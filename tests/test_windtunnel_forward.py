"""
DG_windtunnel_model and DG_postprocessor without an FFD block or mesh warper:
a forward flow analysis on a fixed mesh, with and without a CSDL graph, and
the adjoint derivative with respect to alpha against finite differences.

The domain is a jittered unit square whose bottom side is the "body" wall;
the rest of the boundary is the characteristic far field.
"""
import os

import numpy as np
import pytest
from mpi4py import MPI

import csdl_alpha as csdl

from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model

from cases import jittered_square

BC = {'rho': 1.0, 'p': 1.0, 'M': 0.5, 'alpha': np.radians(2.0)}


def bottom_wall(x):
    return x[1] < 1e-8


@pytest.fixture
def in_tmp_dir(tmp_path):
    """The windtunnel writes output files into the working directory: use one
    temporary directory, shared by all ranks."""
    comm = MPI.COMM_WORLD
    path = comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0)
    cwd = os.getcwd()
    os.chdir(path)
    yield
    # collect what the test left unreferenced while the working directory still exists: an ADIOS2
    # writer destroyed later, after the chdir, aborts the process
    import gc
    from petsc4py import PETSc
    gc.collect()
    PETSc.garbage_cleanup(comm)       # PETSc objects of parallel communicators are freed in a queue
    comm.Barrier()
    os.chdir(cwd)


def make_windtunnel():
    wt = DG_windtunnel_model(jittered_square(8), BC, moments=[("pitch", (0.25, 0.), "pitch")],
                             mesh_inner_bdry_function=bottom_wall,
                             poly_order=0, filename_suffix="test_forward")
    wt.euler_residual_conv_limit = 1e-12
    wt.set_up_sim()
    return wt


@pytest.mark.unit_test
def test_forward_analysis_without_csdl(in_tmp_dir):
    wt = make_windtunnel()
    assert wt.ffd is None and wt.mesh_warper is None
    u, converged, forces = wt.solve_forward()
    assert converged
    assert set(forces) >= {"L", "D", "c_l", "c_d", "moments"}
    assert set(forces["moments"]["pitch"]) == {"M", "c_m"}
    # forces_and_coefficients agrees with the postprocessor's own assemblies
    L, c_l = wt.postprocessor.compute_cl(u)
    assert forces["L"] == L and forces["c_l"] == c_l
    with pytest.raises(RuntimeError):
        wt.wall_geometry()


@pytest.mark.verification
def test_forward_csdl_graph_alpha_derivative(in_tmp_dir):
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    wt = make_windtunnel()
    alpha = csdl.Variable(name='alpha', value=np.array([BC['alpha']]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    sim.run()
    D0 = float(sim[out.D][0])
    totals = sim.compute_totals()
    dD = float(np.asarray(totals[out.D, alpha]).ravel()[0])

    # finite differences of plain forward solves
    h = 1e-6
    a0 = BC['alpha']
    Dp = wt.solve_forward(a0 + h)[2]["D"]
    Dm = wt.solve_forward(a0 - h)[2]["D"]
    fd = (Dp - Dm) / (2 * h)
    assert abs(fd - dD) < 1e-5 * max(abs(fd), 1e-12), (fd, dD)
    assert abs(wt.solve_forward(a0)[2]["D"] - D0) < 1e-10


def rans_alpha_derivative(release, alphas):
    """D and dD/dalpha of a laminar-ish RANS flow at each alpha in turn, in one
    CSDL graph (forward solve, then adjoint, per evaluation)."""
    from dragonfly_sim.core.RANS_model import CompressibleRANSModel
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    wt = DG_windtunnel_model(jittered_square(8), BC, mesh_inner_bdry_function=bottom_wall,
                             poly_order=0, filename_suffix="test_release",
                             model_class=CompressibleRANSModel, model_kwargs={'Re': 1e3})
    wt.euler_residual_conv_limit = 1e-12
    wt.max_newton_iterations = 400
    wt.release_solver_memory = release
    wt.set_up_sim()
    alpha = csdl.Variable(name='alpha', value=np.array([BC['alpha']]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    results = []
    for a in alphas:
        sim[alpha] = np.array([a])
        sim.run()
        totals = sim.compute_totals()
        results.append((float(sim[out.D][0]), float(np.asarray(totals[out.D, alpha]).ravel()[0])))
    # close the output files here: the graph keeps the model alive past the
    # test, and a VTX writer closed after leaving the temporary directory fails
    from dragonfly_sim.utils.filewriter import FileWriter
    for writer in vars(wt.sim_model.flow).values():
        if isinstance(writer, FileWriter) and writer.writer is not None:
            writer.writer.close()
    return wt, results


@pytest.mark.verification
def test_release_solver_memory_gives_the_same_rans_derivatives(in_tmp_dir):
    """release_solver_memory frees the flow solver after every forward solve and
    the condensed dR/dU after every adjoint; both are rebuilt when next needed,
    so values and adjoint derivatives are unchanged. And the derivatives match
    central differences of forward solves: the wall's end cells touch the far
    field, so the drag also depends on alpha through the reconstructed
    gradient (the postprocessor's alpha partial)."""
    alphas = [np.radians(2.0), np.radians(2.5)]
    _, kept = rans_alpha_derivative(False, alphas)
    wt, released = rans_alpha_derivative(True, alphas)
    flow = wt.sim_model.flow
    assert not flow.solver_is_set_up and not hasattr(flow, "_dRdu_condensed")
    for (D, dD), (D_r, dD_r) in zip(kept, released):
        assert abs(D_r - D) <= 1e-10 * abs(D), (D, D_r)
        assert abs(dD_r - dD) <= 1e-8 * abs(dD), (dD, dD_r)
    a, h = alphas[-1], 1e-6
    fd = (wt.solve_forward(a + h)[2]["D"] - wt.solve_forward(a - h)[2]["D"]) / (2 * h)
    assert abs(fd - released[-1][1]) < 1e-5 * abs(fd), (fd, released[-1][1])


@pytest.mark.parametrize("once", [False, True])
@pytest.mark.unit_test
def test_solution_file_fields_and_write_once_per_design(once, in_tmp_dir, monkeypatch):
    """The solution file holds the state as separate fields plus velocity and
    pressure; with write_once_per_design, re-evaluating a design (CSDL re-runs
    the model for the derivatives) writes no second frame."""
    from dragonfly_sim.core.RANS_model import CompressibleRANSModel
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    wt = DG_windtunnel_model(jittered_square(6), BC, mesh_inner_bdry_function=bottom_wall,
                             poly_order=0, filename_suffix="test_fields",
                             model_class=CompressibleRANSModel, model_kwargs={'Re': 1e3})
    wt.max_newton_iterations = 400
    wt.write_once_per_design = once
    wt.set_up_sim()
    flow = wt.sim_model.flow
    writer = flow.fom_solution_writer
    assert writer.field_names == ["density", "momentum", "energy", "rho_nu_tilde",
                                  "velocity", "pressure"]
    labels = []
    monkeypatch.setattr(writer, "interpolate_and_write",
                        lambda values, write_counter=None, time=None: labels.append(
                            (write_counter, {k: v.x.array.copy() for k, v in values.items()})))
    alpha = csdl.Variable(name='alpha', value=np.array([BC['alpha']]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    sim.run()
    sim.compute_totals()            # evaluates the same design again
    sim[alpha] = np.array([BC['alpha'] + 0.01])
    sim.run()
    assert [k for k, _ in labels] == ([0, 2] if once else [0, 1, 2])

    # the fields of the last frame are the components of the state
    values = labels[-1][1]
    U = flow.u_vec.x.array.reshape(-1, flow.n_state)
    np.testing.assert_allclose(values["density"], U[:, 0], rtol=1e-14)
    np.testing.assert_allclose(values["momentum"].reshape(-1, 2), U[:, 1:3], rtol=1e-14)
    np.testing.assert_allclose(values["energy"], U[:, 3], rtol=1e-14)
    np.testing.assert_allclose(values["rho_nu_tilde"], U[:, 4], rtol=1e-14)
    np.testing.assert_allclose(values["velocity"].reshape(-1, 2), U[:, 1:3] / U[:, :1], rtol=1e-13)
    p = 0.4 * (U[:, 3] - 0.5 * (U[:, 1] ** 2 + U[:, 2] ** 2) / U[:, 0])
    np.testing.assert_allclose(values["pressure"], p, rtol=1e-12)
    for w in (writer, wt.mesh._deformation_writer):
        if w is not None and w.writer is not None:
            w.writer.close()


@pytest.mark.verification
def test_muscl_euler_alpha_derivative(in_tmp_dir):
    """MUSCLEulerModel: the Euler model with the Green-Gauss MUSCL
    reconstruction converges by PTC, takes the condensed path, and its
    adjoint dD/dalpha matches finite differences of forward solves."""
    from dragonfly_sim.core.MUSCL_Euler_model import MUSCLEulerModel
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    wt = DG_windtunnel_model(jittered_square(8), BC, mesh_inner_bdry_function=bottom_wall,
                             poly_order=0, filename_suffix="test_muscl", model_class=MUSCLEulerModel)
    wt.euler_residual_conv_limit = 1e-12
    wt.max_newton_iterations = 400
    wt.release_solver_memory = True
    wt.set_up_sim()
    assert wt.sim_model.has_condensed_jacobian and wt.sim_model.face_traces is not None
    alpha = csdl.Variable(name='alpha', value=np.array([BC['alpha']]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    sim.run()
    assert wt.sim_model.last_solve_converged
    D0 = float(sim[out.D][0])
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    h = 1e-6
    a0 = BC['alpha']
    fd = (wt.solve_forward(a0 + h)[2]["D"] - wt.solve_forward(a0 - h)[2]["D"]) / (2 * h)
    assert abs(fd - dD) < 1e-5 * max(abs(fd), 1e-12), (fd, dD)
    assert abs(wt.solve_forward(a0)[2]["D"] - D0) < 1e-10
    w = wt.sim_model.fom_solution_writer
    if w.writer is not None:
        w.writer.close()


def _reversed_warm_start(wt):
    """A finite warm start that the solve cannot recover from in one Newton pass: the converged flow
    with its momentum reversed."""
    V = wt.sim_model.functionspaces["V"]
    n_owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    u = np.array(wt.previous_solution, copy=True)
    for j in (1, 2):                                          # the momentum components (2D)
        dofs = np.asarray(V.sub(j).collapse()[1])
        dofs = dofs[dofs < n_owned]
        u[dofs] *= -1.0
    return u


def _failing_warm_start(wt, ptc):
    """A converged cold solve, then a warm start (the flow with its momentum reversed) that a 2-step
    budget cannot converge. Returns the cold solution."""
    wt.sim_model.use_ptc = ptc
    u_cold, converged, _ = wt.solve_forward()
    assert converged and wt.fom_restarts == 0
    wt.previous_solution = _reversed_warm_start(wt)
    wt.sim_model.max_newton_iterations = 2
    wt.fom_restart_max_steps = 400
    return u_cold


def _record_cfls(wt):
    term = wt.sim_model.time_integrator.term
    seen, set_cfl = [], term.set_cfl
    term.set_cfl = lambda c: (seen.append(c), set_cfl(c))[1]
    return seen


@pytest.mark.unit_test
def test_a_full_solve_keeps_its_cfl_after_a_reduced_one(in_tmp_dir):
    """A full-order solve whose warm start is not the end state of the last full-order solve, as after an accepted
    reduced-order solution, continues at the last solve's final CFL instead of ramping up from cfl0, to the same state."""
    states, steps = [], []
    for reduced in (False, True):
        wt = make_windtunnel()
        wt.sim_model.use_ptc = True
        wt.solve_forward()
        cfl = wt.sim_model.time_integrator._steady_end[1]
        if reduced:                 # stands in for the solution of a reduced-order model
            wt.previous_solution = wt.previous_solution * (1.0 + 1e-6)
        seen = _record_cfls(wt)
        u, converged, _ = wt.solve_forward(BC['alpha'] + 1e-3)
        assert converged and seen[0] == cfl > 100.0
        states.append(u)
        steps.append(wt.sim_model.time_integrator.last_steady_steps)
    assert steps[1] <= steps[0] + 1
    np.testing.assert_allclose(states[1], states[0], rtol=0, atol=1e-8)


@pytest.mark.unit_test
@pytest.mark.parametrize("mode", ["warm", "cold", None])
def test_failed_warm_start_is_solved_again(in_tmp_dir, mode):
    """A warm-started PTC solve that does not converge is solved once more (fom_restart): 'warm' from
    the same warm start with the CFL starting at fom_restart_cfl0, 'cold' from the free stream at the
    model's cfl0, both within fom_restart_max_steps, reaching the cold solve's state; None reports it
    unconverged. The solver settings the retry changes are restored."""
    wt = make_windtunnel()
    wt.fom_restart = mode
    u_cold = _failing_warm_start(wt, ptc=True)
    seen = _record_cfls(wt)
    settings = dict(wt.sim_model.ptc_settings)
    u, converged, _ = wt.solve_forward()
    assert wt.sim_model.max_newton_iterations == 2
    assert wt.sim_model.ptc_settings == settings and wt.sim_model.ptc_warm_start
    rank0 = wt.mesh.mesh.comm.rank == 0          # (the data store is kept on rank 0)
    if mode is None:
        assert not converged and wt.fom_restarts == 0 and (not rank0 or wt.data_store.fom_restarts == [])
        return
    assert converged and wt.fom_restarts == 1
    if rank0:
        (record,) = wt.data_store.fom_restarts
        assert record[1] == mode and record[3]
    # the retry's first step: the first CFL after the failed attempt's 2 steps
    first_retry_cfl = seen[2]
    assert first_retry_cfl == (wt.fom_restart_cfl0 if mode == "warm" else 5.0), seen[:4]
    np.testing.assert_allclose(u, u_cold, rtol=0, atol=1e-8)


@pytest.mark.unit_test
def test_warm_retry_needs_ptc(in_tmp_dir):
    """fom_restart='warm' does not retry a plain Newton solve (it would repeat it)."""
    wt = make_windtunnel()
    _failing_warm_start(wt, ptc=False)
    u, converged, _ = wt.solve_forward()
    assert not converged and wt.fom_restarts == 0


@pytest.mark.unit_test
def test_fom_restart_option_is_validated():
    with pytest.raises(ValueError):
        DG_windtunnel_model(jittered_square(4), BC, mesh_inner_bdry_function=bottom_wall, poly_order=0,
                            filename_suffix="test_restart_option", fom_restart='freestream')
