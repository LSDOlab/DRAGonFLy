"""
core/reduced_order_model.py: the LSPG POD reduced-order model, for the Euler
and the RANS model through the same interface, and its use in
DG_windtunnel_model.

The flow cases are the jittered unit square of test_windtunnel_forward.py
with the bottom side as the body wall: slip for Euler, adiabatic no-slip
(SA-neg RANS, pseudo-transient continuation) for RANS.
"""
import gc
import os

import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc
import ufl
import dolfinx
from csdl_alpha.api import manager as csdl_manager
from csdl_alpha.src.recorder import Namespace

from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.reduced_order_model import ReducedOrderModel, LSPGSolver
from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.core.pod import PODBasis

from cases import jittered_square

BC = {'rho': 1.0, 'p': 1.0, 'M': 0.5, 'alpha': np.radians(2.0)}


_WINDTUNNELS = []


def _close_writers(wt):
    """Close a windtunnel's ADIOS2 writers. A writer destroyed later, after the
    working directory changed, cannot find its relative path and ADIOS2
    aborts the process."""
    m, mesh = wt.sim_model, wt.mesh
    writers = [getattr(m, "fom_solution_writer", None), getattr(m, "fom_pressure_writer", None),
               getattr(mesh, "_deformation_writer", None)]
    writers += list((getattr(mesh, "_quality_writers", None) or {}).values())
    for w in writers:
        if w is not None and w.writer is not None:
            w.writer.close()
            w.writer = None


@pytest.fixture
def in_tmp_dir(tmp_path):
    """The windtunnel writes output files into the working directory."""
    comm = MPI.COMM_WORLD
    path = comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0)
    cwd = os.getcwd()
    os.chdir(path)
    yield
    meshes = [wt.mesh.mesh for wt in _WINDTUNNELS]
    while _WINDTUNNELS:
        wt = _WINDTUNNELS.pop()
        _close_writers(wt)
        solver = getattr(wt.sim_model, "solver", None)
        if solver is not None:
            solver._snes.destroy()      # it holds the solver's methods: a cycle Python's collector does not see
        del wt, solver
    # csdl holds every graph built so far, with its model: in a list of recorders and in the default value of
    # an argument (Namespace's nodes=[], one list for the whole process)
    csdl_manager.constructed_recorders.clear()
    shared_nodes = Namespace.__init__.__defaults__[0]
    if shared_nodes:
        shared_nodes.clear()
    # free the models with their communicators (under MPI, PETSc queues the destroyed objects of each mesh's
    # communicator until garbage_cleanup), or the module runs out of MPICH's 2048
    gc.collect()
    for mesh in meshes:
        PETSc.garbage_cleanup(mesh.comm)
    comm.Barrier()
    os.chdir(cwd)


def make_windtunnel(kind, rom=None, Re=200.0, suffix="rom", **extra):
    kw = dict(extra)
    if kind == "rans":
        kw.update(model_class=CompressibleRANSModel, model_kwargs={"Re": Re})
    wt = DG_windtunnel_model(jittered_square(8), BC, moments=[("pitch", (0.25, 0.), "pitch")],
                             mesh_inner_bdry_function=lambda x: x[1] < 1e-8,
                             poly_order=0, filename_suffix="{}_{}".format(suffix, kind),
                             reduced_order_model=rom, **kw)
    wt.euler_residual_conv_limit = 1e-11
    wt.set_up_sim()
    _WINDTUNNELS.append(wt)
    return wt


def global_array(comm, local):
    return np.concatenate(comm.allgather(np.asarray(local)))


# ----------------------------------------------------------------------
# Model interface
# ----------------------------------------------------------------------
@pytest.mark.unit_test
def test_state_scales(in_tmp_dir):
    wt = make_windtunnel("euler")
    m = wt.sim_model
    inlet = m.farfield_conditions
    U = inlet['M'] * inlet['c']
    assert m.state_scales() == pytest.approx([1.0, U, U, 1.0 / 0.4 + 0.5 * U**2], rel=1e-14)


@pytest.mark.unit_test
def test_rans_state_scales_match_the_limiter_scales(in_tmp_dir):
    wt = make_windtunnel("rans", Re=6e6)
    m = wt.sim_model
    tm = m.turbulence_model
    scales = m.state_scales()
    assert len(scales) == m.n_state == 5
    expected_extra = 1e3 * tm.chi_inf * float(m.mu_inf_const.value)
    assert scales[4] == pytest.approx(expected_extra, rel=1e-12)
    # the MUSCL limiter reads the same expressions
    lim = m._limiter_scales()
    assert [float(s) for s in lim[:4]] == pytest.approx(scales[:4], rel=1e-14)


@pytest.mark.unit_test
def test_steady_residual_switches_the_pseudo_time_term_off(in_tmp_dir):
    wt = make_windtunnel("rans")
    m = wt.sim_model
    assert m.use_ptc
    m.set_up_solver()
    term = m.time_integrator.term
    term.set_cfl(3.0)
    U_old = term.U_old
    U_old.x.array[:] = m.u_vec.x.array
    U_old.x.array[0::m.n_state] *= 1.01        # make the pseudo term nonzero
    U_old.x.scatter_forward()

    b_ptc = m.problem._b.duplicate()
    m.problem.F(m.u_vec.x.petsc_vec, b_ptc)
    with m.steady_residual():
        assert float(term.inv_cfl.value) == 0.0 and float(term.inv_dt.value) == 0.0
        b_steady = m.problem._b.duplicate()
        m.problem.F(m.u_vec.x.petsc_vec, b_steady)
    assert float(term.inv_cfl.value) == pytest.approx(1.0 / 3.0)
    m._ensure_residual_vector()
    m._assemble_physical_residual()
    diff = b_steady.copy()
    diff.axpy(-1.0, m.residual_vec_physical)
    assert diff.norm() <= 1e-12 * max(m.residual_vec_physical.norm(), 1.0)
    b_ptc.axpy(-1.0, b_steady)
    assert b_ptc.norm() > 1e-6
    for v in (b_ptc, b_steady, diff):
        v.destroy()


@pytest.mark.unit_test
def test_positivity_step_length_caps_and_limits(in_tmp_dir):
    m = make_windtunnel("euler").sim_model
    x = m.u_vec.x.petsc_vec
    dx = x.duplicate()
    dx.set(0.0)
    theta, cap = m.positivity_step_length(x, dx)
    assert cap == 0.0
    # a step that empties the density everywhere at theta = 1
    dx.array[0::m.n_state] = x.array[0::m.n_state]
    theta, cap = m.positivity_step_length(x, dx)
    assert 0.0 < theta < 1.0 and theta <= cap
    dx.destroy()


# ----------------------------------------------------------------------
# Inner product and basis
# ----------------------------------------------------------------------
@pytest.mark.unit_test
def test_default_W_is_the_state_scaled_euclidean_product(in_tmp_dir):
    rom = ReducedOrderModel(rb_size=4)
    assert (rom.inner_product, rom.state_scaling) == ("euclidean", "freestream")
    wt = make_windtunnel("rans", rom=rom, Re=6e6)
    m = wt.sim_model
    w = rom.W.w.getArray().reshape(-1, m.n_state)
    assert w == pytest.approx(np.tile(1.0 / rom.scales**2, (w.shape[0], 1)), rel=1e-14)


@pytest.mark.unit_test
def test_W_is_the_scaled_L2_inner_product(in_tmp_dir):
    rom = ReducedOrderModel(rb_size=4, inner_product="l2")
    wt = make_windtunnel("rans", rom=rom, Re=6e6)
    m = wt.sim_model
    s = rom.scales
    u = m.u_vec
    form = sum(u[k]**2 / s[k]**2 for k in range(m.n_state)) * m.forms.dx
    comm = m.mesh_obj.mesh.comm
    exact = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(form)), op=MPI.SUM)
    x = u.x.petsc_vec
    Wx = x.duplicate()
    rom.W.mult(x, Wx)
    assert x.dot(Wx) == pytest.approx(exact, rel=1e-12)
    Wx.destroy()


@pytest.mark.parametrize("inner_product, scaling", [("l2", "freestream"), ("l2", None), ("euclidean", None)])
@pytest.mark.unit_test
def test_restriction_inverts_expansion(in_tmp_dir, inner_product, scaling):
    rom = ReducedOrderModel(rb_size=3, inner_product=inner_product, state_scaling=scaling)
    wt = make_windtunnel("euler", rom=rom)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    rng = np.random.default_rng(1)
    x = m.u_vec.x.petsc_vec
    for j in range(3):
        x.array[:] = rng.standard_normal(x.getLocalSize())
        rom.pod.snapshot_matrix.process_and_append_to_snapshot_lists(x, np.array([float(j)]))
    rom.pod.construct_basis(rb_size=3, layout_vec=x)
    solver = LSPGSolver(rom.pod.basis, comm, W=None if rom.W is None else rom.W.w)
    a = np.array([0.3, -1.2, 2.0])
    solver.expand(a, m.u_vec)
    assert solver.restrict(x) == pytest.approx(a, rel=1e-12, abs=1e-12)
    assert (rom.W is None) == (inner_product == "euclidean" and scaling is None)


@pytest.mark.unit_test
def test_scaled_L2_keeps_the_turbulence_variable_under_truncation(in_tmp_dir):
    """
    At Re 6e6 rho*nu_tilde is ~1e-4 against rho*E ~ 2. Four snapshots: three
    mean-flow perturbations (relative sizes 1, 1, 1e-3) and one perturbing
    rho*nu_tilde alone by its own scale; max_rank 3 drops one. The Euclidean
    POD drops the rho*nu_tilde direction; with the state scaling (with or
    without the mass matrix) the small mean-flow perturbation goes instead.
    """
    errors = {}
    for inner, scaling in (("euclidean", "freestream"), ("l2", "freestream"), ("euclidean", None)):
        rom = ReducedOrderModel(rb_size=3, max_rank=3, inner_product=inner, state_scaling=scaling)
        wt = make_windtunnel("rans", rom=rom, Re=6e6, suffix="trunc_{}_{}".format(inner, scaling))
        m = wt.sim_model
        comm = m.mesh_obj.mesh.comm
        scales = np.asarray(m.state_scales())
        x = m.u_vec.x.petsc_vec
        n_cells = x.getLocalSize() // m.n_state
        rng = np.random.default_rng(5 + comm.rank)
        snapshots = []
        for k, amp in enumerate((1.0, 1.0, 1e-3)):
            d = np.zeros((n_cells, m.n_state))
            d[:, :4] = amp * 1e-2 * scales[:4] * rng.standard_normal((n_cells, 4))
            snapshots.append(d.ravel())
        d = np.zeros((n_cells, m.n_state))
        d[:, 4] = 1e-2 * scales[4] * rng.standard_normal(n_cells)
        snapshots.append(d.ravel())
        for j, snap in enumerate(snapshots):
            x.array[:] = snap
            rom.pod.snapshot_matrix.process_and_append_to_snapshot_lists(x, np.array([float(j)]))
        rom.pod.construct_basis(rb_size=3, layout_vec=x)
        solver = LSPGSolver(rom.pod.basis, comm, W=None if rom.W is None else rom.W.w)
        # relative W-error of projecting the turbulence snapshot onto the basis
        x.array[:] = snapshots[3]
        solver.expand(solver.restrict(x), m.u_vec)
        proj = m.u_vec.x.petsc_vec.getArray().copy()
        err = comm.allreduce(np.sum(((proj - snapshots[3]).reshape(-1, m.n_state)[:, 4])**2), op=MPI.SUM)
        ref = comm.allreduce(np.sum(snapshots[3].reshape(-1, m.n_state)[:, 4]**2), op=MPI.SUM)
        errors[(inner, scaling)] = np.sqrt(err / ref)
    assert errors[("euclidean", "freestream")] < 1e-8
    assert errors[("l2", "freestream")] < 1e-8
    assert errors[("euclidean", None)] > 0.5


# ----------------------------------------------------------------------
# LSPG solve, Euler and RANS through one interface
# ----------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["euler", "rans"])
@pytest.mark.verification
def test_lspg_recovers_a_solution_in_the_basis(in_tmp_dir, kind):
    """With the converged FOM state u* in the snapshot set, the ROM started
    from another state converges back to u* and to FOM-level eta, for each
    inner product. The three FOM solves are shared by the inner products."""
    wt = make_windtunnel(kind)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    states = {}
    for a in (2.0, 2.8, 2.4):
        u, converged, _ = wt.solve_forward(np.radians(a))
        assert converged
        states[a] = u
    m.set_angle_of_attack(np.radians(2.4))
    for inner_product, scaling in (("euclidean", "freestream"), ("l2", "freestream"), ("euclidean", None)):
        rom = ReducedOrderModel(rb_size=5, inner_product=inner_product, state_scaling=scaling,
                                eta_threshold=1e-9)
        rom.set_up(m)
        for a, u in states.items():
            m.set_u_vec(u)
            rom.add_snapshot(m, np.array([np.radians(a)]))
        # start from u*(2.0) at alpha 2.4
        m.set_u_vec(states[2.0])
        if kind == "rans":
            m.time_integrator.term.set_cfl(7.0)
        result = rom.solve(m, np.array([np.radians(2.4)]))
        assert result is not None and result.converged and result.accepted, (inner_product, scaling)
        u_rom, u_fom = global_array(comm, result.solution), global_array(comm, states[2.4])
        assert np.linalg.norm(u_rom - u_fom) <= 1e-8 * np.linalg.norm(u_fom), (inner_product, scaling)
        assert result.eta < 1e-10, (inner_product, scaling)
        if kind == "rans":
            assert float(m.time_integrator.term.inv_cfl.value) == pytest.approx(1.0 / 7.0)
        rom.destroy()


# ----------------------------------------------------------------------
# DG_windtunnel_model
# ----------------------------------------------------------------------
# alpha close to the first snapshot's (2 degrees). The
# ROM interpolating between two snapshots reaches eta ~3e-7 (Euler) and is
# rejected; with three it reaches 1e-10 (Euler) / 5e-9 (RANS at Re 200)
ALPHAS = (2.0, 2.6, 2.3, 2.1, 2.45)


@pytest.mark.parametrize("kind, eta_threshold, run_fom", [("euler", 1e-9, False), ("rans", 1e-7, True)])
@pytest.mark.unit_test
def test_windtunnel_accepts_the_rom_between_snapshots(in_tmp_dir, kind, eta_threshold, run_fom):
    """Two FOM snapshots, a rejected ROM (third snapshot), then two accepted
    ROM solutions. Without run_fom_every_evaluation (Euler) the accepted ROM
    solution is the output and the warm start and no FOM runs; with it (RANS)
    the FOM runs too and the coefficient errors are recorded."""
    rom = ReducedOrderModel(rb_size=5, eta_threshold=eta_threshold, run_fom_every_evaluation=run_fom)
    wt = make_windtunnel(kind, rom=rom)
    out = []
    for a in ALPHAS:
        out.append(wt.solve_forward(np.radians(a)))
        wt.eval_idx += 1                 # as solve_residual_equations does: records match by eval_idx
    assert all(c for _, c, _ in out)
    assert rom.n_snapshots == 3          # the two first evaluations and the rejected third
    if MPI.COMM_WORLD.rank == 0:
        ds = wt.data_store
        assert [acc for _, acc in ds.ROM_meets_threshold] == [False, True, True]
        assert len(ds.ROM_lspg_converged) == 3
        assert all(isinstance(c, (bool, np.bool_)) for _, c in ds.ROM_lspg_converged)
        assert len(ds.global_snapshot_sing_vals_per_iteration) == 3
        assert len(ds.FOM_walltime) == (len(ALPHAS) if run_fom else 3)
        assert len(ds.rom_coefficient_errors) == (3 if run_fom else 1)
        # L2 state errors, over the domain and the wall, wherever the FOM ran after the ROM
        for errors in (ds.absolute_l2_errors_per_iteration, ds.relative_l2_errors_per_iteration,
                       ds.absolute_l2_bdry_errors_per_iteration, ds.relative_l2_bdry_errors_per_iteration):
            assert [e[0] for e in errors] == [e[0] for e in ds.rom_coefficient_errors]
        for _, rel in ds.relative_l2_errors_per_iteration[1:] + ds.relative_l2_bdry_errors_per_iteration[1:]:
            assert 0.0 <= rel < 1e-3
        for _, dcd, dcl, dcm in ds.rom_coefficient_errors[1:]:
            assert max(abs(dcd), abs(dcl), abs(dcm)) < 1e-6
        # every postprocessor output is stored by name for the ROM (and the FOM if it ran)
        names = {"L", "D", "c_l", "c_d", "M_pitch", "c_m_pitch"}
        assert set(ds.output_names) == names
        assert all(len(ds.ROM_outputs[n]) == 3 for n in names)
        for n in names:
            idx, err = ds.output_errors(n, relative=False)
            # an output has an error wherever the FOM ran after the ROM: the same evaluations as rom_coefficient_errors
            assert list(idx) == [e[0] for e in ds.rom_coefficient_errors]
            ref = {"c_d": 1, "c_l": 2, "c_m_pitch": 3}
            if n in ref:
                assert err == pytest.approx([e[ref[n]] for e in ds.rom_coefficient_errors], abs=1e-14)
            if run_fom:
                assert np.all(np.abs(ds.output_errors(n)[1][1:]) < 1e-3)
    u = out[-1][0]
    assert np.array_equal(wt.previous_solution, u)
    if not run_fom:
        # the output is the ROM solution itself
        m = wt.sim_model
        m.set_u_vec(u)
        assert m.relative_residual_norm(m._assemble_physical_residual()) < eta_threshold


@pytest.mark.unit_test
def test_windtunnel_reuses_the_rom_solution_of_a_requeried_design(in_tmp_dir, monkeypatch):
    """A re-evaluation of the design the ROM solved and accepted last returns that solution and keeps its
    adjoint without solving again; a stricter eta_threshold, or a new snapshot, makes it solve again."""
    rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-9)
    wt = make_windtunnel("euler", rom=rom, suffix="reuse")
    for a in ALPHAS[:3]:
        wt.solve_forward(np.radians(a))
        wt.eval_idx += 1
    solves = []
    solve = rom.solve
    monkeypatch.setattr(rom, "solve", lambda *args: solves.append(1) or solve(*args))
    a = np.radians(ALPHAS[3])

    u, converged, outputs = wt.solve_forward(a)
    wt.eval_idx += 1
    assert converged and wt.last_solve_rom_accepted and len(solves) == 1
    adjoint, eta = rom.adjoint, rom._last_accepted[2].eta
    u_again, converged, outputs_again = wt.solve_forward(a)
    wt.eval_idx += 1
    assert converged and wt.last_solve_rom_accepted and len(solves) == 1
    assert np.array_equal(u_again, u) and outputs_again == outputs
    assert rom.adjoint is adjoint
    if MPI.COMM_WORLD.rank == 0:
        ds = wt.data_store
        assert [acc for _, acc in ds.ROM_meets_threshold][-2:] == [True, True]
        assert ds.ROM_walltime[-1][1] == 0.0 and ds.rom_relative_residuals[-1][1] == eta

    # a stricter eta_threshold rejects the stored solution: the ROM solves again
    rom.eta_threshold = 0.5 * eta
    assert rom.reusable_result(np.array([a])) is None
    rom.eta_threshold = 1e-9
    assert rom.reusable_result(np.array([a])) is not None
    # a new snapshot changes the bases a solve would build
    rom.add_snapshot(wt.sim_model, np.array([np.radians(ALPHAS[4])]))
    assert rom.reusable_result(np.array([a])) is None
    wt.solve_forward(a)
    assert len(solves) == 2


@pytest.mark.parametrize("kind, eta_threshold", [("euler", 1e-9), ("rans", 1e-7)])
@pytest.mark.verification
def test_windtunnel_rom_adjoint(in_tmp_dir, kind, eta_threshold):
    """
    dD/dalpha through CSDL with a ROM. At 2.3 degrees the ROM (two snapshots)
    is rejected and the FOM solves; compute_totals re-runs that design, which
    then skips the ROM and takes the full-order adjoint. At 2.45 degrees (three
    snapshots) the ROM is accepted, the derivative takes the reduced adjoint,
    and it matches central differences of the ROM's own solves (accepted at
    both points; the global basis is fixed).
    """
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, eta_threshold=eta_threshold)
    wt = make_windtunnel(kind, rom=rom, suffix="adjoint")
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    root = MPI.COMM_WORLD.rank == 0
    ds = wt.data_store

    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
    # the rejected third solve: its adjoint is kept (for the comparison with the full-order one),
    # but is not the one the derivative uses
    assert rom.n_snapshots == 3 and rom.adjoint is not None and not rom.adjoint.accepted
    sim.compute_totals()
    assert rom.n_snapshots == 3 and rom.adjoint is not None and not rom.adjoint.accepted
    if root:
        assert [acc for _, acc in ds.ROM_meets_threshold] == [False]
        fom_kinds = [k for _, k, _ in ds.adjoint_solves]
        assert fom_kinds and set(fom_kinds) == {"fom"}

    a = np.radians(ALPHAS[4])
    sim[alpha] = np.array([a])
    sim.run()
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert rom.adjoint is not None and rom.adjoint.accepted
    h = 1e-5
    fd = (wt.solve_forward(a + h)[2]["D"] - wt.solve_forward(a - h)[2]["D"]) / (2 * h)
    PETSc.Sys.Print("ROM-ADJOINT-CHECK {}: dD/dalpha {:.12f}, FD of the ROM solves {:.12f}".format(
        kind, dD, fd))
    if root:
        assert [acc for _, acc in ds.ROM_meets_threshold] == [False] + [True] * 4
        assert set(k for _, k, _ in ds.adjoint_solves[len(fom_kinds):]) == {"rom"}
    assert abs(fd - dD) < 1e-6 * abs(fd), (fd, dD)


@pytest.mark.parametrize("kind, eta_threshold", [("euler", 1e-9), ("rans", 1e-7)])
@pytest.mark.verification
def test_windtunnel_adjoint_errors(in_tmp_dir, kind, eta_threshold):
    """
    compute_all_adjoint_errors records the ROM adjoint's error against the
    full-order adjoint at the same state, and leaves the derivative handed to
    the optimizer, and the record of adjoint solves, as they are without it.
    """
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, eta_threshold=eta_threshold)
    wt = make_windtunnel(kind, rom=rom, suffix="adjoint_errors")
    assert wt.compute_all_adjoint_errors is False
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    root = MPI.COMM_WORLD.rank == 0
    ds = wt.data_store

    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
    sim.compute_totals()                 # the rejected design: full-order adjoint, and with the flag off
                                         # nothing is compared
    sim[alpha] = np.array([np.radians(ALPHAS[4])])
    sim.run()
    dD_off = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert rom.adjoint is not None
    n_solves = len(ds.adjoint_solves)
    assert ds.adjoint_errors == []

    wt.compute_all_adjoint_errors = True
    sim.run()                            # the same design: the ROM again
    dD_on = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    # the optimizer still gets the ROM adjoint (the re-run ROM solve restarts from its own
    # solution, hence round-off rather than bitwise equality)
    assert dD_on == pytest.approx(dD_off, rel=1e-9)
    if root:
        assert [k for _, k, _ in ds.adjoint_solves[n_solves:]] == ["rom"]
        (eval_idx, row, absolute, relative, fom_norm, accepted, rom_walltime), = ds.adjoint_errors
        assert eval_idx == ds.adjoint_solves[-1][0] and row == 0 and accepted is True
        assert fom_norm > 0.0 and absolute > 0.0 and rom_walltime > 0.0
        assert relative == pytest.approx(absolute / fom_norm, rel=1e-12)
        assert relative < 1.0
        # the error of the ROM adjoint's contribution to dD/dalpha, small where the vectors are far apart
        (d_eval, d_row, d_accepted, contribution), = ds.adjoint_derivative_errors
        assert (d_eval, d_row, d_accepted) == (eval_idx, row, True) and set(contribution) == {"alpha"}
        assert contribution["alpha"][1] < 1e-4


@pytest.mark.parametrize("kind, eta_threshold", [("euler", 1e-9), ("rans", 1e-7)])
@pytest.mark.verification
def test_windtunnel_adjoint_errors_of_a_rejected_rom(in_tmp_dir, request, kind, eta_threshold):
    """At a design whose ROM solve was rejected the optimizer uses the full-order adjoint, and
    compute_all_adjoint_errors compares the reduced adjoint of the rejected solve, evaluated at
    the full-order state, with it: the derivative is unchanged, the adjoint solve record shows
    only the full-order adjoint, and the error is recorded for every output row."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, eta_threshold=eta_threshold)
    from dragonfly_sim.utils.solver_profiling import PROFILER
    request.addfinalizer(lambda: (PROFILER.configure(enabled=False), PROFILER.reset()))
    wt = make_windtunnel(kind, rom=rom, suffix="adjoint_errors_rejected", profile_phases=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    root = MPI.COMM_WORLD.rank == 0
    ds = wt.data_store

    for a in ALPHAS[:3]:                 # the third solve: two snapshots, the ROM is rejected
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
    assert rom.adjoint is not None and not rom.adjoint.accepted
    dD_off = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    n_solves = len(ds.adjoint_solves)
    assert ds.adjoint_errors == []       # flag off: nothing compared

    wt.compute_all_adjoint_errors = True
    sim.run()                            # the same design: skips the ROM, keeps its adjoint
    assert rom.adjoint is not None and not rom.adjoint.accepted
    dD_on = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert dD_on == pytest.approx(dD_off, rel=1e-9)
    if root:
        assert [k for _, k, _ in ds.adjoint_solves[n_solves:]] == ["fom"]
        (eval_idx, row, absolute, relative, fom_norm, accepted, rom_walltime), = ds.adjoint_errors
        assert eval_idx == ds.adjoint_solves[-1][0] and row == 0 and accepted is False
        assert fom_norm > 0.0 and absolute > 0.0 and rom_walltime > 0.0
        assert relative == pytest.approx(absolute / fom_norm, rel=1e-12)
        # the phases of the adjoint the optimizer used, and of the reference solve, are separate
        kinds = [k for _, k, _ in ds.phase_times if k.startswith("adjoint")]
        assert kinds.count("adjoint_fom") == 2 and kinds.count("adjoint_rom_reference") == 1
        assert "adjoint_rom" not in kinds


@pytest.mark.verification
def test_windtunnel_records_phase_times(in_tmp_dir):
    """profile_phases records the phases of every forward evaluation, of its ROM and FOM flow
    solves and of its adjoint in data_store.phase_times; the adjoint is the ROM's here."""
    import csdl_alpha as csdl
    from dragonfly_sim.utils.solver_profiling import PROFILER
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-9)
    wt = make_windtunnel("euler", rom=rom, suffix="phases", profile_phases=True)
    try:
        alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
        alpha.set_as_design_variable()
        u_vec = wt.evaluate(alpha=alpha)
        out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
        out.D.set_as_objective()
        recorder.stop()
        sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
        for a in tuple(ALPHAS[:3]) + (ALPHAS[4],):
            sim[alpha] = np.array([np.radians(a)])
            sim.run()
        sim.compute_totals()                       # at ALPHAS[4]: the ROM was accepted
        if MPI.COMM_WORLD.rank == 0:
            ds = wt.data_store
            kinds = [k for _, k, _ in ds.phase_times]
            # compute_totals re-runs the design, hence five forward evaluations
            assert kinds.count("forward") == 5 and "fom" in kinds and "rom" in kinds
            assert kinds[-1] == "adjoint_rom"
            idx, forward = ds.phase_time_series("forward", by_group=True)
            assert list(idx) == [0, 1, 2, 3, 4]
            assert "assemble" in forward and "solve" in forward
            # self times partition a record: the phases of the ROM solve add up to no more than
            # the wall time recorded for it, which also covers the unprofiled remainder
            _, rom_phases = ds.phase_time_series("rom", by_group=True)
            assert sum(v.sum() for v in rom_phases.values()) <= sum(w for _, w in ds.ROM_walltime) + 1e-6
            assert all(v >= 0.0 for _, _, p in ds.phase_times for t in p.values() for v in t[:2])
    finally:
        PROFILER.configure(enabled=False)
        PROFILER.reset()


@pytest.mark.verification
def test_recorded_outputs_are_the_optimizers(in_tmp_dir):
    """With use_postprocessor, the outputs recorded for every solve are those of the
    postprocessor the optimizer evaluates, including a moment the windtunnel model was not
    built with, at the evaluation's own angle of attack (the lift direction follows alpha)."""
    import csdl_alpha as csdl
    from dragonfly_sim.core.postprocessor import DG_postprocessor
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    wt = make_windtunnel("euler", suffix="outputs")
    pp = DG_postprocessor(wt.mesh, wt.sim_model, wt.WALL_TAG, p_inf_dim=101325.,
                          moments=[("pitch", (0.25, 0.), "pitch"), ("nose", (0., 0.), "pitch")])
    wt.use_postprocessor(pp)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    out = pp.evaluate(wt.evaluate(alpha=alpha), alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    compared = ("L", "D", "M_pitch", "M_nose", "c_l")
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False,
                                         additional_outputs=[getattr(out, n) for n in compared])
    root = MPI.COMM_WORLD.rank == 0
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        if root:
            recorded = {n: v[-1][1] for n, v in wt.data_store.FOM_outputs.items()}
            assert set(recorded) == {"L", "D", "c_l", "c_d", "M_pitch", "c_m_pitch", "M_nose", "c_m_nose"}
            for n in compared:
                assert recorded[n] == pytest.approx(float(np.asarray(sim[getattr(out, n)]).ravel()[0]),
                                                    rel=1e-12, abs=1e-14), n
    with pytest.raises(ValueError, match="mesh and sim_model"):
        wt.use_postprocessor(DG_postprocessor(wt.mesh, make_windtunnel("euler", suffix="other").sim_model,
                                              wt.WALL_TAG))


@pytest.mark.unit_test
def test_windtunnel_falls_back_to_the_fom(in_tmp_dir):
    """eta_threshold 0 never accepts the ROM: every evaluation is the FOM
    from the same warm start, identical to a windtunnel without a ROM (to the
    last bit serially; in parallel two plain windtunnels already differ by
    ~1e-15 run to run)."""
    rom = ReducedOrderModel(rb_size=5, eta_threshold=0.0)
    wt_rom = make_windtunnel("euler", rom=rom, suffix="fallback")
    wt_fom = make_windtunnel("euler", suffix="plain")
    for a in ALPHAS[:4]:
        u_rom, c_rom, f_rom = wt_rom.solve_forward(np.radians(a))
        u_fom, c_fom, f_fom = wt_fom.solve_forward(np.radians(a))
        assert c_rom and c_fom
        assert u_rom == pytest.approx(u_fom, rel=1e-12, abs=1e-12)
        for name, moment in f_rom.pop("moments").items():
            assert moment == pytest.approx(f_fom["moments"][name], rel=1e-12, abs=1e-12)
        f_fom.pop("moments")
        assert f_rom == pytest.approx(f_fom, rel=1e-12, abs=1e-12)
    assert rom.n_snapshots == 4
    if MPI.COMM_WORLD.rank == 0:
        assert [acc for _, acc in wt_rom.data_store.ROM_meets_threshold] == [False, False]


# ----------------------------------------------------------------------
# LSPG and its stopping rules on a linear stand-in model
# ----------------------------------------------------------------------
class _LinearProblem:
    """R(u) = K u - f with a non-symmetric K, in the problem interface the
    ROM uses (F, J, _A, _b)."""

    def __init__(self, K, f, u):
        self._A, self._b, self.K, self.f, self.u = K, f.duplicate(), K, f, u

    def F(self, x, b):
        self.K.mult(x, b)
        b.axpy(-1.0, self.f)

    def J(self, x, A):
        pass


class _LinearModel:
    """The host interface of core/reduced_order_model.py, for R(u) = K u - f."""

    def __init__(self, comm, n=60, n_state=3, seed=11):
        import contextlib
        from types import SimpleNamespace
        rng = np.random.default_rng(seed)
        self.n_state = n_state
        # blocks of n_state per "cell", like a flow state (the state scaling
        # repeats per block)
        x = PETSc.Vec().createMPI((PETSc.DECIDE, n), bsize=n_state, comm=comm)
        rs, re = x.getOwnershipRange()
        K = PETSc.Mat().createAIJ(size=((re - rs, n), (re - rs, n)), nnz=(3, 3), comm=comm)
        K.setUp()
        for i in range(rs, re):
            K.setValue(i, i, 3.0 + np.sin(i))
            if i + 1 < n:
                K.setValue(i, i + 1, 0.7)          # upper only: non-symmetric
        K.assemble()
        f = x.duplicate()
        f.array[:] = np.random.default_rng(seed + 1).standard_normal(n)[rs:re]
        self.u_vec = SimpleNamespace(x=SimpleNamespace(petsc_vec=x, scatter_forward=lambda: None))
        self.problem = _LinearProblem(K, f, self.u_vec)
        self.mesh_obj = SimpleNamespace(mesh=SimpleNamespace(comm=comm))
        self.functionspaces = {"V": None}          # read, but unused, by the Euclidean weights
        self.steady_residual = contextlib.nullcontext
        self.rng, self.n, self.rs, self.re = rng, n, rs, re

    def set_up_solver(self):
        pass

    def positivity_step_length(self, x, dx):
        return 1.0, 1.0

    def state_scales(self):
        return [1.0] * self.n_state

    def _assemble_physical_residual(self):
        r = self.problem._b
        self.problem.F(self.u_vec.x.petsc_vec, r)
        return r.norm()

    def relative_residual_norm(self, full_norm):
        return full_norm / self.u_vec.x.petsc_vec.norm()


def _linear_rom(model, k=4, state_scaling=None, **kw):
    rom = ReducedOrderModel(rb_size=k, inner_product="euclidean", state_scaling=state_scaling, **kw)
    rom.set_up(model)
    x = model.u_vec.x.petsc_vec
    for j in range(k):
        x.array[:] = model.rng.standard_normal(model.n)[model.rs:model.re]
        rom.add_snapshot(model, np.array([float(j)]))
    x.set(0.0)
    return rom


@pytest.mark.verification
def test_lspg_solves_the_least_squares_normal_equations():
    """The ROM solution satisfies (K V)^T (K V a - f) = 0 (LSPG), not the
    Galerkin V^T (K V a - f) = 0, which differs for a non-symmetric K."""
    comm = MPI.COMM_WORLD
    model = _LinearModel(comm)
    rom = _linear_rom(model)
    result = rom.solve(model, np.array([0.5]))
    assert result.converged
    V = np.vstack(comm.allgather(rom.pod.basis.getDenseArray().copy()))
    K = model.problem.K
    KV = np.column_stack([global_array(comm, _matvec(K, V[:, j], model)) for j in range(V.shape[1])])
    u = global_array(comm, result.solution)
    f = global_array(comm, model.problem.f.getArray())
    r = global_array(comm, _matvec(K, u, model)) - f
    assert np.linalg.norm(KV.T @ r) <= 1e-10 * np.linalg.norm(KV.T @ f)
    assert np.linalg.norm(V.T @ r) > 1e-3 * np.linalg.norm(V.T @ f)


def _matvec(K, v_global, model):
    x = model.u_vec.x.petsc_vec.duplicate()
    x.array[:] = v_global[model.rs:model.re]
    y = x.duplicate()
    K.mult(x, y)
    out = y.getArray().copy()
    x.destroy()
    y.destroy()
    return out


@pytest.mark.unit_test
def test_outer_passes_and_absolute_g_limit():
    """newton_max_it 1 and g_conv_limit 0: max_outer_iterations passes of one
    iteration, never converged (benchmark_pod.py's budget structure)."""
    model = _LinearModel(MPI.COMM_WORLD)
    rom = _linear_rom(model, newton_max_it=1, max_outer_iterations=3, g_conv_limit=0.0)
    result = rom.solve(model, np.array([0.5]))
    assert result.iterations == 3
    assert not result.converged


@pytest.mark.unit_test
def test_relative_g_tolerance_keeps_the_first_pass_reference():
    """g0 is the first iteration of the first pass: a later pass does not
    reset it, so it converges against the same relative target."""
    model = _LinearModel(MPI.COMM_WORLD)
    rom = _linear_rom(model, newton_max_it=1, max_outer_iterations=3, g_conv_limit=0.0)
    rom.solve(model, np.array([0.5]))
    solver = rom.last_solver
    assert solver.g0 is not None and solver.g0 > 0.0
    # the first pass of one iteration started from g0; later passes began lower
    assert solver.last_g_norm < solver.g0


# ----------------------------------------------------------------------
# Mode derivatives in the basis (mode_derivatives)
# ----------------------------------------------------------------------
def _affine_state(model, n_parameters, state_weights):
    """(state, S): u(mu) = K^-1 f(mu) with f affine in mu; state(mu) puts K^-1 f(mu) in the model's
    u_vec and f(mu) in its problem, S is this rank's rows of the constant du/dmu."""
    U = np.random.default_rng(21).standard_normal((model.n, n_parameters + 1)) * state_weights[:, None]

    def state(mu):
        x = model.u_vec.x.petsc_vec
        x.array[:] = (U[:, 0] + U[:, 1:] @ mu)[model.rs:model.re]
        model.problem.K.mult(x, model.problem.f)
    return state, U[model.rs:model.re, 1:]


@pytest.mark.parametrize("centering", [None, "mean", "warm_start"])
@pytest.mark.parametrize("test_space", ["lspg", "galerkin"])
@pytest.mark.verification
def test_mode_derivatives_add_the_first_order_change(centering, test_space):
    """The state is affine in 5 parameters, so a snapshot plus its first-order change is the solution
    at any design. Three snapshots span a plane in the design space only: their basis misses the
    solution elsewhere, with the mode derivatives it holds it. Without sensitivities the basis is the
    ordinary one and the solve starts from the model's state; after that it starts from the first-order
    prediction of the nearest snapshot that has them, and the others stay in the state basis."""
    comm = MPI.COMM_WORLD
    model = _LinearModel(comm)
    scales = [1.0, 10.0, 0.1]
    state, S = _affine_state(model, 5, np.tile(scales, model.n // 3))
    rng = np.random.default_rng(5)
    designs, query = rng.standard_normal((3, 5)), rng.standard_normal(5)
    designs[2] = query + 1e-2           # the nearest one, without sensitivities
    rom = ReducedOrderModel(rb_size=6, basis_mode="local_weighted", centering=centering, test_space=test_space,
                            state_scaling=scales, mode_derivatives=True, eta_threshold=1e-10)
    rom.set_up(model)
    for mu in designs:
        state(mu)
        rom.add_snapshot(model, mu)
    starts, run_passes = [], rom.run_passes

    def recorded(model, *args):
        starts.append(model.u_vec.x.petsc_vec.getArray().copy())
        return run_passes(model, *args)
    rom.run_passes = recorded

    def solve():
        state(query)
        exact = model.u_vec.x.petsc_vec.getArray().copy()
        state(designs[1])               # the warm start; the right-hand side is the query's again below
        model.problem.f.array[:] = _matvec(model.problem.K, global_array(comm, exact), model)
        result = rom.solve(model, query)
        error = np.linalg.norm(global_array(comm, (result.solution - exact)))
        return result, error / np.linalg.norm(global_array(comm, exact))

    result, error = solve()
    assert rom.basis is rom.pod.basis and rom.pod.basis_derivatives is None
    assert error > 1e-4 and not result.accepted

    for mu in designs[:2]:
        rom.add_snapshot_sensitivities(mu, S)
        result, error = solve()
        assert error < 1e-9 and result.accepted
    # the first solve started from the warm start, the second from the prediction, here the solution itself
    snapshots = []
    for mu in [*designs[:2], query]:
        state(mu)
        snapshots.append(model.u_vec.x.petsc_vec.getArray().copy())
    np.testing.assert_allclose(starts[0], snapshots[1], rtol=1e-12)
    np.testing.assert_allclose(starts[1], snapshots[2], rtol=1e-9)
    nearest = int(np.argmin(np.linalg.norm(designs[:2] - query, axis=1)))
    unchanged = {i: np.zeros(S.shape[0]) for i in range(2)}
    rom._set_first_order_start(model, unchanged)
    np.testing.assert_allclose(model.u_vec.x.petsc_vec.getArray(), snapshots[nearest], rtol=1e-9)
    assert np.argmax(rom.pod.snapshot_weights) == 2 and rom.pod.basis.getSize()[1] == (3 if centering is None else 2)
    assert rom.basis.getSize()[1] == result.basis_width > rom.pod.basis.getSize()[1]
    V, w = rom.basis.getDenseArray(), np.ones(S.shape[0]) if rom.W is None else rom.W.w.getArray()
    gram = comm.allreduce(V.T @ (w[:, None] * V), op=MPI.SUM)
    assert gram == pytest.approx(np.eye(V.shape[1]), abs=1e-10)
    rom.destroy()


@pytest.mark.parametrize("test_space", ["lspg", "galerkin"])
@pytest.mark.verification
def test_mode_derivatives_from_a_single_snapshot(test_space):
    """A ROM with one snapshot (the first iteration of TR-RB): its state and its first-order change are the
    basis, which holds the solution at any design here; at the snapshot's own design, where the change
    vanishes, the snapshot alone is left."""
    comm = MPI.COMM_WORLD
    model = _LinearModel(comm)
    state, S = _affine_state(model, 5, np.ones(model.n))
    rng = np.random.default_rng(6)
    mu_1, query = rng.standard_normal((2, 5))
    rom = ReducedOrderModel(rb_size=6, basis_mode="local_weighted", test_space=test_space, state_scaling=None,
                            min_snapshots=1, mode_derivatives=True, eta_threshold=1e-10)
    rom.set_up(model)
    state(mu_1)
    rom.add_snapshot(model, mu_1)
    rom.add_snapshot_sensitivities(mu_1, S)
    for mu, width in ((query, 2), (mu_1, 1)):
        state(mu)                       # leaves the right-hand side of mu
        exact = model.u_vec.x.petsc_vec.getArray().copy()
        model.u_vec.x.petsc_vec.array[:] = 0.0
        result = rom.solve(model, mu)
        assert result.basis_width == width and result.accepted
        np.testing.assert_allclose(global_array(comm, result.solution), global_array(comm, exact), rtol=1e-8, atol=1e-9)
    rom.destroy()


@pytest.mark.verification
@pytest.mark.parametrize("derivative_directions", ["sensitivity_modes", "pod_modes"])
def test_frozen_basis_with_the_centers_sensitivities(derivative_directions):
    """mode_derivatives with test_space='frozen': the basis frozen at the center holds its sensitivities ('pod_modes':
    as derivatives of the offset, the center's state), so here (a state affine in 5 parameters) it holds the solution at
    every design; with fewer slots than sensitivities it keeps their leading modes, scaled by the parameter steps of
    request_freeze."""
    comm = MPI.COMM_WORLD
    model = _LinearModel(comm)
    state, S = _affine_state(model, 5, np.ones(model.n))
    designs = np.random.default_rng(7).standard_normal((4, 5))
    center = designs[1]

    def frozen_rom(rb_size, steps):
        rom = ReducedOrderModel(rb_size=rb_size, basis_mode="local_weighted", test_space="frozen", min_snapshots=1,
                                state_scaling=[1.0, 1.0, 1.0], mode_derivatives=True, eta_threshold=np.inf,
                                derivative_directions=derivative_directions)
        rom.set_up(model)
        for mu in designs[:2]:
            state(mu)
            rom.add_snapshot(model, mu)
            rom.add_snapshot_sensitivities(mu, S)
        rom.request_freeze(steps)       # at the center, whose state the model holds
        rom.solve(model, center)
        return rom

    rom = frozen_rom(12, None)
    V = rom.basis.getDenseArray().copy()
    for mu in designs[2:]:
        state(mu)                       # leaves the right-hand side of mu
        exact = global_array(comm, model.u_vec.x.petsc_vec.getArray().copy())
        result = rom.solve(model, mu)
        np.testing.assert_allclose(global_array(comm, result.solution), exact, rtol=1e-8, atol=1e-9)
        assert np.array_equal(rom.basis.getDenseArray(), V)

    # a center within the snapshots' tolerance of a stored design adds no snapshot; its sensitivities are that snapshot's
    near = center + 1e-12
    state(near)
    rom.add_snapshot(model, near)
    rom.add_snapshot_sensitivities(near, S)
    assert rom.n_snapshots == 2 and len(rom._snapshot_sensitivities) == 2
    rom.request_freeze(None)
    rom.solve(model, near)
    state(designs[2])
    exact = global_array(comm, model.u_vec.x.petsc_vec.getArray().copy())
    np.testing.assert_allclose(global_array(comm, rom.solve(model, designs[2]).solution), exact, rtol=1e-8, atol=1e-9)
    rom.destroy()

    # one state vector (the difference of the two snapshots) and one sensitivity: the one with the large step
    rom = frozen_rom(2, [1e-6, 1e-6, 1e-6, 1.0, 1e-6])
    V = rom.basis.getDenseArray()
    assert rom.basis.getSize()[1] == 2
    s = S[:, 3] / np.sqrt(comm.allreduce(S[:, 3] @ S[:, 3], op=MPI.SUM))
    s = s - V @ comm.allreduce(V.T @ s, op=MPI.SUM)
    assert np.sqrt(comm.allreduce(s @ s, op=MPI.SUM)) < 1e-4
    rom.destroy()


@pytest.mark.verification
def test_rebuilt_basis_with_the_modes_of_the_last_sensitivities():
    """derivative_directions='sensitivity_modes': the basis, rebuilt at every design, holds the leading modes of the
    sensitivities added last (the trust region's center's), scaled by set_parameter_steps, next to the state modes."""
    comm = MPI.COMM_WORLD
    model = _LinearModel(comm)
    state, S = _affine_state(model, 5, np.ones(model.n))
    designs = np.random.default_rng(7).standard_normal((4, 5))

    def rom_with(rb_size, sensitivities):
        rom = ReducedOrderModel(rb_size=rb_size, basis_mode="local_weighted", min_snapshots=1,
                                state_scaling=[1.0, 1.0, 1.0], mode_derivatives=True, eta_threshold=np.inf,
                                derivative_directions="sensitivity_modes")
        rom.set_up(model)
        for mu, S_mu in zip(designs[:2], sensitivities):
            state(mu)
            rom.add_snapshot(model, mu)
            rom.add_snapshot_sensitivities(mu, S_mu)
        return rom

    def missing(rom, s):
        """The part of s / |s| outside the basis."""
        V = rom.basis.getDenseArray()
        s = s / np.sqrt(comm.allreduce(s @ s, op=MPI.SUM))
        s = s - V @ comm.allreduce(V.T @ s, op=MPI.SUM)
        return np.sqrt(comm.allreduce(s @ s, op=MPI.SUM))

    # room for every sensitivity: the solution of the affine problem, at every design
    rom = rom_with(12, [S, S])
    for mu in designs[2:]:
        state(mu)                       # leaves the right-hand side of mu
        exact = global_array(comm, model.u_vec.x.petsc_vec.getArray().copy())
        result = rom.solve(model, mu)
        np.testing.assert_allclose(global_array(comm, result.solution), exact, rtol=1e-8, atol=1e-9)
        assert max(missing(rom, s) for s in S.T) < 1e-8
    rom.destroy()

    # one state vector and one sensitivity: the one with the large step, of the design added last
    rom = rom_with(2, [S[:, ::-1], S])
    for j in (3, 0):
        rom.set_parameter_steps(np.where(np.arange(5) == j, 1.0, 1e-6))
        state(designs[2])
        rom.solve(model, designs[2])
        assert rom.basis.getSize()[1] == 2
        assert missing(rom, S[:, j]) < 1e-4 < missing(rom, S[:, 4 - j])
    rom.destroy()


@pytest.mark.unit_test
def test_mode_derivatives_options():
    for kw in (dict(basis_mode="global"), dict(freeze_basis=True), dict(adjoint_snapshots="concatenate")):
        with pytest.raises(ValueError, match="mode_derivatives"):
            ReducedOrderModel(mode_derivatives=True, **dict(dict(basis_mode="local_weighted"), **kw))
    with pytest.raises(ValueError, match="derivative_directions"):
        ReducedOrderModel(basis_mode="local_weighted", mode_derivatives=True, derivative_directions="state")
    model = _LinearModel(MPI.COMM_WORLD)
    rom = _linear_rom(model, basis_mode="local_weighted", mode_derivatives=True)
    with pytest.raises(ValueError, match="2 sensitivity columns for 1 parameters"):
        rom.add_snapshot_sensitivities(np.array([0.0]), np.zeros((model.re - model.rs, 2)))
    rom.destroy()


# ----------------------------------------------------------------------
# The reduced (LSPG) adjoint
# ----------------------------------------------------------------------
@pytest.mark.verification
def test_tsqr_matches_numpy_qr():
    """Thin QR of a 7 x 4 matrix split by rows: on 3 ranks every block has
    fewer rows than columns."""
    from dragonfly_sim.utils.pod_utils import tsqr
    comm = MPI.COMM_WORLD
    X = np.random.default_rng(3).standard_normal((7, 4))
    Q_local, R = tsqr(comm, X[np.array_split(np.arange(7), comm.size)[comm.rank]])
    Q = np.vstack(comm.allgather(Q_local))
    np.testing.assert_allclose(Q @ R, X, atol=1e-13)
    np.testing.assert_allclose(Q.T @ Q, np.eye(4), atol=1e-13)
    np.testing.assert_array_equal(np.triu(R), R)
    np.testing.assert_allclose(np.abs(R), np.abs(np.linalg.qr(X)[1]), rtol=1e-12, atol=1e-13)


@pytest.mark.verification
def test_reduced_adjoint_is_the_lspg_adjoint():
    """
    The adjoint of an accepted LSPG solution of R(u) = K u - f, with a state
    scaling (S != I). R is linear, so the reduced adjoint psi is the exact
    derivative of the ROM output: with dR/df = -I, the change of g^T u_rom
    under f -> f + df is psi^T df. psi solves the Petrov-Galerkin projection
    V^T (K^T psi - g) = 0, differs from the full-order adjoint K^-T g, and a
    second right-hand side reuses the factorization.
    """
    comm = MPI.COMM_WORLD
    model = _LinearModel(comm)
    n_J = []
    J = model.problem.J
    model.problem.J = lambda x, A: (n_J.append(1), J(x, A))
    rom = _linear_rom(model, state_scaling=[1.0, 10.0, 0.1], eta_threshold=np.inf)
    result = rom.solve(model, np.array([0.5]))
    assert result.accepted and rom.adjoint is not None
    u0 = global_array(comm, result.solution)
    s = global_array(comm, rom.adjoint.S.getArray())
    assert s.max() / s.min() == pytest.approx(100.0)

    g = np.random.default_rng(21).standard_normal(model.n)[model.rs:model.re]
    calls = len(n_J)
    psi = rom.adjoint.solve(model, g)
    assert len(n_J) == calls + 1
    np.testing.assert_allclose(rom.adjoint.solve(model, -2.0 * g), -2.0 * psi, rtol=1e-14, atol=1e-14)
    assert len(n_J) == calls + 1

    K = model.problem.K
    Kd = np.column_stack([global_array(comm, _matvec(K, np.eye(model.n)[:, j], model))
                          for j in range(model.n)])
    V = np.vstack(comm.allgather(rom.pod.basis.getDenseArray().copy()))
    psi, g = global_array(comm, psi), global_array(comm, g)
    assert np.linalg.norm(V.T @ (Kd.T @ psi - g)) <= 1e-12 * np.linalg.norm(V.T @ g)
    psi_fom = np.linalg.solve(Kd.T, g)
    assert np.linalg.norm(psi - psi_fom) > 0.1 * np.linalg.norm(psi_fom)

    # the derivative of the ROM output itself: re-solve with a perturbed f
    df = np.random.default_rng(22).standard_normal(model.n)
    model.problem.f.array[:] += df[model.rs:model.re]
    u1 = global_array(comm, rom.solve(model, np.array([0.5])).solution)
    assert g @ (u1 - u0) == pytest.approx(psi @ df, rel=1e-9)


@pytest.mark.unit_test
def test_solve_forward_without_snapshot_and_parameter_size_guard(in_tmp_dir):
    """A baseline solve with snapshot=False stores nothing; snapshots of a
    different parameter count are refused with a clear error (not a scipy
    cdist failure)."""
    rom = ReducedOrderModel(rb_size=2)
    wt = make_windtunnel("euler", rom=rom)
    wt.solve_forward(np.radians(2.0), snapshot=False)
    assert rom.n_snapshots == 0
    assert wt.reduced_order_model is rom
    wt.solve_forward(np.radians(2.0))
    assert rom.n_snapshots == 1
    with pytest.raises(ValueError, match="same parameter vector"):
        rom.add_snapshot(wt.sim_model, np.zeros(26))


@pytest.mark.parametrize("centering, mean_weighting", [("mean", "snapshot_weights"), ("mean", "uniform"),
                                                       ("warm_start", "snapshot_weights")])
@pytest.mark.verification
def test_windtunnel_rom_adjoint_with_centred_basis(in_tmp_dir, centering, mean_weighting):
    """local_weighted basis centred on the weighted mean or the warm start
    (u = V a + c): the ROM is accepted, the reduced adjoint is used, and
    dD/dalpha matches central differences of the ROM's own solves."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-9, basis_mode='local_weighted',
                            centering=centering, mean_weighting=mean_weighting)
    wt = make_windtunnel("euler", rom=rom, suffix="adjoint_mean")
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
    a = np.radians(ALPHAS[4])
    sim[alpha] = np.array([a])
    sim.run()
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert rom.pod.mean is not None and rom.adjoint is not None
    h = 1e-5
    fd = (wt.solve_forward(a + h)[2]["D"] - wt.solve_forward(a - h)[2]["D"]) / (2 * h)
    assert abs(fd - dD) < 1e-6 * abs(fd), (fd, dD)


@pytest.mark.unit_test
def test_centering_options_are_validated():
    assert ReducedOrderModel(basis_mode='local_weighted').centering == 'warm_start'   # the default
    assert ReducedOrderModel().centering is None                                     # global: none
    assert ReducedOrderModel(basis_mode='local_weighted', centering=None).centering is None
    with pytest.raises(ValueError, match="local_weighted"):
        ReducedOrderModel(centering='mean')
    with pytest.raises(ValueError, match="mean_weighting"):
        ReducedOrderModel(basis_mode='local_weighted', centering='mean', mean_weighting='bogus')
    with pytest.warns(DeprecationWarning):
        assert ReducedOrderModel(basis_mode='local_weighted', subtract_mean=True).centering == 'mean'


@pytest.mark.unit_test
def test_g_conv_limit_is_relative_to_the_first_g():
    """A linear problem converges in one iteration: accepted with a relative
    limit, never with 0."""
    model = _LinearModel(MPI.COMM_WORLD)
    rom = _linear_rom(model, g_conv_limit=1e-10)
    result = rom.solve(model, np.array([0.5]))
    assert result.converged
    assert rom.last_solver.last_g_norm <= max(rom.newton_atol, 1e-10 * rom.last_solver.g0)



# ----------------------------------------------------------------------
# Adjoint snapshots
# ----------------------------------------------------------------------
@pytest.mark.unit_test
def test_tagged_snapshots_are_duplicates_only_of_their_kind():
    """An adjoint snapshot at a design is no duplicate of that design's state snapshot, but a
    second one of the same output row is; only state columns are counted as states."""
    from dragonfly_sim.core.pod import SnapshotMatrix
    comm = MPI.COMM_WORLD
    sm = SnapshotMatrix(comm)
    x = PETSc.Vec().createMPI(40, comm=comm)
    rng = np.random.default_rng(comm.rank)
    p = np.array([0.1, 2.0])
    for tag in (None, ('adjoint', 0), ('adjoint', 1)):
        x.array[:] = rng.standard_normal(x.getLocalSize())
        assert sm.process_and_append_to_snapshot_lists(x, p, tag=tag)
    x.array[:] = rng.standard_normal(x.getLocalSize())
    assert not sm.process_and_append_to_snapshot_lists(x, p, tag=('adjoint', 0))
    assert sm.n_snapshots == 3 and list(sm.state_mask) == [1.0, 0.0, 0.0]
    x.destroy()
    sm.destroy()


@pytest.mark.unit_test
def test_centring_and_mean_use_state_snapshots_only():
    """With an adjoint snapshot in the snapshot matrix, the 'mean' offset of a centred
    local_weighted basis is the weighted mean of the state snapshots alone, and the basis
    still spans the adjoint direction (it is not centred)."""
    comm = MPI.COMM_WORLD
    n = 30
    pod = PODBasis(comm, n, basis_mode='local_weighted', centering='mean', mean_weighting='uniform')
    x = PETSc.Vec().createMPI(n, comm=comm)
    rstart, rend = x.getOwnershipRange()
    rng = np.random.default_rng(4)
    states = [rng.standard_normal(n) for _ in range(3)]
    adjoint = rng.standard_normal(n)
    for j, s in enumerate(states):
        x.array[:] = s[rstart:rend]
        pod.snapshot_matrix.process_and_append_to_snapshot_lists(x, np.array([float(j)]))
    x.array[:] = adjoint[rstart:rend]
    pod.snapshot_matrix.process_and_append_to_snapshot_lists(x, np.array([1.0]), tag=('adjoint', 0))
    pod.construct_basis(rb_size=4, local_parametervector=np.array([1.0]), layout_vec=x,
                        snapshot_weights=np.ones(4))
    mean = global_array(comm, pod.mean.getArray())
    assert mean == pytest.approx(np.mean(states, axis=0), rel=1e-12, abs=1e-12)
    V = global_array(comm, pod.basis.getDenseArray())
    a = adjoint - mean * 0.0                     # the adjoint column is not centred: it is in span(V)
    assert np.linalg.norm(a - V @ np.linalg.lstsq(V, a, rcond=None)[0]) <= 1e-10 * np.linalg.norm(a)
    x.destroy()
    pod.destroy()


@pytest.mark.unit_test
def test_least_squares_adjoint_recovers_an_adjoint_in_its_basis(in_tmp_dir):
    """With the exact adjoint in the adjoint basis, the least-squares adjoint is that adjoint."""
    from dragonfly_sim.core.reduced_order_model import LSPGAdjoint
    from dragonfly_sim.utils.pod_utils import petsc_dense_from_local_block
    rom = ReducedOrderModel(rb_size=3)
    wt = make_windtunnel("euler", rom=rom, suffix="lsadj")
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    u, _, _ = wt.solve_forward(np.radians(2.0))
    rng = np.random.default_rng(comm.rank + 7)
    n_local = u.size
    V = petsc_dense_from_local_block(comm, rng.standard_normal((n_local, 3)))
    psi_true = rng.standard_normal(n_local)
    m.set_up_solver()
    with m.steady_residual():
        m.problem.J(m.u_vec.x.petsc_vec, m.problem._A)
    x, y = m.problem._A.createVecLeft(), m.problem._A.createVecRight()
    x.array[:] = psi_true
    m.problem._A.multTranspose(x, y)
    g = y.getArray().copy()
    Psi = petsc_dense_from_local_block(comm, psi_true[:, None].copy())
    S = rom.residual_weight(m)
    adj = LSPGAdjoint(V, S, comm, [2.0], u, adjoint_basis=Psi,
                      dual_weight=1.0 / np.sqrt(rom.W.w.getArray(readonly=True)))
    psi = adj.solve(m, g)
    err = np.sqrt(comm.allreduce(float(np.sum((psi - psi_true)**2)), op=MPI.SUM))
    assert err <= 1e-8 * np.sqrt(comm.allreduce(float(psi_true @ psi_true), op=MPI.SUM))
    adj.destroy()
    for obj in (V, Psi, x, y):
        obj.destroy()


@pytest.mark.parametrize("mode, rb_size", [("separate", 5), ("augment", 12)])
@pytest.mark.verification
def test_windtunnel_adds_the_full_order_adjoints_as_snapshots(in_tmp_dir, mode, rb_size):
    """The optimizer's full-order adjoints (designs the FOM solved) become ROM snapshots, one per
    output row and design; the state snapshot count and the derivatives' agreement with the
    full-order ones are kept, and with a separate adjoint basis the accepted ROM's adjoint is
    the full-order one to ~1e-6 (here the adjoint basis holds the nearby designs' adjoints)."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=rb_size, eta_threshold=1e-9, adjoint_snapshots=mode, adjoint_rb_size=9)
    wt = make_windtunnel("euler", rom=rom, suffix="adjsnap_" + mode, compute_all_adjoint_errors=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    # not L: on the flat slip wall the force is the normal pressure force, and L's adjoint is a
    # multiple of D's (which the snapshot matrix then rightly finds to add no direction)
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()
    assert rom.n_snapshots == 3 and rom.n_adjoint_snapshots == 6          # 3 FOM designs x 2 output rows
    if MPI.COMM_WORLD.rank == 0:
        ds = wt.data_store
        assert [(e[1], e[2]) for e in ds.adjoint_snapshots] == [(0, True), (1, True)] * 3
        accepted = [e for e in ds.adjoint_errors if e[5]]
        # compute_totals re-runs every design: the accepted ones are solved by the ROM twice
        assert accepted and [acc for _, acc in ds.ROM_meets_threshold] == [False] + [True] * 4
        for e in ds.adjoint_derivative_errors:
            if e[2]:
                assert e[3]["alpha"][1] < 1e-5
        if mode == "separate":
            assert max(e[3] for e in accepted) < 1e-4


@pytest.mark.unit_test
def test_galerkin_adjoint_recovers_an_adjoint_in_the_basis(in_tmp_dir):
    """The Galerkin reduced adjoint (adjoint_solve='galerkin') is exact for an adjoint in span(V)."""
    from dragonfly_sim.core.reduced_order_model import LSPGAdjoint
    from dragonfly_sim.utils.pod_utils import petsc_dense_from_local_block
    rom = ReducedOrderModel(rb_size=3)
    wt = make_windtunnel("euler", rom=rom, suffix="galadj")
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    u, _, _ = wt.solve_forward(np.radians(2.0))
    rng = np.random.default_rng(comm.rank + 3)
    psi_true = rng.standard_normal(u.size)
    V = petsc_dense_from_local_block(comm, np.column_stack([rng.standard_normal((u.size, 2)), psi_true]))
    m.set_up_solver()
    with m.steady_residual():
        m.problem.J(m.u_vec.x.petsc_vec, m.problem._A)
    x, y = m.problem._A.createVecLeft(), m.problem._A.createVecRight()
    x.array[:] = psi_true
    m.problem._A.multTranspose(x, y)
    adj = LSPGAdjoint(V, rom.residual_weight(m), comm, [2.0], u, galerkin=True)
    psi = adj.solve(m, y.getArray().copy())
    err = np.sqrt(comm.allreduce(float(np.sum((psi - psi_true)**2)), op=MPI.SUM))
    assert err <= 1e-8 * np.sqrt(comm.allreduce(float(psi_true @ psi_true), op=MPI.SUM))
    adj.destroy()
    for obj in (V, x, y):
        obj.destroy()


@pytest.mark.parametrize("kind, rb_size, test_space", [("euler", 5, 'lspg'), ("rans", 8, 'lspg'),
                                                     ("euler", 5, 'hybrid'), ("rans", 8, 'hybrid')])
@pytest.mark.verification
def test_concatenated_state_and_adjoint_basis(in_tmp_dir, kind, rb_size, test_space):
    """
    adjoint_snapshots='concatenate': the basis is the state basis of ceil(rb_size / 2) vectors,
    unchanged, followed by floor(rb_size / 2) adjoint vectors orthogonalized against it (all
    rb_size state vectors before there are adjoint snapshots), the whole W-orthonormal; the ROM
    is accepted as with the state basis, the default adjoint is the LSPG one, and with the
    Galerkin adjoint, or the hybrid test space with its own adjoint, the optimizer's derivatives
    match the full-order ones to ~1e-7.
    """
    import csdl_alpha as csdl
    eta = 1e-9 if kind == "euler" else 1e-7

    def derivatives(rom):
        recorder = csdl.Recorder(inline=False)
        recorder.start()
        wt = make_windtunnel(kind, rom=rom, suffix="concat_{}".format(rom is not None))
        alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
        alpha.set_as_design_variable()
        u_vec = wt.evaluate(alpha=alpha)
        out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
        out.D.set_as_objective()
        out.M_pitch.set_as_constraint()
        recorder.stop()
        sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
        totals, widths = [], []
        for a in ALPHAS:
            sim[alpha] = np.array([np.radians(a)])
            sim.run()
            if rom is not None and rom.basis is not None:
                widths.append((rom.n_adjoint_snapshots, rom.pod.basis.getSize()[1], rom.basis.getSize()[1]))
            t = sim.compute_totals()
            totals.append([float(np.asarray(t[o, alpha]).ravel()[0]) for o in (out.D, out.M_pitch)])
        return wt, np.array(totals), widths

    _, reference, _ = derivatives(None)
    assert ReducedOrderModel(rb_size=rb_size, adjoint_snapshots='concatenate').adjoint_solve == 'lspg'
    rom = ReducedOrderModel(rb_size=rb_size, eta_threshold=eta, adjoint_snapshots='concatenate',
                            **(dict(adjoint_solve='galerkin') if test_space == 'lspg' else dict(test_space='hybrid')))
    assert rom.adjoint_rb_size == rb_size // 2
    wt, totals, widths = derivatives(rom)
    n_state, n_adjoint = (rb_size + 1) // 2, rb_size // 2
    for n_adj_snapshots, state_width, width in widths:
        if n_adj_snapshots == 0:
            assert state_width == min(rb_size, rom.n_snapshots) and width == state_width
        elif n_adj_snapshots >= n_adjoint:
            assert state_width <= n_state and width <= rb_size
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    V = rom.basis.getDenseArray()
    w = rom.W.w.getArray(readonly=True)
    n_s = rom.pod.basis.getSize()[1]
    assert V.shape[1] > n_s                                     # adjoint directions in the basis
    assert np.array_equal(V[:, :n_s], rom.pod.basis.getDenseArray())   # the state block as the POD gives it
    assert comm.allreduce(V.T @ (w[:, None] * V), op=MPI.SUM) == pytest.approx(np.eye(V.shape[1]), abs=1e-10)
    if comm.rank == 0:
        ds = wt.data_store
        assert [acc for _, acc in ds.ROM_meets_threshold] == [False] + [True] * 4
    accepted = slice(3, None)
    assert np.max(np.abs(totals[accepted] - reference[accepted]) / np.abs(reference[accepted])) < 1e-7
    # the FOM designs: the full-order adjoint (identical serially; in parallel solves differ by round-off)
    assert totals[:3] == pytest.approx(reference[:3], rel=1e-10)


@pytest.mark.verification
def test_hybrid_adjoint_is_the_derivative_of_the_hybrid_rom(in_tmp_dir):
    """test_space='hybrid': the derivative at an accepted design is that of the hybrid ROM's own
    outputs (central differences of its solves, the basis fixed between them), as the LSPG
    adjoint's is of the LSPG ROM's."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-9, adjoint_snapshots='concatenate', test_space='hybrid')
    wt = make_windtunnel("euler", rom=rom, suffix="hybrid_fd")
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()                     # FOM designs: their adjoints become snapshots
    a = np.radians(ALPHAS[4])
    sim[alpha] = np.array([a])
    sim.run()
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    from dragonfly_sim.core.reduced_order_model import HybridLSPGAdjoint
    assert isinstance(rom.adjoint, HybridLSPGAdjoint) and rom.adjoint.accepted
    n_snapshots = (rom.n_snapshots, rom.n_adjoint_snapshots)
    h = 1e-5
    fd = (wt.solve_forward(a + h)[2]["D"] - wt.solve_forward(a - h)[2]["D"]) / (2 * h)
    assert (rom.n_snapshots, rom.n_adjoint_snapshots) == n_snapshots       # both solves were the ROM's
    PETSc.Sys.Print("HYBRID-ADJOINT-CHECK: dD/dalpha {:.12f}, FD of the ROM solves {:.12f}".format(dD, fd))
    assert abs(fd - dD) < 1e-6 * abs(fd), (fd, dD)


def test_orthonormal_hybrid_state_test_changes_the_basis_not_the_rom(in_tmp_dir):
    """hybrid_state_test='orthonormal' replaces the state test columns S^2 A V_s by S Q, a basis of
    the same span: the reduced equations, hence the ROM's solutions and its adjoint, are the same
    as with 'normal_equations' up to round-off."""
    import csdl_alpha as csdl
    results = {}
    for mode in ('normal_equations', 'orthonormal'):
        recorder = csdl.Recorder(inline=False)
        recorder.start()
        rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-9, adjoint_snapshots='concatenate', test_space='hybrid',
                                hybrid_state_test=mode)
        wt = make_windtunnel("euler", rom=rom, suffix="hybrid_" + mode)
        alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
        alpha.set_as_design_variable()
        u_vec = wt.evaluate(alpha=alpha)
        out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
        out.D.set_as_objective()
        out.M_pitch.set_as_constraint()
        recorder.stop()
        sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
        for a in ALPHAS[:3]:
            sim[alpha] = np.array([np.radians(a)])
            sim.run()
            sim.compute_totals()
        sim[alpha] = np.array([np.radians(ALPHAS[4])])
        sim.run()
        totals = sim.compute_totals()
        assert rom.adjoint.accepted and rom.adjoint.orthonormal == (mode == 'orthonormal')
        results[mode] = (np.array(sim[out.D]).ravel()[0], float(np.asarray(totals[out.D, alpha]).ravel()[0]),
                         float(np.asarray(totals[out.M_pitch, alpha]).ravel()[0]), rom.adjoint.inf_sup)
    ref, orth = results['normal_equations'], results['orthonormal']
    assert orth[:3] == pytest.approx(ref[:3], rel=1e-8)
    # the basis-independent singular values do not depend on the basis either
    assert orth[3] == pytest.approx(ref[3], rel=1e-6)


@pytest.mark.verification
@pytest.mark.parametrize("paired_update", ["warm_start", "newton", "solution", "solution_offset"])
@pytest.mark.parametrize("kind", ["euler", "rans"])
def test_paired_hybrid_adjoint_is_consistent_and_holds_the_adjoint(in_tmp_dir, kind, paired_update):
    """hybrid_trial='paired': the trial directions paired with the adjoint test directions Psi are
    W^-1 A^T Psi, with the Jacobian at the warm start, at every Newton iteration or at the solution,
    re-solved or for the adjoint only (paired_update). The derivative at an accepted design is the hybrid ROM's own (central differences
    of its solves), and its adjoint is close to the full-order one."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=8, eta_threshold=1e-9, adjoint_snapshots='concatenate', test_space='hybrid',
                            hybrid_trial='paired', paired_update=paired_update)
    wt = make_windtunnel(kind, rom=rom, suffix="paired", compute_all_adjoint_errors=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()
    a = np.radians(ALPHAS[4])
    sim[alpha] = np.array([a])
    sim.run()
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert rom.adjoint.accepted
    assert bool(rom.paired_updates) == (paired_update != 'warm_start')
    assert max(rom.orthonormality.values()) < 1e-10, rom.orthonormality
    h = 1e-5
    fd = (wt.solve_forward(a + h)[2]["D"] - wt.solve_forward(a - h)[2]["D"]) / (2 * h)
    PETSc.Sys.Print("PAIRED-ADJOINT-CHECK ({}): dD/dalpha {:.12f}, FD of the ROM solves {:.12f}".format(
        paired_update, dD, fd))
    assert abs(fd - dD) < 1e-6 * abs(fd), (fd, dD)
    if MPI.COMM_WORLD.rank == 0:
        accepted = [e for e in wt.data_store.adjoint_space_errors if e[2]]
        worst = max(e[5]['solve'] for e in accepted)
        PETSc.Sys.Print("PAIRED-ADJOINT-ERROR ({}): {:.3e}".format(paired_update, worst))
        assert worst < 1e-3


@pytest.mark.verification
@pytest.mark.parametrize("kind", ["euler", "rans"])
def test_per_output_adjoint_bases(in_tmp_dir, kind):
    """adjoint_bases='per_output': an adjoint basis per output row, orthonormalized together into the
    hybrid's Psi. With two output rows the basis holds more adjoint directions than one shared basis
    would; the derivative at an accepted design is still the ROM's own and its adjoint close to the
    full-order one."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=8, eta_threshold=1e-9, adjoint_snapshots='concatenate', test_space='hybrid',
                            hybrid_trial='paired', adjoint_bases='per_output')
    wt = make_windtunnel(kind, rom=rom, suffix="per_output", compute_all_adjoint_errors=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()
    assert sorted(rom.adjoint_pods) == [0, 1]
    assert rom.n_adjoint_snapshots == sum(p.snapshot_matrix.n_snapshots for p in rom.adjoint_pods.values()) > 0
    a = np.radians(ALPHAS[4])
    sim[alpha] = np.array([a])
    sim.run()
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert rom.adjoint.accepted
    n_state, Psi = rom.hybrid_test_space()
    assert Psi.shape[1] > rom.adjoint_rb_size          # more than one shared basis would hold
    # the concatenated basis is W-orthonormal (state and adjoint blocks mutually orthogonal), Psi W^-1-orthonormal
    assert max(rom.orthonormality.values()) < 1e-10, rom.orthonormality
    h = 1e-5
    fd = (wt.solve_forward(a + h)[2]["D"] - wt.solve_forward(a - h)[2]["D"]) / (2 * h)
    PETSc.Sys.Print("PER-OUTPUT-ADJOINT-CHECK: {} adjoint directions, dD/dalpha {:.12f}, FD {:.12f}".format(
        Psi.shape[1], dD, fd))
    assert abs(fd - dD) < 1e-6 * abs(fd), (fd, dD)
    if MPI.COMM_WORLD.rank == 0:
        worst = max(e[5]['solve'] for e in wt.data_store.adjoint_space_errors if e[2])
        PETSc.Sys.Print("PER-OUTPUT-ADJOINT-ERROR: {:.3e}".format(worst))
        assert worst < 1e-3


@pytest.mark.parametrize("adjoint_snapshots", [None, 'augment'])
def test_per_output_adjoint_bases_need_an_adjoint_basis(adjoint_snapshots):
    with pytest.raises(ValueError):
        ReducedOrderModel(rb_size=8, adjoint_snapshots=adjoint_snapshots, adjoint_bases='per_output')


@pytest.mark.verification
@pytest.mark.parametrize("adjoint_snapshots", [None, 'concatenate'])
@pytest.mark.parametrize("kind", ["euler", "rans"])
def test_galerkin_rom_adjoint_is_consistent(in_tmp_dir, kind, adjoint_snapshots):
    """test_space='galerkin': the Galerkin solve V^T R = 0 and its adjoint psi = V z. The derivative at
    an accepted design is the Galerkin ROM's own (central differences of its solves), on the state
    basis alone and on the concatenated state-adjoint basis, whose adjoint is then close to the
    full-order one."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    # the Galerkin solve does not minimize the residual: eta 3e-9 on the RANS case with the concatenated basis
    rom = ReducedOrderModel(rb_size=8, eta_threshold=1e-8, adjoint_snapshots=adjoint_snapshots,
                            test_space='galerkin')
    assert rom.adjoint_solve == 'galerkin'
    wt = make_windtunnel(kind, rom=rom, suffix="galerkin", compute_all_adjoint_errors=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()
    a = np.radians(ALPHAS[4])
    sim[alpha] = np.array([a])
    sim.run()
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert rom.adjoint.accepted and rom.adjoint.galerkin
    h = 1e-5
    fd = (wt.solve_forward(a + h)[2]["D"] - wt.solve_forward(a - h)[2]["D"]) / (2 * h)
    PETSc.Sys.Print("GALERKIN-ADJOINT-CHECK ({}): dD/dalpha {:.12f}, FD of the ROM solves {:.12f}".format(
        adjoint_snapshots, dD, fd))
    assert abs(fd - dD) < 1e-6 * abs(fd), (fd, dD)
    if MPI.COMM_WORLD.rank == 0:
        worst = max(e[3] for e in wt.data_store.adjoint_errors if e[5])
        PETSc.Sys.Print("GALERKIN-ADJOINT-ERROR ({}): {:.3e}".format(adjoint_snapshots, worst))
        if adjoint_snapshots == 'concatenate':
            assert worst < 1e-3


def test_galerkin_test_space_needs_the_galerkin_adjoint():
    with pytest.raises(ValueError):
        ReducedOrderModel(rb_size=8, test_space='galerkin', adjoint_solve='lspg')
    with pytest.raises(ValueError):
        ReducedOrderModel(rb_size=8, test_space='galerkin', adjoint_snapshots='separate')


def test_paired_update_needs_the_paired_trial_basis():
    with pytest.raises(ValueError):
        ReducedOrderModel(rb_size=8, adjoint_snapshots='concatenate', test_space='hybrid', paired_update='newton')


@pytest.mark.parametrize("kw", [dict(adjoint_snapshots='concatenate'), dict(adjoint_snapshots=None)])
def test_dual_corrected_needs_a_separate_adjoint_basis(kw):
    with pytest.raises(ValueError):
        ReducedOrderModel(rb_size=5, adjoint_solve='dual_corrected', **kw)


@pytest.mark.verification
@pytest.mark.parametrize("kind,basis_mode,adjoint_bases", [
    ("euler", "global", "shared"), ("euler", "local_weighted", "shared"), ("rans", "global", "shared"),
    ("rans", "local_weighted", "shared"), ("euler", "local_weighted", "per_output"),
    ("rans", "local_weighted", "per_output")])
def test_dual_corrected_adjoint_is_consistent_and_holds_the_adjoint(in_tmp_dir, kind, basis_mode, adjoint_bases):
    """adjoint_solve='dual_corrected': the LSPG adjoint plus the dual ROM's adjoint outside its span.
    At an accepted design the CSDL outputs are the ROM's corrected by -psi_d^T R(u_r)
    (ROM_output_corrections), the derivative matches central differences of those corrected outputs
    and the adjoint is close to the full-order one. At the rejected designs, the dual-weighted residual correction with the full-order
    adjoint removes the ROM's first-order output error (the sign convention of output_corrections).
    With adjoint_bases='per_output' the dual ROM's basis holds an adjoint basis per output row."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=4, basis_mode=basis_mode, eta_threshold=1e-9, adjoint_snapshots='separate',
                            adjoint_rb_size=4, adjoint_solve='dual_corrected', adjoint_bases=adjoint_bases)
    wt = make_windtunnel(kind, rom=rom, suffix="dual_corrected", compute_all_adjoint_errors=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()
    a = np.radians(ALPHAS[4])
    sim[alpha] = np.array([a])
    sim.run()
    dD = float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0])
    assert rom.adjoint.accepted and rom.adjoint.dual_corrected
    # the error estimates of the corrected outputs (TR-RB's indicator): one per output, finite and positive
    estimates = wt.rom_output_estimates
    assert sorted(estimates) == ["D", "L", "M_pitch"] and all(np.isfinite(v) and v > 0.0 for v in estimates.values())
    assert wt.last_rom_result is not None and wt.last_rom_result.accepted
    D_csdl = float(np.asarray(sim[out.D]).ravel()[0])
    if MPI.COMM_WORLD.rank == 0:
        ds = wt.data_store
        eval_idx, correction = ds.ROM_output_corrections[-1]
        D_rom = dict(ds.ROM_outputs["D"])[eval_idx]
        PETSc.Sys.Print("DUAL-CORRECTED-OUTPUT: D_rom {:.12e}, correction {:.3e}, CSDL D {:.12e}".format(
            D_rom, correction["D"], D_csdl))
        assert sorted(correction) == ["D", "L", "M_pitch"]
        assert correction["D"] != 0.0
        assert D_csdl == pytest.approx(D_rom + correction["D"], rel=1e-14, abs=1e-15)
    if adjoint_bases == 'per_output':
        assert sorted(rom.adjoint_pods) == [0, 1]
        # more directions than one shared basis would hold, W^-1-orthonormal
        Psi = rom.adjoint.adjoint_basis.getDenseArray()
        assert Psi.shape[1] > rom.adjoint_rb_size
        w = rom.W_dual.w.getArray(readonly=True) if rom.W_dual is not None else np.ones(Psi.shape[0])
        G = MPI.COMM_WORLD.allreduce(Psi.T @ (w[:, None] * Psi), op=MPI.SUM)
        assert np.max(np.abs(G - np.eye(G.shape[0]))) < 1e-10
    h = 1e-5
    corrected = []
    for ah in (a + h, a - h):
        sim[alpha] = np.array([ah])
        sim.run()
        assert rom.adjoint.accepted
        corrected.append(float(np.asarray(sim[out.D]).ravel()[0]))
    fd = (corrected[0] - corrected[1]) / (2 * h)
    PETSc.Sys.Print("DUAL-CORRECTED-CHECK: dD/dalpha {:.12f}, FD of the corrected outputs {:.12f}".format(dD, fd))
    assert abs(fd - dD) < 1e-6 * abs(fd), (fd, dD)
    if MPI.COMM_WORLD.rank == 0:
        accepted = [e for e in wt.data_store.adjoint_space_errors if e[2]]
        worst = max(e[5]['solve'] for e in accepted)
        PETSc.Sys.Print("DUAL-CORRECTED-ERROR: {:.3e}; output corrections {}".format(
            worst, wt.data_store.output_corrections))
        assert worst < 1e-3
        corrections = wt.data_store.output_corrections
        assert corrections and all(np.isfinite(c[2:]).all() for c in corrections)
        for _, _, first_order, with_fom, _, with_dual in corrections:
            assert abs(first_order + with_fom) < 0.1 * abs(first_order) + 1e-14


@pytest.mark.unit_test
def test_freeze_basis_keeps_the_basis_until_the_next_freeze(in_tmp_dir):
    """freeze_basis: the local weighted basis is built at the design of the solve after request_freeze and
    kept, offset included, for the solves at other designs (one basis per trust-region iteration); the next
    freeze builds it again. Without freeze_basis the basis of every solve is its own design's."""
    comm = MPI.COMM_WORLD
    bases = {}
    for freeze in (True, False):
        rom = ReducedOrderModel(rb_size=2, basis_mode='local_weighted', eta_threshold=0.0, distance_weighting=None,
                                freeze_basis=freeze)
        wt = make_windtunnel("euler", rom=rom, suffix="freeze_basis_{}".format(freeze))
        for a in ALPHAS[:4]:
            wt.solve_forward(np.radians(a))
        assert rom.n_snapshots == 4
        rom.eta_threshold = np.inf
        if freeze:
            rom.request_freeze()
        seen = []
        for a in (2.3, 2.05, 2.55):
            _, converged, _ = wt.solve_forward(np.radians(a))
            assert converged and wt.last_solve_rom_accepted
            seen.append(global_array(comm, rom.basis.getDenseArray().copy()))
        bases[freeze] = seen
        if freeze:
            assert all(np.array_equal(V, seen[0]) for V in seen[1:])
            rom.request_freeze()
            wt.solve_forward(np.radians(2.55))
            assert not np.allclose(global_array(comm, rom.basis.getDenseArray()), seen[0])
    assert not np.allclose(bases[False][2], bases[False][0])
    # the frozen basis is the basis of the design it was frozen at
    assert np.allclose(bases[True][0], bases[False][0])
    with pytest.raises(ValueError, match="freeze_basis needs"):
        ReducedOrderModel(rb_size=4, adjoint_snapshots='concatenate', freeze_basis=True)


@pytest.mark.unit_test
def test_frozen_test_space_options_are_validated():
    with pytest.raises(ValueError, match="adjoint_snapshots must be None"):
        ReducedOrderModel(rb_size=5, test_space='frozen', adjoint_snapshots='separate')
    with pytest.raises(ValueError, match="goes with test_space='frozen'"):
        ReducedOrderModel(rb_size=5, adjoint_solve='frozen')
    with pytest.raises(ValueError, match="request_freeze needs"):
        ReducedOrderModel(rb_size=5).request_freeze()
    assert ReducedOrderModel(rb_size=5, test_space='frozen').adjoint_solve == 'frozen'


@pytest.mark.verification
@pytest.mark.parametrize("basis_mode", ["global", "local_weighted"])
@pytest.mark.parametrize("kind", ["euler", "rans"])
def test_frozen_test_space_is_exact_at_the_center_and_consistent_away_from_it(in_tmp_dir, kind, basis_mode):
    """test_space='frozen': frozen at a design the full-order model solved (whose derivative evaluation
    recorded the full-order adjoints of D and M_pitch), the ROM's corrected outputs and their total
    derivatives are the full-order ones at that center; away from it the total derivatives are the exact
    derivatives of the corrected outputs (central differences of the ROM solves, frozen at the same center).
    With a local weighted basis the weights are about the center."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, basis_mode=basis_mode, eta_threshold=0.0, min_snapshots=1, test_space='frozen')
    wt = make_windtunnel(kind, rom=rom, suffix="frozen_" + basis_mode)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)

    def values_and_totals():
        totals = sim.compute_totals()
        return (np.array([float(np.ravel(sim[out.D])[0]), float(np.ravel(sim[out.M_pitch])[0])]),
                np.array([float(np.ravel(totals[out.D, alpha])[0]), float(np.ravel(totals[out.M_pitch, alpha])[0])]))

    # full-order snapshots (eta_threshold 0 rejects the ROM); the last design is the center
    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        fom_values, fom_totals = values_and_totals()
    assert not wt.last_solve_rom_accepted
    center = np.array(wt.previous_solution, copy=True)

    def rom_run(a):
        """The ROM at a, from the center's solution, without the full-order repeat of the center."""
        wt.previous_solution = center
        wt._fom_design = None
        sim[alpha] = np.array([a])
        sim.run()
        assert wt.last_solve_rom_accepted

    rom.eta_threshold = np.inf
    rom.request_freeze()
    rom_run(np.radians(ALPHAS[2]))
    assert rom.adjoint.frozen_dual and sorted(rom.adjoint.duals) == ["D", "M_pitch"]
    values, totals = values_and_totals()
    PETSc.Sys.Print("FROZEN-CENTER {} {}: values {} vs full order {}; totals {} vs {}".format(
        kind, basis_mode, values, fom_values, totals, fom_totals))
    assert np.allclose(values, fom_values, rtol=1e-9, atol=1e-13)
    assert np.allclose(totals, fom_totals, rtol=1e-6, atol=1e-10)

    a = np.radians(ALPHAS[4])
    rom_run(a)
    values, totals = values_and_totals()
    h = 1e-5
    corrected = []
    for ah in (a + h, a - h):
        rom_run(ah)
        corrected.append(np.array([float(np.ravel(sim[out.D])[0]), float(np.ravel(sim[out.M_pitch])[0])]))
    fd = (corrected[0] - corrected[1]) / (2 * h)
    PETSc.Sys.Print("FROZEN-CHECK {} {}: totals {} vs central differences {}".format(kind, basis_mode, totals, fd))
    assert np.allclose(totals, fd, rtol=1e-6), (totals, fd)
    # still frozen at the center: the corrections are those of the frozen dual, not zero
    if MPI.COMM_WORLD.rank == 0:
        _, correction = wt.data_store.ROM_output_corrections[-1]
        assert sorted(correction) == ["D", "M_pitch"] and correction["D"] != 0.0


@pytest.mark.verification
def test_frozen_duals_of_output_combinations(in_tmp_dir):
    """test_space='frozen' with an objective and a constraint that both combine outputs (D + 0.3 M_pitch and
    D - 0.5 M_pitch, as fuel burn combines D, L and the root bending moment; on this geometry dL/du is parallel
    to dD/du, so L is no independent output): their adjoint right-hand sides are matched as combinations of the
    outputs' state derivatives, the outputs' own duals recovered from them at the freeze, so the totals are the
    full-order ones at the center and the exact derivatives of the corrected values away from it."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, basis_mode="global", eta_threshold=0.0, min_snapshots=1, test_space='frozen')
    wt = make_windtunnel("euler", rom=rom, suffix="frozen_combinations")
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    objective = out.D + 0.3 * out.M_pitch
    objective.set_as_objective()
    constraint = out.D - 0.5 * out.M_pitch
    constraint.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    outputs = (objective, constraint)

    def values():
        return np.array([float(np.ravel(sim[v])[0]) for v in outputs])

    def values_and_totals():
        totals = sim.compute_totals()
        return values(), np.array([float(np.ravel(totals[v, alpha])[0]) for v in outputs])

    for a in ALPHAS[:3]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        fom_values, fom_totals = values_and_totals()
    assert not wt.last_solve_rom_accepted
    center = np.array(wt.previous_solution, copy=True)

    def rom_run(a):
        wt.previous_solution = center
        wt._fom_design = None
        sim[alpha] = np.array([a])
        sim.run()
        assert wt.last_solve_rom_accepted

    rom.eta_threshold = np.inf
    rom.request_freeze()
    rom_run(np.radians(ALPHAS[2]))
    # no right-hand side is a single output's, but D and M_pitch both get their dual
    assert sorted(rom.adjoint.duals) == ["D", "M_pitch"]
    values_c, totals = values_and_totals()
    PETSc.Sys.Print("FROZEN-COMBINATIONS-CENTER: values {} vs {}; totals {} vs {}".format(
        values_c, fom_values, totals, fom_totals))
    assert np.allclose(values_c, fom_values, rtol=1e-9, atol=1e-13)
    assert np.allclose(totals, fom_totals, rtol=1e-6, atol=1e-10)

    a = np.radians(ALPHAS[4])
    rom_run(a)
    _, totals = values_and_totals()
    h = 1e-5
    corrected = []
    for ah in (a + h, a - h):
        rom_run(ah)
        corrected.append(values())
    fd = (corrected[0] - corrected[1]) / (2 * h)
    PETSc.Sys.Print("FROZEN-COMBINATIONS-CHECK: totals {} vs central differences {}".format(totals, fd))
    assert np.allclose(totals, fd, rtol=1e-6), (totals, fd)


def test_frozen_duals_are_recovered_from_combinations():
    """ReducedOrderModel.frozen_duals: psi_i from rows psi_row = sum_i s_i psi_i when e_i is in the span of
    the rows' coefficients; a row with the same combination replaces the earlier; outputs that only appear in
    a fixed combination get none."""
    rom = ReducedOrderModel(rb_size=5, test_space='frozen')
    rng = np.random.default_rng(0)
    psi = {n: rng.standard_normal(7) for n in ("D", "L", "M")}
    x = np.array([0.3, 1.0])

    def row(c):
        return sum(s * psi[n] for n, s in c.items())
    for c in ({"D": 2.0, "L": -0.5}, {"L": 3.0}, {"L": 3.0}, {"M": 1.0, "D": 0.25}):
        rom.record_full_order_adjoint(x, c, row(c))
    assert len(rom._full_order_adjoints[x.tobytes()]) == 3
    duals = rom.frozen_duals(x)
    assert sorted(duals) == ["D", "L", "M"]
    for n in duals:
        assert np.allclose(duals[n], psi[n], rtol=1e-12, atol=1e-12)
    # D and M only as D + M: neither is recoverable, L is
    y = np.array([0.4, 1.0])
    rom.record_full_order_adjoint(y, {"D": 1.0, "M": 1.0}, row({"D": 1.0, "M": 1.0}))
    rom.record_full_order_adjoint(y, "L", psi["L"])
    duals = rom.frozen_duals(y)
    assert sorted(duals) == ["L"] and np.allclose(duals["L"], psi["L"])


@pytest.mark.verification
def test_rom_solutions_are_not_written_when_write_rom_solutions_is_off(in_tmp_dir, monkeypatch):
    """write_rom_solutions=False: an evaluation whose accepted solution is the ROM's writes no output frame; the
    full-order ones still do, at their eval_idx."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-9)
    wt = make_windtunnel("euler", rom=rom, suffix="write_rom")
    wt.write_rom_solutions = False
    written = []
    write = wt.sim_model.write_solution_output
    monkeypatch.setattr(wt.sim_model, "write_solution_output",
                        lambda counter, solution_array=None: (written.append(counter),
                                                              write(counter, solution_array=solution_array)))
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    wt.postprocessor.evaluate(u_vec, alpha=alpha).D.set_as_objective()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    evaluations = []
    for a in ALPHAS:
        sim[alpha] = np.array([np.radians(a)])
        idx = wt.eval_idx
        sim.run()
        evaluations.append((idx, wt.last_solve_rom_accepted))
    assert any(rom for _, rom in evaluations) and not all(rom for _, rom in evaluations)
    assert written == [idx for idx, rom in evaluations if not rom]


@pytest.mark.verification
def test_rom_adjoint_total_derivatives(in_tmp_dir):
    """attach_rom_adjoint_derivative_comparison: at every design with a rejected ROM solve, the total
    derivatives with the ROM's adjoint differ from the optimizer's (full-order) ones by the difference
    of the adjoints' derivative contributions (adjoint_derivative_errors), per output; the optimizer
    keeps the full-order derivatives."""
    import csdl_alpha as csdl
    from dragonfly_sim.utils.dv_sensitivity import attach_rom_adjoint_derivative_comparison
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=4, eta_threshold=1e-15, adjoint_snapshots='separate', adjoint_rb_size=2,
                            adjoint_solve='dual_corrected')
    wt = make_windtunnel("euler", rom=rom, suffix="total_derivatives", compute_all_adjoint_errors=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    attach_rom_adjoint_derivative_comparison(sim, wt, wt.data_store, printer=PETSc.Sys.Print)
    returned = []
    for a in ALPHAS[:4]:
        sim[alpha] = np.array([np.radians(a)])
        d = sim.compute_optimization_derivatives()
        returned.append((float(np.ravel(d['df'])[0]), float(np.ravel(d['dc'])[0])))
    if MPI.COMM_WORLD.rank == 0:
        records = wt.data_store.rom_adjoint_total_derivatives
        PETSc.Sys.Print("ROM-ADJOINT-TOTALS: {}".format(records))
        contributions = {}
        for eval_idx, row, accepted, errors in wt.data_store.adjoint_derivative_errors:
            assert not accepted
            contributions.setdefault(eval_idx, []).append(errors['alpha'][0])
        # the designs after the first two (too few snapshots for a ROM solve before)
        assert len(records) == 2 and all(r[0] in contributions for r in records)
        for eval_idx, df_fom, dc_fom, df_rom, dc_rom in records:
            diffs = sorted([abs(float(np.ravel(df_rom - df_fom)[0])), abs(float(np.ravel(dc_rom - dc_fom)[0]))])
            expected = sorted(contributions[eval_idx])
            assert np.allclose(diffs, expected, rtol=1e-8, atol=1e-14), (diffs, expected)
            assert min(diffs) > 0.0
        # the optimizer got the full-order derivatives
        fom = [(float(np.ravel(r[1])[0]), float(np.ravel(r[2])[0])) for r in records]
        assert fom == returned[2:]


@pytest.mark.verification
def test_first_order_corrections_are_recorded(in_tmp_dir):
    """data_store.first_order_corrections: with the ROM never accepted, every design from the second
    rejected one on gets, per output row, the ROM derivative contributions corrected by their error at
    the previous design. The uncorrected error is the ROM adjoint's (adjoint_derivative_errors), not that of
    the other adjoints the adjoint-space diagnostics evaluate after it."""
    import csdl_alpha as csdl
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=4, eta_threshold=1e-15, adjoint_snapshots='separate', adjoint_rb_size=2,
                            adjoint_solve='dual_corrected')
    wt = make_windtunnel("euler", rom=rom, suffix="first_order", compute_all_adjoint_errors=True)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS[:5]:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()
    if MPI.COMM_WORLD.rank == 0:
        managed = wt.data_store.first_order_corrections
        PETSc.Sys.Print("FIRST-ORDER-CORRECTIONS: {}".format(managed))
        # designs 3, 4 and 5 have rejected ROM solves (the first two have too few snapshots)
        assert sorted({(m[0], m[1]) for m in managed}) == [(e, r) for e in (7, 9) for r in (0, 1)]
        rom_errors = {(e[0], e[1]): e[3] for e in wt.data_store.adjoint_derivative_errors}
        for eval_idx, row, source, errors in managed:
            assert source == eval_idx - 2 and np.isfinite(errors['alpha']).all()
            for k, e in errors.items():
                assert np.isclose(e[2], rom_errors[eval_idx, row][k][1], rtol=1e-10), (k, e, rom_errors[eval_idx, row])
