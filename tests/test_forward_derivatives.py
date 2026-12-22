"""
Forward-mode (direct-sensitivity) derivatives, DG_windtunnel_model(derivative_mode='forward').

csdl_alpha differentiates in reverse mode only. In forward mode the model
computes the sensitivities du/dq of the state to its design inputs q (the flat
shape parameters and alpha) once per design, by iterative tangent solves on one
KSP, and answers every reverse request of csdl from them. These tests check:

* the 'fwd' branches of the derivative products against their 'rev'
  counterparts (dot-product tests: w . (J v) = (J^T w) . v) -- the mesh warper's
  JVP, the residual's partials dR/dalpha and dR/dx, and the tangent solve
  against the adjoint solve;
* csdl total derivatives (JaxSimulator.compute_totals) in forward mode
  against reverse mode, for the plain Euler path, the condensed (MUSCL, RANS)
  path with an assembled and a matrix-free operator, and a shape
  parameterization (FFD + IDWarp, also with the reduced-order mesh warp); and
  against finite differences;
* the same with a reduced-order flow model: the stored sensitivities replace
  its full-order adjoints, a design the ROM solves keeps the reduced adjoint;
* the solve counts: forward mode solves n_q tangent systems per design and no
  adjoint system.

The domain is test_windtunnel_forward's jittered unit square with the bottom
side as the wall.
"""
import difflib

import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl

from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.hyper_reduction import HyperReductionComparison
from dragonfly_sim.core.reduced_order_model import ReducedOrderModel
from dragonfly_sim.core.shape_design import FFDShapeParameterization, ControlPointMotions

from cases import jittered_square
from test_windtunnel_forward import BC, bottom_wall, in_tmp_dir  # noqa: F401

pytestmark = [pytest.mark.verification]

COMM = MPI.COMM_WORLD


def positive_square(n=8):
    """test_windtunnel_forward's jittered square mirrored in x (the bottom side
    stays the wall): dolfinx's unit-square quads are negatively oriented for
    Mesh's quality check (is_valid needs every Jacobian determinant > 0), which
    the mirror flips. Only deforming meshes (shape variables) need it."""
    msh = jittered_square(n)
    msh.geometry.x[:, 0] = 1.0 - msh.geometry.x[:, 0]
    return msh


def _model_class(name):
    if name == "euler":
        return None, None
    if name.startswith("muscl"):
        from dragonfly_sim.core.MUSCL_Euler_model import MUSCLEulerModel
        return MUSCLEulerModel, None
    if name == "rans":
        from dragonfly_sim.core.RANS_model import CompressibleRANSModel
        return CompressibleRANSModel, {'Re': 1e3}
    raise ValueError(name)


def close_writers(wt):
    """Close the model's output files while the temporary directory exists."""
    from dragonfly_sim.utils.filewriter import FileWriter
    for owner in (wt.sim_model, getattr(wt.sim_model, 'flow', None), wt.mesh):
        if owner is None:
            continue
        for w in vars(owner).values():
            if isinstance(w, FileWriter) and w.writer is not None:
                w.writer.close()


def build(mode, physics="euler", shape=False, **wt_kwargs):
    """The csdl graph alpha (+ FFD shape variables) -> D (objective), L and
    M_pitch (constraints), with the windtunnel (given wt_kwargs) in derivative
    mode `mode`. Returns (simulator, windtunnel, outputs, design variables)."""
    model_class, model_kwargs = _model_class(physics)
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    kwargs = dict(moments=[("pitch", (0.25, 0.), "pitch")], mesh_inner_bdry_function=bottom_wall,
                  poly_order=0, filename_suffix="test_fwd_{}_{}".format(mode, physics),
                  derivative_mode=mode, **wt_kwargs)
    if model_class is not None:
        kwargs.update(model_class=model_class, model_kwargs=model_kwargs)
    ffd = FFDShapeParameterization([5, 3], [2, 2], layers=[ControlPointMotions({1: 0.01})]) if shape else None
    wt = DG_windtunnel_model(positive_square(8) if shape else jittered_square(8), BC, ffd, **kwargs)
    wt.euler_residual_conv_limit = 1e-12
    wt.max_newton_iterations = 400
    wt.write_mesh_deformation = False
    if physics == "muscl_mf":
        wt.set_adjoint_options(matrix_free=True)
    wt.set_up_sim()

    dvs = []
    if shape:
        p = ffd.declare_design_variables()
        # a non-zero design: the derivatives are taken on a deformed mesh
        for v in ffd.dvs.variables:
            v.value = 0.002 * np.cos(np.arange(v.size)).reshape(v.shape)
        dvs += list(ffd.dvs.variables)
    alpha = csdl.Variable(name='alpha', value=np.array([BC['alpha']]))
    alpha.set_as_design_variable()
    dvs.append(alpha)
    if shape:
        motions = wt.deform_mesh()
        u_vec = wt.evaluate(motions, p, alpha)
        out = wt.postprocessor.evaluate(u_vec, motions, alpha, p)
    else:
        u_vec = wt.evaluate(alpha=alpha)
        out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.add_name('drag')
    out.D.set_as_objective()
    out.L.add_name('lift')
    out.L.set_as_constraint()
    out.M_pitch.add_name('pitch')
    out.M_pitch.set_as_constraint()
    if shape:
        # p -> (W, dW/dp) for the tests below (built inside the recording)
        wt.test_wall_jacobian = ffd.wall_displacement_jacobian_function()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    return sim, wt, [out.D, out.L, out.M_pitch], dvs


def totals(sim, outputs, dvs):
    sim.run()
    t = sim.compute_totals()
    return {(o.name, d.name): np.asarray(t[o, d], dtype=float).reshape(-1) for o in outputs for d in dvs}


def assert_totals_close(fwd, rev, rtol):
    for key in rev:
        a, b = fwd[key], rev[key]
        scale = max(np.abs(b).max(), 1e-14)
        assert np.abs(a - b).max() <= rtol * scale, (key, a, b)


# --------------------------------------------------------------------------
# csdl total derivatives: forward mode = reverse mode
# --------------------------------------------------------------------------
@pytest.mark.parametrize("physics", ["euler", "muscl", "muscl_mf", "rans"])
def test_alpha_totals_forward_equal_reverse(physics, in_tmp_dir):
    """Every output row of csdl's reverse pass is answered from the single
    stored sensitivity du/dalpha in forward mode: one tangent solve per
    design instead of three adjoint solves, and the same totals."""
    results = {}
    for mode in ("reverse", "forward"):
        sim, wt, outputs, dvs = build(mode, physics)
        results[mode] = totals(sim, outputs, dvs)
        assert wt.sim_model.last_solve_converged
        ds = wt.data_store
        if COMM.rank == 0:
            kinds = [k for _, k, _ in ds.adjoint_solves]
            if mode == "forward":
                assert kinds == ["stored_fwd"] * 3
                assert len(ds.forward_sensitivity_solves) == 1
                assert ds.forward_sensitivity_solves[0][1] == 1           # alpha only
            else:
                assert kinds == ["fom"] * 3 and not ds.forward_sensitivity_solves
        if mode == "forward":
            # and against central differences of forward solves
            a0, h = BC['alpha'], 1e-6
            fd = (wt.solve_forward(a0 + h)[2]["D"] - wt.solve_forward(a0 - h)[2]["D"]) / (2 * h)
            dD = results[mode][('drag', 'alpha')][0]
            assert abs(fd - dD) < 1e-5 * abs(fd), (fd, dD)
        close_writers(wt)
    assert_totals_close(results["forward"], results["reverse"], 1e-8)


def test_shape_totals_forward_equal_reverse_and_finite_differences(in_tmp_dir):
    """FFD shape variables + alpha (16 inputs) to D, L, M_pitch: forward mode
    chains dW/dp, the warp's JVP and dR/dx into 16 tangent solves; the totals
    equal the adjoint ones, and csdl's own finite-difference check."""
    results = {}
    for mode in ("reverse", "forward"):
        sim, wt, outputs, dvs = build(mode, "euler", shape=True)
        results[mode] = totals(sim, outputs, dvs)
        n_q = sum(d.size for d in dvs)
        if mode == "forward":
            if COMM.rank == 0:
                assert [k for _, k, _ in wt.data_store.adjoint_solves] == ["stored_fwd"] * 3
                (_, n_rhs, iterations, _), = wt.data_store.forward_sensitivity_solves
                assert n_rhs == n_q and len(iterations) == n_q
            check = sim.check_totals(step_size=1e-7, print_results=False)
            for key, entry in check.items():
                analytical, fd = np.asarray(entry['value']), np.asarray(entry['fd_value'])
                scale = max(np.abs(fd).max(), 1e-10)
                assert np.abs(analytical - fd).max() <= 1e-4 * scale, (key, analytical, fd)
            # a second design: its tangent solves start from the last design's
            # sensitivities, so they take fewer Krylov iterations than the cold
            # start of the first design
            p = dvs[0]
            sim[p] = sim[p] * 1.1
            sim.run()
            sim.compute_totals()
            if COMM.rank == 0:
                solves = wt.data_store.forward_sensitivity_solves
                assert sum(solves[-1][2]) < sum(solves[0][2]), solves
                # the plain Euler path's Krylov diagonal scaling rules out the block method
                assert set(wt.data_store.forward_sensitivity_methods) == {"columns"}
        close_writers(wt)
    assert_totals_close(results["forward"], results["reverse"], 1e-7)


def test_shape_totals_with_the_reduced_mesh_warp(in_tmp_dir):
    """With mesh_warp_rom, forward mode takes the reduced warp's tangents: the
    totals equal the adjoint ones, for a reduced and for a full-warp query."""
    results = {}
    for mode in ("reverse", "forward"):
        sim, wt, outputs, dvs = build(mode, "euler", shape=True, mesh_warp_rom=True,
                                      mesh_warp_rom_options={'seed_random': 2})
        results[mode] = [totals(sim, outputs, dvs)]
        assert wt.mesh_warper.last_warp_reduced
        with wt.mesh_warp_mode(reduced=False):
            results[mode].append(totals(sim, outputs, dvs))
            assert not wt.mesh_warper.last_warp_reduced
        close_writers(wt)
    for forward, reverse in zip(results["forward"], results["reverse"]):
        assert_totals_close(forward, reverse, 1e-7)


def test_shape_totals_with_a_reduced_order_model(in_tmp_dir):
    """A ROM of the flow in forward mode. At a design whose ROM solution is
    rejected (the full-order model solves it) the totals come from the stored
    sensitivities, at one whose ROM solution is accepted from the reduced
    adjoint, through mesh_node_motions; both equal reverse mode's, on one graph."""
    results, kinds = {}, {}
    for mode in ("reverse", "forward"):
        rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-30)
        sim, wt, outputs, dvs = build(mode, "euler", shape=True, reduced_order_model=rom)
        p0, a0 = [np.array(sim[d]) for d in dvs]
        for scale, da in ((0.9, 0.0), (1.1, 0.0), (1.0, 1e-3)):
            sim[dvs[0]], sim[dvs[1]] = scale * p0, a0 + da
            results[mode] = [totals(sim, outputs, dvs)]
            assert not wt.last_solve_rom_accepted
        rom.eta_threshold = 1.0
        sim[dvs[0]], sim[dvs[1]] = 1.02 * p0, a0 + 5e-4
        results[mode].append(totals(sim, outputs, dvs))
        assert wt.last_solve_rom_accepted
        kinds[mode] = [k for _, k, _ in wt.data_store.adjoint_solves]
        close_writers(wt)
    if COMM.rank == 0:
        assert kinds["reverse"] == ["fom"] * 9 + ["rom"] * 3
        assert kinds["forward"] == ["stored_fwd"] * 9 + ["rom"] * 3
    for forward, reverse in zip(results["forward"], results["reverse"]):
        assert_totals_close(forward, reverse, 1e-7)


# --------------------------------------------------------------------------
# dot-product tests of the 'fwd' branches
# --------------------------------------------------------------------------
def _gdot(a, b):
    return COMM.allreduce(float(np.dot(np.ravel(a), np.ravel(b))), op=MPI.SUM)


@pytest.mark.parametrize("physics", ["euler", "muscl", "muscl_mf"])
def test_fwd_and_rev_products_are_transposes(physics, in_tmp_dir):
    """At a converged state on a deformed mesh, with random vectors (local
    arrays differ per rank, replicated ones agree):
      w . (dR/dq v) = (dR/dq^T w) . v              compute_jacvec_product
      w . (dR/du)^-1 v = ((dR/du)^-T w) . v         apply_inverse_jacobian
      w . (dX/dW v) = (dX/dW^T w) . v               IDWarp_jax"""
    sim, wt, outputs, dvs = build("reverse", physics, shape=True)
    sim.run()
    mw = wt.mesh_warper
    rng = np.random.default_rng(1234 + COMM.rank)
    rng_rep = np.random.default_rng(99)

    p = np.concatenate([np.ravel(sim[v]) for v in dvs[:-1]])
    W, _ = wt.test_wall_jacobian(p)
    out = {}
    mw.compute({"bdry_motions": W, "shape_parameters": p}, out)
    motions = out["mesh_node_motions"]
    inputs = {'mesh_node_motions': motions, 'shape_parameters': p, 'alpha': np.array([BC['alpha']])}
    wt._linearize(inputs, None)
    u = wt.sim_model.u_vec.x.petsc_vec.getArray().copy()
    outs = {'u_vec': u}

    # IDWarp_jax
    v_wall = rng_rep.standard_normal(W.shape)
    w_nodes = rng.standard_normal(motions.shape)
    warp_inputs = {"bdry_motions": W, "shape_parameters": p}
    d_out = {}
    mw.compute_jacvec_product(warp_inputs, {}, {"bdry_motions": v_wall}, d_out, "fwd")
    d_in = {}
    mw.compute_jacvec_product(warp_inputs, {}, d_in, {"mesh_node_motions": w_nodes}, "rev")
    lhs, rhs = _gdot(w_nodes, d_out["mesh_node_motions"]), float(np.sum(d_in["bdry_motions"] * v_wall))
    assert abs(lhs - rhs) <= 1e-10 * max(abs(lhs), 1.0), (lhs, rhs)

    # dR/d(alpha, mesh motions)
    w = rng.standard_normal(u.shape)
    v_alpha = np.array([rng_rep.standard_normal()])
    v_motions = rng.standard_normal(motions.shape)
    d_res = {}
    wt.compute_jacvec_product(inputs, outs, {'alpha': v_alpha, 'mesh_node_motions': v_motions}, {}, d_res, 'fwd')
    d_in = {'alpha': np.zeros(1), 'mesh_node_motions': np.zeros_like(motions)}
    wt.compute_jacvec_product(inputs, outs, d_in, {}, {'u_vec': w}, 'rev')
    lhs = _gdot(w, d_res['u_vec'])
    rhs = float(d_in['alpha'][0] * v_alpha[0]) + _gdot(d_in['mesh_node_motions'], v_motions)
    assert abs(lhs - rhs) <= 1e-9 * max(abs(lhs), 1.0), (lhs, rhs)

    # (dR/du)^-1: the tangent solve against the adjoint solve
    v = rng.standard_normal(u.shape)
    d_outs = {}
    wt.apply_inverse_jacobian(inputs, outs, d_outs, {'u_vec': v}, 'fwd')
    d_resid = {}
    wt.apply_inverse_jacobian(inputs, outs, {'u_vec': w}, d_resid, 'rev')
    lhs, rhs = _gdot(w, d_outs['u_vec']), _gdot(d_resid['u_vec'], v)
    assert abs(lhs - rhs) <= 1e-7 * max(abs(lhs), 1.0), (lhs, rhs)
    close_writers(wt)


def test_forward_mode_rejects_what_needs_full_order_adjoints():
    """The options that use the full-order adjoints themselves, which forward mode does not solve for."""
    lspg = ReducedOrderModel(rb_size=5)
    for match, kwargs in (
            ("adjoint_snapshots", dict(reduced_order_model=ReducedOrderModel(rb_size=5, adjoint_snapshots='augment'))),
            ("frozen", dict(reduced_order_model=ReducedOrderModel(rb_size=5, test_space='frozen'))),
            ("hyper_reduction", dict(reduced_order_model=lspg, hyper_reduction=HyperReductionComparison())),
            ("compute_all_adjoint_errors", dict(reduced_order_model=lspg, compute_all_adjoint_errors=True))):
        with pytest.raises(NotImplementedError, match=match):
            DG_windtunnel_model(jittered_square(4), BC, mesh_inner_bdry_function=bottom_wall,
                                derivative_mode='forward', **kwargs)
    with pytest.raises(ValueError):
        DG_windtunnel_model(jittered_square(4), BC, mesh_inner_bdry_function=bottom_wall,
                            derivative_mode='sideways')


# --------------------------------------------------------------------------
# block Krylov tangent solves (PETSc built with HPDDM) and their fallback
# --------------------------------------------------------------------------
# Every model build leaves communicators behind until the process ends (see the
# comment on LAUNCHES in test_parallel.py), so these tests compare the solve
# methods on one model each, recomputing its sensitivities per method.
def _methods(wt):
    """The tangent-solve methods of the model's designs, on every rank."""
    return COMM.bcast(list(wt.data_store.forward_sensitivity_methods) if COMM.rank == 0 else None, root=0)


def _last_record(wt):
    """The last tangent solve's record (kept on rank 0), on every rank."""
    return COMM.bcast(wt.data_store.forward_sensitivity_stats[-1] if COMM.rank == 0 else None, root=0)


def _ksp_configuration(ksp, path):
    """The parts of the KSP's view that must agree between the block and the
    column-by-column tangent solves: the Krylov method's tolerances, iteration
    budget, preconditioning side and convergence norm, and the whole
    preconditioner (ASM, its overlap and its sub-solvers' ILU settings)."""
    from petsc4py import PETSc
    viewer = PETSc.Viewer().createASCII(path, comm=COMM)
    ksp.view(viewer)
    viewer.destroy()
    COMM.Barrier()
    with open(path) as f:
        text = f.read()
    head, pc = text.split("PC Object", 1)
    krylov = [line.strip() for line in head.splitlines()
              if any(k in line for k in ("tolerances:", "maximum iterations", "preconditioning", "norm type"))
              and "HPDDM type" not in line]      # the method's own line (checked separately)
    return krylov, pc


def _recomputed_totals(sim, wt, outputs, dvs):
    """The totals with the stored sensitivities and their warm start dropped,
    so the tangent solves run again (cold) with the model's current settings."""
    wt._release_forward_ksp()
    wt._forward_cache = None
    wt._forward_warm = None
    return totals(sim, outputs, dvs)


def test_block_tangent_solve_and_its_fallbacks(in_tmp_dir, monkeypatch):
    """FFD shape variables and alpha (16 right-hand sides of rank 8: several
    control points move the wall in combinations of the others), MUSCL. The
    block Krylov solve -- when PETSc has HPDDM -- gives the totals of the
    column-by-column solves; without HPDDM, or when a block solve fails, the
    model solves column by column."""
    from dragonfly_sim.utils.solver_utils import hpddm_available
    import dragonfly_sim.core.windtunnel_model as windtunnel_module
    sim, wt, outputs, dvs = build("forward", "muscl", shape=True)
    converted = []
    if hpddm_available():
        real_convert = wt._convert_to_block_ksp

        def spy(ksp):
            real_convert(ksp)
            converted.append((wt._TANGENT_GMRES_RESTART,
                              PETSc.Options().getInt(ksp.getOptionsPrefix() + "ksp_gmres_restart")))

        monkeypatch.setattr(wt, "_convert_to_block_ksp", spy)
    block = totals(sim, outputs, dvs)
    block_ksp = _ksp_configuration(wt._forward_cache['ksp'], "block_ksp.txt")
    wt.forward_block_krylov = False
    columns = _recomputed_totals(sim, wt, outputs, dvs)
    column_ksp = _ksp_configuration(wt._forward_cache['ksp'], "column_ksp.txt")
    assert _methods(wt) == ["block bgmres" if hpddm_available() else "columns", "columns"]
    assert_totals_close(block, columns, 1e-8)
    # the block solve runs with the column solver's configuration: the same preconditioner,
    # tolerances, iteration budget, preconditioning side, convergence norm and restart length
    assert block_ksp[0] == column_ksp[0], (block_ksp[0], column_ksp[0])
    assert block_ksp[1] == column_ksp[1], "\n".join(
        line for line in difflib.unified_diff(column_ksp[1].splitlines(), block_ksp[1].splitlines(), lineterm=""))
    if hpddm_available():
        assert len(converted) == 1 and converted[0][0] == converted[0][1], converted
        with open("block_ksp.txt") as f:
            view = f.read()
        assert "HPDDM type: bgmres (with support for variable preconditioning)" in view  # = FGMRES

    # a PETSc build without HPDDM (conda-forge's)
    wt.forward_block_krylov = True
    with monkeypatch.context() as m:
        m.setattr(windtunnel_module, "hpddm_available", lambda: False)
        assert "no HPDDM" in wt._block_tangent_unavailable_reason()
        assert_totals_close(_recomputed_totals(sim, wt, outputs, dvs), columns, 1e-8)
    assert _methods(wt)[-1] == "columns"

    # a block solve that misses linear_residual_accept_limit is repeated column by column
    if hpddm_available():
        real, calls = wt._block_tangent_solve, []

        def failing(*args, **kwargs):
            X, its, _, improved, rnorms, bnorms = real(*args, **kwargs)
            calls.append(its)
            return X, its, False, improved, rnorms, bnorms

        def broken(ksp, B, block, X0):
            # a breakdown's result: far worse than the zero guess, so not reused
            X, its, _, improved, rnorms, bnorms = real(ksp, B, block, X0)
            calls.append(its)
            return np.full_like(X, 1e8), its, False, False, rnorms, bnorms

        with monkeypatch.context() as m:
            m.setattr(wt, "_block_tangent_solve", failing)
            assert_totals_close(_recomputed_totals(sim, wt, outputs, dvs), columns, 1e-8)
        assert len(calls) == 1 and _methods(wt)[-1] == "block bgmres + columns"
        with monkeypatch.context() as m:
            m.setattr(wt, "_block_tangent_solve", broken)
            assert_totals_close(_recomputed_totals(sim, wt, outputs, dvs), columns, 1e-8)
        assert len(calls) == 2 and _methods(wt)[-1] == "block bgmres + columns"

        # blocks of at most 5 columns, one after the other on the same preconditioner; only the
        # failing block is repeated column by column
        n_rhs = _last_record(wt)['n_nonzero']
        wt.forward_block_max_columns = 5
        assert_totals_close(_recomputed_totals(sim, wt, outputs, dvs), columns, 1e-8)
        record = _last_record(wt)
        assert record['block_columns'] == [5] * (n_rhs // 5) + ([n_rhs % 5] if n_rhs % 5 else []), record
        assert record['method'] == "block bgmres" and not record['fallback_columns']
        calls.clear()

        def second_block_fails(ksp, B, block, X0):
            X, its, ok, improved, rnorms, bnorms = real(ksp, B, block, X0)
            calls.append(list(block))
            return X, its, ok and len(calls) != 2, improved, rnorms, bnorms

        with monkeypatch.context() as m:
            m.setattr(wt, "_block_tangent_solve", second_block_fails)
            assert_totals_close(_recomputed_totals(sim, wt, outputs, dvs), columns, 1e-8)
        record = _last_record(wt)
        assert record['fallback_columns'] == calls[1], (record['fallback_columns'], calls)
        assert record['method'] == "block bgmres + columns"
        wt.forward_block_max_columns = None

    # every column's true residual is checked at the end, whichever way it was solved
    record = _last_record(wt)
    assert len(record['true_residuals']) == record['n_nonzero']
    assert max(record['true_residuals']) <= (wt.forward_block_true_residual_factor
                                             * wt.linear_residual_accept_limit)
    assert record['setup_time'] > 0 and record['solve_time'] > 0 and record['mumps'] is None
    factor = wt.forward_block_true_residual_factor
    wt.forward_block_true_residual_factor = 1e-12
    with pytest.raises(Exception, match="true residual norm of column"):
        _recomputed_totals(sim, wt, outputs, dvs)
    wt.forward_block_true_residual_factor = factor
    close_writers(wt)


def test_block_tangent_solve_matrix_free(in_tmp_dir):
    """The block solve applies the matrix-free condensed operator (a python
    Mat) to a block of vectors at once: the same totals as column by column."""
    from dragonfly_sim.utils.solver_utils import hpddm_available
    sim, wt, outputs, dvs = build("forward", "muscl_mf", shape=True)
    block = totals(sim, outputs, dvs)
    wt.forward_block_krylov = False
    columns = _recomputed_totals(sim, wt, outputs, dvs)
    assert _methods(wt) == ["block bgmres" if hpddm_available() else "columns", "columns"]
    assert_totals_close(block, columns, 1e-8)
    close_writers(wt)


def test_block_tangent_solve_of_columns_of_very_different_norms(in_tmp_dir):
    """Right-hand sides whose norms differ by 1e6 (alpha's column is ~1e5
    times the shape columns' on OAT15A): the block solve scales the columns
    of norm above one to unit norm, so it converges on every column -- the
    small ones to the absolute tolerance, the large one relative to its norm
    -- without falling back to column solves."""
    from dragonfly_sim.utils.solver_utils import hpddm_available
    if not hpddm_available():
        pytest.skip("PETSc without HPDDM")
    sim, wt, outputs, dvs = build("forward", "muscl", shape=True)
    totals(sim, outputs, dvs)
    key = wt._forward_cache['key']
    ksp = wt._forward_ksp(key)
    n = ksp.getOperators()[0].getSizes()[0][0]
    rng = np.random.default_rng(1 + MPI.COMM_WORLD.rank)
    B = rng.standard_normal((n, 4))
    B /= np.sqrt(MPI.COMM_WORLD.allreduce(np.sum(B ** 2, axis=0), op=MPI.SUM))
    B *= np.array([1e5, 0.1, 0.5, 0.1])
    X, its, ok, improved, rnorms, bnorms = wt._block_tangent_solve(ksp, B, [0, 1, 2, 3], None)
    assert ok and improved, (its, rnorms, bnorms)
    np.testing.assert_allclose(bnorms, [1e5, 0.1, 0.5, 0.1], rtol=1e-12)
    assert np.all(rnorms <= wt._tangent_residual_limits(bnorms)), rnorms
    close_writers(wt)


def test_tangent_record_of_a_mumps_blr_preconditioner(in_tmp_dir):
    """The MUMPS block-low-rank LU of the full operator as the tangent
    preconditioner: the same totals, converged in a few iterations, and its
    factor statistics recorded with the solve (data_store.forward_sensitivity_stats)."""
    sim, wt, outputs, dvs = build("forward", "muscl", shape=True)
    reference = totals(sim, outputs, dvs)
    wt.forward_preconditioner_operator = "full"
    wt.forward_ksp_options = {"pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
                              "mat_mumps_icntl_35": 2, "mat_mumps_cntl_7": 1e-4}
    assert_totals_close(_recomputed_totals(sim, wt, outputs, dvs), reference, 1e-8)
    record = _last_record(wt)
    mumps = record['mumps']
    assert mumps is not None, record
    assert 0 < mumps['entries_blr'] <= mumps['entries_full_rank'], mumps
    assert 0 < mumps['mb_max_process'] <= mumps['mb_total'], mumps
    assert max(record['iterations']) <= 5, record['iterations']
    for key in ('setup_time', 'solve_time', 'rhs_time', 'walltime', 'peak_rss_gib_max_rank'):
        assert np.isfinite(record[key]) and record[key] > 0, (key, record)
    close_writers(wt)


def _phase_times(wt, start=0):
    """{phase: [seconds, ...]} of data_store.derivative_times from entry `start`, on every rank."""
    entries = COMM.bcast(list(wt.data_store.derivative_times[start:]) if COMM.rank == 0 else None, root=0)
    out = {}
    for _, phase, seconds in entries:
        out.setdefault(phase, []).append(seconds)
    return out


def test_dgmres_tangent_solves_and_derivative_phase_times(in_tmp_dir):
    """The reverse mode's DGMRES adjoint solver as the tangent solver (wing_opt_rans --tangent-pc dgmres): one
    column at a time on one KSP, the same totals as reverse mode. data_store.derivative_times splits each
    derivative evaluation into its linear solve, the mesh-warp derivatives (JVPs of the forward right-hand sides,
    VJPs of the outputs' mesh derivatives) and the right-hand-side products."""
    sim, wt, outputs, dvs = build("reverse", "muscl", shape=True)
    reference = totals(sim, outputs, dvs)
    rev = _phase_times(wt)
    # one adjoint solve and one IDWarp VJP per output row
    assert len(rev["linear_solve"]) == 3 and len(rev["pc_setup"]) == 3, rev
    assert len(rev["idwarp_vjp"]) == 3 and "idwarp_jvp" not in rev, rev
    close_writers(wt)

    sim, wt, outputs, dvs = build("forward", "muscl", shape=True)
    wt.forward_preconditioner_operator = "compact"
    wt.forward_ksp_options = {"ksp_type": "dgmres", "ksp_gmres_restart": 200, "ksp_dgmres_eigen": 30,
                              "ksp_dgmres_max_eigen": 60, "ksp_pc_side": "right",
                              "ksp_norm_type": "unpreconditioned"}
    assert_totals_close(totals(sim, outputs, dvs), reference, 1e-7)
    assert _methods(wt) == ["columns"]
    fwd = _phase_times(wt)
    # one tangent solve of all columns, its right-hand sides from the warp's JVPs; the IDWarp VJPs remain
    # (the outputs' own mesh derivatives)
    assert len(fwd["linear_solve"]) == 1 and len(fwd["idwarp_jvp"]) == 1, fwd
    assert len(fwd["idwarp_vjp"]) == 3, fwd
    for phase in ("linear_solve", "idwarp_jvp", "rhs_dRdx", "rhs_dRdalpha", "wall_jacobian", "idwarp_vjp"):
        assert all(np.isfinite(t) and t > 0 for t in fwd[phase]), (phase, fwd)
    assert fwd["pc_setup"][0] <= fwd["linear_solve"][0]
    if COMM.rank == 0:
        record = wt.data_store.forward_sensitivity_stats[-1]
        assert record["phase_times"]["idwarp_jvp"] == fwd["idwarp_jvp"][0]
    close_writers(wt)
