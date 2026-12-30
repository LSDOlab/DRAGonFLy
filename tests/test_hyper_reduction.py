"""
core/hyper_reduction.py: the sampled Jacobian and residual assembly (exact on
their rows, for the plain and the condensed-gradient models), DEIM and MDEIM, the
hyper-reduced LSPG solve and adjoint, the sampled cells and weights of ECSW, and the
comparison beside the ROM in DG_windtunnel_model.

The flow cases are those of test_reduced_order_model.py. Every test is
communicator-agnostic (test_parallel.py runs this module on 3 ranks, where the
sampled cells' facets owned by another rank are the case that can go wrong).
"""
import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc

from dragonfly_sim.core.hyper_reduction import (RestrictedJacobian, DEIM, MDEIM, HyperReducedLSPG,
                                                HyperReducedLSPGAdjoint, HyperReducedFrozenTestSolver,
                                                HyperReductionComparison, greedy_deim_indices, design_weights,
                                                ECSW, ECSWFrozenTestSolver, nonnegative_weights)
from dragonfly_sim.core.reduced_order_model import (ReducedOrderModel, LSPGSolver, LSPGAdjoint, FrozenTestSolver,
                                                    FrozenTestAdjoint, scaled_jacobian_basis)
from dragonfly_sim.core.MUSCL_Euler_model import MUSCLEulerModel
from dragonfly_sim.utils.pod_utils import petsc_dense_from_local_block, tsqr

from test_reduced_order_model import in_tmp_dir, make_windtunnel, global_array, ALPHAS  # noqa: F401


def _windtunnel(kind, **kw):
    if kind == "muscl":
        return make_windtunnel("euler", model_class=MUSCLEulerModel, suffix="hr", **kw)
    return make_windtunnel(kind, suffix="hr", **kw)


def _steady_jacobian(m):
    m.set_up_solver()
    with m.steady_residual():
        m.problem.J(m.u_vec.x.petsc_vec, m.problem._A)
    return m.problem._A


def _random_basis(m, k, seed=3):
    """A random k-column dense Mat in the state layout (owned rows), the same on any partitioning."""
    x = m.u_vec.x.petsc_vec
    rstart, rend = x.getOwnershipRange()
    full = np.random.default_rng(seed).standard_normal((x.getSize(), k))
    return petsc_dense_from_local_block(m.mesh_obj.mesh.comm, full[rstart:rend].copy())


def _owned_rows_of_cells(m, every):
    """The owned rows of every `every`-th owned cell (local indices)."""
    msh = m.mesh_obj.mesh
    n_owned = msh.topology.index_map(msh.topology.dim).size_local
    rows = m.forms.dofs_for_cells(np.arange(0, n_owned, every, dtype=np.int32))
    return rows[rows < m.u_vec.x.petsc_vec.getLocalSize()]


def _row_values(A, rows_local):
    """{(local row, global col): value} of the rows `rows_local` of a Mat."""
    indptr, cols, data = A.getValuesCSR()
    out = {}
    for r in rows_local:
        for j in range(indptr[r], indptr[r + 1]):
            out[(int(r), int(cols[j]))] = data[j]
    return out


# ----------------------------------------------------------------------
# Sampled assembly
# ----------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["euler", "muscl", "rans"])
@pytest.mark.unit_test
def test_restricted_jacobian_rows_are_exact(in_tmp_dir, kind):
    """The sampled rows of the restricted Jacobian equal those of the Newton problem's steady
    Jacobian, on cells next to the boundary and to other ranks too; with a reconstructed
    gradient through the 2-ring closure. And it is a restriction: most rows are not computed."""
    wt = _windtunnel(kind)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    wt.solve_forward(np.radians(2.0))
    rows = _owned_rows_of_cells(m, 13)
    rj = RestrictedJacobian(m)
    assert rj.condensed == (kind != "euler")
    rj.bind(rows)
    m.update_derived_fields()
    A_s = rj.assemble()
    sampled = _row_values(A_s, rows)
    full = _row_values(_steady_jacobian(m), rows)
    scale = comm.allreduce(max((abs(v) for v in full.values()), default=0.0), op=MPI.MAX)
    worst = max((abs(sampled.get(key, 0.0) - v) for key, v in full.items()), default=0.0)
    worst = max([worst] + [abs(v) for key, v in sampled.items() if key not in full])
    assert comm.allreduce(worst, op=MPI.MAX) <= 1e-12 * scale
    if kind != "euler":
        assert rj.n_closure_cells > rj.n_cells
    # only the rows of the sampled cells' (one or, condensed, two) facet rings are assembled
    msh = m.mesh_obj.mesh
    ring = m.forms.cell_neighbours(m.forms.cells_for_dofs(rows))
    if kind != "euler":
        ring = m.forms.cell_neighbours(ring)
    allowed = m.forms.dofs_for_cells(ring)
    indptr = A_s.getValuesCSR()[0]
    assembled = np.flatnonzero(np.diff(indptr))
    assert np.all(np.isin(assembled, allowed))
    n_cells = msh.topology.index_map(msh.topology.dim).size_global
    assert comm.allreduce(int(ring.size), op=MPI.SUM) < n_cells
    rj.destroy()


@pytest.mark.parametrize("kind", ["euler", "muscl", "rans"])
@pytest.mark.unit_test
def test_restricted_residual_rows_are_exact(in_tmp_dir, kind):
    """The sampled rows of RestrictedJacobian.residual equal those of the Newton problem's steady residual, at a
    state the reconstructed gradient was not updated for; assemble() after it needs no other gradient update."""
    wt = _windtunnel(kind)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    wt.solve_forward(np.radians(2.0))
    rows = _owned_rows_of_cells(m, 13)
    rj = RestrictedJacobian(m)
    rj.bind(rows)
    x = m.u_vec.x.petsc_vec
    x.array[:] *= 1.0 + 1e-2 * np.sin(np.arange(*x.getOwnershipRange()))
    m.u_vec.x.scatter_forward()
    sampled = np.array(rj.residual())[rows]
    A_s = _row_values(rj.assemble(), rows)
    m.set_up_solver()
    r = m.problem._b.duplicate()
    with m.steady_residual():
        m.problem.F(x, r)
    full = r.getArray(readonly=True)
    scale = comm.allreduce(np.abs(full).max(initial=0.0), op=MPI.MAX)
    assert scale > 1e-3                                       # far from converged
    assert comm.allreduce(np.abs(sampled - full[rows]).max(initial=0.0), op=MPI.MAX) <= 1e-12 * scale
    A = _row_values(_steady_jacobian(m), rows)
    scale = comm.allreduce(max((abs(v) for v in A.values()), default=0.0), op=MPI.MAX)
    worst = max((abs(A_s.get(key, 0.0) - v) for key, v in A.items()), default=0.0)
    assert comm.allreduce(worst, op=MPI.MAX) <= 1e-12 * scale
    r.destroy()
    rj.destroy()


@pytest.mark.unit_test
def test_greedy_points_do_not_depend_on_the_partitioning():
    comm = MPI.COMM_WORLD
    n, k = 97, 5
    full = np.random.default_rng(7).standard_normal((n, k))
    sizes = [n // comm.size + (r < n % comm.size) for r in range(comm.size)]
    rstart = sum(sizes[:comm.rank])
    local = full[rstart:rstart + sizes[comm.rank]]
    for n_points in (k, 2 * k + 1):
        distributed = greedy_deim_indices(comm, local, rstart, n_points=n_points)
        serial = greedy_deim_indices(MPI.COMM_SELF, full, 0, n_points=n_points)
        assert np.array_equal(distributed, serial)
        assert len(set(distributed.tolist())) == n_points


@pytest.mark.unit_test
def test_design_weights_follow_the_rom():
    settings = {'basis_mode': 'local_weighted', 'design_parameters': np.array([[0.1, 2.0], [0.3, 2.5]]),
                'design_weights': np.array([0.75, 0.25])}
    keys = np.array([[0.1, 2.0, 0.0], [0.1, 2.0, 1.0 + 3e-6], [0.3, 2.5, 0.0], [0.9, 2.5, 0.0]])
    assert design_weights(settings, keys) == pytest.approx([0.75, 0.75, 0.25, 0.0])
    assert design_weights({'basis_mode': 'global'}, keys) is None


# ----------------------------------------------------------------------
# DEIM, MDEIM and the hyper-reduced LSPG
# ----------------------------------------------------------------------
def _scaled_AV(m, V, S):
    A = _steady_jacobian(m)
    AV = A.matMult(V)
    SAV = AV.getDenseArray() * S.getArray(readonly=True)[:, None]
    AV.destroy()
    return SAV.copy()


@pytest.mark.parametrize("kind", ["euler", "rans"])
@pytest.mark.unit_test
def test_deim_and_mdeim_reproduce_a_jacobian_in_their_basis(in_tmp_dir, kind):
    """With this state's S A V (DEIM) or vec(S A) (MDEIM) in the snapshots, the hyper-reduced
    S A V is exact up to round-off, and so are the Gauss-Newton system and the adjoint, which
    then equal the plain LSPG solver's and LSPGAdjoint's."""
    rom = ReducedOrderModel(rb_size=3)
    wt = _windtunnel(kind, rom=rom)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    wt.solve_forward(np.radians(2.0))
    k = 3
    V = _random_basis(m, k)
    S = rom.residual_weight(m)
    SAV = _scaled_AV(m, V, S)
    ref = np.sqrt(comm.allreduce(float(np.sum(SAV**2)), op=MPI.SUM))

    deim = DEIM(comm, n_modes=k)
    vec = m.u_vec.x.petsc_vec.duplicate()
    for j in range(k):
        vec.array[:] = SAV[:, j]
        assert deim.add_snapshot(vec, [2.0, float(j)])
    mdeim = MDEIM(comm, n_modes=1)
    A = _steady_jacobian(m)
    assert mdeim.add_values(mdeim.scaled_values(A, S.getArray(readonly=True)), [2.0, 0.0])

    r = m.problem._b.duplicate()
    m.problem.F(m.u_vec.x.petsc_vec, r)
    Sr = r.getArray(readonly=True) * S.getArray(readonly=True)
    H_ref = comm.allreduce(SAV.T @ SAV, op=MPI.SUM)
    g_ref = comm.allreduce(SAV.T @ Sr, op=MPI.SUM)
    rhs = np.random.default_rng(comm.rank).standard_normal(SAV.shape[0])
    plain = LSPGAdjoint(V, None if S is None else S.copy(), comm, [2.0], m.u_vec.x.petsc_vec.getArray())
    psi_ref = plain.solve(m, rhs)

    for hr, layout in ((deim, m.u_vec.x.petsc_vec), (mdeim, mdeim.template_vec)):
        hr.build_basis(None, layout_vec=layout)
        hr.select_indices()
        m.update_derived_fields()
        hr.prepare(m, V, S)
        err = np.sqrt(comm.allreduce(float(np.sum((hr.scaled_jacobian_basis() - SAV)**2)), op=MPI.SUM))
        assert err <= 1e-9 * ref, hr.name
        H, g = hr.reduced_system(Sr)
        assert H == pytest.approx(H_ref, rel=1e-8, abs=1e-10 * np.abs(H_ref).max())
        assert g == pytest.approx(g_ref, rel=1e-7, abs=1e-9 * np.abs(g_ref).max())
        adj = HyperReducedLSPGAdjoint(hr, V, None if S is None else S.copy(), comm, [2.0],
                                      m.u_vec.x.petsc_vec.getArray())
        psi = adj.solve(m, rhs)
        diff = np.sqrt(comm.allreduce(float(np.sum((psi - psi_ref)**2)), op=MPI.SUM))
        assert diff <= 1e-7 * np.sqrt(comm.allreduce(float(psi_ref @ psi_ref), op=MPI.SUM)), hr.name
        adj.destroy()
        hr.destroy()
    plain.destroy()
    for obj in (vec, r, S, V):
        obj.destroy()


@pytest.mark.unit_test
def test_hyper_reduced_solver_takes_the_operator_system(in_tmp_dir):
    """HyperReducedLSPG is LSPGSolver with the operator's Gauss-Newton system."""
    class Exact:
        def __init__(self, model, V, S):
            self.m, self.V, self.S = model, V, S

        def reduced_system(self, Sr):
            SAV = _scaled_AV(self.m, self.V, self.S)
            comm = self.m.mesh_obj.mesh.comm
            return comm.allreduce(SAV.T @ SAV, op=MPI.SUM), comm.allreduce(SAV.T @ Sr, op=MPI.SUM)

    rom = ReducedOrderModel(rb_size=3)
    wt = _windtunnel("euler", rom=rom)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    wt.solve_forward(np.radians(2.0))
    V = _random_basis(m, 3)
    S = rom.residual_weight(m)
    plain = rom.make_solver(LSPGSolver, V, S, None, comm)
    hyper = rom.make_solver(HyperReducedLSPG, V, S, None, comm, operator=Exact(m, V, S))
    m.set_up_solver()
    with m.steady_residual():
        H0, g0, r0 = plain._reduced_system(m)
        H1, g1, r1 = hyper._reduced_system(m)
    assert r1 == r0
    assert H1 == pytest.approx(H0, rel=1e-12) and g1 == pytest.approx(g0, rel=1e-12, abs=1e-14)
    plain.destroy()
    hyper.destroy()


@pytest.mark.parametrize("kind", ["euler", "rans"])
@pytest.mark.unit_test
def test_mdeim_frozen_system_is_the_frozen_solvers(in_tmp_dir, kind):
    """With this state's vec(S A) in its snapshots, the MDEIM's Petrov-Galerkin system on a test basis T
    (prepare(test_basis=T)) is FrozenTestSolver's, merit gradient included, and
    HyperReducedFrozenTestSolver takes it."""
    rom = ReducedOrderModel(rb_size=3)
    wt = _windtunnel(kind, rom=rom)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    wt.solve_forward(np.radians(2.0))
    V = _random_basis(m, 3)
    T_mat = _random_basis(m, 3, seed=5)
    T = T_mat.getDenseArray().copy()
    S = rom.residual_weight(m)
    mdeim = MDEIM(comm, n_modes=1)
    assert mdeim.add_values(mdeim.scaled_values(_steady_jacobian(m), S.getArray(readonly=True)), [2.0, 0.0])
    mdeim.build_basis(None, layout_vec=mdeim.template_vec)
    mdeim.select_indices()
    m.update_derived_fields()
    mdeim.prepare(m, V, S, test_basis=T)
    plain = rom.make_solver(FrozenTestSolver, V, S, None, comm, T=T)
    hyper = rom.make_solver(HyperReducedFrozenTestSolver, V, S, None, comm, T=T, operator=mdeim)
    m.set_up_solver()
    with m.steady_residual():
        H0, g0, r0 = plain._reduced_system(m)
        H1, g1, r1 = hyper._reduced_system(m)
    assert r1 == r0
    assert g1 == pytest.approx(g0, rel=1e-12, abs=1e-14 * np.abs(g0).max())
    assert H1 == pytest.approx(H0, rel=1e-8, abs=1e-10 * np.abs(H0).max())
    mg0, mg1 = plain._merit_gradient, hyper._merit_gradient
    assert mg1 == pytest.approx(mg0, rel=1e-7, abs=1e-9 * np.abs(mg0).max())
    plain.destroy()
    hyper.destroy()
    mdeim.destroy()
    for obj in (S, V, T_mat):
        obj.destroy()


# ----------------------------------------------------------------------
# ECSW
# ----------------------------------------------------------------------
@pytest.mark.verification
def test_nonnegative_weights_are_the_nonnegative_least_squares_solution():
    """Fitted to round-off, the weights are scipy's nnls solution, on any partitioning, also where no nonnegative
    weights reach d; with a tolerance the fit stops there, with fewer nonzeros."""
    from scipy.optimize import nnls
    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(11)
    m, n = 12, 200
    C = rng.standard_normal((m, n))
    C[:, 7] = 0.0
    ends = np.linspace(0, n, comm.size + 1).astype(int)
    mine = slice(ends[comm.rank], ends[comm.rank + 1])
    for d, reachable in ((C @ np.maximum(rng.standard_normal(n), 0.0), True), (np.r_[-1.0, np.ones(m - 1)], False)):
        if not reachable:
            C[0] = np.abs(C[0])
        z_ref, _ = nnls(C, d)
        z, misfit = nonnegative_weights(comm, C[:, mine], d, 1e-13)
        z = np.concatenate(comm.allgather(z))
        assert z.min() >= 0.0 and np.count_nonzero(z) <= m
        assert misfit == pytest.approx(np.linalg.norm(C @ z - d) / np.linalg.norm(d), abs=1e-12)
        assert misfit <= np.linalg.norm(C @ z_ref - d) / np.linalg.norm(d) + 1e-10
        assert (misfit < 1e-10) == reachable
    d = C @ np.ones(n)
    z, misfit = nonnegative_weights(comm, C[:, mine], d, 0.1)
    assert misfit <= 0.1 and comm.allreduce(np.count_nonzero(z), op=MPI.SUM) < m


def _frozen_case(kind):
    """A frozen ROM at alpha = 2 deg by hand: (windtunnel, V, mean, S, T), V spanning the states at three other
    angles about the center's, T = S A V there, the model at the center."""
    rom = ReducedOrderModel(rb_size=3)
    wt = _windtunnel(kind, rom=rom)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    states = [np.array(wt.solve_forward(np.radians(a), snapshot=False)[0]) for a in (1.0, 1.5, 3.0, 2.0)]
    Q = tsqr(comm, np.column_stack([u - states[-1] for u in states[:-1]]))[0]
    V = petsc_dense_from_local_block(comm, Q.copy())
    mean = m.u_vec.x.petsc_vec.duplicate()
    mean.array[:] = states[-1]
    S = rom.residual_weight(m)
    m.set_u_vec(states[-1])
    m.update_derived_fields()
    m.set_up_solver()
    with m.steady_residual():
        SAV, AV = scaled_jacobian_basis(m, V, S)
    T = SAV.copy()
    AV.destroy()
    return wt, rom, V, mean, S, T


def _some_weights(m, every, seed=4):
    """Positive weights on every `every`-th cell (input numbering), the same on any partitioning."""
    msh = m.mesh_obj.mesh
    cell_map = msh.topology.index_map(msh.topology.dim)
    original = msh.topology.original_cell_index[:cell_map.size_local]
    z = np.random.default_rng(seed).uniform(0.1, 2.0, cell_map.size_global) * every
    return np.where(original % every == 0, z[original], 0.0)


@pytest.mark.parametrize("kind", ["euler", "muscl", "rans"])
@pytest.mark.verification
def test_ecsw_system_is_the_weighted_sum_over_the_cells(in_tmp_dir, kind):
    """Away from the center, the sampled system (the residual and Jacobian assembled on the sampled cells) is that of
    FrozenTestSolver with the test basis Z T and full assembly. The training system holds the reduced Jacobian cell by
    cell: with weights 1 it adds up to its target; the fit reaches the tolerance on fewer cells. The rows of this small
    basis are those of a large one, split by state component."""
    wt, rom, V, mean, S, T = _frozen_case(kind)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    ecsw = ECSW(m, tol=1e-3)
    ecsw.set_weights(_some_weights(m, 5))
    z = ecsw.row_weights
    plain = rom.make_solver(FrozenTestSolver, V, S, mean, comm, T=z[:, None] * T)
    sampled = rom.make_solver(ECSWFrozenTestSolver, V, S, mean, comm, T=T, ecsw=ecsw)
    a = 0.3 * sampled.restrict(petsc_state(m, wt, 3.0))
    sampled.expand(a, m.u_vec)
    H1, g1, r1 = sampled._reduced_system(m)
    with m.steady_residual():
        H0, g0, _ = plain._reduced_system(m)
        Sr = plain._weighted_residual(m)[0]
    assert np.linalg.norm(H1 - H0) <= 1e-11 * np.linalg.norm(H0)
    assert np.linalg.norm(g1 - g0) <= 1e-10 * np.linalg.norm(g0)
    assert r1 == pytest.approx(np.sqrt(comm.allreduce(float(z @ Sr**2), op=MPI.SUM)), rel=1e-10)
    # the slope of the sampled merit ||Z^1/2 S R||^2 / 2
    h, direction = 1e-6, np.array([1.0, -0.5, 0.3]) * np.linalg.norm(a)
    phi = []
    for sign in (1.0, -1.0):
        sampled.expand(a + sign * h * direction, m.u_vec)
        phi.append(0.5 * sampled._weighted_residual(m)[1]**2)
    assert (phi[0] - phi[1]) / (2.0 * h) == pytest.approx(sampled._merit_gradient @ direction, rel=1e-5)

    C, d = ecsw.training_system(T)
    assert np.linalg.norm(comm.allreduce(C.sum(axis=1), op=MPI.SUM) - d) <= 1e-12 * np.linalg.norm(d)
    ecsw.SPLIT_BELOW = 0
    C1, d1 = ecsw.training_system(T)
    del ecsw.SPLIT_BELOW
    n, bs = d1.size - 1, m.u_vec.function_space.dofmap.index_map_bs
    assert d.size == bs * n + 1 and n == T.shape[1] * (T.shape[1] + 1) // 2
    np.testing.assert_allclose(C[:-1].reshape(bs, n, -1).sum(axis=0), C1[:-1], atol=1e-14)
    np.testing.assert_allclose(d[:-1].reshape(bs, n).sum(axis=0), d1[:-1], atol=1e-12)
    ecsw.fit(T)
    n_cells = m.mesh_obj.mesh.topology.index_map(2).size_global
    assert ecsw.misfit <= 1e-3 and 0 < ecsw.n_cells <= d.size < n_cells
    H = comm.allreduce(T.T @ (ecsw.row_weights[:, None] * T), op=MPI.SUM)
    H_full = comm.allreduce(T.T @ T, op=MPI.SUM)
    assert np.linalg.norm(H - H_full) <= 1e-2 * np.linalg.norm(H_full)
    for obj in (plain, sampled, ecsw, V, mean, S):
        obj.destroy()


def petsc_state(m, wt, alpha_deg):
    """The model's u_vec at the full-order solution of `alpha_deg`; the angle of attack is set back to 2 deg."""
    wt.solve_forward(np.radians(alpha_deg), snapshot=False)
    m.set_angle_of_attack(np.radians(2.0))
    return m.u_vec.x.petsc_vec


@pytest.mark.parametrize("kind", ["euler", "muscl", "rans"])
@pytest.mark.verification
def test_ecsw_solves_return_the_center_and_have_an_exact_adjoint(in_tmp_dir, kind):
    """With weights that are not fitted, the sampled solve at the center's design returns the center, and
    FrozenTestAdjoint with the solver's test basis Z T is the derivative of the sampled solves away from it (finite
    differences), of an output with and without the correction -psi_k^T R by a fixed psi_k on the full mesh."""
    wt, rom, V, mean, S, T = _frozen_case(kind)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    ecsw = ECSW(m)
    ecsw.set_weights(_some_weights(m, 5))
    a_max = np.linalg.norm(rom.make_solver(FrozenTestSolver, V, S, mean, comm, T=T).restrict(petsc_state(m, wt, 3.0)))

    def solve(alpha, a0):
        m.set_angle_of_attack(alpha)
        solver = rom.make_solver(ECSWFrozenTestSolver, V, S, mean, comm, T=T, ecsw=ecsw)
        solver.expand(a0, m.u_vec)
        solver.solve(m)
        a = solver.restrict(m.u_vec.x.petsc_vec)
        T_z = solver.T
        solver.destroy()
        return a, T_z

    a, T_z = solve(np.radians(2.0), np.array([1e-2, -5e-3, 5e-3]) * a_max)
    assert np.linalg.norm(a) <= 1e-7 * a_max

    x = m.u_vec.x.petsc_vec
    lo, hi = x.getOwnershipRange()
    rng = np.random.default_rng(5)
    c, psi_k = rng.standard_normal(x.getSize())[lo:hi], rng.standard_normal(x.getSize())[lo:hi]

    def outputs(alpha, a0):
        solve(alpha, a0)
        with m.steady_residual():
            m._assemble_physical_residual()
        r = m.residual_vec_physical.getArray(readonly=True)
        u = x.getArray(readonly=True)
        return comm.allreduce(np.array([c @ u, c @ u - psi_k @ r]), op=MPI.SUM)

    alpha, h = np.radians(2.2), 1e-5
    a, _ = solve(alpha, 0.2 * a_max * np.array([0.0, 0.0, 1.0]))
    fd = (outputs(alpha + h, a) - outputs(alpha - h, a)) / (2.0 * h)
    solve(alpha, a)
    u = np.array(x.getArray(readonly=True))
    adjoint = FrozenTestAdjoint(V, S.copy(), comm, [alpha], u, T=T_z, duals={"f": psi_k})
    dR = np.array(wt._dR_dalpha_local(u, alpha, None))
    m.set_u_vec(u)
    for value, dual in zip(fd, (None, {"f": 1.0})):
        psi = adjoint.solve(m, c, dual=dual)
        assert -comm.allreduce(float(psi @ dR), op=MPI.SUM) == pytest.approx(value, rel=1e-5)
    for obj in (adjoint, ecsw, V, mean, S):
        obj.destroy()


@pytest.mark.unit_test
def test_driving_options_are_validated():
    with pytest.raises(ValueError, match="drive must be"):
        HyperReductionComparison(drive='mdeim')
    with pytest.raises(ValueError, match="drive must be"):
        HyperReductionComparison(methods=('deim',), drive='deim')
    with pytest.raises(ValueError, match="drive must be"):
        HyperReductionComparison(drive='ecsw')
    with pytest.raises(ValueError, match="methods must be"):
        HyperReductionComparison(methods=('ecsw',))
    for name in ('mdeim', 'ecsw'):
        assert HyperReductionComparison(methods=(name,), drive=name).drive == name


# ----------------------------------------------------------------------
# The comparison in DG_windtunnel_model
# ----------------------------------------------------------------------
def _run_sequence(wt, alphas=ALPHAS):
    out = []
    for a in alphas:
        out.append(wt.solve_forward(np.radians(a)))
        wt.eval_idx += 1                 # as solve_residual_equations does
    return out


@pytest.mark.parametrize("kind, eta_threshold", [("euler", 1e-9), ("rans", 1e-7)])
@pytest.mark.verification
def test_comparison_leaves_the_optimizer_unchanged(in_tmp_dir, request, kind, eta_threshold):
    """
    With the comparison, every solution handed back is the one without it, the ROM keeps its
    snapshots, and DEIM and MDEIM record a solve for every design the ROM solved once they hold
    two snapshots, in the documented layouts, with their phases, which assemble the sampled
    Jacobian and never the full one. MDEIM reproduces the ROM's solution closely.
    """
    from dragonfly_sim.utils.solver_profiling import PROFILER
    request.addfinalizer(lambda: (PROFILER.configure(enabled=False), PROFILER.reset()))
    reference = _run_sequence(_windtunnel(kind, rom=ReducedOrderModel(rb_size=5, eta_threshold=eta_threshold)))
    rom = ReducedOrderModel(rb_size=5, eta_threshold=eta_threshold)
    hr = HyperReductionComparison(deim_n_modes=8, mdeim_n_modes=4, validate=True)
    wt = _windtunnel(kind, rom=rom, hyper_reduction=hr, profile_phases=True)
    out = _run_sequence(wt)
    comm = MPI.COMM_WORLD
    for (u0, c0, f0), (u1, c1, f1) in zip(reference, out):
        assert c0 == c1
        u0, u1 = global_array(comm, u0), global_array(comm, u1)
        assert np.linalg.norm(u1 - u0) <= 1e-12 * np.linalg.norm(u0)
    assert rom.n_snapshots == 3
    if comm.rank == 0:
        ds = wt.data_store
        rom_evals = [e for e, _ in ds.rom_relative_residuals]
        for m in ("deim", "mdeim"):
            M = m.upper()
            evals = [e for e, _ in getattr(ds, m + "_relative_residuals")]
            assert evals and set(evals) <= set(rom_evals)
            n = len(evals)
            for name in (M + "_walltime", M + "_force_coefficients", M + "_meets_threshold",
                         M + "_lspg_converged", m + "_iterations", m + "_coefficient_errors",
                         m + "_l2_errors", m + "_operator_info", m + "_validation"):
                assert [r[0] for r in getattr(ds, name)] == evals, name
            for _, online, offline in getattr(ds, M + "_walltime"):
                assert online > 0.0 and offline > 0.0
            for _, info in getattr(ds, m + "_operator_info"):
                assert info["sampled_cells"] <= info["assembled_cells"] < info["total_cells"]
            for _, diag in getattr(ds, m + "_validation"):
                assert diag["restriction_max_error"] <= 1e-12
            assert all(len(v) == n for v in getattr(ds, M + "_outputs").values())
            idx, err = ds.output_errors("c_l", relative=True, kind=M, reference="ROM")
            assert list(idx) == evals and np.all(np.isfinite(err))
            assert [s[0] for s in getattr(ds, m + "_snapshots")] == [0, 1, 2]
            records = [p for _, k, p in ds.phase_times if k == m]
            assert len(records) == n
            for p in records:
                assert "assemble:jacobian_sampled" in p and "assemble:jacobian" not in p
            assert len([k for _, k, _ in ds.phase_times if k == m + "_offline"]) == n
        # MDEIM, trained on the Jacobians of the snapshots, tracks the ROM
        for row in ds.mdeim_l2_errors[1:]:
            assert row[5] < 1e-6


@pytest.mark.verification
def test_comparison_follows_a_local_weighted_rom(in_tmp_dir):
    """With a local_weighted ROM the DEIM and MDEIM bases are local_weighted too, with each
    snapshot weighted by its design's weight in the ROM's basis."""
    rom = ReducedOrderModel(rb_size=3, basis_mode='local_weighted', eta_threshold=1e-9)
    hr = HyperReductionComparison(deim_n_modes=6, mdeim_n_modes=3)
    wt = _windtunnel("euler", rom=rom, hyper_reduction=hr)
    _run_sequence(wt)
    settings = rom.basis_settings()
    assert settings['basis_mode'] == 'local_weighted'
    for name, model in hr.models.items():
        assert model.pod.basis_mode == 'local_weighted'
        w = model.pod.snapshot_weights
        assert w is not None
        expected = design_weights(settings, model.snapshot_matrix.snapshot_list_parameters)
        assert w == pytest.approx(expected / expected.sum(), rel=1e-12), name
    if MPI.COMM_WORLD.rank == 0:
        assert wt.data_store.mdeim_relative_residuals


@pytest.mark.verification
def test_comparison_adjoints(in_tmp_dir, request):
    """
    dD/dalpha through CSDL with the comparison: the derivative is the one without it, and the
    DEIM and MDEIM adjoints of each derivative are recorded against the full-order adjoint and,
    where the optimizer used it, the ROM's: at a rejected design (full-order adjoint) and at an
    accepted one (ROM adjoint, the full-order reference then solved by the comparison).
    """
    import csdl_alpha as csdl
    from dragonfly_sim.utils.solver_profiling import PROFILER
    request.addfinalizer(lambda: (PROFILER.configure(enabled=False), PROFILER.reset()))

    def derivatives(hyper_reduction):
        recorder = csdl.Recorder(inline=False)
        recorder.start()
        rom = ReducedOrderModel(rb_size=5, eta_threshold=1e-9)
        wt = _windtunnel("euler", rom=rom, hyper_reduction=hyper_reduction, profile_phases=True)
        alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
        alpha.set_as_design_variable()
        u_vec = wt.evaluate(alpha=alpha)
        out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
        out.D.set_as_objective()
        recorder.stop()
        sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
        dD = []
        for a in ALPHAS[:3]:
            sim[alpha] = np.array([np.radians(a)])
            sim.run()
        dD.append(float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0]))   # rejected: FOM adjoint
        sim[alpha] = np.array([np.radians(ALPHAS[4])])
        sim.run()
        dD.append(float(np.asarray(sim.compute_totals()[out.D, alpha]).ravel()[0]))   # accepted: ROM adjoint
        return wt, dD

    _, dD_ref = derivatives(None)
    wt, dD = derivatives(HyperReductionComparison(deim_n_modes=8, mdeim_n_modes=4))
    assert dD == pytest.approx(dD_ref, rel=1e-9)
    if MPI.COMM_WORLD.rank == 0:
        ds = wt.data_store
        kinds = [k for _, k, _ in ds.adjoint_solves]
        assert kinds[-1] == "rom" and "fom" in kinds
        for m in ("deim", "mdeim"):
            errors = getattr(ds, m + "_adjoint_errors")
            assert errors, m
            for eval_idx, row, absolute, relative, rel_rom, walltime, relative_dual in errors:
                assert row == 0 and np.isfinite(absolute) and np.isfinite(relative) and walltime > 0.0
                assert np.isfinite(relative_dual)
            # the last derivative took the ROM adjoint: compared with it too
            assert np.isfinite(errors[-1][4])
            assert "adjoint_" + m in [k for _, k, _ in ds.phase_times]
        # MDEIM's adjoint is the ROM's up to the Jacobian approximation (both are reduced
        # adjoints, far from the full-order one on a basis of three snapshots)
        assert ds.mdeim_adjoint_errors[-1][4] < 1e-3
        # ... and what they put into the derivative is close to the full-order adjoint's
        for m in ("deim", "mdeim"):
            vector, derivative = getattr(ds, m + "_adjoint_errors"), getattr(ds, m + "_adjoint_derivative_errors")
            assert [r[:2] for r in derivative] == [r[:2] for r in vector]
            for _, _, errors in derivative:
                assert set(errors) == {"alpha"}
                absolute, relative, reference, vs_rom = errors["alpha"]
                assert reference > 0.0 and relative == pytest.approx(absolute / reference, rel=1e-12)
        _, _, mdeim_last = ds.mdeim_adjoint_derivative_errors[-1]
        assert mdeim_last["alpha"][1] < 1e-4 and mdeim_last["alpha"][3] < 1e-4
        assert ds.mdeim_adjoint_errors[-1][3] > 0.5          # while the vectors are far apart


@pytest.mark.unit_test
def test_derivative_contributions(in_tmp_dir):
    """The derivative contribution of an adjoint is (dR/dinput)^T psi, for alpha and (with mesh
    motions) the mesh coordinates, and its errors are those of the contributions: an adjoint
    1.1 times the full-order one is 10% off for every input, also when the vectors are compared
    with the ROM's."""
    rom = ReducedOrderModel(rb_size=3)
    wt = _windtunnel("euler", rom=rom)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    u, _, _ = wt.solve_forward(np.radians(2.0))
    motions = np.zeros((wt.mesh.mesh.geometry.x.shape[0], wt.mesh.mesh.geometry.dim))
    wt._adjoint_point = (u, np.radians(2.0), motions)
    wt._fom_contribution = None
    wt._contribution_operators = None
    wt._current_adjoint_row = 0
    psi = np.random.default_rng(comm.rank).standard_normal(u.size)
    try:
        c, c2 = wt._derivative_contributions([psi, 2.0 * psi])
        assert set(c) == {"alpha", "mesh_node_motions"}
        dr_dalpha = m.assemble_dRdalpha_vec(u).getArray()[:u.size]
        assert c["alpha"] == pytest.approx(comm.allreduce(float(dr_dalpha @ psi), op=MPI.SUM), rel=1e-12)
        dr_dx = m.compute_dRdxmesh_mat(u, wt.mesh.coordinate_space)
        x, y = dr_dx.createVecLeft(), dr_dx.createVecRight()
        x.array[:] = psi
        dr_dx.multTranspose(x, y)
        assert c["mesh_node_motions"] == pytest.approx(y.getArray(), rel=1e-12, abs=1e-14)
        assert c2["mesh_node_motions"] == pytest.approx(2.0 * c["mesh_node_motions"], rel=1e-12, abs=1e-14)
        errors = wt._contribution_errors(1.1 * psi, psi, psi_rom=1.2 * psi)
        for key in ("alpha", "mesh_node_motions"):
            absolute, relative, reference, vs_rom = errors[key]
            assert relative == pytest.approx(0.1, rel=1e-10)
            assert vs_rom == pytest.approx(0.1 / 1.2, rel=1e-10)
    finally:
        wt._release_contribution_operators()


@pytest.mark.parametrize("kind, rb_size", [("euler", 5), ("rans", 8)])
@pytest.mark.verification
def test_hyper_reduced_adjoint_is_the_derivative_of_its_solve(in_tmp_dir, kind, rb_size):
    """
    With the ROM's concatenated basis and hybrid test space, the comparison solves the same
    hybrid equations (with its approximate S A V), and its adjoint, linearized about its own
    solution, is the derivative of that solve: g . du/dalpha from central differences of
    the hyper-reduced solves (operators frozen) equals -psi . dR/dalpha, for every method
    whose solves converge.
    """
    import csdl_alpha as csdl
    from time import perf_counter
    from dragonfly_sim.core.hyper_reduction import HyperReducedHybridLSPG
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    eta = 1e-9 if kind == "euler" else 1e-7
    rom = ReducedOrderModel(rb_size=rb_size, eta_threshold=eta, adjoint_snapshots='concatenate', test_space='hybrid')
    hr = HyperReductionComparison(deim_n_modes=12, mdeim_n_modes=4)
    wt = _windtunnel(kind, rom=rom, hyper_reduction=hr)
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(ALPHAS[0])]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    out.D.set_as_objective()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for a in ALPHAS:
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        sim.compute_totals()
    assert hr._hybrid is not None                       # the comparison mirrors the hybrid test space
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    a = np.radians(ALPHAS[4])
    pv = wt._parameter_vector(None, a)
    g = np.random.default_rng(comm.rank + 1).standard_normal(m.u_vec.x.petsc_vec.getLocalSize())
    h = 1e-5
    checked = []
    for name in hr.prepared_methods:
        u0 = hr.solution(name)

        def solve_at(alpha_):
            m.set_angle_of_attack(alpha_)
            m.set_u_vec(u0)
            solver = rom.make_solver(HyperReducedHybridLSPG, hr._V, hr._S, hr._mean, comm, operator=hr.models[name],
                                     n_state=hr._hybrid[0], Psi=hr._hybrid[1])
            result = rom.run_passes(m, solver, perf_counter())
            return result.solution, result.converged

        (u_plus, ok_plus), (u_minus, ok_minus) = solve_at(a + h), solve_at(a - h)
        m.set_angle_of_attack(a)
        if not (ok_plus and ok_minus):
            continue
        fd = comm.allreduce(float(g @ (u_plus - u_minus)) / (2 * h), op=MPI.SUM)
        m.set_u_vec(u0)
        psi, _ = hr.adjoint(name, m, pv, g)
        dr_dalpha = m.assemble_dRdalpha_vec(u0).getArray()[:g.size]
        adjoint = -comm.allreduce(float(psi @ dr_dalpha), op=MPI.SUM)
        PETSc.Sys.Print("HR-ADJOINT-CHECK {} {}: g.du/dalpha FD {:.10e}, adjoint {:.10e}".format(kind, name, fd, adjoint))
        assert abs(fd - adjoint) < 1e-5 * abs(fd), (name, fd, adjoint)
        checked.append(name)
    assert "mdeim" in checked


@pytest.mark.unit_test
def test_contributions_at_another_state_keep_the_cached_derived_field_jacobians(in_tmp_dir):
    """
    With the reconstruction's Jacobian cache on (set_adjoint_options(cache_jacobians=True), as in the
    RANS wing optimization), the derivative contributions of a hyper-reduced adjoint, evaluated at its
    own solution, must leave the cache of the optimizer's state alone: the cached dR/dx operator of
    compute_jacvec_product (cache_jacvec_operators) holds the cached mesh Jacobian, and releasing it
    (another state's key) left that operator with a destroyed matrix -- a segmentation fault in the
    next output row's compute_jacvec_product.
    """
    rom = ReducedOrderModel(rb_size=3)
    wt = _windtunnel("rans", rom=rom)
    wt.set_adjoint_options(cache_jacobians=True, cache_jacvec_operators=True)
    m = wt.sim_model
    comm = m.mesh_obj.mesh.comm
    u, _, _ = wt.solve_forward(np.radians(2.0))
    gradient = m.reconstruction.gradient
    dr_dx = m.compute_dRdxmesh_mat(u, wt.mesh.coordinate_space)        # holds the cached dG/dx
    cached = gradient._cache["mesh"]
    motions = np.zeros((wt.mesh.mesh.geometry.x.shape[0], wt.mesh.mesh.geometry.dim))
    wt._adjoint_point = (u, np.radians(2.0), motions)
    wt._fom_contribution = None
    wt._contribution_operators = None
    wt._current_adjoint_row = 0
    other = 1.001 * u                                                  # another state
    psi = np.random.default_rng(comm.rank).standard_normal(u.size)
    with wt._uncached_derived_fields():
        wt._derivative_contributions([psi], state=other)
    m.set_u_vec(u)
    m.update_derived_fields()
    assert gradient._cache is not None and gradient._cache["mesh"] is cached
    x, y = dr_dx.createVecLeft(), dr_dx.createVecRight()
    x.array[:] = psi
    dr_dx.multTranspose(x, y)                                          # the cached operator still works
    assert np.all(np.isfinite(y.getArray()))
    wt._release_contribution_operators()


@pytest.mark.verification
def test_comparison_in_a_shape_optimization_with_cached_adjoint_operators(in_tmp_dir):
    """
    The RANS wing optimization's settings on a small shape problem (an FFD control-point design
    variable and alpha, three outputs): the concatenated hybrid ROM, the comparison, the adjoint
    error records, released solver memory and set_adjoint_options(cache_jacobians=True,
    cache_jacvec_operators=True). Evaluating the hyper-reduced adjoints' contributions at their own
    solutions used to release the derived-field Jacobian cache under compute_jacvec_product's
    cached dR/dx: a segmentation fault in the second output row of the first design with a
    comparison (cluster run slurm-13826353). Every design's derivatives must now come through, with
    the comparison's mesh-motion contributions recorded.
    """
    import csdl_alpha as csdl
    from dragonfly_sim.core.shape_design import FFDShapeParameterization, ControlPointMotions
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    shape = FFDShapeParameterization([5, 3], [2, 2], layers=[ControlPointMotions({1: 0.01})])
    rom = ReducedOrderModel(rb_size=10, basis_mode='local_weighted', eta_threshold=1e-7, cubic_cutoff=0.8,
                            adjoint_snapshots='concatenate', test_space='hybrid')
    hr = HyperReductionComparison(deim_n_modes=20, mdeim_n_modes=4, mdeim_max_rank=6,
                                  mdeim_max_snapshots_per_solve=1)
    from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
    from dragonfly_sim.core.RANS_model import CompressibleRANSModel
    from cases import jittered_square
    from test_reduced_order_model import BC, _WINDTUNNELS
    wt = DG_windtunnel_model(jittered_square(8), BC, shape, mesh_inner_bdry_function=lambda x: x[1] < 1e-8,
                             poly_order=0, filename_suffix="hr_shape", model_class=CompressibleRANSModel,
                             model_kwargs={"Re": 200.0}, reduced_order_model=rom, hyper_reduction=hr,
                             moments=[("pitch", (0.25, 0.), "pitch")], compute_all_adjoint_errors=True)
    _WINDTUNNELS.append(wt)
    wt.euler_residual_conv_limit = 1e-11
    wt.release_solver_memory = True
    wt.write_mesh_deformation = False
    # Mesh.is_valid reads dolfinx's tensor-product quad numbering of this square as inverted (every
    # cell Jacobian determinant negative); valid here is "no cell flipped": all of one sign
    quality = wt.mesh._update_quality

    def one_orientation():
        quality()
        jac = wt.mesh._quality["jac"].x.array
        c = wt.mesh.mesh.comm
        wt.mesh.is_valid = bool(c.allreduce(bool(np.all(jac < 0)), op=MPI.LAND)
                                or c.allreduce(bool(np.all(jac > 0)), op=MPI.LAND))
    wt.mesh._update_quality = one_orientation
    wt.set_up_sim()
    wt.set_adjoint_options(cell_centre_matrix=True, cache_jacobians=True, structured_gradient=True,
                           cache_jacvec_operators=True)
    shape_params = shape.declare_design_variables()
    alpha = csdl.Variable(name='alpha', value=np.array([np.radians(2.0)]))
    alpha.set_as_design_variable()
    motions = wt.deform_mesh()
    u = wt.evaluate(motions, shape_params, alpha)
    out = wt.postprocessor.evaluate(u, motions, alpha, shape_params)
    out.D.set_as_objective()
    out.L.set_as_constraint()
    out.M_pitch.set_as_constraint()
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    for p, a in [(0.0, 2.0), (0.004, 2.3), (-0.003, 2.15), (0.002, 2.2)]:
        sim[shape_params] = np.full(shape_params.shape, p)
        sim[alpha] = np.array([np.radians(a)])
        sim.run()
        totals = sim.compute_totals()
        assert np.all(np.isfinite(np.asarray(totals[out.D, shape_params])))
        assert np.isfinite(float(np.asarray(totals[out.D, alpha]).ravel()[0]))
    if MPI.COMM_WORLD.rank == 0:
        records = wt.data_store.mdeim_adjoint_derivative_errors
        assert records and all("mesh_node_motions" in e[2] for e in records)


def test_hyper_reduced_adjoint_total_derivatives(in_tmp_dir):
    """attach_rom_adjoint_derivative_comparison with the comparison: at every design with a rejected ROM
    solve, the total derivatives with the ROM's and with each hyper-reduced method's adjoint (at the
    full-order solution) are recorded beside the optimizer's, which keeps the full-order ones. MDEIM's
    Jacobian is close to the true one here, so its derivatives are close to the ROM's."""
    import csdl_alpha as csdl
    from dragonfly_sim.utils.dv_sensitivity import attach_rom_adjoint_derivative_comparison
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    rom = ReducedOrderModel(rb_size=4, eta_threshold=1e-15)
    wt = make_windtunnel("euler", rom=rom, suffix="hr_totals",
                         hyper_reduction=HyperReductionComparison(deim_n_modes=8, mdeim_n_modes=4))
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
    for a in ALPHAS[:5]:
        sim[alpha] = np.array([np.radians(a)])
        d = sim.compute_optimization_derivatives()
        returned.append(np.array([np.ravel(d['df'])[0], np.ravel(d['dc'])[0]]))
    if MPI.COMM_WORLD.rank == 0:
        ds = wt.data_store
        rom_records = ds.rom_adjoint_total_derivatives
        assert len(rom_records) >= 2
        for m in ("deim", "mdeim"):
            records = getattr(ds, m + "_adjoint_total_derivatives")
            # the designs whose comparison had operators: all ROM designs but the first (no Jacobian snapshots yet)
            by_eval = {rr[0]: rr for rr in rom_records}
            assert len(records) >= 1 and all(r[0] in by_eval for r in records), m
            for r in records:
                rr = by_eval[r[0]]
                J_fom = np.array([np.ravel(r[1])[0], np.ravel(r[2])[0]])
                J = np.array([np.ravel(r[3])[0], np.ravel(r[4])[0]])
                J_rom = np.array([np.ravel(rr[3])[0], np.ravel(rr[4])[0]])
                assert np.array_equal(J_fom, np.array([np.ravel(rr[1])[0], np.ravel(rr[2])[0]]))
                assert np.all(np.isfinite(J)) and np.any(J != J_fom)
                PETSc.Sys.Print("HR-ADJOINT-TOTALS {} eval {}: rel to FOM {}, rel to ROM {}".format(
                    m, r[0], np.abs(J - J_fom) / np.abs(J_fom), np.abs(J - J_rom) / np.abs(J_rom)))
                if m == "mdeim":
                    assert np.allclose(J, J_rom, rtol=1e-2), (J, J_rom)
        # the optimizer got the full-order derivatives
        fom = [np.array([np.ravel(r[1])[0], np.ravel(r[2])[0]]) for r in rom_records]
        assert all(any(np.array_equal(f, g) for g in returned) for f in fom)


@pytest.mark.parametrize("kind", ["euler", "rans"])
@pytest.mark.verification
def test_mdeim_driven_frozen_rom_has_the_frozen_roms_solution(in_tmp_dir, kind):
    """drive='mdeim': the frozen ROM's Newton loop takes its Jacobian from an MDEIM built at the freeze
    (recorded in mdeim_operator_info) and converges to the solution of the frozen ROM with the exact
    Jacobian, frozen at the same center; there is no comparison. Needs test_space='frozen'."""
    comm = MPI.COMM_WORLD

    def frozen_run(hyper_reduction):
        rom = ReducedOrderModel(rb_size=3, eta_threshold=0.0, min_snapshots=1, test_space='frozen')
        wt = _windtunnel(kind, rom=rom, hyper_reduction=hyper_reduction)
        _run_sequence(wt, ALPHAS[:3])
        center = np.array(wt.previous_solution, copy=True)
        rom.eta_threshold = np.inf
        out = []
        # frozen at the center by its first solve
        rom.request_freeze()
        for a in (ALPHAS[2], ALPHAS[4]):
            wt.previous_solution = center
            wt._fom_design = None
            u, _, _ = wt.solve_forward(np.radians(a))
            wt.eval_idx += 1
            assert wt.last_solve_rom_accepted and wt.last_rom_result.converged
            out.append(global_array(comm, u))
        return wt, out

    _, reference = frozen_run(None)
    hr = HyperReductionComparison(methods=('mdeim',), drive='mdeim', mdeim_n_modes=4)
    wt, driven = frozen_run(hr)
    assert wt.reduced_order_model.jacobian_hyper_reduction is hr
    for u0, u1 in zip(reference, driven):
        assert np.linalg.norm(u1 - u0) <= 1e-8 * np.linalg.norm(u0)
    if comm.rank == 0:
        ds = wt.data_store
        assert not ds.mdeim_relative_residuals          # no comparison solves
        driving = [info for _, info in ds.mdeim_operator_info if info["driving"]]
        assert driving
        for info in driving:
            assert info["sampled_cells"] <= info["assembled_cells"] < info["total_cells"]
            assert info["offline_walltime"] > 0.0
    for kw in (dict(test_space='galerkin'), dict(freeze_basis=True), dict(adjoint_snapshots='separate')):
        with pytest.raises(ValueError, match="test_space='frozen'"):
            HyperReductionComparison(methods=('mdeim',), drive='mdeim').set_up(
                wt.sim_model, ReducedOrderModel(rb_size=3, basis_mode='local_weighted', **kw))


@pytest.mark.parametrize("kind", ["euler", "muscl", "rans"])
@pytest.mark.verification
def test_ecsw_driven_frozen_rom(in_tmp_dir, kind):
    """drive='ecsw': the frozen ROM's equations sampled on cells whose weights are fitted at the freeze (recorded in
    ecsw_operator_info). Close to the frozen ROM's solution, the solution at the center itself, and the adjoint is the
    derivative of the sampled solve. A misfit no weights reach leaves the ROM on all cells."""
    comm = MPI.COMM_WORLD
    designs = (ALPHAS[2], ALPHAS[4])

    def run(hyper_reduction):
        rom = ReducedOrderModel(rb_size=3, eta_threshold=0.0, min_snapshots=1, test_space='frozen')
        wt = _windtunnel(kind, rom=rom, hyper_reduction=hyper_reduction)
        _run_sequence(wt, ALPHAS[:3])
        center = np.array(wt.previous_solution, copy=True)
        rom.eta_threshold = np.inf
        out = []
        rom.request_freeze()
        for a in designs:
            wt.previous_solution = center
            wt._fom_design = None
            u, _, _ = wt.solve_forward(np.radians(a))
            wt.eval_idx += 1
            assert wt.last_solve_rom_accepted and wt.last_rom_result.converged
            out.append(global_array(comm, u))
        return wt, global_array(comm, center), out

    _, center, reference = run(None)
    hr = HyperReductionComparison(methods=('ecsw',), drive='ecsw', ecsw_tol=1e-3)
    wt, _, sampled = run(hr)
    rom, m = wt.reduced_order_model, wt.sim_model
    assert rom.jacobian_hyper_reduction is hr and not hr.models
    assert np.linalg.norm(sampled[0] - center) <= 1e-7 * np.linalg.norm(center)
    # the error of the sampling, against the change of the state it approximates
    assert np.linalg.norm(sampled[1] - reference[1]) <= 0.05 * np.linalg.norm(reference[1] - center)
    if comm.rank == 0:
        (_, info), = [i for i in wt.data_store.ecsw_operator_info if i[0] == 3]
        assert info["driving"] and info["misfit"] <= 1e-3
        assert info["sampled_cells"] <= info["assembled_cells"] <= info["total_cells"]
        assert not wt.data_store.mdeim_snapshots

    # the adjoint at the last design, against central differences of the solve
    a, h, S0 = np.radians(designs[-1]), 1e-5, rom._frozen['S']
    g = np.random.default_rng(comm.rank + 1).standard_normal(m.u_vec.x.petsc_vec.getLocalSize())
    u0 = np.array(rom.adjoint.solution)

    def solve_at(alpha_):
        m.set_angle_of_attack(alpha_)
        m.set_u_vec(u0)
        S = S0.copy()
        result = rom.run_passes(m, hr.frozen_solver(rom, rom._frozen, S, comm), 0.0)
        S.destroy()
        return result.solution
    psi = rom.adjoint.solve(m, g)
    dr_dalpha = m.assemble_dRdalpha_vec(u0).getArray()[:g.size]
    adjoint = -comm.allreduce(float(psi @ dr_dalpha), op=MPI.SUM)
    fd = comm.allreduce(float(g @ (solve_at(a + h) - solve_at(a - h))) / (2 * h), op=MPI.SUM)
    m.set_angle_of_attack(a)
    assert adjoint == pytest.approx(fd, rel=1e-5)

    # no weights fit better than round-off: the ROM on all cells
    wt, _, exact = run(HyperReductionComparison(methods=('ecsw',), drive='ecsw', ecsw_tol=0.0))
    assert np.linalg.norm(exact[1] - reference[1]) <= 1e-12 * np.linalg.norm(reference[1])
    with pytest.raises(ValueError, match="test_space='frozen'"):
        HyperReductionComparison(methods=('ecsw',), drive='ecsw').set_up(m, ReducedOrderModel(rb_size=3))


@pytest.mark.parametrize("kind", ["euler", "rans"])
@pytest.mark.verification
def test_mdeim_driven_lspg_rom(in_tmp_dir, kind):
    """drive='mdeim' with the plain LSPG ROM, whose basis is rebuilt at every design: the MDEIM is rebuilt after
    every full-order solve and serves the designs in between on their own bases. The solutions are close to those
    with the exact Jacobian, and the adjoint is the derivative of the solve."""
    comm = MPI.COMM_WORLD
    solutions, designs = {}, (ALPHAS[2], ALPHAS[4], ALPHAS[1])

    def run(hyper_reduction):
        rom = ReducedOrderModel(rb_size=3, basis_mode='local_weighted', eta_threshold=0.0, min_snapshots=1)
        wt = _windtunnel(kind, rom=rom, hyper_reduction=hyper_reduction)
        _run_sequence(wt, ALPHAS[:3])
        center = np.array(wt.previous_solution, copy=True)
        rom.eta_threshold = np.inf
        out = []
        for a in designs:
            wt.previous_solution = center
            wt._fom_design = None
            u, _, _ = wt.solve_forward(np.radians(a))
            wt.eval_idx += 1
            assert wt.last_solve_rom_accepted and wt.last_rom_result.converged
            out.append(global_array(comm, u))
        return wt, rom, out

    _, _, reference = run(None)
    hr = HyperReductionComparison(methods=('mdeim',), drive='mdeim', mdeim_n_modes=4)
    wt, rom, driven = run(hr)
    for u0, u1 in zip(reference, driven):
        assert np.linalg.norm(u1 - u0) <= 1e-6 * np.linalg.norm(u0)
    # built at the first ROM solve after each full-order solve: twice in the sequence, then once for three designs
    info = comm.bcast([i["driving"] for _, i in wt.data_store.mdeim_operator_info] if comm.rank == 0 else None)
    assert info == [True] * 3

    # the adjoint at the last design, against central differences of the solve on its basis
    m = wt.sim_model
    a, h, V = np.radians(designs[-1]), 1e-5, rom.basis
    g = np.random.default_rng(comm.rank + 1).standard_normal(m.u_vec.x.petsc_vec.getLocalSize())
    u0 = np.array(rom.adjoint.solution)

    def solve_at(alpha_):
        m.set_angle_of_attack(alpha_)
        m.set_u_vec(u0)
        S = rom.residual_weight(m)
        solver = hr.lspg_solver(m, rom, V, S, comm)
        result = rom.run_passes(m, solver, 0.0)
        S.destroy()
        assert result.converged
        return result.solution
    psi = rom.adjoint.solve(m, g)
    dr_dalpha = m.assemble_dRdalpha_vec(u0).getArray()[:g.size]
    adjoint = -comm.allreduce(float(psi @ dr_dalpha), op=MPI.SUM)
    fd = comm.allreduce(float(g @ (solve_at(a + h) - solve_at(a - h))) / (2 * h), op=MPI.SUM)
    m.set_angle_of_attack(a)
    assert rom.adjoint.accepted and abs(fd - adjoint) < 1e-4 * abs(fd), (fd, adjoint)


@pytest.mark.unit_test
@pytest.mark.parametrize("max_rank", [None, 4])
def test_snapshot_batch_is_one_at_a_time(max_rank):
    """DEIM/MDEIM add_snapshot_batch (the solve's harvest in one append, HyperReductionComparison.flush) keeps
    what add_snapshot one at a time keeps: zero and non-finite snapshots dropped, the same singular values
    (with max_rank: the leading ones of all snapshots, truncated once)."""
    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(5)
    n, b = 53, 6
    X = rng.standard_normal((n, b))
    X[:, 2] = 0.0
    X[:, 4] = np.nan
    keys = [np.array([0.1, float(j)]) for j in range(b)]
    vec = PETSc.Vec().createMPI((PETSc.DECIDE, n), comm=comm)
    rs, re = vec.getOwnershipRange()
    seq, bat = (DEIM(comm, n_modes=3, max_rank=max_rank) for _ in range(2))
    try:
        n_seq = 0
        for j in range(b):
            vec.setArray(X[rs:re, j])
            n_seq += bool(seq.add_snapshot(vec, keys[j]))
        n_bat = bat.add_snapshot_batch(np.asfortranarray(X[rs:re]), keys, vec)
        assert n_bat == 4
        assert bat.n_snapshots == 4
        s_bat = bat.snapshot_matrix.Sigma.getArray().copy()
        ref = np.linalg.svd(X[:, [0, 1, 3, 5]], compute_uv=False)
        assert np.abs(s_bat - ref[:s_bat.size]).max() < 1e-10 * ref[0]
        if max_rank is None:
            assert n_seq == n_bat
            assert np.abs(seq.snapshot_matrix.Sigma.getArray() - s_bat).max() < 1e-10 * ref[0]
    finally:
        seq.pod.destroy()
        bat.pod.destroy()
        vec.destroy()
