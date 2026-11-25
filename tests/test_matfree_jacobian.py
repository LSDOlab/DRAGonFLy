"""
jacobian_mode "matfree_pc" (utils/gradient_condensation.py): the exact
condensed Jacobian applied matrix-free, A x = A_UU x + A_UG (dG/dU x), with
the compact A_UU as preconditioning matrix.

  - CondensedOperator with the reconstruction's dG/dU (the structured
    Green-Gauss operator, or the assembled matrix of another gradient)
    applies the same operator as the assembled CondensedJacobian;
  - a PTC solve in matfree_pc takes the same path as in compact_pc (same
    operator and preconditioner: Krylov round-off apart), also when the
    solver is released and rebuilt between solves;
  - the matrix-free problem never allocates the condensed matrices and
    refuses problem.J().

    pytest tests/test_matfree_jacobian.py
    mpirun -n 2 python -m pytest tests/test_matfree_jacobian.py
"""
import inspect

import numpy as np
import pytest
import dolfinx
from mpi4py import MPI

from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.utils.gradient_condensation import CondensedOperator

from cases import FREESTREAM
from test_boundary_tags import tagged_square, BOTTOM
from test_windtunnel_forward import in_tmp_dir  # noqa: F401  (fixture)

pytestmark = [pytest.mark.unit_test]


def windtunnel(msh, mode, steps=3, **model_kwargs):
    kw = dict({'Re': 1e3, 'jacobian_mode': mode, 'limiter': 'vanalbada'}, **model_kwargs)
    wt = DG_windtunnel_model(msh, FREESTREAM, poly_order=0, filename_suffix="test_matfree",
                             wall_tags=BOTTOM if msh.facet_tags is not None else None,
                             mesh_inner_bdry_function=None if msh.facet_tags is not None
                             else (lambda x: x[2] < 1e-8),
                             model_class=CompressibleRANSModel, model_kwargs=kw)
    wt.max_newton_iterations = steps
    wt.set_up_sim()
    return wt


def tet_cube(n=3):
    msh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, dolfinx.mesh.CellType.tetrahedron)
    x = msh.geometry.x
    inner = np.all((x > 1e-12) & (x < 1 - 1e-12), axis=1)
    x[inner, 0] += 0.02 * np.sin(7.1 * x[inner, 1]) * np.sin(5.3 * x[inner, 2])
    msh.facet_tags = None
    msh.facet_tag_names = {}
    return msh


def apply_both(wt):
    """(A x from the assembled CondensedJacobian of the steady residual, the same from
    CondensedOperator), at the current state, for a random x."""
    flow = wt.sim_model.flow
    rec = wt.sim_model.reconstruction
    flow.update_derived_fields()
    ref = rec.condensed_jacobian(flow.F)
    A_ref = ref.assemble()
    a_UU, a_UG = rec.compact_forms(flow.F)
    A_UU = dolfinx.fem.petsc.create_matrix(a_UU)
    A_UG = dolfinx.fem.petsc.create_matrix(a_UG)
    for M, a in ((A_UU, a_UU), (A_UG, a_UG)):
        M.zeroEntries()
        dolfinx.fem.petsc.assemble_matrix(M, a)
        M.assemble()
    B = rec.forward_state_operator()
    ctx = CondensedOperator(A_UU, A_UG, B)
    A_mf = ctx.create_mat(A_UU.getComm())
    x = A_ref.createVecRight()
    rng = np.random.default_rng(3 + MPI.COMM_WORLD.rank)
    x.setArray(rng.standard_normal(x.getLocalSize()))
    y_ref, y_mf = A_ref.createVecLeft(), A_ref.createVecLeft()
    A_ref.mult(x, y_ref)
    A_mf.mult(x, y_mf)
    out = (y_ref.norm(), (y_ref - y_mf).norm())
    for obj in (A_mf, B, A_UU, A_UG, x, y_ref, y_mf):
        obj.destroy()
    for name in ("A_UU", "A_UG", "B_GU", "_C", "A"):
        getattr(ref, name).destroy()
    return out


HAS_GRADIENT_OPTION = "gradient" in inspect.signature(CompressibleRANSModel.__init__).parameters


@pytest.mark.parametrize("gradient", ["green_gauss", "hybrid"])
@pytest.mark.parametrize("mesh", ["square", "tet_cube"])
def test_matrix_free_operator_equals_assembled(in_tmp_dir, mesh, gradient):  # noqa: F811
    """Green-Gauss: the structured dG/dU; hybrid (least squares, where the model offers it):
    the assembled dG/dU."""
    if gradient != "green_gauss" and not HAS_GRADIENT_OPTION:
        pytest.skip("this CompressibleRANSModel has no gradient option")
    msh = tagged_square(6) if mesh == "square" else tet_cube()
    kw = {} if gradient == "green_gauss" else {"gradient": gradient}
    wt = windtunnel(msh, "compact_pc", steps=2, **kw)
    wt.solve_forward()                     # a non-trivial state (two PTC steps)
    norm, diff = apply_both(wt)
    assert norm > 1e-6
    assert diff <= 1e-12 * norm, (diff, norm)


def test_matfree_solve_matches_compact_pc(in_tmp_dir):  # noqa: F811
    results = {}
    for mode in ("compact_pc", "matfree_pc"):
        wt = windtunnel(tagged_square(8), mode, steps=25)
        wt.release_solver_memory = True
        u1, _, f1 = wt.solve_forward()
        # released and rebuilt: a second solve, warm-started, still works
        u2, _, f2 = wt.solve_forward()
        results[mode] = (u1, f1, u2, f2)
    a, b = results["compact_pc"], results["matfree_pc"]
    for i in (0, 2):
        scale = np.linalg.norm(a[i])
        assert np.linalg.norm(a[i] - b[i]) <= 1e-7 * scale
    for key in ("L", "D", "D_friction"):
        assert b[1][key] == pytest.approx(a[1][key], rel=1e-6, abs=1e-12)
        assert b[3][key] == pytest.approx(a[3][key], rel=1e-6, abs=1e-12)


def test_matfree_problem_allocates_no_condensed_matrices(in_tmp_dir):  # noqa: F811
    wt = windtunnel(tagged_square(6), "matfree_pc", steps=1)
    wt.solve_forward()
    problem = wt.sim_model.flow.problem
    assert problem.matrix_free and problem._condensed is None
    assert problem._operator.getType() == "python"
    assert problem._A is problem._A_UU
    with pytest.raises(RuntimeError, match="matfree_pc"):
        problem.J(problem.u.x.petsc_vec, problem._A)
