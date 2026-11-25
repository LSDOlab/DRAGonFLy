"""
Newton problems whose residual reads a gradient field that is eliminated
from the unknowns.

At p = 0 the RANS model reconstructs a DG0 gradient G of the state by
Green-Gauss (core/reconstruction.py),

    M_G G = b(U),    b(U; tau) = sum over facets of int u_f (x) n : tau ds,

with M_G the diagonal (cell-volume) DG0 mass matrix. G is linear in the
facet states, so it is eliminated exactly instead of being carried as an
unknown:

    R(U) = R_U(U, G(U)),    dR/dU = A_UU + A_UG M_G^-1 B_GU,

with A_UU = dR_U/dU at fixed G, A_UG = dR_U/dG and B_GU = db/dU. The product
widens the Jacobian's stencil to the neighbours' neighbours, which is the
stencil of the reconstructed scheme. Everything downstream (SNES, the
positivity limiter, the time integrator) still sees a single-field problem
in U.

jacobian_mode selects what Newton's linear solve uses (configure_snes wires
it into an existing SNES):

  exact       operator = preconditioning matrix = A_UU + A_UG M^-1 B_GU
  compact_pc  operator exact, preconditioning matrix A_UU: the compact,
              nearest-neighbour part (gradients frozen), as finite-volume
              codes precondition with their first-order Jacobian. The
              default: on the coarse SA NACA0012 C-grid it takes the same
              PTC path as MUMPS, 5x faster, and scales to the 181k-cell STW
              wing where every exact factorization runs out of memory.
  compact     operator = preconditioning matrix = A_UU: approximate Newton
              (defect correction); converges linearly
  matfree_pc  as compact_pc, but the exact operator is never assembled:
              FGMRES applies it as A_UU x + A_UG (dG/dU x) (CondensedOperator),
              with dG/dU from the reconstruction (for Green-Gauss the
              structured W (x) I operator). Neither M^-1 B_GU, the product C
              nor A is stored: on 3D tetrahedral RANS meshes ~19 kB per cell
              less than compact_pc, the same Newton steps up to Krylov
              round-off. problem.J() is not available in this mode.
"""
import ufl
from petsc4py import PETSc
from dolfinx.fem.forms import form as _create_form
from dolfinx.fem.petsc import assemble_matrix, create_matrix

from dragonfly_sim.utils.Nonlinear_utils import NonlinearProblem_mod
from dragonfly_sim.utils.solver_profiling import PROFILER as _PROF


class CondensedJacobian:
    """
    A = A_UU + A_UG M^-1 B_GU for a residual form F(U, G), with `b_G` the UFL
    Green-Gauss right-hand side (test function on G's space) and `inv_mass`
    M_G^-1 as a Vec in G's layout. The matrices are plain aij: MatMatMult
    does not take baij here. The product's sparsity is fixed by the
    operands', so one symbolic product sizes A for good.
    """

    def __init__(self, F, u, G, b_G, inv_mass, jit_options={}, A_UU=None, a_UU=None):
        self._inv_mass = inv_mass
        self._a = a_UU if a_UU is not None else _create_form(ufl.derivative(F, u), jit_options=jit_options)
        self._a_UG = _create_form(ufl.derivative(F, G, ufl.TrialFunction(G.function_space)),
                                  jit_options=jit_options)
        self._a_GU = _create_form(ufl.derivative(b_G, u, ufl.TrialFunction(u.function_space)),
                                  jit_options=jit_options)
        self.A_UU = A_UU if A_UU is not None else create_matrix(self._a)
        self.A_UG = create_matrix(self._a_UG)
        self.B_GU = create_matrix(self._a_GU)
        self._assemble_blocks()
        self._C = self.A_UG.matMult(self.B_GU)
        A = self.A_UU.duplicate(copy=True)
        A.axpy(1.0, self._C, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        A.zeroEntries()
        self.A = A

    def _assemble_blocks(self):
        for M, a in ((self.A_UU, self._a), (self.A_UG, self._a_UG), (self.B_GU, self._a_GU)):
            M.zeroEntries()
            assemble_matrix(M, a)
            M.assemble()
        self.B_GU.diagonalScale(L=self._inv_mass)

    def assemble(self):
        """Assemble A_UU, A_UG, M^-1 B_GU and A at the current state; G must
        be up to date."""
        self._assemble_blocks()
        self.A_UG.matMult(self.B_GU, result=self._C)
        self.A.zeroEntries()
        self.A.axpy(1.0, self.A_UU, structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
        self.A.axpy(1.0, self._C, structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
        self.A.assemble()
        return self.A


class CondensedOperator:
    """
    Python-Mat context of the condensed Jacobian without forming it:

        A x = A_UU x + A_UG (B x),    B = M_G^-1 dG/dU-part (any Mat with mult)

    the forward twin of TransposedCondensedOperator. A_UU, A_UG and B belong
    to the caller (CondensedGradientProblem), which reassembles them in place
    or swaps B (set_B) at every Jacobian; only the work vectors are owned here.

    Diagonal scaling (ksp_diagonal_scale): the KSP scales its operator and
    its preconditioning matrix in place with the same vectors, D A D, and
    unscales both after the solve (ksp_diagonal_scale_fix). A_UU is that
    preconditioning matrix, so its part is scaled by the KSP itself;
    diagonalScale records L and R for the condensed part A_UG B only. Used
    with any other preconditioning matrix, A_UU would have to be scaled
    by the caller in the same way.
    """

    def __init__(self, A_UU, A_UG, B):
        self.A_UU, self.A_UG, self.B = A_UU, A_UG, B
        self._w = A_UG.createVecRight()
        self._xs = A_UU.createVecRight()
        self._L = self._R = None

    def set_B(self, B):
        """A new dG/dU after the matrices were reassembled (unscaled): the
        recorded scaling is dropped as well."""
        self.B = B
        self._L = self._R = None

    def diagonalScale(self, mat, L=None, R=None):
        for side, v in (("_L", L), ("_R", R)):
            if v is None:
                continue
            cur = getattr(self, side)
            if cur is None:
                setattr(self, side, v.copy())
            else:
                cur.pointwiseMult(cur, v)

    def mult(self, mat, x, y):
        # y = A_UU x + L (A_UG B (R x)), A_UU already carrying L and R
        xs = x
        if self._R is not None:
            self._xs.pointwiseMult(x, self._R)
            xs = self._xs
        self.B.mult(xs, self._w)
        self.A_UG.mult(self._w, y)
        if self._L is not None:
            y.pointwiseMult(y, self._L)
        self.A_UU.multAdd(x, y, y)

    def destroy(self, mat=None):
        # called by PETSc when the python Mat is destroyed
        for v in (self._w, self._xs, self._L, self._R):
            if v is not None:
                v.destroy()
        self._w = self._xs = self._L = self._R = None
        self.A_UU = self.A_UG = self.B = None

    def create_mat(self, comm):
        M = PETSc.Mat().createPython(self.A_UU.getSizes(), comm=comm)
        M.setPythonContext(self)
        M.setUp()
        return M


class TransposedCondensedOperator:
    """
    Python-Mat context of the transposed condensed Jacobian without forming it:

        A^T x = (A_UU + A_UG B)^T x = P x + B^T (A_UG^T x),    P = A_UU^T

    with B = M_G^-1 dG/dU (any Mat with mult / multTranspose, e.g. the
    structured GreenGaussStateOperator). Neither A nor the product A_UG B
    is ever assembled. It owns P (also the preconditioning matrix), A_UG and
    B (released through `release_B`, a callable) and frees them in destroy().
    """

    def __init__(self, P, A_UG, B, release_B):
        self.P, self.A_UG, self.B, self._release_B = P, A_UG, B, release_B
        self._w = A_UG.createVecRight()

    def mult(self, mat, x, y):
        self.A_UG.multTranspose(x, self._w)
        self.B.multTranspose(self._w, y)
        self.P.multAdd(x, y, y)

    def destroy(self, mat=None):
        # called by PETSc when the python Mat is destroyed
        if self.P is None:
            return
        self._release_B(self.B)
        for obj in (self._w, self.A_UG, self.P):
            obj.destroy()
        self.P = self.A_UG = self.B = None

    def create_mat(self, comm):
        M = PETSc.Mat().createPython(self.P.getSizes(), comm=comm)
        M.setPythonContext(self)
        M.setUp()
        return M


class CondensedGradientProblem(NonlinearProblem_mod):
    """
    NonlinearProblem_mod for R_U(U, G(U)).

    `G` is the gradient Function the residual reads, `b_G` the UFL form of
    the Green-Gauss right-hand side, `update_G()` recomputes G from the
    current u in place and `inv_mass` is M_G^-1 as a Vec in G's layout.
    """

    MODES = ("exact", "compact_pc", "compact", "matfree_pc")

    def __init__(self, F, J, u, G, b_G, update_G, inv_mass, jit_options={}, matrix_free=False,
                 state_operator=None):
        """matrix_free: build only A_UU and A_UG, for jacobian_mode
        "matfree_pc" (the assembled condensed Jacobian is then never
        allocated); state_operator() returns M_G^-1 dG/dU at the current
        state as a Mat with mult, destroyed with destroy() when replaced."""
        super().__init__(F, J, u, jit_options=jit_options, mat_type=None)
        self.G = G
        self.update_G = update_G
        self.update_G()
        self.matrix_free = bool(matrix_free)
        self._A_UU = self._A
        if self.matrix_free:
            if state_operator is None:
                raise ValueError("matrix_free needs state_operator (dG/dU)")
            self._condensed = None
            self._state_operator = state_operator
            self._a_UG = _create_form(ufl.derivative(F, G, ufl.TrialFunction(G.function_space)),
                                      jit_options=jit_options)
            self._A_UG = create_matrix(self._a_UG)
            self._B = None
            self._operator = None
            self.jacobian_mode = "matfree_pc"
            return
        self._condensed = CondensedJacobian(F, u, G, b_G, inv_mass, jit_options=jit_options,
                                            A_UU=self._A, a_UU=self._a)
        self._A = self._condensed.A
        self.jacobian_mode = "exact"

    def _refresh_matrix_free(self):
        """A_UU, A_UG and dG/dU at the current u (G updated first)."""
        self.update_G()
        for M, a in ((self._A_UU, self._a), (self._A_UG, self._a_UG)):
            M.zeroEntries()
            assemble_matrix(M, a)
            M.assemble()
        B, self._B = self._B, self._state_operator()
        if self._operator is not None:
            self._operator.getPythonContext().set_B(self._B)
        if B is not None:
            B.destroy()

    def release_operator(self):
        """Free what the matrix-free mode owns besides A_UU (problem._A)."""
        if not self.matrix_free:
            return
        for name in ("_operator", "_B", "_A_UG"):
            obj = getattr(self, name, None)
            if obj is not None:
                obj.destroy()
            setattr(self, name, None)

    def configure_snes(self, snes, mode):
        """Re-wire `snes`'s Jacobian for jacobian_mode `mode` (see the module
        docstring). Call after the solver is built."""
        if mode not in self.MODES:
            raise ValueError("jacobian_mode must be one of {}".format(self.MODES))
        if (mode == "matfree_pc") != self.matrix_free:
            raise ValueError("jacobian_mode '{}' needs a problem built with matrix_free={}".format(
                mode, mode == "matfree_pc"))
        self.jacobian_mode = mode
        if mode == "exact":
            return

        def sync(x):
            x.copy(self.u.x.petsc_vec)
            self.u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT,
                                           mode=PETSc.ScatterMode.FORWARD)

        if mode == "matfree_pc":
            self._refresh_matrix_free()
            ctx = CondensedOperator(self._A_UU, self._A_UG, self._B)
            self._operator = ctx.create_mat(self._A_UU.getComm())

            def jac(snes_, x, A, P):
                if self.jacobian_observer is not None:
                    raise RuntimeError("jacobian_mode 'matfree_pc' assembles no Newton Jacobian for "
                                       "the jacobian_observer to supply; use compact_pc")
                sync(x)
                with _PROF.phase("assemble:jacobian"):
                    self._refresh_matrix_free()
                A.assemble()
            snes.setJacobian(jac, self._operator, self._A_UU)
            return

        if mode == "compact_pc":
            def jac(snes_, x, A, P):
                sync(x)
                self.J(x, self._A)            # assembles A_UU on the way
            snes.setJacobian(jac, self._A, self._A_UU)
            return

        def compact(snes_, x, A, P):
            sync(x)
            with _PROF.phase("assemble:jacobian"):
                self.update_G()
                self._A_UU.zeroEntries()
                assemble_matrix(self._A_UU, self._a)
                self._A_UU.assemble()
        snes.setJacobian(compact, self._A_UU, self._A_UU)

    def F(self, x, b):
        self.update_G()
        super().F(x, b)

    def J(self, x, A):
        if self.matrix_free:
            raise RuntimeError("the assembled condensed Jacobian is not available with jacobian_mode "
                               "'matfree_pc' (it is never formed); use another mode")
        # the observer is NonlinearProblem_mod's (see there)
        if self.jacobian_observer is None or not self.jacobian_observer(x):
            with _PROF.phase("assemble:jacobian"):
                self.update_G()
                self._condensed.assemble()
        if A.handle != self._A.handle:
            A.assemble()
            self._A.copy(A)
