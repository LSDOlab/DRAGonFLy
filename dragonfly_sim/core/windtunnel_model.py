import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import dolfinx

import contextlib
import datetime
import resource
import os
import gc

import csdl_alpha as csdl

from time import perf_counter

from dragonfly_sim.core.mesh_manager import Mesh
from dragonfly_sim.core.Euler_model import CompressibleEulerModel
from dragonfly_sim.core.meshwarping import IDWarp_jax
from dragonfly_sim.utils.data_handler import DataStore

from dragonfly_sim.utils.petsc_utils import set_petsc_vec_array
from dragonfly_sim.utils.derived_fields import destroy_chained_operator
from dragonfly_sim.utils.solver_utils import ksp_converged_reason_name, hpddm_available
from dragonfly_sim.core.postprocessor import DG_postprocessor
from dragonfly_sim.core.reduced_order_model import subspace_distance, orthonormal_columns
from dragonfly_sim.utils.pod_utils import tsqr
import scipy.linalg as sp_la
from dragonfly_sim.utils.solver_profiling import PROFILER as _PROF


def _process_memory_gib():
    """(resident size, peak resident size) of this process in GiB, from
    /proc/self/status (Linux); (nan, nan) where it is unavailable."""
    rss = hwm = float("nan")
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1048576.0
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return rss, hwm


def _mumps_infog(F, i):
    """INFOG(i) of a MUMPS factor; MUMPS reports counts above 2^31 as
    -(count / 1e6)."""
    v = F.getMumpsInfog(i)
    return float(-v * 1e6) if v < 0 else float(v)


def mumps_factor_statistics(pc, comm):
    """Memory statistics of the MUMPS factors of a preconditioner -- a MUMPS
    LU (one factor distributed over comm) or ASM with MUMPS subdomain LUs (one
    factor per subdomain and rank) -- or None for any other preconditioner:

      entries_estimated  factor entries estimated by the analysis (INFOG(20))
      entries_full_rank  factor entries after the factorization, counted
                         full-rank (INFOG(29))
      entries_blr        factor entries with the block-low-rank compression
                         (INFOG(35); equal to INFOG(29) without BLR)
      mb_max_process     MUMPS memory effectively used in the factorization
                         by the busiest process [MB] (INFOG(21))
      mb_total           that memory summed over all processes [MB] (INFOG(22))

    Summed over the subdomains of ASM. Collective on comm."""
    pc_type = pc.getType()
    if pc_type == PETSc.PC.Type.ASM:
        factors = [k.getPC().getFactorMatrix() for k in pc.getASMSubKSP()
                   if k.getPC().getType() in (PETSc.PC.Type.LU, PETSc.PC.Type.CHOLESKY)]
    elif pc_type in (PETSc.PC.Type.LU, PETSc.PC.Type.CHOLESKY):
        factors = [pc.getFactorMatrix()]
    else:
        factors = []
    is_mumps = bool(factors) and all(F.getType() == "mumps" for F in factors)
    if not comm.allreduce(is_mumps, op=MPI.LAND):
        return None
    local = np.array([sum(_mumps_infog(F, i) for F in factors) for i in (20, 29, 35, 22)])
    if pc_type == PETSc.PC.Type.ASM:
        # rank-local factors: sum over ranks; a rank's subdomains share its process
        total = comm.allreduce(local, op=MPI.SUM)
        mb_max = comm.allreduce(local[3], op=MPI.MAX)
    else:
        # one distributed factor: INFOG is global, the same on every rank
        total, mb_max = local, _mumps_infog(factors[0], 21)
    return dict(entries_estimated=total[0], entries_full_rank=total[1], entries_blr=total[2],
                mb_max_process=float(mb_max), mb_total=total[3])


# TODO: Look into using entropy variables instead of conservative variables;
#       these would potentially allow us to do simulations from low Mach all
#       the way to supersonic
class DG_windtunnel_model(csdl.experimental.CustomImplicitOperation):
    # The solve/adjoint callbacks contain MPI collectives (PETSc, mpi4py) and deform
    # the shared mesh, so they must never overlap -- also on a single process.
    ordered_callbacks = True

    def __init__(self, mesh, boundary_dict, shape_parameterization=None, moments=None,
                 mesh_inner_bdry_function=None, wall_tags=None, symmetry_tags=None,
                 poly_order=1, gamma=1.4,
                 filename_suffix="test",
                 asm_overlap=None, ilu_levels=None,
                 model_class=CompressibleEulerModel, model_kwargs=None,
                 reduced_order_model=None, compute_all_adjoint_errors=False, profile_phases=False,
                 hyper_reduction=None, mesh_warp_rom=False, mesh_warp_rom_options=None,
                 mesh_warp_err_tol=1e-5, mesh_warp_weight_cache=False, mesh_warp_options=None,
                 derivative_mode='reverse',
                 fom_restart='warm', fom_restart_cfl0=10.0, fom_restart_max_steps=None):
        """
        boundary_dict: the free-stream state {'rho', 'p', 'M', 'alpha'} (density,
        pressure, Mach number, angle of attack in rad). The whole outer boundary
        is a characteristic far field built from it, so the angle of attack can
        change by any amount during an optimization; there is no inflow/outflow
        division to choose or to keep valid.

        The shape of the object being optimized (the wall) is defined in one of
        three ways, in this order of precedence:
        1. `mesh_inner_bdry_function`, a function of the boundary facet midpoints
           (shape (dim, n)) returning a boolean wall mask. It can encode
           exclusions the FFD block cannot. If the mesh also carries boundary
           facet tags (utils/mesh_io_utils.py:load_dolfinx_mesh stores them on
           the mesh), a warning lists them: they could be used instead.
        2. `wall_tags`: the mesh's boundary facet tags (values or names, one or
           several) that are the wall, and `symmetry_tags` those that are
           symmetry planes (slip walls). Every other boundary is far field.
           In 3D without tags, the symmetry plane is y = 0.
        3. The shape parameterization's FFD block corners
           (shape_parameterization.inner_boundary_function()), which bound the
           box the inner boundary facets are contained in.
        At least one is required.

        shape_parameterization: the wall-shape parameterization, e.g. a
        shape_design.FFDShapeParameterization -- the FFD block and the layers
        that define the shape design variables and their bounds. The model does
        not need to know what those variables are: set_up_sim builds the IDWarp
        mesh warper (self.mesh_warper) and hands the wall to
        shape_parameterization.setup(); deform_mesh() turns its wall
        displacement into mesh node motions; evaluate() takes those and the
        flat shape parameter vector: shape optimization. Without it (None) no
        warper is built, the mesh stays fixed, and evaluate() takes alpha only:
        a forward flow analysis, with derivatives with respect to alpha.
        solve_forward() runs one flow solve without a CSDL graph at all.

        moments: the moments of the wall force to compute, print and differentiate,
        a sequence of (name, point, direction[, ref_length]) tuples (see
        DG_postprocessor); default none. E.g. the pitching moment about the quarter
        chord of a wing, ("pitch", (0.25, 0., 0.), "pitch"), and its root
        bending moment, ("root_bending", (0.25, 0., 0.), (1., 0., 0.)).

        model_class / model_kwargs select the flow model: CompressibleEulerModel
        (the default) or e.g. core.RANS_model.CompressibleRANSModel with
        model_kwargs={'Re': 6e6}. The body's wall is the model's
        define_wall_bc (slip for Euler, adiabatic no-slip for RANS).

        reduced_order_model: a core.reduced_order_model.ReducedOrderModel to
        try before every flow solve (see _solve), or None for full-order
        solves only. Where its solution is accepted, the derivatives use the
        adjoint of its projected equations (see apply_inverse_jacobian).

        compute_all_adjoint_errors: diagnostic, default False. When a derivative
        uses the ROM adjoint, also solve the full-order adjoint at the same state
        and right-hand side and record the ROM adjoint's error against it in
        data_store.adjoint_errors. The adjoint handed to the optimizer is the
        ROM's either way; the extra full-order solve costs about as much as the
        adjoint the ROM saves, and is not part of data_store.adjoint_solves.

        profile_phases: time the phases of the flow solves, mesh motion, ROM and adjoint
        (see enable_profiling) and record them per evaluation in data_store.phase_times;
        default False.

        hyper_reduction: a core.hyper_reduction.HyperReductionComparison, or None. Needs
        reduced_order_model. DEIM and/or MDEIM, trained on the Jacobians of the FOM solves,
        then solve every design the ROM solves and the adjoint of every derivative, beside
        the ROM and FOM, and are recorded against them in data_store (the DEIM_* / MDEIM_*
        records); the optimizer's solutions and adjoints are unchanged. A diagnostic: it adds
        their solves and harvesting to every evaluation (and to its 'forward' phase record).
        With drive='mdeim' (test_space 'frozen' or 'lspg') there is no comparison: the MDEIM,
        trained the same way, gives the ROM's Newton loop its Jacobian, and what it built
        after each full-order solve is recorded in data_store.mdeim_operator_info. With
        drive='ecsw' (test_space 'frozen') the ROM's equations are sampled on a few cells,
        whose weights are fitted at every freeze (data_store.ecsw_operator_info).

        mesh_warp_rom: the on/off switch of the reduced-order mesh warp (default
        off; core/meshwarping_rom.py): IDWarp_jax projects each design's surface
        features onto a POD basis of earlier full warps instead of running the
        kd-tree warp, forward and reverse. Wall displacements stay exact; a design
        whose error indicator exceeds the tolerance is warped in full and added.
        The basis is seeded on the first warp from the shape parameterization
        (FFDShapeParameterization.warp_rom_seeds: designs at the bounds, and with
        nonlinear layers such as WingShape also the FFD control-point fields,
        which make the reduced warp's wall-displacement part exact).
        mesh_warp_rom_options: dict with the acceptance test of a reduced warp (a valid
        mesh that meets the boundary motion; IDWarp_jax): 'min_jacobian_ratio' (0.1)
        and 'min_scaled_jacobian_ratio' (0.5), the corner det J and scaled Jacobian
        over their baseline values, 'boundary_tol' (1e-14: the largest offset of a
        wall or anchor node from its prescribed motion), and the optional 'tol' (None: IDWarp_jax's
        rom_tol, a limit on the estimated deviation from the full warp), the seeding options 'seed_scale' (1.0: seeds at the
        design-variable bounds), 'seed_random' (10 Latin-hypercube designs on top of
        the +-bound ones) and 'seed_one_sided' (False), and WarpROM's options for
        the rotation part ('basis_mode' 'global' or 'local_weighted', 'rb_size',
        'weightfunction', 'n_nonzero_weights', 'cubic_cutoff', 'centering',
        'max_rank', 'qr_rank_tol').
        Which warp a query gets is set by mesh_warp_mode(reduced): an optimizer that
        knows whether it queries the full-order model or the ROM (utils/
        trust_region_optimization.py) warps full-order queries in full and ROM
        queries with the reduced warp.
        mesh_warp_err_tol: the kd-tree pruning tolerance of the IDW warp (default
        1e-5; IDWarp_jax err_tol), for the full warps and the reduced warp's
        snapshots alike.
        mesh_warp_weight_cache: keep the IDW interaction weights, which do not
        depend on the deformation, with the warper's route cache (idwarp_jax
        weight_cache='host'): every full warp, forward and reverse, then skips
        computing them, for one float per cached interaction (about twice the
        route cache's memory). Off by default.
        mesh_warp_options: further keyword arguments for IDWarp_jax (and the
        package's build_volume_pts_func), e.g. progress=True for its per-stage
        timings.

        derivative_mode: how the total derivatives the optimizer asks csdl for
        are computed.
          'reverse' (default)  the adjoint method: one adjoint solve per output
                               row (L, D, each moment, each constraint entry
                               that depends on the flow), whatever the number
                               of design variables.
          'forward'            the direct (forward-sensitivity) method: at each
                               design, the sensitivities S = du/dq of the state
                               to every design input q (the flat shape
                               parameters and alpha) are computed once, by
                               n_q iterative tangent solves on one Krylov
                               solver and preconditioner, and stored; every
                               output row's request is then answered from S
                               with dot products, without solving anything.
                               Cheaper when the flow-dependent outputs
                               outnumber the design inputs. See
                               _forward_sensitivities.
        Both give the same derivatives (to the linear solver tolerance), and
        csdl's own reverse mode drives both: 'forward' is invisible to it.
        With a reduced_order_model, forward mode replaces the full-order adjoints:
        a design whose accepted solution is the ROM's keeps the ROM's own adjoint
        (or, with its sensitivity_gradients, takes the nearest snapshot's sensitivities, those of its own
        reduced tangent equations, or the full-order adjoints at its solution).
        What needs the full-order adjoints themselves is not available in forward
        mode and raises NotImplementedError: the ROM's adjoint_snapshots and
        test_space='frozen' (its frozen duals; allowed with mode_derivatives, then
        without a dual), the hyper_reduction comparison (not
        drive='mdeim') and compute_all_adjoint_errors.

        fom_restart: what to do when a full-order solve that started from the
        previous solution (the warm start) does not converge; it is solved once
        more:
          'warm' (default): from the same warm start, with the PTC CFL starting
              at fom_restart_cfl0 (default 10) instead of the previous solve's
              final CFL, so that the first steps are damped pseudo-time steps
              rather than plain Newton steps (needs model.use_ptc; a Newton
              solve is not retried);
          'cold': from the free stream, the CFL starting at the flow model's
              cfl0;
          None: not retried.
        A design that fails the second time too is reported unconverged. Only
        converged solutions become the next solve's warm start
        (_keeps_warm_start).
        fom_restart_max_steps: the step budget of the second solve (None: the
        flow model's max_newton_iterations; a caller may have lowered it for the
        first solve, as TR-RB's trial_max_steps does).
        """
        super().__init__()

        if derivative_mode not in ('reverse', 'forward'):
            raise ValueError("derivative_mode must be 'reverse' or 'forward', got {!r}".format(
                derivative_mode))
        if derivative_mode == 'forward':
            rom = reduced_order_model
            needs_adjoints = [name for name, used in (
                ("the ROM's adjoint_snapshots", rom is not None and rom.adjoint_snapshots is not None),
                ("the ROM's test_space='frozen' without mode_derivatives",
                 rom is not None and rom.test_space == 'frozen' and not rom.mode_derivatives),
                ("the hyper_reduction comparison", hyper_reduction is not None and hyper_reduction.drive is None),
                ("compute_all_adjoint_errors", compute_all_adjoint_errors)) if used]
            if needs_adjoints:
                raise NotImplementedError(
                    "derivative_mode='forward' solves no full-order adjoint, which {} need(s): use "
                    "derivative_mode='reverse'".format(" and ".join(needs_adjoints)))
        elif reduced_order_model is not None and reduced_order_model.mode_derivatives:
            raise ValueError("the ROM's mode_derivatives are built from the forward sensitivities of the state: "
                             "use derivative_mode='forward'")
        self.derivative_mode = derivative_mode
        # whether a derivative evaluation at an accepted ROM solution also records the gradient of the ROM's squared
        # relative residual (_record_rom_residual_gradient), for TrustRegionReducedBasis estimate_mode='penalty'. In
        # reverse mode with a shape parameterization it must be set before deform_mesh()
        self.record_rom_residual_gradient = False
        self.last_rom_residual_gradient = None

        self.mesh_warp_rom = bool(mesh_warp_rom)
        self.mesh_warp_rom_options = dict(mesh_warp_rom_options or {})
        self.mesh_warp_err_tol = float(mesh_warp_err_tol)
        self.mesh_warp_weight_cache = bool(mesh_warp_weight_cache)
        self.mesh_warp_options = dict(mesh_warp_options or {})
        if fom_restart not in ('warm', 'cold', None):
            raise ValueError("fom_restart must be 'warm', 'cold' or None, not {!r}".format(fom_restart))
        self.fom_restart = fom_restart
        self.fom_restart_cfl0 = float(fom_restart_cfl0)
        self.fom_restart_max_steps = None if fom_restart_max_steps is None else int(fom_restart_max_steps)
        self.fom_restarts = 0               # how many full-order solves were solved a second time

        self.asm_overlap = asm_overlap
        self.ilu_levels = ilu_levels

        # --- Linear-solve convergence criteria ----------------------------
        # We use one set of convergence criteria for all linear solves.
        # This does not cover the Newton solver for the Euler model itself,
        # but all other things (adjoint, Helmholtz, elasticity-based 
        # mesh warping, etc.) when used.
        self.linear_solver_rtol = 1e-20
        self.linear_solver_atol = 1e-11
        self.linear_solver_max_it = 1000

        # If linear solves converge above this tolerance, we raise an error
        self.linear_residual_accept_limit = 1e-10

        # --- Nonlinear (Euler) convergence criteria -----------------------
        self.euler_residual_conv_limit = 1e-9
        # Total Newton-step budget for the FOM solve
        self.max_newton_iterations = 100
        # KDTree coincidence radius for the dof <-> mesh-node permutation.
        # These two orderings are 1:1 by construction and differ only in
        # index order, so this tolerance accounts for round-off errors
        self.mesh_node_match_tol = 1e-10

        if shape_parameterization is not None and not hasattr(shape_parameterization, 'setup'):
            raise TypeError("shape_parameterization must be a shape parameterization object "
                            "(e.g. shape_design.FFDShapeParameterization), got {!r}. The FFD "
                            "block arguments (ffd_shape, ffd_degree, ffd_block_corner_list, "
                            "cp_coord_opt_idxs) moved there.".format(shape_parameterization))
        if mesh_inner_bdry_function is None and wall_tags is None and shape_parameterization is not None:
            mesh_inner_bdry_function = shape_parameterization.inner_boundary_function()
        if mesh_inner_bdry_function is None and wall_tags is None:
            raise ValueError("Provide either mesh_inner_bdry_function, wall_tags (the mesh's own "
                             "boundary tags) or a shape parameterization with FFD block corners "
                             "to locate the inner boundary facets.")

        # Initial instantiation of mesh and simulation model
        self.mesh = Mesh(mesh, mesh_inner_bdry_function,
                         node_match_tol=self.mesh_node_match_tol,
                         wall_tags=wall_tags, symmetry_tags=symmetry_tags)
        if model_class is CompressibleEulerModel:
            _euler_kwargs = dict(poly_order=poly_order, gamma=gamma)
            self.sim_model = CompressibleEulerModel(self.mesh, **_euler_kwargs)
        else:
            self.sim_model = model_class(self.mesh, gamma=gamma, **(model_kwargs or {}))
        # TODO: Perhaps split up CompressibleEulerModel into an Euler model class and a solver class that facilitates solver interactions; 
        #       the solver has become so complicated recently that spinning it off into its own class would likely help with code readability

        if asm_overlap is not None:
            self.sim_model.asm_overlap = asm_overlap
        if ilu_levels is not None:
            self.sim_model.ilu_levels = ilu_levels

        # Set by solve_residual_equations, once, as the LAST write to this
        # name for the evaluation: whether the solve that produced the
        # accepted u_vec actually converged. 
        # Mainly used for testing purposes.
        self.sim_model.last_solve_converged = False

        # Mesh warping only with a shape parameterization (see __init__)
        self.shape_parameterization = shape_parameterization
        self.shape_parameterized = shape_parameterization is not None

        # The mesh warper, built in set_up_sim()
        self.mesh_warper = None

        # Define data storage object for external post-processing
        self.data_store = DataStore()

        self.previous_solution = None

        # POD reduced-order model (None: full-order solves only)
        self.reduced_order_model = reduced_order_model
        if hyper_reduction is not None and reduced_order_model is None:
            raise ValueError("hyper_reduction compares with a reduced-order model: pass reduced_order_model")
        self.hyper_reduction = hyper_reduction
        self.compute_all_adjoint_errors = compute_all_adjoint_errors
        if profile_phases:
            self.enable_profiling()
        # (eval_idx, number of adjoint solves so far at it): the output row of
        # the derivative evaluation that CSDL is on
        self._adjoint_row = (None, 0)
        self._current_adjoint_row = 0
        # (parameter vector, converged) of the last evaluation if the FOM
        # solved it, else None: a re-evaluation of that design skips the ROM
        # (see _solve)
        self._fom_design = None
        # rom_adjoint_shadow(): the reverse products use the rejected ROM's adjoint
        self._rom_adjoint_shadow = False          # rom_adjoint_shadow(): the method, 'rom', 'deim' or 'mdeim'
        self._rom_adjoint_shadow_failed = False
        # (accepted ROM solution, {output name: correction}) of _dual_output_corrections, else None
        self._output_corrections = None
        # whether the last forward solve returned the ROM's solution (utils/staged_optimization reads it)
        self.last_solve_rom_accepted = False

        # Naming suffix for exported files
        self.filename_suffix = filename_suffix

        # Free the flow solver's matrices after every forward solve and the
        # condensed dR/dU after every condensed adjoint
        # (sim_model.release_solver), so the two never coexist; they are
        # rebuilt when next needed. For memory-bound runs (3D RANS).
        self.release_solver_memory = False

        # Leave out Python's garbage collection in a forward pass when nothing was solved
        # (flow, ROM or adjoint) since the last one, as in the forward pass that CSDL repeats
        # before every derivative evaluation. PETSc's cleanup and malloc_trim still run.
        # False: collect in every pass (to compare the memory of a 3D run).
        self.skip_idle_garbage_collection = True
        self._work_since_collection = True

        # Adjoint reuse. The transposed dR/dU and the preconditioned KSP of the
        # state last linearized (condensed Jacobian), kept for the adjoint
        # solves of every output of that design: {'key': state key, 'ksp': KSP};
        # freed when the next flow solve starts or a different state is
        # linearized.
        self._adjoint_cache = None

        # Options of the adjoint of a model with a condensed Jacobian (default off;
        # set_adjoint_options sets them together with those of the reconstruction):
        #   adjoint_matrix_free   the adjoint operator A_UU^T x + B^T (A_UG^T x), without
        #                         forming A or the product A_UG B
        #   cache_jacvec_operators  the dR/dx operator and dR/dalpha of the
        #                         compute_jacvec_product calls of all outputs of one
        #                         design are built once (freed with the adjoint cache)
        self.adjoint_matrix_free = False
        self.cache_jacvec_operators = False
        # PETSc options (names without the "adj_" prefix) overriding the adjoint KSP's settings of the
        # model, e.g. {"ksp_type": "hpddm", "ksp_hpddm_type": "gcrodr", "ksp_hpddm_recycle": 20}; the KSP
        # is kept for all outputs of a design, so a recycling method carries its subspace between them
        self.adjoint_ksp_options = None
        self._dRdx_cache = None
        self._dRdalpha_cache = None

        # Start each condensed adjoint solve from a first-order solution: the
        # solution of the same transposed system with the compact (nearest
        # neighbour, gradients frozen) part A_UU of the Jacobian alone -- the
        # first-order Jacobian the preconditioner is built from -- solved to a
        # relative tolerance first_order_adjoint_rtol. It reuses the
        # preconditioner's factors, so costs only Krylov iterations. Applies to
        # models with a condensed Jacobian (MUSCL / RANS); the guess is always
        # used, and its effect is logged (self._last_first_order_guess).
        self.adjoint_first_order_guess = False
        self.first_order_adjoint_rtol = 1e-2
        self._last_first_order_guess = None

        # The matrix the condensed adjoint's preconditioner is built from (see
        # CompressibleEulerModel.linearized_solver's pc_operator): "compact" (the
        # transposed A_UU, default) or "full" (the transposed second-order dR/dU).
        self.adjoint_preconditioner_operator = "compact"
        # Start each condensed adjoint solve from the adjoint of the same output
        # (the same position in the reverse requests of a design) at the
        # previous design. Not combined with adjoint_first_order_guess.
        self.adjoint_warm_start = False
        self._adjoint_warm = {}
        self._adjoint_request = 0

        # Forward mode (derivative_mode='forward'). PETSc options (names without the
        # "fwd_" prefix) overriding the tangent KSP's settings, like adjoint_ksp_options;
        # e.g. {"ksp_type": "dgmres", "ksp_dgmres_eigen": 30}: the KSP solves all n_q
        # right-hand sides of a design, so a deflating method carries its subspace
        # between them. The tangent solves use the condensed operator matrix-free with
        # adjoint_matrix_free (set_adjoint_options(matrix_free=True)).
        self.forward_ksp_options = None
        # Start each design's tangent solves from the previous design's sensitivities
        self.forward_warm_start = True
        # Solve a design's right-hand sides together with a block Krylov method
        # (KSPMatSolve with PETSc's KSPHPDDM, -ksp_hpddm_type forward_block_type) when
        # the PETSc build has HPDDM (configured with --download-hpddm; conda-forge's is
        # not); otherwise, or with forward_block_krylov = False, one Krylov solve per
        # column on the same KSP. The block method also needs an iterative solver
        # without diagonal scaling, and no ksp_type of another method in
        # forward_ksp_options. The block method runs with the column solver's
        # configuration (preconditioner, tolerances, max_it, restart, preconditioning
        # side; see _convert_to_block_ksp) and the same acceptance test; a block solve
        # that diverges is repeated column by column.
        self.forward_block_krylov = True
        self.forward_block_type = "bgmres"
        # Restart length (block iterations) of the block method. None: the column
        # solver's. The block Krylov basis holds (number of right-hand sides) x
        # (2 x restart + 1) vectors: the flexible variant keeps the preconditioned ones too
        self.forward_block_restart = None
        # HPDDM's -ksp_hpddm_deflation_tol: drops right-hand-side directions that are
        # (nearly) linearly dependent on the others. Shape columns often are -- FFD
        # control points whose wall motions are combinations of others' -- and without
        # it the block method breaks down at its first iteration
        self.forward_block_deflation_tol = 1e-8
        # HPDDM's -ksp_hpddm_recycle for the recycling block method (forward_block_type
        # 'bgcrodr'): the number of harmonic Ritz vectors kept across restarts. 0: HPDDM's
        # default (20 for GCRODR methods, unused by 'bgmres')
        self.forward_block_recycle = 0
        # further HPDDM options of the block KSP (names without the prefix), applied last,
        # e.g. {"ksp_hpddm_recycle_strategy": "B"}
        self.forward_block_options = None
        # A converged block solve is accepted only when every column's true residual
        # ||b - A x|| is at most this factor times linear_residual_accept_limit (times
        # ||b|| for right-hand sides of norm above one, see _tangent_residual_limits): the
        # block method's residual estimates can drift far from the true residuals (on
        # OAT15A with a subdomain-LU preconditioner, converged with a true residual of
        # 4.5e-4). The factor leaves room for the gap FGMRES's own estimate has (true
        # residuals ~2e-10 where it reports 1e-11).
        self.forward_block_true_residual_factor = 10.0
        # Solve at most this many right-hand sides per block solve (KSPMatSolve on the
        # same KSP and preconditioner, one block after the other). None: all of them in
        # one block. The block Krylov basis holds (columns per block) x (2 x restart + 1)
        # vectors, so this bounds its memory when there are many design variables
        self.forward_block_max_columns = None
        # Matrix the tangent solves' preconditioner is built from, for a condensed
        # (assembled) Jacobian: 'compact' (A_UU, as the adjoint), 'full' (the condensed
        # dR/du itself) or 'full_on_compact' (its values on A_UU's pattern); see
        # Euler_model.linearized_solver's pc_operator
        self.forward_preconditioner_operator = "compact"
        # Build the tangent preconditioner from a point-block (BAIJ) copy with this block
        # size (the model's n_state: one block per cell), so (block) ILU factors each
        # cell's coupled equations together. None: the matrix as assembled
        self.forward_preconditioner_block_size = None
        # timings, iteration counts, true residuals and memory of the last tangent solve
        # (see _tangent_solve), also stored in data_store.forward_sensitivity_stats
        self._tangent_record = None
        # how the last tangent solve ran ('block <type>' or 'columns'), and the last
        # reason printed for not using the block method (printed once per reason)
        self._last_tangent_method = None
        self._last_block_fallback_reason = None
        self._column_ksp_type = None
        # {'key', 'ksp', 'S'}: the tangent KSP of the state last linearized and the
        # stored sensitivities; freed with the adjoint cache. _forward_warm keeps the
        # last S (numpy only) across designs as the warm start.
        self._forward_cache = None
        self._forward_warm = None
        # set by deform_mesh in forward mode: p -> (W(p), dW/dp), and the mesh node
        # motions variable it returned (evaluate checks it gets that one)
        self._wall_jacobian_fn = None
        self._deform_mesh_output = None

        # Write mesh_deformation_<suffix>.bp (the node motions of every design
        # evaluation). The solution files are written either way.
        self.write_mesh_deformation = True

        # Write the output frame (solution and mesh deformation) only for the
        # first evaluation of each design: an optimizer that evaluates the
        # same design again (CSDL re-runs the model for the derivatives) then
        # does not duplicate the frame. Frames keep the eval_idx of that first
        # evaluation, so their labels have gaps.
        self.write_once_per_design = False
        self._last_written_design = None
        # Write the output frame of an evaluation whose solution is an accepted ROM solution;
        # False: only the frames of full-order solutions (a trust region evaluates hundreds of
        # designs with the ROM)
        self.write_rom_solutions = True


        # Discretization and physics-related parameters
        self.poly_order:int = poly_order
        self.gamma:float = gamma
        self.boundary_condition_dict = boundary_dict
        self.moments = moments

        # Dolfinx mesh tags for the various boundaries
        self.WALL_TAG = 2  # walls (including wing/airfoil boundaries)
        self.SYMMETRY_TAG = 5  # symmetry planes (3D: y = 0, or the mesh's symmetry_tags)
        self.FARFIELD_TAG = 6  # characteristic far field: the whole outer boundary

        # global evaluation index of solve_residual_equations
        self.eval_idx = 0

    def set_up_sim(self):
        # pass the various tolerances and limits to the Euler sim model
        self.sim_model.residual_conv_limit = self.euler_residual_conv_limit
        self.sim_model.max_newton_iterations = self.max_newton_iterations

        # use the free-stream dictionary to define the far-field conditions
        self.sim_model.define_farfield_conditions(self.boundary_condition_dict)

        # compute boundary facet boolean arrays
        inner_facets = self.mesh.inner_bdry_facet_mask
        
        # Find the symmetry face facets (only relevant in 3D at the moment)
        # NOTE: The symmetry plane is currently hardcoded at y=0
        has_symmetry = self.mesh.symmetry_facet_mask is not None or self.sim_model.dimensions == 3
        if self.mesh.symmetry_facet_mask is not None:
            symmetry_facets = self.mesh.symmetry_facet_mask  # from the mesh's boundary tags
        elif self.sim_model.dimensions == 3:
            symmetry_facets = self.mesh.bdry_midpoints[:, 1] <= 1e-6
        else:
            symmetry_facets = np.array([False]*inner_facets.shape[0])

        # Everything that is neither wall nor symmetry plane is far field. The
        # characteristic far-field state decides facet by facet whether the flow
        # enters or leaves, so no inflow/outflow division (and nothing to
        # re-tag when the angle of attack changes) is needed.
        farfield_facets = ~np.asarray(inner_facets, dtype=bool) & ~np.asarray(symmetry_facets, dtype=bool)

        # Print the local number of facets of each type for each MPI rank
        PETSc.Sys.syncPrint("Rank {}, number of wing boundary facets: {}".format(self.mesh.mesh.comm.Get_rank(), np.count_nonzero(inner_facets)))
        PETSc.Sys.syncPrint("Rank {}, number of symmetry facets: {}".format(self.mesh.mesh.comm.Get_rank(), np.count_nonzero(symmetry_facets)))
        PETSc.Sys.syncPrint("Rank {}, number of far-field facets: {}".format(self.mesh.mesh.comm.Get_rank(), np.count_nonzero(farfield_facets)))
        PETSc.Sys.syncFlush()

        # Pair the boundary facet sets with the various mesh tags
        bdry_meshtags_and_ds_list = [(farfield_facets, self.FARFIELD_TAG), (inner_facets, self.WALL_TAG)]
        if has_symmetry:
            bdry_meshtags_and_ds_list += [(symmetry_facets, self.SYMMETRY_TAG)]

        # Build the boundary facet tags and define the corresponding quadrature measure
        self.mesh.tag_boundary_facets(bdry_meshtags_and_ds_list)
        self.mesh.form_manager.build_boundary_measure(
            measure_metadata={'quadrature_degree': 3*self.poly_order + 1})

        self.mesh.configure_output(self.filename_suffix,
                                   deformation=self.shape_parameterized and self.write_mesh_deformation)

        if self.shape_parameterized:
            # The JAX-based IDWarp implementation as mesh warper. err_tol is its kd-tree pruning tolerance
            # (IDWarp_jax); it is fixed when the warp is built, in the constructor, so it has to be passed here
            rom_kwargs = {}
            if self.mesh_warp_rom:
                opts = dict(self.mesh_warp_rom_options)
                tol = opts.pop('tol', None)
                quality_kw = dict(rom_min_jacobian_ratio=opts.pop('min_jacobian_ratio', 0.1),
                                  rom_min_scaled_jacobian_ratio=opts.pop('min_scaled_jacobian_ratio', 0.5),
                                  rom_boundary_tol=opts.pop('boundary_tol', 1e-14))
                seed_kw = dict(scale=opts.pop('seed_scale', 1.0), n_random=opts.pop('seed_random', 10),
                               one_sided=opts.pop('seed_one_sided', False))
                shape = self.shape_parameterization
                # lazily: the design variables are declared after set_up_sim
                rom_kwargs = dict(rom=True, rom_tol=tol, rom_options=opts, **quality_kw,
                                  rom_seed_fn=lambda: shape.warp_rom_seeds(**seed_kw))
            self.mesh_warper = IDWarp_jax(self.mesh, wall_meshtag_val=self.WALL_TAG,
                                          anchor_meshtag_vals=(self.FARFIELD_TAG,),
                                          err_tol=self.mesh_warp_err_tol,
                                          **({"weight_cache": "host"} if self.mesh_warp_weight_cache else {}),
                                          **self.mesh_warp_options, **rom_kwargs)

            self.mesh_warper.derivative_timer = self._record_derivative_time
            PETSc.Sys.Print("Initialized mesh warping object")

            # The shape parameterization gets the wall nodes (replicated, in the
            # numbering of the mesh's wall node set) and facets; its
            # wall_displacement() is the (M_global, dim) array mesh_warper.evaluate
            # takes.
            wall_nodes = self.mesh.boundary_node_set((self.WALL_TAG,))
            self.shape_parameterization.setup(self.mesh.mesh.comm, wall_nodes.coords,
                                              wall_nodes.global_idx,
                                              self.mesh.wall_facets(self.WALL_TAG))
        else:
            PETSc.Sys.Print("No shape parameterization given: fixed mesh, forward flow analysis")

        # define the integration measure for the mesh cells and non-boundary facets
        self.mesh.form_manager.build_cell_and_interior_facet_measures(
            measure_metadata={'quadrature_degree': 3*self.poly_order + 1})

        # Define the required Dolfinx objects for the simulation, including the initial conditions
        self.sim_model.define_elements_functionspaces()
        self.sim_model.define_trial_testfunctions()
        self.sim_model.compute_initial_conditions_from_farfield()
        self.sim_model.interpolate_solution_vector()

        # We output the facet mesh tags to an xdmf file, so we can inspect the BCs in paraview
        self.mesh.mesh.topology.create_connectivity(self.sim_model.dimensions-1, self.sim_model.dimensions)
        with dolfinx.io.XDMFFile(self.mesh.mesh.comm, "output_meshtags.xdmf", "w") as xdmf:
            # Write the Mesh object to the file
            xdmf.write_mesh(self.mesh.mesh)
            # Write the MeshTags object to the file
            xdmf.write_meshtags(self.mesh.meshtags, self.mesh.mesh.geometry)

        # Define the boundary condition terms of the Euler weak form
        self.sim_model.define_farfield_bc(self.FARFIELD_TAG)
        self.sim_model.define_wall_bc(self.WALL_TAG)
        if has_symmetry:
            self.sim_model.define_slipwall_bc(self.SYMMETRY_TAG)

        # Construct the Euler weak form for forward evaluation
        self.sim_model.compute_weakform()

        # Define the file names and objects for solution writes to external files for Paraview
        self.sim_model.define_sol_export_files(self.sim_model.functionspaces["V"],
                                               file_name_addendum=self.filename_suffix,
                                               mesh_deformation=self.shape_parameterized)

        # We instantiate a separate DG_postprocessor object here so we can print 
        # forces and moments and coefficients after each forward solve
        self.postprocessor = DG_postprocessor(
            self.mesh, self.sim_model, self.WALL_TAG,
            moments=self.moments,
            p_inf_dim=101325.)
        self.postprocessor.output_correction = self._output_correction_for

        if self.reduced_order_model is not None:
            self.reduced_order_model.set_up(self.sim_model)
        if self.hyper_reduction is not None:
            self.hyper_reduction.set_up(self.sim_model, self.reduced_order_model)

    def _log_memory(self, stage):
        # We write a log file for each MPI rank that documents the peak local memory usage
        # at various points during an optimization run.
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rank = MPI.COMM_WORLD.Get_rank()
        fname = 'memory_logs/r{}_{}.log'.format(rank, self.filename_suffix)
        os.makedirs('memory_logs', exist_ok=True)
        with open(fname, 'a') as f:
            f.write('{}   {}  {}  {}  {}\n'.format(
                self.eval_idx, datetime.datetime.now(), os.getpid(), mem, stage))

    @property
    def ffd(self):
        """The shape parameterization's FFD block (None without one, or before
        set_up_sim)."""
        if self.shape_parameterization is None:
            return None
        return getattr(self.shape_parameterization, 'ffd', None)

    def wall_geometry(self):
        """Geometric constraint quantities of the FFD-deformed wall (area/volume,
        thickness, planform); the shape parameterization's
        shape_parameterization.WallGeometry.

        Built on first use. Collective: call it on every rank.
        """
        if self.ffd is None:
            raise RuntimeError("wall_geometry needs a shape parameterization (an FFD block), "
                               "set up by set_up_sim")
        return self.shape_parameterization.geometry

    def deform_mesh(self):
        """Mesh node motions (CSDL) for the shape parameterization's current
        wall displacement: the first input of evaluate(). Call after the
        shape design variables are declared."""
        if not self.shape_parameterized:
            raise RuntimeError("deform_mesh needs a shape parameterization")
        shape = self.shape_parameterization
        motions = self.mesh_warper.evaluate(shape.wall_displacement(), shape.parameter_vector())
        if self.derivative_mode == 'forward' or self.record_rom_residual_gradient:
            # what the tangent right-hand sides seed the flow with: dW/dp, as a
            # numerical function outside the graph, and the warp's forward
            # derivative; both compiled now, not inside a csdl callback
            self._wall_jacobian_fn = shape.wall_displacement_jacobian_function()
            self.mesh_warper.prepare_forward()
            self._deform_mesh_output = motions
        return motions

    @contextlib.contextmanager
    def mesh_warp_mode(self, reduced):
        """Within the block, the mesh warp is the reduced one (reduced=True; the
        default with mesh_warp_rom) or the full IDW warp (False), forward and
        reverse. Nothing changes without mesh_warp_rom."""
        warper = getattr(self, 'mesh_warper', None)
        if warper is None or getattr(warper, 'rom', None) is None:
            yield
            return
        before, warper.rom_enabled = warper.rom_enabled, bool(reduced)
        try:
            yield
        finally:
            warper.rom_enabled = before

    def evaluate(self, mesh_node_motions:csdl.Variable = None, shape_parameters:csdl.Variable = None,
                 alpha:csdl.Variable = None):
        """
        The flow state u_vec as a CSDL output.

        Shape optimization (a shape parameterization was given):
        evaluate(mesh_node_motions, shape_parameters, alpha), with
        mesh_node_motions from deform_mesh() and shape_parameters the flat
        shape parameter vector. Forward analysis on the fixed mesh:
        evaluate(alpha=alpha). alpha is always required.
        """
        if alpha is None:
            raise ValueError("evaluate needs alpha")
        if (mesh_node_motions is None) != (shape_parameters is None):
            raise ValueError("pass mesh_node_motions and shape_parameters together, or neither")
        if mesh_node_motions is not None and not self.shape_parameterized:
            raise ValueError("mesh_node_motions given, but there is no shape parameterization / "
                             "mesh warper (pass shape_parameterization to DG_windtunnel_model)")

        # set inputs using self.declare_input
        if mesh_node_motions is not None:
            self.declare_input('mesh_node_motions', mesh_node_motions)
            self.declare_input('shape_parameters', shape_parameters)
        self.declare_input('alpha', alpha)

        # The output on this rank is only the local portion of the solution vector
        u_vec = self.create_output('u_vec', (self.sim_model.u_vec.x.petsc_vec.local_size,))

        if mesh_node_motions is not None and self.derivative_mode == 'forward':
            # Forward mode seeds the shape parameters themselves: their
            # sensitivities include the whole chain p -> wall -> mesh -> u
            # (_forward_sensitivities), so a request answered from them puts the
            # derivative into shape_parameters and zero into mesh_node_motions.
            # A request answered by a reduced adjoint does the opposite, as in
            # reverse mode, so u_vec depends on both. The motions have to be the
            # warp of the shape's wall displacement, i.e. deform_mesh()'s output.
            if mesh_node_motions is not self._deform_mesh_output:
                raise ValueError("derivative_mode='forward' needs the mesh_node_motions returned by "
                                 "this model's deform_mesh()")
        elif mesh_node_motions is not None:
            # We have declared shape_parameters as an input here, just for logging and computation purposes,
            # not because we actually need it; mesh_node_motions carries the effect of the shape_parameters.
            self.declare_derivative_parameters(of='u_vec', wrt='shape_parameters', dependent=False)

        return u_vec

    def solve_forward(self, alpha=None, snapshot=True):
        """
        One flow solve on the current (undeformed) mesh, without CSDL: set
        alpha (radians; default: the boundary dictionary's), solve, print the
        coefficients. Warm-starts from the previous solve. Call set_up_sim()
        first. Returns (u_vec array, converged, forces), forces being
        DG_postprocessor.forces_and_coefficients (L, D, c_l, c_d, the moments, and
        the friction drag for a viscous model).

        The ROM (if any) stores the solve as a snapshot at the parameter vector
        (alpha). With shape parameters that vector is longer, so a solve for a
        baseline that is not a design of the optimization passes snapshot=False.
        """
        if alpha is not None:
            self.sim_model.set_angle_of_attack(alpha)
            self.postprocessor.set_angle_of_attack(alpha)
        self.sim_model.compute_weakform()
        rom, self.reduced_order_model = self.reduced_order_model, (self.reduced_order_model if snapshot else None)
        try:
            solution, converged = self._solve(
                self._parameter_vector(None, self.sim_model.farfield_conditions['alpha']))
        finally:
            self.reduced_order_model = rom
        self.sim_model.last_solve_converged = converged
        if self._keeps_warm_start(solution, converged):
            self.previous_solution = solution
        return solution, converged, self.postprocessor.forces_and_coefficients(solution)

    def _keeps_warm_start(self, solution, converged):
        """Whether a solution becomes the warm start of the next solve: when it converged and is finite (the
        first one when finite). A solve that failed at a hard design ends in a state the next design's
        solve may not recover from (e.g. a pressure at the positivity floor), even at a design that converged
        before. Collective."""
        finite = np.isfinite(np.linalg.norm(solution))
        return bool(finite and (converged or self.previous_solution is None))

    def enable_profiling(self, enabled=True, barriers=True, reset=True):
        """Phase timing of the flow solves, the mesh motion, the ROM and the adjoint
        (utils/solver_profiling.py): per-evaluation records in data_store.phase_times.
        barriers=True synchronizes the ranks at every phase edge so that load imbalance is
        charged to the phase causing it (a few percent of run time); pass False to measure
        undisturbed wall time. The profiler is shared by every model in the process.
        Also the constructor's profile_phases=True. Collective."""
        return self.sim_model.enable_profiling(enabled=enabled, barriers=barriers, reset=reset)

    def use_postprocessor(self, postprocessor):
        """
        Compute the outputs recorded in data_store (FOM_outputs, ROM_outputs, the
        *_force_coefficients and their errors) and printed after every solve with
        `postprocessor`, typically the DG_postprocessor whose outputs are the
        objective and constraints, instead of the one set_up_sim builds from the
        constructor's moments. Its moments are then the recorded ones. It must be
        built on this model's mesh and flow model. Call after set_up_sim.
        """
        if postprocessor.sim_model is not self.sim_model or postprocessor.mesh_obj is not self.mesh:
            raise ValueError("the postprocessor must be built on this windtunnel model's mesh and sim_model")
        self.postprocessor = postprocessor
        postprocessor.output_correction = self._output_correction_for

    def _record_phases(self, kind, eval_idx, before):
        # the phase times spent since the snapshot `before` (None: profiling off); collective
        if before is None:
            return
        phases = _PROF.delta(before)
        if phases and self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.record_phase_times(kind, eval_idx, phases)

    def _phase_snapshot(self):
        return _PROF.snapshot() if _PROF.enabled else None

    @contextlib.contextmanager
    def _phase_record(self, kind, eval_idx=None):
        # the phases of the block as a record of `kind` (eval_idx: the current evaluation's)
        before = self._phase_snapshot()
        yield
        self._record_phases(kind, self.eval_idx if eval_idx is None else eval_idx, before)

    def rom_adjoint_shadow_available(self, method='rom'):
        """Whether the design the FOM solved last has the adjoint of a rejected ROM solve
        (method 'rom'), or operators of the hyper-reduced comparison method 'deim' / 'mdeim',
        which rom_adjoint_shadow(method) can differentiate with."""
        if self._fom_design is None:
            return False
        if method != 'rom':
            hr = self.hyper_reduction
            return hr is not None and method in hr.prepared_methods and hr.has_operators(self._fom_design[0])
        rom = self.reduced_order_model
        adjoint = None if rom is None else rom.adjoint
        return adjoint is not None and not adjoint.accepted and adjoint.matches_design(self._fom_design[0])

    @contextlib.contextmanager
    def rom_adjoint_shadow(self, method='rom'):
        """
        A derivative evaluation of the design the FOM solved last with the adjoint of its
        rejected ROM solve (method 'rom'), or of the hyper-reduced comparison method 'deim' /
        'mdeim', evaluated at the full-order solution as compute_all_adjoint_errors does for the
        ROM, in place of the full-order adjoint: the total derivatives that adjoint would give
        the optimizer, through the same chain (mesh warping, shape parameterization, explicit
        output derivatives) as the full-order ones. At the full-order state, the hyper-reduced
        adjoints differ from the full-order one by the reduction and the Jacobian approximation
        alone (their logged adjoint errors are at their own solutions). Nothing is solved, logged
        or stored in it beyond the re-evaluation CSDL runs first (a repeat of that design, which
        takes an evaluation index). Yields a callable that is True when an adjoint call found
        no such adjoint (its products are then nan).
        """
        self._rom_adjoint_shadow, self._rom_adjoint_shadow_failed = method, False
        try:
            yield lambda: self._rom_adjoint_shadow_failed
        finally:
            self._rom_adjoint_shadow = False

    def solve_residual_equations(self, input_vals, output_vals):
        phases_before = self._phase_snapshot()
        # Define inputs
        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        shape_parameters = input_vals['shape_parameters'] if 'shape_parameters' in input_vals else None
        alpha = input_vals['alpha'][0]

        # Update the angle of attack to its current value
        self.sim_model.set_angle_of_attack(alpha)

        PETSc.Sys.Print("angle of attack: {} deg".format(np.degrees(alpha)))
        PETSc.Sys.Print("shape parameters: {}".format(shape_parameters))
        PETSc.Sys.Print("solve_residual_equations, stepping into mesh.apply_node_motions")
        if mesh_node_motions is not None:
            PETSc.Sys.Print("mesh_node_motions 2-norm: {}".format(np.linalg.norm(mesh_node_motions)))

            # Apply the mesh node motions to the mesh
            self.mesh.apply_node_motions(mesh_node_motions, design=shape_parameters)

        # If the mesh is not valid (e.g. has inverted cells), set the output to zero and don't run any simulations
        if not self.mesh.is_valid:
            PETSc.Sys.Print("Mesh is not valid, skipping simulations.")
            output_vals['u_vec'] = np.zeros((self.sim_model.u_vec.x.petsc_vec.local_size,))
            self._fom_design = None
            self._output_corrections = None
            self.last_solve_rom_accepted = False
            if self.reduced_order_model is not None:
                self.reduced_order_model.discard_adjoint()
            return

        # re-define the current weak form if necessary
        self.sim_model.compute_weakform()

        # --- flow solve (ROM, else FOM) -----------------------------------
        solution_output, solution_converged = self._solve(self._parameter_vector(shape_parameters, alpha))

        self._log_memory("after flow solve, before setting u_vec output")

        self.sim_model.last_solve_converged = solution_converged

        PETSc.Sys.Print("setting u_vec output...")
        output_vals['u_vec'] = solution_output

        # Warm start: keep the accepted solution if it converged (_keeps_warm_start)
        if self._keeps_warm_start(solution_output, solution_converged):
            PETSc.Sys.Print("Updating warm start solution")
            self.previous_solution = solution_output
        else:
            PETSc.Sys.Print("Not updating warm start solution (the solve did not converge), using the previous one")

        design = np.concatenate([[alpha], np.ravel(shape_parameters)
                                 if shape_parameters is not None else []])
        source = "ROM" if self.last_solve_rom_accepted else "FOM"
        if (self.write_once_per_design and self._last_written_design is not None
                and np.array_equal(design, self._last_written_design)):
            PETSc.Sys.Print("Same design as the last written frame: not writing eval_idx {}".format(
                self.eval_idx))
        elif self.last_solve_rom_accepted and not self.write_rom_solutions:
            PETSc.Sys.Print("ROM solution: not writing eval_idx {} (write_rom_solutions is off)".format(
                self.eval_idx))
        else:
            PETSc.Sys.Print("Writing aligned output frame at eval_idx {} ({} solution)".format(
                self.eval_idx, source))
            # we write the deformation and the solution outputs to the same time step indices
            with _PROF.phase("output:solution"):
                if mesh_node_motions is not None:
                    self.mesh.write_deformation_output(mesh_node_motions, self.eval_idx)
                self.sim_model.write_solution_output(self.eval_idx,
                                                     solution_array=solution_output)
            self._last_written_design = design

        # Explicitly collect garbage and cleanup PETSc objects
        if self._collection_needed():
            gc.collect()
            self._work_since_collection = False
        else:
            PETSc.Sys.Print("Nothing solved since the last garbage collection: not collecting again")
        # collective, so on every pass whatever this rank decided above
        PETSc.garbage_cleanup(self.mesh.mesh.comm)

        self._log_memory("after Euler PDE solve")

        self._record_phases("forward", self.eval_idx, phases_before)
        self.eval_idx += 1

    def _collection_needed(self):
        return self._work_since_collection or not self.skip_idle_garbage_collection

    @staticmethod
    def _parameter_vector(shape_parameters, alpha):
        """The ROM snapshot parameter vector of an evaluation: the flat shape
        parameters (if any), then alpha."""
        parts = [] if shape_parameters is None else [np.asarray(shape_parameters, dtype=float).ravel()]
        return np.concatenate(parts + [np.array([float(alpha)])])

    def _solve(self, parameter_vector):
        """
        The accepted flow solution of one evaluation: (owned solution entries,
        converged).

        Without a reduced-order model this is the full-order (FOM) solve from
        the warm start. With one, the ROM is tried first (once it holds enough
        snapshots), from the warm start projected onto the basis (with
        mode_derivatives from a first-order prediction instead), and its
        solution is accepted when eta = ||R||/||u|| < eta_threshold; the ROM
        then holds the adjoint of that solution (rom.adjoint), which
        apply_inverse_jacobian uses. Otherwise the FOM solves from the warm
        start exactly as without a ROM, and its solution, if converged and
        finite, becomes a snapshot at `parameter_vector`.

        A re-evaluation of the design the FOM solved last skips the ROM: the
        FOM restarts from its own solution (no Newton steps if that
        converged), so the design keeps the FOM solution and the full-order
        adjoint. CSDL re-runs the model before every derivative evaluation,
        and by then the ROM would reproduce that solution, now a snapshot, and
        accept it. The adjoint of the rejected ROM solve is kept through that
        re-evaluation (its basis predates the design's snapshot), so that
        apply_inverse_jacobian can compare it with the full-order adjoint when
        compute_all_adjoint_errors is on.
        """
        # the forward solve needs the memory of the last design's adjoint operators
        collect = self._collection_needed()
        if self._release_adjoint_cache(collect=collect) and collect:
            self._work_since_collection = False
        self.postprocessor.clear_derivative_cache()
        self._output_corrections = None
        self.last_solve_rom_accepted = False
        # the ROM result of this evaluation (None: no ROM solve) and the output error estimates of
        # _dual_output_corrections, for error-aware optimizers (utils/trust_region_reduced_basis.py)
        self.last_rom_result = None
        self.rom_output_estimates = None
        self.last_rom_residual_gradient = None
        rom = self.reduced_order_model
        if rom is None:
            return self._run_fom_solve()
        repeat = self._fom_design is not None and np.array_equal(parameter_vector, self._fom_design[0])
        # a re-evaluation of the design the ROM solved and accepted last keeps that solution and its
        # adjoint, unless its bases would now be built differently (ReducedOrderModel.reusable_result)
        reused = None if repeat or rom.run_fom_every_evaluation else rom.reusable_result(parameter_vector)
        if not (repeat and rom.adjoint is not None and rom.adjoint.matches_design(parameter_vector)) \
                and reused is None:
            rom.discard_adjoint()
        # else: the adjoint of the ROM solve that was rejected for this design (see below), or of the
        # reused one
        rom_result = rom_forces = None
        if repeat:
            PETSc.Sys.Print("Re-evaluating the design the FOM solved last: skipping the ROM")
        elif reused is not None:
            PETSc.Sys.Print("Re-evaluating the design the ROM solved last: reusing its solution (eta {:.3e})".format(
                reused.eta))
            self.sim_model.set_u_vec(reused.solution)
            rom_result = reused
            rom_forces = self._log_rom_solve(rom_result)
        else:
            self.sim_model.interpolate_solution_vector(self.previous_solution)
            phases_before = self._phase_snapshot()
            self._work_since_collection = True
            rom_result = rom.solve(self.sim_model, parameter_vector)
            self._record_phases("rom", self.eval_idx, phases_before)
            self._log_driving_hyper_reduction()
            if rom_result is not None:
                rom_forces = self._log_rom_solve(rom_result)
        self.last_rom_result = rom_result
        accept_rom = rom_result is not None and rom_result.accepted
        if accept_rom:
            # at the ROM solution, before anything moves the model away from it
            self._dual_output_corrections(rom_result.solution)
        if accept_rom and not rom.run_fom_every_evaluation:
            PETSc.Sys.Print("Accepting ROM solution")
            if reused is None:
                self._compare_hyper_reduced(parameter_vector, rom_result, rom_forces, None, None)
            self._fom_design = None
            self.last_solve_rom_accepted = True
            return rom_result.solution, True

        # the hyper-reduction trains on the Jacobians of a FOM solve of a new design
        harvest = self.hyper_reduction is not None and self.hyper_reduction.harvests and not repeat
        solution_fom, fom_converged = self._run_fom_solve(
            harvest_basis=(rom.basis if rom_result is not None else None) if harvest else False)
        if rom_forces is not None and fom_converged:
            self._log_rom_error(rom_forces)
            self._log_rom_state_error(rom_result.solution, solution_fom)
        if not repeat:
            self._compare_hyper_reduced(parameter_vector, rom_result, rom_forces,
                                        solution_fom if fom_converged else None,
                                        self._last_fom_coefficients if fom_converged else None)
        if accept_rom:
            PETSc.Sys.Print("Accepting ROM solution (FOM run for comparison)")
            if harvest:
                # the ROM keeps no snapshot of this design, so neither does the comparison
                self.hyper_reduction.discard_buffers()
            self._fom_design = None
            self.last_solve_rom_accepted = True
            return rom_result.solution, True

        PETSc.Sys.Print("Accepting FOM solution")
        finite = self.mesh.mesh.comm.allreduce(bool(np.all(np.isfinite(solution_fom))), op=MPI.LAND)
        converged = fom_converged and finite
        if harvest:
            # after the comparison of this design: its snapshots are out of sample there
            self._work_since_collection = True
            if converged:
                counts = self.hyper_reduction.flush(parameter_vector)
                self._log_hyper_reduction_snapshots(counts)
            else:
                self.hyper_reduction.discard_buffers()
        if converged and repeat and self._fom_design[1]:
            PETSc.Sys.Print("The snapshot of this design is already stored")
        elif converged:
            self.sim_model.set_u_vec(solution_fom)
            self._work_since_collection = True
            rom.add_snapshot(self.sim_model, parameter_vector)
            sigma = rom.snapshot_singular_values()
            if self.mesh.mesh.comm.Get_rank() == 0 and sigma is not None:
                self.data_store.global_snapshot_sing_vals_per_iteration += [(self.eval_idx, sigma)]
        else:
            PETSc.Sys.Print("Not adding a ROM snapshot: the FOM solve did not converge")
        self._fom_design = (np.array(parameter_vector, dtype=float), converged)
        return solution_fom, fom_converged

    def _dual_output_corrections(self, solution):
        """
        adjoint_solve='dual_corrected': the dual-weighted residual corrections -psi_d^T R(u_r) of the
        differentiated outputs (D, L, M_<name>) at the accepted ROM solution u_r, psi_d the dual ROM's
        adjoint for the output's state derivative (LSPGAdjoint.dual_adjoint, the psi_d of the reduced
        adjoint CSDL asks for later). The postprocessor adds them to its CSDL outputs
        (_output_correction_for), so that the optimizer gets the values of the corrected outputs
        f(u_r) - psi_d^T R(u_r), whose derivative that reduced adjoint gives. Recorded in
        data_store.ROM_output_corrections. Collective.

        Also the error estimates rom_output_estimates, {output name: ||W^-1/2 R(u_r)|| ||W^-1/2 (A^T psi_d
        - g)||}: the leading term Delta_pr ||r_du|| of the bound of Keil et al. (ESAIM: M2AN 2021, Prop. 2.5)
        on the error of the corrected output, with the stability constant of A taken as 1. Not a bound
        here: an indicator, with an unknown constant.
        """
        adjoint = self.reduced_order_model.adjoint
        if adjoint is not None and getattr(adjoint, "frozen_dual", False) and adjoint.duals:
            self._frozen_dual_corrections(adjoint, solution)
            return
        if adjoint is None or not getattr(adjoint, "dual_corrected", False):
            return
        self._work_since_collection = True      # dual solves
        comm = self.mesh.mesh.comm
        with _PROF.phase("rom:output_correction"):
            gradients = self._output_state_gradients(solution)
            r = self._residual_at(solution, solution)
            # the reduced adjoint's factorization takes the Jacobian at the model's state
            self.sim_model.set_u_vec(solution)
            dual_weight = getattr(adjoint, "dual_weight", None)
            Dr = r if dual_weight is None else dual_weight * r
            primal = float(np.sqrt(comm.allreduce(float(Dr @ Dr), op=MPI.SUM)))
            corrections, estimates = {}, {}
            for name, g in gradients.items():
                corrections[name] = -comm.allreduce(float(adjoint.dual_adjoint(self.sim_model, g) @ r), op=MPI.SUM)
                estimates[name] = primal * adjoint.last_dual_residual
        self._output_corrections = (np.array(solution, dtype=float), corrections)
        self.rom_output_estimates = estimates
        if comm.Get_rank() == 0:
            self.data_store.ROM_output_corrections += [(self.eval_idx, dict(corrections))]
        PETSc.Sys.Print("dual-corrected ROM outputs: corrections -psi_d^T R(u_r) " + ", ".join(
            "{} {:.6e}".format(name, value) for name, value in corrections.items()))

    def _frozen_dual_corrections(self, adjoint, solution):
        """test_space='frozen': the corrections -psi_k^T R(u_r) of the outputs with a frozen dual psi_k (the
        center's full-order adjoint; FrozenTestAdjoint), added to the CSDL outputs as those of
        _dual_output_corrections. Collective."""
        comm = self.mesh.mesh.comm
        with _PROF.phase("rom:output_correction"):
            r = self._residual_at(solution, solution)
            corrections = {name: -comm.allreduce(float(psi @ r), op=MPI.SUM) for name, psi in adjoint.duals.items()}
        self._output_corrections = (np.array(solution, dtype=float), corrections)
        if comm.Get_rank() == 0:
            self.data_store.ROM_output_corrections += [(self.eval_idx, dict(corrections))]
        PETSc.Sys.Print("frozen-dual ROM outputs: corrections -psi_k^T R(u_r) " + ", ".join(
            "{} {:.6e}".format(name, value) for name, value in corrections.items()))

    def _output_state_gradients(self, solution):
        """{output name: this rank's entries of its state derivative} at `solution` (owned entries), on the
        current mesh and angle of attack, for D, L and M_<name> of every moment. Collective."""
        pp = self.postprocessor
        pp.set_angle_of_attack(self.sim_model.farfield_conditions['alpha'])
        pp.refresh_geometry_dependent_reference_quantities()
        cached = pp.cached_state_gradients(solution)
        if cached is not None:
            return {name: np.asarray(g, dtype=float) for name, g in cached.items()}
        gradients = {"D": pp.compute_D_deriv(solution), "L": pp.compute_L_deriv(solution)}
        for spec in pp.moment_specs:
            gradients["M_" + spec.name] = pp.compute_moment_deriv(solution, spec)
        return {name: np.asarray(g, dtype=float) for name, g in gradients.items()}

    # a right-hand side of the adjoint is a combination sum_i s_i (d output_i / du) of the outputs' state
    # derivatives when its distance from their span is below this, relative
    OUTPUT_MATCH_RTOL = 1e-8
    # coefficients whose term is below this, relative to the right-hand side, are dropped (rounding)
    OUTPUT_MATCH_DROP = 1e-10

    def _match_outputs(self, rhs, solution):
        """{output name: s_i} with rhs = sum_i s_i (d output_i / du) at `solution` (owned entries), by least
        squares onto the span of the outputs' state derivatives (D, L, M_<name>), or None if rhs is not in that
        span: which outputs an adjoint right-hand side belongs to. The objective and constraints of an
        optimization are often functions of several outputs (fuel burn of D, L and M_root_bending): their
        right-hand sides are such combinations, and the adjoint being linear, their duals the same
        combinations of the outputs' duals. Collective."""
        comm = self.mesh.mesh.comm
        rhs = np.asarray(rhs, dtype=float)
        rr = np.sqrt(max(comm.allreduce(float(rhs @ rhs), op=MPI.SUM), 0.0))
        gradients = self._output_state_gradients(solution)
        # classical Gram-Schmidt, twice, on the (normalized) derivatives: Q and R of G = Q R, columns kept
        # while they add a direction
        names, norms, Q, R = [], [], [], []
        for name, g in gradients.items():
            gn = np.sqrt(max(comm.allreduce(float(g @ g), op=MPI.SUM), 0.0))
            if not gn > 0.0:
                continue
            q, r = g / gn, np.zeros(len(Q) + 1)
            for _ in range(2):
                if Q:
                    c = comm.allreduce(np.array([float(qj @ q) for qj in Q]), op=MPI.SUM)
                    q = q - sum(cj * qj for cj, qj in zip(c, Q))
                    r[:-1] += c
            qn = np.sqrt(max(comm.allreduce(float(q @ q), op=MPI.SUM), 0.0))
            if qn <= 1e-10:
                continue
            r[-1] = qn
            names.append(name)
            norms.append(gn)
            Q.append(q / qn)
            R.append(r)
        if not Q or not rr > 0.0:
            return None
        k = len(Q)
        Rm = np.zeros((k, k))
        for j, r in enumerate(R):
            Rm[:j + 1, j] = r
        qr = comm.allreduce(np.array([float(qj @ rhs) for qj in Q]), op=MPI.SUM)
        d = rhs - sum(c * qj for c, qj in zip(qr, Q))
        distance = np.sqrt(max(comm.allreduce(float(d @ d), op=MPI.SUM), 0.0)) / rr
        coefficients = np.linalg.solve(Rm, qr) / np.array(norms)
        if not (distance <= self.OUTPUT_MATCH_RTOL and np.all(np.isfinite(coefficients))):
            PETSc.Sys.Print("adjoint right-hand side is no combination of the outputs {} (distance {:.3e} from "
                            "their span); no frozen dual".format(names, distance))
            return None
        return {name: float(s) for name, s, gn in zip(names, coefficients, norms)
                if abs(s) * gn > self.OUTPUT_MATCH_DROP * rr}

    def _output_correction_for(self, u_vec):
        """The corrections of _dual_output_corrections, {output name: correction}, if u_vec (owned
        entries) is the accepted ROM solution they belong to, else None: DG_postprocessor.compute adds
        them to its outputs. Collective."""
        stored = self._output_corrections
        match = stored is not None and np.array_equal(np.asarray(u_vec, dtype=float), stored[0])
        if not self.mesh.mesh.comm.allreduce(bool(match), op=MPI.LAND):
            return None
        return stored[1]

    def _log_rom_solve(self, result):
        # coefficients of the ROM solution, logged like the FOM's
        with _PROF.phase("post:coefficients"):
            outputs, (cd, cl, *cms) = self._evaluate_outputs(result.solution)
        cms = tuple(cms)
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.record_outputs("ROM", self.eval_idx, outputs)
            self.data_store.ROM_walltime += [(self.eval_idx, result.walltime)]
            self.data_store.rom_relative_residuals += [(self.eval_idx, result.eta)]
            self.data_store.ROM_force_coefficients += [(self.eval_idx, cd, cl) + cms]
            self.data_store.ROM_meets_threshold += [(self.eval_idx, result.accepted)]
            self.data_store.ROM_lspg_converged += [(self.eval_idx, result.converged)]
            self.data_store.rom_iterations += [(self.eval_idx, result.iterations)]
        PETSc.Sys.Print("ROM coefficients: c_d: {}, c_l: {}".format(cd, cl) + self._moment_log_string(cms))
        return (cd, cl) + cms

    def _log_rom_error(self, rom_forces):
        # ROM-vs-FOM coefficient errors against the FOM solve just run
        errors = tuple(float(r - f) for r, f in zip(rom_forces, self._last_fom_coefficients))
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.rom_coefficient_errors += [(self.eval_idx,) + errors]
        PETSc.Sys.Print("ROM - FOM coefficient errors: c_d: {:.3e}, c_l: {:.3e}".format(*errors[:2])
                        + "".join(", c_m_{}: {:.3e}".format(spec.name, e)
                                  for spec, e in zip(self.postprocessor.moment_specs, errors[2:])))

    def _evaluate_outputs(self, solution):
        """Every output of the postprocessor for a flow state: ({name: value},
        (c_d, c_l, c_m_1, ...)). The names are DG_postprocessor.evaluate's (L, D,
        c_l, c_d, M_<name>, c_m_<name>); the tuple is the layout of the
        *_force_coefficients records, one moment per moment spec, in order.
        Evaluated like DG_postprocessor.compute: at the current angle of attack
        (the lift direction) and reference area and chord of the current mesh."""
        self.postprocessor.set_angle_of_attack(self.sim_model.farfield_conditions['alpha'])
        self.postprocessor.refresh_geometry_dependent_reference_quantities()
        L, c_l = self.postprocessor.compute_cl(solution)
        D, c_d = self.postprocessor.compute_cd(solution)
        outputs = {"L": L, "D": D, "c_l": c_l, "c_d": c_d}
        cms = []
        for spec in self.postprocessor.moment_specs:
            M, c_m = self.postprocessor.compute_moment(solution, spec)
            outputs["M_" + spec.name], outputs["c_m_" + spec.name] = M, c_m
            cms.append(c_m)
        return outputs, (c_d, c_l, *cms)

    def _state_errors(self, solution, reference):
        """(|u - u_ref|, relative to |u_ref|, the same over the wall, relative), the L2
        norms of compute_L2_norm, of the owned entries `solution` against `reference`; None
        if `solution` is not finite. Collective."""
        if not self.mesh.mesh.comm.allreduce(bool(np.all(np.isfinite(solution))), op=MPI.LAND):
            return None
        diff = np.subtract(reference, solution)
        l2, l2_rel = self.sim_model.compute_L2_norm(diff, normalization_vec=reference)
        l2_wall, l2_wall_rel = self.sim_model.compute_L2_norm(
            diff, normalization_vec=reference, wall_tag=self.WALL_TAG)
        return l2, l2_rel, l2_wall, l2_wall_rel

    def _log_rom_state_error(self, solution_rom, solution_fom):
        # absolute and relative L2 errors of the ROM state against the FOM state just
        # run, over the domain and over the wall. Both are this rank's owned entries.
        errors = self._state_errors(solution_rom, solution_fom)
        if errors is None:
            return
        l2, l2_rel, l2_wall, l2_wall_rel = errors
        if self.mesh.mesh.comm.Get_rank() == 0:
            ds = self.data_store
            ds.absolute_l2_errors_per_iteration += [(self.eval_idx, l2)]
            ds.relative_l2_errors_per_iteration += [(self.eval_idx, l2_rel)]
            ds.absolute_l2_bdry_errors_per_iteration += [(self.eval_idx, l2_wall)]
            ds.relative_l2_bdry_errors_per_iteration += [(self.eval_idx, l2_wall_rel)]
        PETSc.Sys.Print("ROM L2 error relative to the FOM: domain {:.3e}, wall {:.3e}".format(l2_rel, l2_wall_rel))

    def _compare_hyper_reduced(self, parameter_vector, rom_result, rom_forces, solution_fom, fom_forces):
        """
        The hyper-reduction comparison of this design, if there is one and the ROM solved
        it: DEIM/MDEIM solves on the basis of the ROM solve just run, recorded against it
        and against the FOM solution and coefficients (None: the FOM did not run or did not
        converge). The model's u_vec keeps the optimizer's solution. Collective.
        """
        hr = self.hyper_reduction
        if hr is None or rom_result is None or hr.drive is not None:
            return
        model = self.sim_model
        model.u_vec.x.scatter_forward()
        state = model.u_vec.x.petsc_vec.getArray().copy()
        try:
            results = hr.compare(model, self.reduced_order_model, parameter_vector, self.previous_solution,
                                 self._phase_record)
        finally:
            model.set_u_vec(state)
            if self.release_solver_memory:
                # the comparison's solves rebuilt the Newton problem the FOM solve had freed
                model.release_solver()
        for res in results:
            self._log_hyper_reduced_solve(res, rom_result, rom_forces, solution_fom, fom_forces)

    def _log_hyper_reduced_solve(self, res, rom_result, rom_forces, solution_fom, fom_forces):
        # a DEIM/MDEIM solve, logged like the ROM's, with its errors against the FOM and the ROM
        result, m = res.result, res.method
        M = m.upper()
        with _PROF.phase("post:coefficients"):
            outputs, forces = self._evaluate_outputs(result.solution)
        forces = tuple(float(f) for f in forces)
        vs_fom = None if fom_forces is None else tuple(float(a - b) for a, b in zip(forces, fom_forces))
        vs_rom = tuple(float(a - b) for a, b in zip(forces, rom_forces))
        fom_errors = None if solution_fom is None else self._state_errors(result.solution, solution_fom)
        rom_errors = self._state_errors(result.solution, rom_result.solution)
        l2 = (fom_errors or (np.nan,) * 4) + ((rom_errors or (np.nan,) * 4)[1],)
        e = self.eval_idx
        if self.mesh.mesh.comm.Get_rank() == 0:
            ds = self.data_store
            ds.record_outputs(M, e, outputs)
            getattr(ds, M + "_walltime").append((e, result.walltime, res.offline_walltime))
            getattr(ds, m + "_relative_residuals").append((e, result.eta))
            getattr(ds, M + "_force_coefficients").append((e,) + forces)
            getattr(ds, M + "_meets_threshold").append((e, result.accepted))
            getattr(ds, M + "_lspg_converged").append((e, result.converged))
            getattr(ds, m + "_iterations").append((e, result.iterations))
            getattr(ds, m + "_coefficient_errors").append((e, vs_fom, vs_rom))
            getattr(ds, m + "_l2_errors").append((e,) + tuple(float(x) for x in l2))
            getattr(ds, m + "_operator_info").append((e, dict(res.info)))
            if res.validation is not None:
                getattr(ds, m + "_validation").append((e, dict(res.validation)))
        PETSc.Sys.Print("{} coefficients: c_d: {}, c_l: {}{}; eta {:.3e}, {} iterations, online {:.3f} s, "
                        "offline {:.3f} s".format(M, forces[0], forces[1], self._moment_log_string(forces[2:]),
                                                  result.eta, result.iterations, result.walltime,
                                                  res.offline_walltime))
        PETSc.Sys.Print("{} L2 error relative to the FOM: domain {:.3e}, wall {:.3e}; to the ROM: {:.3e}".format(
            M, l2[1], l2[3], l2[4]))
        if res.validation is not None:
            PETSc.Sys.Print("{} validation: {}".format(M, res.validation))

    def _log_driving_hyper_reduction(self):
        # hyper_reduction drive: the operators of a freeze in the ROM solve just run
        hr = self.hyper_reduction
        info = None if hr is None or hr.drive is None else hr.pop_freeze_info()
        if info is not None and self.mesh.mesh.comm.Get_rank() == 0:
            getattr(self.data_store, hr.drive + "_operator_info").append((self.eval_idx, dict(info)))

    def _log_hyper_reduction_snapshots(self, counts):
        if self.mesh.mesh.comm.Get_rank() == 0:
            for m, (offered, added) in counts.items():
                getattr(self.data_store, m + "_snapshots").append(
                    (self.eval_idx, offered, added, self.hyper_reduction.models[m].n_snapshots))

    def _moment_log_string(self, coefficients):
        return "".join(", c_m_{}: {}".format(spec.name, c)
                       for spec, c in zip(self.postprocessor.moment_specs, coefficients))

    def _fom_solve_attempt(self, harvest, harvest_basis):
        """One full-order solve from the current state (the solver set up); returns |R|. A harvest
        starts afresh (hyper_reduction.harvesting empties its buffers), so a restarted solve keeps
        only its own iterates."""
        harvesting = self.hyper_reduction.harvesting(self.sim_model, self.reduced_order_model, harvest_basis) \
            if harvest else contextlib.nullcontext()
        with harvesting:
            return self.sim_model.solve_system().norm()

    def _restart_needed(self, initial_condition):
        """A warm-started solve (from a previous solution, not the free stream) that did not converge,
        with a restart mode that applies to this flow model."""
        if self.fom_restart is None or initial_condition is None or self.sim_model.solver_converged:
            return False
        if self.fom_restart == 'warm' and not getattr(self.sim_model, 'use_ptc', False):
            PETSc.Sys.Print("WARNING: the warm-started FOM solve did not converge; not retried (fom_restart='warm' "
                            "needs a PTC solve)")
            return False
        return True

    def _fom_restart(self, initial_condition, harvest, harvest_basis, residual_norm):
        """Solve once more (fom_restart): 'warm' from the same warm start with the CFL starting at
        fom_restart_cfl0, 'cold' from the free stream; within fom_restart_max_steps. Returns |R|."""
        sim = self.sim_model
        mode = self.fom_restart
        self.fom_restarts += 1
        PETSc.Sys.Print("WARNING: the warm-started FOM solve did not converge (|R| = {:.6e}); retrying {} "
                        "(restart {})".format(residual_norm, "from the same warm start at CFL {:g}".format(
                            self.fom_restart_cfl0) if mode == 'warm' else "from the free stream",
                            self.fom_restarts))
        sim.interpolate_solution_vector(initial_condition if mode == 'warm' else None)
        sim.u_vec.x.scatter_forward()
        saved = (sim.max_newton_iterations, getattr(sim, 'ptc_settings', None), getattr(sim, 'ptc_warm_start', None))
        if self.fom_restart_max_steps is not None:
            sim.max_newton_iterations = self.fom_restart_max_steps
        if mode == 'warm':
            # start at fom_restart_cfl0, not at the previous solve's final CFL (the failed solve left no
            # converged end state to continue from, but be explicit)
            sim.ptc_settings = {**(saved[1] or {}), 'cfl0': self.fom_restart_cfl0}
            sim.ptc_warm_start = False
        try:
            residual_norm = self._fom_solve_attempt(harvest, harvest_basis)
        finally:
            sim.max_newton_iterations = saved[0]
            if mode == 'warm':
                sim.ptc_settings, sim.ptc_warm_start = saved[1], saved[2]
        converged = bool(sim.solver_converged)
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.fom_restarts.append((self.eval_idx, mode, float(residual_norm), converged))
        PETSc.Sys.Print("FOM restart ({}) {} (|R| = {:.6e})".format(
            mode, "converged" if converged else "did NOT converge either", residual_norm))
        return residual_norm

    def _run_fom_solve(self, harvest_basis=False):
        phases_before = self._phase_snapshot()
        out = self._run_fom_solve_untimed(harvest_basis)
        self._record_phases("fom", self.eval_idx, phases_before)
        return out

    def _run_fom_solve_untimed(self, harvest_basis=False):
        # harvest_basis: False, or harvest the Jacobians of the solve for the hyper-reduction
        # comparison, with the POD basis of this evaluation (None: none)
        # Run the FOM model and output its solution

        # store pre-FOM time stamp for performance profiling
        fom_pre_time = perf_counter()

        # use the most recent converged solution as warm start
        initial_condition = self.previous_solution
        self.sim_model.interpolate_solution_vector(initial_condition)

        # solve the FOM
        # an incoming state that already meets the convergence criterion
        # needs no solver (SNES, KSP/PC, matrices): skip building it
        harvest = harvest_basis is not False
        if harvest:
            self._work_since_collection = True
        if self.sim_model.incoming_state_converged():
            residual_norm = self.sim_model.residual_vec_physical.norm()
            if harvest:
                # no Newton iterates: the Jacobian at the (converged) state alone, e.g. at the
                # baseline design of an optimization, solved before it started
                self.hyper_reduction.begin_harvest(self.sim_model, self.reduced_order_model, harvest_basis)
        else:
            self._work_since_collection = True
            self.sim_model.set_up_solver()
            integrator = getattr(self.sim_model, 'time_integrator', None)
            if initial_condition is not None and integrator is not None:
                # a converged state of a nearby design, whether the last full solve's, a reduced-order model's or a
                # trust region's center: no ramp of the CFL number from cfl0
                integrator.continue_from(initial_condition)
            residual_norm = self._fom_solve_attempt(harvest, harvest_basis)
            if self._restart_needed(initial_condition):
                residual_norm = self._fom_restart(initial_condition, harvest, harvest_basis, residual_norm)
        fom_converged = self.sim_model.solver_converged
        if harvest and fom_converged:
            # the steady Jacobian at the solution, before release_solver_memory frees the solver
            self.hyper_reduction.harvest_converged_state(self.sim_model)
        eta = self.sim_model.relative_residual_norm(residual_norm)
        solution_fom = self.sim_model.u_vec.x.petsc_vec.getArray().copy()
        if self.release_solver_memory:
            self.sim_model.release_solver(collect=self._collection_needed())

        self._log_memory("after FOM solve, before doing anything else")

        # store post-FOM time stamp for performance profiling
        fom_post_time = perf_counter()
        PETSc.Sys.Print("FOM wall time: {}".format(fom_post_time - fom_pre_time))

        with _PROF.phase("post:coefficients"):
            outputs_fom, (cd_fom, cl_fom, *cms_fom) = self._evaluate_outputs(solution_fom)
        cms_fom = tuple(cms_fom)
        self._last_fom_coefficients = (cd_fom, cl_fom) + cms_fom

        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.record_outputs("FOM", self.eval_idx, outputs_fom)
            self.data_store.FOM_walltime += [(self.eval_idx, fom_post_time - fom_pre_time)]
            self.data_store.fom_relative_residuals += [(self.eval_idx, eta)]
            self.data_store.FOM_force_coefficients += [(self.eval_idx, cd_fom, cl_fom) + cms_fom]
        PETSc.Sys.Print("FOM coefficients: c_d: {}, c_l: {}".format(cd_fom, cl_fom) + self._moment_log_string(cms_fom))
        PETSc.Sys.Print("FOM relative residual norm eta: {} (||r||: {})".format(
            eta, residual_norm))

        return solution_fom, fom_converged

    def apply_inverse_jacobian(self, input_vals, outputs, d_outputs, d_residuals, mode):
        pre_apply_inverse_jacobian_time = perf_counter()
        self._adjoint_phases_before = self._phase_snapshot()
        # Here we solve the adjoint equation when calculating derivatives for optimization
        print("starting apply_inverse_jacobian in DG_windtunnel_model...")
        self._work_since_collection = True

        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        shape_parameters = input_vals['shape_parameters'] if 'shape_parameters' in input_vals else None
        alpha = input_vals['alpha'][0]
        u_vec = outputs['u_vec'] # numpy array

        if mode == 'rev' and self._answers_from_sensitivities(input_vals, u_vec):
            # Forward mode: csdl's reverse request for this output row is
            # answered from the stored sensitivities S (computed here at the
            # first row of a design). d_residuals is passed through unchanged,
            # and compute_jacvec_product contracts it with S: no solve.
            self._linearize(input_vals, u_vec)
            self._forward_sensitivities(input_vals, u_vec)
            d_residuals['u_vec'] = np.array(d_outputs['u_vec'], dtype=np.float64, copy=True)
            self._log_adjoint("stored_fwd", pre_apply_inverse_jacobian_time)
            return

        if mode == 'fwd':
            # The tangent solve d_outputs = (dR/du)^-1 d_residuals (OpenMDAO's
            # solve_linear in fwd mode), on the KSP the forward sensitivities use
            self._linearize(input_vals, u_vec)
            rhs = np.asarray(d_residuals['u_vec'], dtype=np.float64).reshape(-1, 1)
            X, _ = self._tangent_solve(rhs, self._forward_state_key(input_vals, u_vec))
            d_outputs['u_vec'] = X[:, 0]
            return

        if mode == 'rev':
            # compute d_residual = (dr_du^-1)*d_outputs

            # apply the input mesh node motions to the mesh of the sim model
            # and set the angle of attack before constructing the weak form
            # and the corresponding solution that we are linearizing around
            if mesh_node_motions is not None:
                PETSc.Sys.Print("apply_inverse_jacobian, stepping into mesh.apply_node_motions")
                self.mesh.apply_node_motions(mesh_node_motions, design=shape_parameters)
            self.sim_model.set_angle_of_attack(alpha)
            self.sim_model.compute_weakform()
            self.sim_model.set_u_vec(u_vec)
            # for the derivative contributions of the adjoint comparisons; the full-order
            # adjoint's contribution is computed once per output row
            self._adjoint_point = (u_vec, alpha, mesh_node_motions)
            self._adjoint_rhs = d_outputs['u_vec']
            self._fom_contribution = None
            self._contribution_operators = None
            try:
                self._apply_inverse_jacobian_rev(input_vals, u_vec, alpha, mesh_node_motions, shape_parameters,
                                                 d_outputs, d_residuals, pre_apply_inverse_jacobian_time)
            finally:
                self._release_contribution_operators()
        else:
            raise ValueError("mode must be 'fwd' or 'rev', got {!r}".format(mode))

    def _apply_inverse_jacobian_rev(self, input_vals, u_vec, alpha, mesh_node_motions, shape_parameters,
                                    d_outputs, d_residuals, pre_apply_inverse_jacobian_time):
        rom = self.reduced_order_model
        adjoint = None if rom is None else rom.adjoint
        parameter_vector = self._parameter_vector(shape_parameters, alpha)
        if self._rom_adjoint_shadow:
            # rom_adjoint_shadow(): the rejected ROM's (or a hyper-reduced method's) adjoint at this,
            # the full-order, state
            method, hr = self._rom_adjoint_shadow, self.hyper_reduction
            if method == 'rom' and adjoint is not None and not adjoint.accepted and \
                    adjoint.matches_design(parameter_vector):
                with _PROF.phase("rom:adjoint"):
                    d_residuals['u_vec'] = adjoint.solve(self.sim_model, d_outputs['u_vec'])
            elif method != 'rom' and hr is not None and method in hr.prepared_methods and \
                    hr.has_operators(parameter_vector):
                with _PROF.phase("rom:adjoint"):
                    d_residuals['u_vec'], _ = hr.adjoint(method, self.sim_model, parameter_vector, d_outputs['u_vec'])
            else:
                self._rom_adjoint_shadow_failed = True
                d_residuals['u_vec'] = np.full_like(np.asarray(d_outputs['u_vec'], dtype=float), np.nan)
            return
        if adjoint is not None and adjoint.accepted and rom.sensitivity_gradients != 'full' and \
                adjoint.matches(parameter_vector, u_vec):
            # The accepted solution is the ROM's: the adjoint of its
            # projected (LSPG) equations, lifted to the full state, which
            # compute_jacvec_product then uses like the full-order one
            rom_start = perf_counter()
            with _PROF.phase("rom:adjoint"):
                if getattr(adjoint, "frozen_dual", False):
                    dual = self._match_outputs(d_outputs['u_vec'], u_vec)
                    self.sim_model.set_u_vec(u_vec)
                    d_residuals['u_vec'] = adjoint.solve(self.sim_model, d_outputs['u_vec'], dual=dual)
                else:
                    d_residuals['u_vec'] = adjoint.solve(self.sim_model, d_outputs['u_vec'])
            rom_walltime = perf_counter() - rom_start
            self._log_adjoint("rom", pre_apply_inverse_jacobian_time)
            psi_fom = None
            if self.compute_all_adjoint_errors:
                # after the ROM adjoint's own timing; d_residuals is not touched
                psi_fom = self._log_adjoint_error(input_vals, u_vec, alpha, mesh_node_motions,
                                                  d_outputs, d_residuals['u_vec'], rom_walltime)
            self._hyper_reduced_adjoints(input_vals, u_vec, alpha, mesh_node_motions, d_outputs,
                                         parameter_vector, psi_fom, d_residuals['u_vec'])
            return

        # the full-order adjoint is the optimizer's, as without a ROM (sensitivity_gradients='full': also at
        # the ROM's solution)
        self._fom_adjoint(input_vals, u_vec, alpha, mesh_node_motions, d_outputs, d_residuals,
                          pre_apply_inverse_jacobian_time)
        self._add_adjoint_snapshot(parameter_vector, d_residuals['u_vec'])
        if rom is not None and rom.test_space == 'frozen':
            # the frozen duals of a freeze at this design: this row's adjoint with the combination of outputs
            # it belongs to (the freeze recovers the outputs' own duals from the rows')
            match = self._match_outputs(d_outputs['u_vec'], u_vec)
            self.sim_model.set_u_vec(u_vec)
            if match:
                rom.record_full_order_adjoint(parameter_vector, match,
                                              np.asarray(d_residuals['u_vec'], dtype=float))
        psi_rom = None
        if (self.compute_all_adjoint_errors and adjoint is not None and not adjoint.accepted
                and adjoint.matches_design(parameter_vector)):
            # a rejected ROM: its adjoint, evaluated at this (the full-order) state, against
            # the full-order adjoint just computed; d_residuals is not touched
            psi_rom = self._log_rejected_rom_adjoint_error(adjoint, d_outputs, d_residuals['u_vec'])
        self._hyper_reduced_adjoints(input_vals, u_vec, alpha, mesh_node_motions, d_outputs,
                                     parameter_vector, d_residuals['u_vec'], psi_rom)

    def _add_adjoint_snapshot(self, parameter_vector, psi):
        """The optimizer's full-order adjoint psi of this output row as a ROM snapshot
        (ReducedOrderModel adjoint_snapshots), at a design the FOM solved and converged, whose
        state snapshot the ROM holds. Collective."""
        rom = self.reduced_order_model
        if rom is None or rom.adjoint_snapshots is None:
            return
        fom = self._fom_design
        if fom is None or not fom[1] or not np.array_equal(parameter_vector, fom[0]):
            return
        eval_idx, row = self.eval_idx - 1, self._current_adjoint_row
        with self._phase_record("adjoint_snapshot", eval_idx):
            added = rom.add_adjoint_snapshot(self.sim_model, parameter_vector, row, psi)
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.adjoint_snapshots += [(eval_idx, row, bool(added), rom.n_adjoint_snapshots)]

    def _fom_adjoint(self, input_vals, u_vec, alpha, mesh_node_motions, d_outputs, d_residuals,
                     start_time, log=True):
        """The full-order adjoint psi = (dR/dU)^-T d_outputs['u_vec'] at the model's current
        state, written to d_residuals['u_vec']. log=False leaves it out of data_store.adjoint_solves
        (the reference solve of compute_all_adjoint_errors)."""
        if self.sim_model.has_condensed_jacobian:
            self._condensed_adjoint(d_outputs, d_residuals,
                                    self._adjoint_state_key(u_vec, alpha, mesh_node_motions))
            if self.release_solver_memory:
                self.sim_model.release_solver()
            PETSc.garbage_cleanup()
            if log:
                self._log_adjoint("fom", start_time)
            return

        with _PROF.phase("assemble:adjoint_jacobian"):
            self._drdu_mat = self.sim_model.assemble_dRdu_mat()
        if not hasattr(self, '_d_output_petsc'):
            self._d_output_petsc = self._drdu_mat.createVecLeft()
            self._d_residual_petsc = self._drdu_mat.createVecLeft()
            self._F_form = dolfinx.fem.form(self.sim_model.F)
            self._residual_vec_petsc = dolfinx.fem.petsc.create_vector(
                dolfinx.fem.extract_function_spaces(self._F_form))

        with self._residual_vec_petsc.localForm() as loc:
            loc.set(0.0)
        dolfinx.fem.petsc.assemble_vector(self._residual_vec_petsc, self._F_form)
        self._residual_vec_petsc.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        PETSc.Sys.Print("max residual entry: {}".format(self._residual_vec_petsc.max()[1]))
        residual_norm = self._residual_vec_petsc.norm()
        PETSc.Sys.Print("forward eval residual norm: {}".format(residual_norm))

        # (no assembly here any more: assemble_dRdu_mat above already
        # returns the matrix assembled. It hands back the same cached
        # Mat object every call, so the KSP's operator reference below
        # stays valid.)
        if not hasattr(self, '_adj_solver'):
            self._adj_solver = PETSc.KSP().create(self.mesh.mesh.comm)
            self._adj_solver.setOperators(self._drdu_mat)
            self._adj_solver.setOptionsPrefix("adj_")

            # define the adjoint solver settings
            self.sim_model.apply_krylov_solver_settings(
                self._adj_solver, max_it=self.linear_solver_max_it,
                gmres_restart=200,
                monitor_convergence=False,
                rtol=self.linear_solver_rtol,
                atol=self.linear_solver_atol)

        set_petsc_vec_array(self._d_output_petsc, d_outputs['u_vec'])

        # solve the transposed linear system and output the solution
        pre_solve = perf_counter()
        with _PROF.phase("solve:adjoint"):
            self._adj_solver.solveTranspose(self._d_output_petsc, self._d_residual_petsc)
            self._record_derivative_time("linear_solve", perf_counter() - pre_solve)

        rnorm = self._adj_solver.getResidualNorm()
        PETSc.Sys.Print("adj_ solve: {} iterations, residual norm {} [{}]".format(
            self._adj_solver.getIterationNumber(), rnorm,
            ksp_converged_reason_name(self._adj_solver.getConvergedReason())))

        if rnorm > self.linear_residual_accept_limit:
            raise ValueError(
                "apply_inverse_jacobian residual norm is too high: {:.6e} > "
                "linear_residual_accept_limit {:.1e}".format(
                    rnorm, self.linear_residual_accept_limit))

        PETSc.Sys.Print("d_residual norm: {}".format(self._d_residual_petsc.norm()))

        if mesh_node_motions is not None:
            PETSc.Sys.Print("mesh_node_motions min, max: {}, {}".format(mesh_node_motions.min(), mesh_node_motions.max()))
            PETSc.Sys.Print("shape parameters: {}".format(input_vals['shape_parameters']))
        PETSc.Sys.Print("alpha: {}".format(np.degrees(alpha)))

        d_residuals['u_vec'] = self._d_residual_petsc.getArray()

        PETSc.garbage_cleanup()

        if log:
            self._log_adjoint("fom", start_time)

    def _log_adjoint_error(self, input_vals, u_vec, alpha, mesh_node_motions, d_outputs, psi_rom,
                           rom_walltime):
        """The accepted ROM's adjoint psi_rom against the full-order adjoint at the same state,
        design and right-hand side (the reference solve is not part of data_store.adjoint_solves;
        its phases are recorded as 'adjoint_fom_reference'). Collective."""
        scratch = {}
        phases_before = self._phase_snapshot()
        try:
            self._fom_adjoint(input_vals, u_vec, alpha, mesh_node_motions, d_outputs, scratch,
                              perf_counter(), log=False)
        except ValueError as exc:
            # a diagnostic must not stop the optimization
            PETSc.Sys.Print("adjoint error: the full-order reference adjoint failed: {}".format(exc))
            return None
        self._record_phases("adjoint_fom_reference", self.eval_idx - 1, phases_before)
        # copy: the plain full-order path returns a view of a PETSc vector the next solve reuses
        psi_fom = np.array(scratch['u_vec'], dtype=float)
        self._record_adjoint_error(psi_rom, psi_fom, True, rom_walltime)
        return psi_fom

    def _log_rejected_rom_adjoint_error(self, adjoint, d_outputs, psi_fom):
        """The adjoint of a rejected ROM solve against the full-order adjoint psi_fom that the
        optimizer uses, both at the model's current state (the full-order solution). The reduced
        adjoint only needs the Jacobian there and the basis and weights of the rejected solve
        (built before this design's snapshot was added). Its phases are recorded as
        'adjoint_rom_reference'. Collective."""
        phases_before = self._phase_snapshot()
        start = perf_counter()
        try:
            with _PROF.phase("rom:adjoint"):
                psi_rom = adjoint.solve(self.sim_model, d_outputs['u_vec'])
        except ValueError as exc:
            PETSc.Sys.Print("adjoint error: the reduced adjoint of the rejected ROM solve failed: {}".format(exc))
            return None
        walltime = perf_counter() - start
        self._record_phases("adjoint_rom_reference", self.eval_idx - 1, phases_before)
        self._record_adjoint_error(psi_rom, psi_fom, False, walltime)
        try:
            self._log_output_correction(adjoint, psi_rom, psi_fom)
        except Exception as exc:
            # a diagnostic must not stop the optimization
            PETSc.Sys.Print("output correction: failed: {!r}".format(exc))
        try:
            self._log_first_order_correction()
        except Exception as exc:
            PETSc.Sys.Print("first-order correction: failed: {!r}".format(exc))
        return psi_rom

    def _log_first_order_correction(self):
        """
        First-order model management (data_store.first_order_corrections): the ROM derivative of this
        output row corrected by the ROM's derivative error at the previous design with a full-order
        derivative, mu_0, as a trust-region method corrects its model's gradient at the centre:
        dJ_rom(mu) + (dJ_fom - dJ_rom)(mu_0). Here every design with a rejected ROM is such a mu_0 for the
        next. The derivative error is that of the contributions (dR/dinput)^T psi (dJ/dinput =
        df/dinput|_u - (dR/dinput)^T psi), so the corrected contribution is c_rom(mu) + (c_fom -
        c_rom)(mu_0). Collective.
        """
        comm = self.mesh.mesh.comm
        c_rom, c_fom = self._rom_contributions
        eval_idx, row = self.eval_idx - 1, self._current_adjoint_row
        err = {k: np.atleast_1d(np.asarray(c_fom[k], dtype=float) - np.asarray(c_rom[k], dtype=float)).copy()
               for k in c_fom}
        store = getattr(self, "_first_order_points", None)
        if store is None:
            store = self._first_order_points = {}
        prev = store.get(row)
        store[row] = (eval_idx, err, {k: np.atleast_1d(np.asarray(c_fom[k], dtype=float)).copy() for k in c_fom})
        if prev is None or prev[0] == eval_idx:
            return

        def norm(key, v):
            return float(abs(v[0])) if key == 'alpha' else float(np.sqrt(comm.allreduce(float(v @ v), op=MPI.SUM)))
        errors = {}
        for k in err:
            ref = norm(k, np.atleast_1d(c_fom[k]))
            corrected = norm(k, err[k] - prev[1][k])
            # for comparison: the uncorrected ROM, and mu_0's full-order derivative reused as it is
            stale = norm(k, np.atleast_1d(c_fom[k]) - prev[2][k])
            errors[k] = tuple(v / ref if ref > 0.0 else np.nan for v in (corrected, norm(k, err[k]), stale))
            errors[k] = (corrected,) + errors[k]
        if comm.Get_rank() == 0:
            self.data_store.first_order_corrections += [(eval_idx, row, prev[0], errors)]
        PETSc.Sys.Print("first-order correction (output row {}, from design {}): derivative contributions relative "
                        "error {} (uncorrected {}; design {}'s full-order ones {})".format(
                            row, prev[0], ", ".join("{} {:.3e}".format(k, e[1]) for k, e in errors.items()),
                            ", ".join("{} {:.3e}".format(k, e[2]) for k, e in errors.items()), prev[0],
                            ", ".join("{} {:.3e}".format(k, e[3]) for k, e in errors.items())))

    def _log_output_correction(self, adjoint, psi_rom, psi_fom):
        """The dual-weighted residual correction of this output row at the rejected ROM solution
        (data_store.output_corrections). Collective."""
        comm = self.mesh.mesh.comm
        u_fom = np.asarray(self._adjoint_point[0], dtype=float)
        u_rom = adjoint.solution
        eval_idx, row = self.eval_idx - 1, self._current_adjoint_row
        cache = getattr(self, "_rom_residual_cache", None)
        if cache is None or cache[0] != eval_idx:
            # R(u_r), once per design
            self._rom_residual_cache = cache = (eval_idx, self._residual_at(u_rom, u_fom))
        r_rom = cache[1]

        def dot(a, b):
            return comm.allreduce(float(np.dot(a, b)), op=MPI.SUM)
        g = np.asarray(self._adjoint_rhs, dtype=float)
        dual = getattr(adjoint, "last_dual", None)
        record = (dot(g, u_rom - u_fom), -dot(psi_fom, r_rom), -dot(psi_rom, r_rom),
                  np.nan if dual is None else -dot(dual, r_rom))
        if comm.Get_rank() == 0:
            self.data_store.output_corrections += [(eval_idx, row) + tuple(float(v) for v in record)]
        PETSc.Sys.Print("output correction (output row {}): ROM output error to first order {:.3e}; corrected "
                        "with the full-order adjoint {:.3e}, the ROM adjoint {:.3e}, the dual ROM adjoint {:.3e}".format(
                            row, record[0], record[0] + record[1], record[0] + record[2], record[0] + record[3]))

    def _residual_at(self, state, restore):
        """This rank's owned entries of the steady residual R(state) on the current mesh and angle
        of attack; the model is put back at `restore` (owned entries) afterwards. Collective."""
        model = self.sim_model
        with self._uncached_derived_fields():
            try:
                model.set_u_vec(state)
                if hasattr(model, "update_derived_fields"):
                    model.update_derived_fields()
                model.set_up_solver()
                b = model.problem._b.duplicate()
                with model.steady_residual():
                    model.problem.F(model.u_vec.x.petsc_vec, b)
                r = np.array(b.getArray(readonly=True)[:len(state)], copy=True)
                b.destroy()
            finally:
                model.set_u_vec(restore)
                if hasattr(model, "update_derived_fields"):
                    model.update_derived_fields()
        return r

    def _hyper_reduced_adjoints(self, input_vals, u_vec, alpha, mesh_node_motions, d_outputs,
                                parameter_vector, psi_fom, psi_rom):
        """
        The hyper-reduced adjoints of the comparison (if it solved this design), at the
        optimizer's state and right-hand side, recorded against the full-order adjoint
        psi_fom (solved here, as 'adjoint_fom_reference', when None) and the ROM adjoint
        psi_rom (None: there is none to compare with) in data_store.<m>_adjoint_errors.
        d_residuals is not touched. Collective.
        """
        hr = self.hyper_reduction
        if hr is None or not hr.has_operators(parameter_vector) or not hr.prepared_methods:
            return
        comm = self.mesh.mesh.comm
        if psi_fom is None:
            scratch = {}
            try:
                with self._phase_record("adjoint_fom_reference", self.eval_idx - 1):
                    self._fom_adjoint(input_vals, u_vec, alpha, mesh_node_motions, d_outputs, scratch,
                                      perf_counter(), log=False)
            except ValueError as exc:
                PETSc.Sys.Print("hyper-reduced adjoint errors: the full-order reference adjoint failed: {}".format(exc))
                return
            psi_fom = scratch['u_vec']
        psi_fom = np.array(psi_fom, dtype=float)
        psi_rom = None if psi_rom is None else np.array(psi_rom, dtype=float)

        def norm(x):
            return np.sqrt(comm.allreduce(float(x @ x), op=MPI.SUM))

        fom_norm = norm(psi_fom)
        rom_norm = None if psi_rom is None else norm(psi_rom)
        eval_idx, row = self.eval_idx - 1, self._current_adjoint_row
        model = self.sim_model
        try:
            for m in hr.prepared_methods:
                self._hyper_reduced_adjoint(hr, m, parameter_vector, d_outputs, psi_fom, psi_rom, fom_norm,
                                            rom_norm, eval_idx, row)
        finally:
            # the optimizer's state, which compute_jacvec_product linearizes about
            model.set_u_vec(u_vec)
            model.update_derived_fields()

    def _hyper_reduced_adjoint(self, hr, m, parameter_vector, d_outputs, psi_fom, psi_rom, fom_norm, rom_norm,
                               eval_idx, row):
        """Method m's adjoint, linearized about its own solution (consistent with its forward
        solve), and its errors against the full-order and ROM adjoints and contributions. Leaves
        the model at that solution. Collective."""
        comm = self.mesh.mesh.comm

        def norm(x):
            return np.sqrt(comm.allreduce(float(x @ x), op=MPI.SUM))

        state = hr.solution(m)
        if state is None or not comm.allreduce(bool(np.all(np.isfinite(state))), op=MPI.LAND):
            return
        with self._uncached_derived_fields():
            self._hyper_reduced_adjoint_at(hr, m, state, parameter_vector, d_outputs, psi_fom, psi_rom, fom_norm,
                                           rom_norm, eval_idx, row, norm)

    @contextlib.contextmanager
    def _uncached_derived_fields(self):
        """
        Within this block the derived fields do not use their Jacobian cache
        (set_adjoint_options(cache_jacobians=True)): for evaluations at a state other than the
        optimizer's (a hyper-reduced solution). The cache is keyed by state and released when
        another state asks for it, which would destroy the matrices that operators cached for the
        optimizer's state still hold (compute_jacvec_product's dR/dx with cache_jacvec_operators):
        a segmentation fault in its next use. Uncached, those evaluations build and free their own.
        """
        rec = getattr(self.sim_model, "reconstruction", None)
        saved = None if rec is None else rec.cache_jacobians
        if rec is not None:
            rec.cache_jacobians = False
        try:
            yield
        finally:
            if rec is not None:
                rec.cache_jacobians = saved

    def _hyper_reduced_adjoint_at(self, hr, m, state, parameter_vector, d_outputs, psi_fom, psi_rom, fom_norm,
                                  rom_norm, eval_idx, row, norm):
        comm = self.mesh.mesh.comm
        self.sim_model.set_u_vec(state)
        try:
            with self._phase_record("adjoint_" + m, eval_idx):
                psi, walltime = hr.adjoint(m, self.sim_model, parameter_vector, d_outputs['u_vec'])
        except ValueError as exc:
            PETSc.Sys.Print("{} adjoint failed: {}".format(m.upper(), exc))
            return
        abs_err = norm(psi - psi_fom)
        rel_err = abs_err / fom_norm if fom_norm > 0.0 else np.nan
        rel_rom = np.nan if psi_rom is None or not rom_norm > 0.0 else norm(psi - psi_rom) / rom_norm
        scale = self._dual_norm_scale()
        rel_dual = np.nan if scale is None else norm(scale * (psi - psi_fom)) / norm(scale * psi_fom)
        contribution = self._contribution_errors(psi, psi_fom, psi_rom, state=state)
        if comm.Get_rank() == 0:
            getattr(self.data_store, m + "_adjoint_errors").append(
                (eval_idx, row, float(abs_err), float(rel_err), float(rel_rom), float(walltime), float(rel_dual)))
            getattr(self.data_store, m + "_adjoint_derivative_errors").append((eval_idx, row, contribution))
        PETSc.Sys.Print("{} adjoint error (output row {}): |psi - psi_fom| = {:.3e}, relative {:.3e} (in the dual "
                        "norm {:.3e}); relative to the ROM adjoint {:.3e}; {:.3f} s; derivative contributions: {}".format(
                            m.upper(), row, abs_err, rel_err, rel_dual, rel_rom, walltime,
                            self._contribution_string(contribution)))

    def _record_adjoint_error(self, psi_rom, psi_fom, rom_accepted, rom_walltime):
        """(eval_idx, output row, ||psi_rom - psi_fom||_2, that relative to ||psi_fom||_2,
        ||psi_fom||_2, whether the ROM solve was accepted, wall time of the reduced adjoint
        solve) in data_store.adjoint_errors. The row is the order of the adjoint solves within
        the evaluation, i.e. of CSDL's derivative rows. Collective."""
        # copy: the plain full-order path returns a view of a PETSc vector the next solve reuses
        psi_fom = np.array(psi_fom, dtype=float)
        comm = self.mesh.mesh.comm
        diff = comm.allreduce(float(np.sum((np.asarray(psi_rom) - psi_fom)**2)), op=MPI.SUM)
        ref = comm.allreduce(float(psi_fom @ psi_fom), op=MPI.SUM)
        abs_err, fom_norm = np.sqrt(diff), np.sqrt(ref)
        rel_err = abs_err / fom_norm if fom_norm > 0.0 else np.nan
        eval_idx, row = self.eval_idx - 1, self._current_adjoint_row
        contribution = self._contribution_errors(psi_rom, psi_fom)
        # the ROM adjoint's, before _log_adjoint_space computes others (_log_first_order_correction)
        self._rom_contributions = self._last_contributions
        self._last_reduced_adjoint = psi_rom
        if comm.Get_rank() == 0:
            self.data_store.adjoint_errors += [(eval_idx, row, float(abs_err), float(rel_err), float(fom_norm),
                                                bool(rom_accepted), float(rom_walltime))]
            self.data_store.adjoint_derivative_errors += [(eval_idx, row, bool(rom_accepted), contribution)]
        PETSc.Sys.Print("{} ROM adjoint error (output row {}): |psi_rom - psi_fom| = {:.3e}, relative {:.3e}; "
                        "derivative contributions: {}".format(
                            "accepted" if rom_accepted else "rejected", row, abs_err, rel_err,
                            self._contribution_string(contribution)))
        self._log_adjoint_space(self.reduced_order_model.adjoint, psi_fom, rel_err, rom_accepted)

    def _log_adjoint_space(self, adjoint, psi_fom, rel_err, rom_accepted):
        """
        Where the ROM adjoint's error comes from: the relative 2-norm distance of psi_fom to the
        space the reduced adjoint lies in (no reduced adjoint there can be closer), to the
        adjoint basis it holds and to all adjoint snapshot data the ROM keeps (the span of the
        adjoint snapshot matrix, truncated at adjoint_max_rank), the condition number of the
        reduced adjoint matrix and the derivative contributions of the best approximation (the
        projection of psi_fom onto that space). The ratio of the adjoint's error to the first
        distance is what the reduced solve adds to the approximation error. In
        data_store.adjoint_space_errors. Collective.
        """
        spaces = getattr(adjoint, "spaces", None)
        if spaces is None or getattr(adjoint, "condition_number", None) is None:
            return
        comm = self.mesh.mesh.comm
        test, adjoint_part = spaces()
        rom = self.reduced_order_model
        # the stored adjoint data
        stored = rom.stored_adjoint_subspace()
        psi_fom = np.asarray(psi_fom, dtype=float)
        bs = self.sim_model.u_vec.x.block_size
        eval_idx, row = self.eval_idx - 1, self._current_adjoint_row
        record = [eval_idx, row, bool(rom_accepted), float(adjoint.condition_number)]
        # in the 2-norm, and in the ROM's dual norm (W^-1 = D^2, the adjoint POD's inner product,
        # which balances the components: a component's adjoint scales as 1 / its residual scale)
        for name, scale in (("2-norm", None), ("dual norm", self._dual_norm_scale())):
            if name != "2-norm" and scale is None:
                record.append(None)
                continue

            def scaled(X):
                return None if X is None else (X if scale is None else
                                                (scale[:, None] * X if X.ndim == 2 else scale * X))
            x = scaled(psi_fom)
            dist_test, best = subspace_distance(comm, scaled(test), x)
            dist_adjoint = np.nan if adjoint_part is None else subspace_distance(comm, scaled(adjoint_part), x)[0]
            dist_stored = np.nan if stored is None else subspace_distance(comm, scaled(stored), x)[0]
            psi_rom = self._last_reduced_adjoint
            solve_err = np.nan
            if psi_rom is not None:
                d = scaled(np.asarray(psi_rom, dtype=float)) - x
                solve_err = np.sqrt(comm.allreduce(float(d @ d), op=MPI.SUM)
                                    / max(comm.allreduce(float(x @ x), op=MPI.SUM), 1e-300))
            # the best approximation in this norm, in the state layout, and its contributions
            best_psi = best if scale is None else best / scale
            contribution = self._contribution_errors(best_psi, psi_fom)
            # per state variable (the components of the blocked state): its share of |psi_fom|^2 and
            # of |psi_fom - best|^2 (the part no reduced adjoint in the space has), in this norm
            shares = []
            for v in (x, x - best):
                per = comm.allreduce(np.sum(v.reshape(-1, bs)**2, axis=0), op=MPI.SUM)
                shares.append(tuple(float(s) for s in per / max(per.sum(), 1e-300)))
            record.append(dict(space=float(dist_test), adjoint_basis=float(dist_adjoint), stored=float(dist_stored),
                               solve=float(solve_err), best_contributions=contribution, shares=shares[0],
                               misfit_shares=shares[1]))
            PETSc.Sys.Print("ROM adjoint space (output row {}, {}): relative distance of psi_fom to the reduced "
                            "adjoint space {:.3e} (the solve gives {:.3e}, x{:.2g}), to the adjoint basis {:.3e}, "
                            "to the stored adjoint snapshots {:.3e}; reduced matrix condition {:.3e}; derivative "
                            "contributions of the best approximation: {}; share of |psi_fom|^2 per state variable "
                            "{}, of the best approximation's misfit {}".format(
                                row, name, dist_test, solve_err,
                                solve_err / dist_test if dist_test > 0.0 else np.nan, dist_adjoint, dist_stored,
                                adjoint.condition_number, self._contribution_string(contribution),
                                np.round(shares[0], 4), np.round(shares[1], 4)))
        try:
            record.append(self._min_residual_adjoint(adjoint, test, psi_fom, row, adjoint_part))
        except Exception as exc:
            # a diagnostic must not stop the optimization
            PETSc.Sys.Print("ROM adjoint space: the minimum-residual comparison failed: {!r}".format(exc))
            record.append(None)
        if comm.Get_rank() == 0:
            self.data_store.adjoint_space_errors += [tuple(record)]

    def _min_residual_adjoint(self, adjoint, test, psi_fom, row, adjoint_part=None):
        """
        For comparison with the reduced adjoint: the minimum-residual adjoint over the same space,
        psi = T z minimizing ||D (A^T T z - g)||, T an orthonormal basis of the space, g the adjoint's
        right-hand side, A the Jacobian at the reduced adjoint's linearization point (A^T T formed
        once per reduced adjoint, for all its output rows) and D the state scales (W^-1/2). Not the
        derivative of the reduced solve, but what a stable solve on that space gives. Returns {'dual': relative error in the dual norm, '2-norm': in the
        2-norm, 'contributions': as adjoint_derivative_errors, 'singular_values': those of D A^T T}.
        With adjoint_part (the adjoint basis Psi in the space, e.g. the hybrid test space's adjoint
        block) the same over span(Psi) alone, under 'adjoint_basis': whether the rest of the space
        (the hybrid's state test directions S^2 A V_s) makes the least-squares adjoint worse.
        Collective.
        """
        comm = self.mesh.mesh.comm
        scale = self._dual_norm_scale()
        d = np.ones_like(psi_fom) if scale is None else scale
        model = self.sim_model
        cache = getattr(self, "_min_residual_cache", None)
        if cache is None or cache[0] is not adjoint:
            # A^T T at this state (the reduced adjoint's linearization point), once per reduced
            # adjoint; the solver may have been released since its factorization
            if model.problem is None:
                model.set_up_solver()
            with model.steady_residual():
                model.problem.J(model.u_vec.x.petsc_vec, model.problem._A)
            A = model.problem._A
            T = orthonormal_columns(comm, np.asarray(test, dtype=float))
            x, y = A.createVecLeft(), A.createVecRight()
            ATT = np.empty_like(T)
            for j in range(T.shape[1]):
                x.array[:] = T[:, j]
                A.multTranspose(x, y)
                ATT[:, j] = y.array
            x.destroy()
            y.destroy()
            Q, R = tsqr(comm, d[:, None] * ATT)
            sub = None
            if adjoint_part is not None and adjoint_part.shape[1] > 0:
                # span(Psi) within the space: T_a = T C, C the coordinates of an orthonormal basis of
                # span(Psi), so A^T T_a = (A^T T) C without more products with A^T
                C = comm.allreduce(T.T @ orthonormal_columns(comm, np.asarray(adjoint_part, dtype=float)),
                                   op=MPI.SUM)
                sub = (T @ C,) + tuple(tsqr(comm, d[:, None] * (ATT @ C)))
            self._min_residual_cache = cache = (adjoint, (T, Q, R), sub)
        _, full, sub = cache
        g = np.asarray(self._adjoint_rhs, dtype=float)

        def rel(v, w):
            return np.sqrt(comm.allreduce(float((v - w) @ (v - w)), op=MPI.SUM)
                           / max(comm.allreduce(float(w @ w), op=MPI.SUM), 1e-300))

        def least_squares(T, Q, R):
            psi = T @ sp_la.solve_triangular(R, comm.allreduce(Q.T @ (d * g), op=MPI.SUM), lower=False)
            return {'dual': float(rel(d * psi, d * psi_fom)), '2-norm': float(rel(psi, psi_fom)),
                    'contributions': self._contribution_errors(psi, psi_fom),
                    'singular_values': np.linalg.svd(R, compute_uv=False)}
        out = least_squares(*full)
        PETSc.Sys.Print("ROM adjoint space (output row {}): the minimum-residual adjoint over the same space has "
                        "relative error {:.3e} (dual norm), {:.3e} (2-norm); derivative contributions: {}".format(
                            row, out['dual'], out['2-norm'], self._contribution_string(out['contributions'])))
        if sub is not None:
            out['adjoint_basis'] = least_squares(*sub)
            sv, sva = out['singular_values'], out['adjoint_basis']['singular_values']
            PETSc.Sys.Print("ROM adjoint space (output row {}): the minimum-residual adjoint over the adjoint basis "
                            "alone ({} of {} directions) has relative error {:.3e} (dual norm), {:.3e} (2-norm); "
                            "derivative contributions: {}; singular values of D A^T T: space {:.2e} .. {:.2e}, "
                            "adjoint basis {:.2e} .. {:.2e}".format(
                                row, sva.size, sv.size, out['adjoint_basis']['dual'], out['adjoint_basis']['2-norm'],
                                self._contribution_string(out['adjoint_basis']['contributions']),
                                sv.max(), sv.min(), sva.max(), sva.min()))
        return out

    def _dual_norm_scale(self):
        """This rank's entries of W^-1/2 = D (the square root of the ROM's dual weight), None
        without a state scaling."""
        rom = self.reduced_order_model
        if rom is None or rom.W is None:
            return None
        return 1.0 / np.sqrt(rom.W.w.getArray(readonly=True))

    def _derivative_contributions(self, psis, state=None):
        """
        The contributions of the adjoints `psis` (owned entries) to the derivative of an
        output: (dR/dinput)^T psi for every input of the model at the linearization point of
        the current adjoint call, as compute_jacvec_product forms them: {'alpha': float,
        'mesh_node_motions': this rank's owned entries in the mesh coordinate space} (the
        latter with mesh node motions). dR/dalpha and dR/dx are built once for all of them.
        With `state` (owned entries), at that state instead (operators built and freed here).
        Collective.
        """
        u_vec, alpha, mesh_node_motions = self._adjoint_point
        m = self.sim_model
        comm = self.mesh.mesh.comm
        if state is not None:
            # another linearization point (a hyper-reduced solution): its own operators, freed below
            ops = self._contribution_operators_at(state, mesh_node_motions)
            try:
                return self._apply_contribution_operators(ops, psis)
            finally:
                self._destroy_contribution_operators(ops)
        if self._contribution_operators is None:
            # dR/dalpha and dR/dx at the adjoint's linearization point, kept for the rest of the
            # adjoint call (released at its end)
            self._contribution_operators = self._contribution_operators_at(u_vec, mesh_node_motions)
        return self._apply_contribution_operators(self._contribution_operators, psis)

    def _contribution_operators_at(self, state, mesh_node_motions):
        m = self.sim_model
        local_size = m.u_vec.x.petsc_vec.local_size
        dr_dalpha = np.array(m.assemble_dRdalpha_vec(state).getArray()[:local_size], copy=True)
        dr_dxmesh = None if mesh_node_motions is None else m.compute_dRdxmesh_mat(state, self.mesh.coordinate_space)
        return dr_dalpha, dr_dxmesh

    def _apply_contribution_operators(self, ops, psis):
        comm = self.mesh.mesh.comm
        dr_dalpha, dr_dxmesh = ops
        out = [{'alpha': comm.allreduce(float(np.dot(dr_dalpha, psi)), op=MPI.SUM)} for psi in psis]
        if dr_dxmesh is not None:
            x, y = dr_dxmesh.createVecLeft(), dr_dxmesh.createVecRight()
            for o, psi in zip(out, psis):
                set_petsc_vec_array(x, psi)
                y.set(0.0)
                dr_dxmesh.multTranspose(x, y)
                o['mesh_node_motions'] = y.getArray().copy()
            x.destroy()
            y.destroy()
        return out

    def _release_contribution_operators(self):
        ops, self._contribution_operators = getattr(self, "_contribution_operators", None), None
        self._destroy_contribution_operators(ops)

    def _destroy_contribution_operators(self, ops):
        if ops is not None and ops[1] is not None and self.sim_model.derived_fields:
            # a fresh chained operator (as compute_jacvec_product's uncached one)
            destroy_chained_operator(ops[1])

    def _contribution_errors(self, psi, psi_fom, psi_rom=None, state=None):
        """
        {input: (|c - c_fom|, relative to |c_fom|, |c_fom|, |c - c_rom| / |c_rom|)} with c,
        c_fom and c_rom the derivative contributions (_derivative_contributions) of the
        adjoint psi, of the full-order adjoint psi_fom (computed once per output row) and of
        the ROM adjoint psi_rom (None: nan), c at `state` (None: the adjoint's linearization
        point; a hyper-reduced adjoint's is its own solution) and c_fom, c_rom at the adjoint's
        linearization point. Norms are 2-norms over the input (for alpha, the absolute value). This, not the distance between the adjoint vectors, is the error a
        reduced adjoint puts into the derivative. Collective.
        """
        comm = self.mesh.mesh.comm
        with self._phase_record("adjoint_contributions", self.eval_idx - 1):
            row = self._current_adjoint_row
            if self._fom_contribution is None or self._fom_contribution[0] != row:
                self._fom_contribution = (row, self._derivative_contributions([np.asarray(psi_fom, dtype=float)])[0])
            c_fom = self._fom_contribution[1]
            psi = np.asarray(psi, dtype=float)
            c_rom = None if psi_rom is None else \
                self._derivative_contributions([np.asarray(psi_rom, dtype=float)])[0]
            c = self._derivative_contributions([psi], state=state)[0]
        # the ROM adjoint's are kept by _record_adjoint_error for _log_first_order_correction
        self._last_contributions = (c, c_fom)

        def norm(key, v):
            v = np.atleast_1d(v)
            return float(abs(v[0])) if key == 'alpha' else float(np.sqrt(comm.allreduce(float(v @ v), op=MPI.SUM)))

        errors = {}
        for key in c_fom:
            ref = norm(key, c_fom[key])
            diff = norm(key, np.atleast_1d(c[key]) - np.atleast_1d(c_fom[key]))
            if c_rom is None:
                vs_rom = np.nan
            else:
                rom_norm = norm(key, c_rom[key])
                vs_rom = norm(key, np.atleast_1d(c[key]) - np.atleast_1d(c_rom[key])) / rom_norm \
                    if rom_norm > 0.0 else np.nan
            errors[key] = (diff, diff / ref if ref > 0.0 else np.nan, ref, float(vs_rom))
        return errors

    @staticmethod
    def _contribution_string(errors):
        return ", ".join("{} relative {:.3e}".format(k, e[1]) for k, e in errors.items())

    def _record_derivative_time(self, phase, seconds):
        """One entry (eval_idx, phase, seconds) of data_store.derivative_times (rank 0; see DataStore for the
        phases)."""
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.derivative_times.append((self.eval_idx - 1, phase, float(seconds)))

    def _log_adjoint(self, kind, start_time):
        # which adjoint ('rom' or 'fom') the derivative of the last evaluation
        # used, and its wall time; 'stored_fwd' is a request answered from the
        # forward sensitivities (its time includes computing them, at the first
        # request of a design)
        walltime = perf_counter() - start_time
        eval_idx = self.eval_idx - 1
        self._current_adjoint_row = self._adjoint_row[1] if self._adjoint_row[0] == eval_idx else 0
        self._adjoint_row = (eval_idx, self._current_adjoint_row + 1)
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.adjoint_solves += [(eval_idx, kind, walltime)]
        self._record_phases("adjoint_" + kind, self.eval_idx - 1, self._adjoint_phases_before)
        self._record_derivative_time("apply_inverse_jacobian", walltime)
        PETSc.Sys.Print("apply_inverse_jacobian total time ({} adjoint): {}".format(kind, walltime))

    def _condensed_adjoint(self, d_outputs, d_residuals, state_key):
        """The adjoint solve for a model whose dR/dU is a condensed product
        (a reconstructed gradient): the model's own transposed linearized
        solve (CompressibleEulerModel.linearized_solver). The transposed
        matrix and the preconditioned KSP are built once per state and reused
        by the adjoint solves of all outputs at it."""
        if self._adjoint_cache_matches(state_key):
            PETSc.Sys.Print("adj_: reusing the transposed Jacobian and preconditioner of this state")
        else:
            self._release_adjoint_cache()
            if self.release_solver_memory:
                # free queued PETSc objects before the large assembly
                gc.collect()
                PETSc.garbage_cleanup(self.mesh.mesh.comm)
            # the condensed dR/dU is freed once its transposes exist: only they are used from then on
            with _PROF.phase("setup:adjoint_solver"):
                ksp = self.sim_model.linearized_solver(
                    transpose=True, prefix="adj_", rtol=self.linear_solver_rtol,
                    atol=self.linear_solver_atol, max_it=self.linear_solver_max_it,
                    release_operands=True, matrix_free=self.adjoint_matrix_free,
                    ksp_options=self.adjoint_ksp_options, pc_operator=self.adjoint_preconditioner_operator)
            self._adjoint_cache = {'key': state_key, 'ksp': ksp}
            self._adjoint_request = 0
        ksp = self._adjoint_cache['ksp']
        A = ksp.getOperators()[0]
        rhs, sol = A.createVecLeft(), A.createVecLeft()
        set_petsc_vec_array(rhs, d_outputs['u_vec'])
        guess_used = self.adjoint_first_order_guess and self._first_order_adjoint_guess(ksp, A, rhs, sol)
        request = self._adjoint_request
        self._adjoint_request += 1
        warm = self._adjoint_warm.get(request) if self.adjoint_warm_start else None
        if not guess_used and warm is not None and warm.shape == sol.getArray().shape:
            sol.setArray(warm)
            guess_used = True
            PETSc.Sys.Print("adj_ solve: warm start from the previous design's adjoint of request {}".format(request))
        ksp.setInitialGuessNonzero(bool(guess_used))
        pre_setup = perf_counter()
        with _PROF.phase("setup:adjoint_solver"):
            ksp.setUp()
            ksp.getPC().setUpOnBlocks()
        setup_time = perf_counter() - pre_setup
        pre_solve = perf_counter()
        with _PROF.phase("solve:adjoint"):
            ksp.solve(rhs, sol)
        solve_time = perf_counter() - pre_solve
        PETSc.Sys.Print("adj_ timing: preconditioner setup {:.2f} s, Krylov solve {:.2f} s".format(
            setup_time, solve_time))
        self._record_derivative_time("linear_solve", setup_time + solve_time)
        self._record_derivative_time("pc_setup", setup_time)
        rnorm = ksp.getResidualNorm()
        reason = ksp_converged_reason_name(ksp.getConvergedReason())
        PETSc.Sys.Print("adj_ solve: {} iterations, residual norm {} [{}]".format(
            ksp.getIterationNumber(), rnorm, reason))
        record = dict(eval_idx=self.eval_idx - 1, request=request, new_state=request == 0,
                      iterations=int(ksp.getIterationNumber()), residual_norm=float(rnorm),
                      converged_reason=reason, setup_time=setup_time, solve_time=solve_time,
                      warm_start=bool(guess_used))
        if request == 0:
            record['mumps'] = mumps_factor_statistics(ksp.getPC(), self.mesh.mesh.comm)
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.adjoint_solve_stats += [record]
        if rnorm > self.linear_residual_accept_limit:
            raise ValueError(
                "apply_inverse_jacobian residual norm is too high: {:.6e} > "
                "linear_residual_accept_limit {:.1e}".format(rnorm, self.linear_residual_accept_limit))
        d_residuals['u_vec'] = sol.getArray().copy()
        if self.adjoint_warm_start:
            self._adjoint_warm[request] = d_residuals['u_vec'].copy()
        rhs.destroy()
        sol.destroy()

    # ---- adjoint reuse: cached operators -----------------------------------
    def _first_order_adjoint_guess(self, ksp, A, rhs, sol):
        """
        Fill `sol` with the first-order adjoint solution of `rhs`: the solution
        of P x = rhs, P the transposed compact part A_UU of the Jacobian (the
        KSP's preconditioning matrix), to a relative tolerance
        first_order_adjoint_rtol. The KSP is switched to operator P for the
        solve, which keeps its preconditioner (P's factors), and back to
        (A, P) afterwards, with its tolerances. Returns False, leaving `sol`
        zero, if the first-order solve did not converge. The residual of the
        exact system at the guess, |rhs - A guess| / |rhs|, the iterations and
        the time are logged and kept in self._last_first_order_guess.
        Collective.
        """
        P = ksp.getOperators()[1]
        if P.handle == A.handle:
            return False                   # direct solver: A is P, nothing to precondition with
        pre_time = perf_counter()
        rtol, atol, divtol, max_it = ksp.getTolerances()
        ksp.setOperators(P, P)
        ksp.setTolerances(rtol=self.first_order_adjoint_rtol, atol=0.0, max_it=self.linear_solver_max_it)
        ksp.setInitialGuessNonzero(False)
        try:
            ksp.solve(rhs, sol)
            iterations, reason = ksp.getIterationNumber(), ksp.getConvergedReason()
        finally:
            ksp.setOperators(A, P)
            ksp.setTolerances(rtol=rtol, atol=atol, divtol=divtol, max_it=max_it)
        if reason <= 0:
            PETSc.Sys.Print("adj_ first-order guess: no convergence after {} iterations [{}]: zero guess".format(
                iterations, ksp_converged_reason_name(reason)))
            sol.zeroEntries()
            self._last_first_order_guess = dict(iterations=iterations, ratio=np.nan, used=False)
            return False
        residual = rhs.duplicate()
        A.mult(sol, residual)
        residual.aypx(-1.0, rhs)
        ratio = residual.norm() / rhs.norm()
        residual.destroy()
        walltime = perf_counter() - pre_time
        PETSc.Sys.Print("adj_ first-order guess: {} iterations, {:.1f} s; the exact system's initial residual is "
                        "{:.3e} of |rhs|".format(iterations, walltime, ratio))
        self._last_first_order_guess = dict(iterations=iterations, ratio=float(ratio), used=True, walltime=walltime)
        return True

    @staticmethod
    def _adjoint_state_key(u_vec, alpha, mesh_node_motions):
        """What the adjoint's matrix depends on: the state, alpha and the mesh motion."""
        return (np.array(u_vec, copy=True), float(alpha),
                None if mesh_node_motions is None else np.array(mesh_node_motions, copy=True))

    def _state_keys_equal(self, key0, key):
        u0, alpha0, motions0 = key0
        u, alpha, motions = key
        same = (alpha == alpha0 and np.array_equal(u0, u) and (motions0 is None) == (motions is None)
                and (motions is None or np.array_equal(motions0, motions)))
        return bool(self.mesh.mesh.comm.allreduce(int(same), op=MPI.MIN))

    def _adjoint_cache_matches(self, state_key):
        cache = self._adjoint_cache
        return cache is not None and self._state_keys_equal(cache['key'], state_key)

    def _release_adjoint_cache(self, collect=True):
        """Free what the adjoint of the last state keeps: the transposed matrices
        and KSP, the cached jacvec operators and the derived fields' cached
        Jacobians. Returns whether the freed memory was handed back
        (_return_freed_memory; collect=False: without gc.collect)."""
        cache, self._adjoint_cache = self._adjoint_cache, None
        freed = cache is not None
        if freed:
            self.sim_model.destroy_adjoint_operator(cache['ksp'])
            del cache
        freed = self._release_forward_ksp() or freed
        self._forward_cache = None
        if self._dRdx_cache is not None:
            destroy_chained_operator(self._dRdx_cache['op'])
            self._dRdx_cache = None
            freed = True
        if self._dRdalpha_cache is not None:
            self._dRdalpha_cache = None
        if self.sim_model.derived_fields:
            self.sim_model.release_derived_caches()
            freed = True
        if freed:
            self.sim_model._return_freed_memory(collect=collect)
        return freed

    def set_adjoint_options(self, cell_centre_matrix=False, cache_jacobians=False, structured_gradient=False,
                            matrix_free=False, cache_jacvec_operators=False):
        """
        Switch the speed-ups of the adjoint of a model with a condensed Jacobian
        (all exact reformulations; each off by default). Frees every cache.
          cell_centre_matrix       build the constant cell-centre matrix dc/dx vectorized, once
          cache_jacobians          keep the Green-Gauss Jacobians dG/dU, dG/dalpha, dG/dx
                                   while the state, alpha and the mesh are unchanged
          structured_gradient      apply dG/dU as W (x) I plus a boundary part instead of an
                                   assembled matrix
          matrix_free              the adjoint operator without forming A or A_UG B
          cache_jacvec_operators   build the dR/dx operator and dR/dalpha once per design
        """
        self._release_adjoint_cache()
        rec = getattr(self.sim_model, "reconstruction", None)
        if rec is not None:
            rec.fast_cell_centre_jacobian = bool(cell_centre_matrix)
            rec.cache_jacobians = bool(cache_jacobians)
            rec.structured_state_jacobian = bool(structured_gradient)
        self.adjoint_matrix_free = bool(matrix_free)
        self.cache_jacvec_operators = bool(cache_jacvec_operators)

    def compute_jacvec_product(self, input_vals, outputs, d_inputs, d_outputs, d_residuals, mode):
        """
        Products with the partial derivatives dR/d(inputs) of the residual,
        for the inputs alpha and mesh_node_motions.

        mode 'rev' (csdl's reverse pass, after apply_inverse_jacobian):
        d_inputs = (dR/dinputs)^T d_residuals. For a request that forward mode
        answers (_answers_from_sensitivities) it is instead the contraction of
        d_residuals (passed through by apply_inverse_jacobian) with the stored
        sensitivities S = du/dq, d_inputs[q] = -S_q^T d_residuals: csdl negates
        d_inputs, so the input cotangent it receives is S^T g, exactly the
        adjoint method's.

        mode 'fwd': d_residuals = (dR/dinputs) d_inputs, the tangent
        (OpenMDAO's apply_linear in fwd mode).
        """
        pre_compute_jacvec_product_time = perf_counter()
        print("starting compute_jacvec_product in DG_windtunnel_model...")
        self._work_since_collection = True

        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        alpha = input_vals['alpha'][0]
        u_vec = outputs['u_vec'] # numpy array

        # apply the input mesh node motions to the mesh of the sim model,
        # apply the angle of attack and compute the weak form
        self._linearize(input_vals, None)

        if mode == 'rev' and self._answers_from_sensitivities(input_vals, u_vec):
            self._stored_sensitivity_products(input_vals, u_vec, d_inputs, d_residuals['u_vec'])

        elif mode == 'rev':
            # compute d_input = (dr_dinput^T)*d_residual
            if 'alpha' in d_inputs:
                # alpha is a single global scalar, so dR/d(alpha) is one column
                # and this reverse product is a plain dot product between vectors
                dr_dalpha_local = self._dR_dalpha_local(u_vec, alpha, mesh_node_motions)
                assert dr_dalpha_local.shape == d_residuals['u_vec'].shape, (
                    "dR/dalpha local slice {} does not match d_residuals['u_vec'] {}".format(
                        dr_dalpha_local.shape, d_residuals['u_vec'].shape))

                # we do the multiplication of the local objects through Numpy,
                # after which we sum the contributions on every MPI rank
                local_contribution = float(np.dot(dr_dalpha_local, d_residuals['u_vec']))
                d_inputs['alpha'] = np.array(
                    [self.mesh.mesh.comm.allreduce(local_contribution, op=MPI.SUM)],
                    dtype=np.float64)

                PETSc.Sys.Print("d_inputs['alpha']: {}".format(d_inputs['alpha']))

            if 'mesh_node_motions' in d_inputs:
                dr_dxmesh, destroy = self._dR_dx_operator(u_vec, alpha, mesh_node_motions)

                if not hasattr(self, '_d_residual_jvp_petsc'):
                    self._d_residual_jvp_petsc = dr_dxmesh.createVecLeft()
                    self._d_input_jvp_petsc = dr_dxmesh.createVecRight()

                set_petsc_vec_array(self._d_residual_jvp_petsc, d_residuals['u_vec'])

                # compute d_input
                self._d_input_jvp_petsc.set(0.0)
                dr_dxmesh.multTranspose(self._d_residual_jvp_petsc, self._d_input_jvp_petsc)
                d_input = self._d_input_jvp_petsc
                if destroy:
                    # a fresh chained operator per call (not cached): free it now
                    destroy_chained_operator(dr_dxmesh)

                PETSc.Sys.Print("d_input norm: {}".format(d_input.norm()))

                d_input_cg1 = d_input.getArray().reshape(-1, self.mesh.mesh.geometry.dim)   # (N_CG1_dofs, gdim)
                d_input_geom = self.mesh.dof_to_node_map.T @ d_input_cg1  # (N_geom_nodes, gdim)
                d_inputs['mesh_node_motions'] = d_input_geom

                PETSc.garbage_cleanup()

        elif mode == 'fwd':
            # compute d_residual = dr_dinput * d_input
            d_res = np.zeros(self.sim_model.u_vec.x.petsc_vec.local_size, dtype=np.float64)
            if 'alpha' in d_inputs:
                d_alpha = float(np.asarray(d_inputs['alpha']).ravel()[0])
                d_res += d_alpha * self._dR_dalpha_local(u_vec, alpha, mesh_node_motions)
            if 'mesh_node_motions' in d_inputs and mesh_node_motions is not None:
                dr_dxmesh, destroy = self._dR_dx_operator(u_vec, alpha, mesh_node_motions)
                d_res += self._dR_dx_apply(dr_dxmesh, d_inputs['mesh_node_motions'])
                if destroy:
                    destroy_chained_operator(dr_dxmesh)
            d_residuals['u_vec'] = d_res
        else:
            raise ValueError("mode must be 'fwd' or 'rev', got {!r}".format(mode))

        if mode == 'rev' and self.record_rom_residual_gradient and self.last_rom_residual_gradient is None \
                and self._at_rom_solution(input_vals, u_vec):
            self._record_rom_residual_gradient(input_vals, u_vec)

        PETSc.Sys.Print("DG_windtunnel_model compute_jacvec_product done")

        post_compute_jacvec_product_time = perf_counter()
        total_compute_jacvec_product_time = post_compute_jacvec_product_time - pre_compute_jacvec_product_time

        PETSc.Sys.Print("compute_jacvec_product total time: {}".format(total_compute_jacvec_product_time))
        self._record_derivative_time("residual_jacvec", total_compute_jacvec_product_time)

    # ---- partial derivatives of the residual -------------------------------
    def _linearize(self, input_vals, u_vec=None):
        """Put the model at the linearization point of an evaluation: the mesh
        deformed by its node motions, its alpha, the weak form, and (if given)
        the state u_vec. Collective."""
        if 'mesh_node_motions' in input_vals:
            shape_parameters = input_vals['shape_parameters'] if 'shape_parameters' in input_vals else None
            self.mesh.apply_node_motions(input_vals['mesh_node_motions'], design=shape_parameters)
        self.sim_model.set_angle_of_attack(input_vals['alpha'][0])
        self.sim_model.compute_weakform()
        if u_vec is not None:
            self.sim_model.set_u_vec(u_vec)

    def _dR_dalpha_local(self, u_vec, alpha, mesh_node_motions):
        """This rank's owned entries of dR/dalpha at the state (a copy);
        cached per state with cache_jacvec_operators. Collective."""
        local_size = self.sim_model.u_vec.x.petsc_vec.local_size
        if self.cache_jacvec_operators and self.sim_model.derived_fields:
            key = self._adjoint_state_key(u_vec, alpha, mesh_node_motions)
            if self._dRdalpha_cache is None or not self._state_keys_equal(self._dRdalpha_cache[0], key):
                dr_dalpha = self.sim_model.assemble_dRdalpha_vec(u_vec)
                self._dRdalpha_cache = (key, np.array(dr_dalpha.getArray()[:local_size], copy=True))
            return self._dRdalpha_cache[1]
        dr_dalpha = self.sim_model.assemble_dRdalpha_vec(u_vec)
        return np.array(dr_dalpha.getArray()[:local_size], copy=True)

    def _dR_dx_operator(self, u_vec, alpha, mesh_node_motions):
        """(dR/dx on the coordinate space, whether the caller must destroy it):
        the assembled matrix, or with derived fields the chained operator --
        then kept per state with cache_jacvec_operators, else fresh, and the
        caller frees it (destroy_chained_operator). Collective."""
        if self.cache_jacvec_operators and self.sim_model.derived_fields:
            key = self._adjoint_state_key(u_vec, alpha, mesh_node_motions)
            if self._dRdx_cache is None or not self._state_keys_equal(self._dRdx_cache['key'], key):
                if self._dRdx_cache is not None:
                    destroy_chained_operator(self._dRdx_cache['op'])
                self._dRdx_cache = {'key': key, 'op': self.sim_model.compute_dRdxmesh_mat(
                    u_vec, self.mesh.coordinate_space)}
            return self._dRdx_cache['op'], False
        op = self.sim_model.compute_dRdxmesh_mat(u_vec, self.mesh.coordinate_space)
        return op, bool(self.sim_model.derived_fields)

    def _dR_dx_apply(self, dr_dxmesh, node_motions):
        """dR/dx times rank-local (n_owned_nodes, gdim) node motion tangents
        (geometry-node order): the owned entries of the residual tangent.
        The forward counterpart of the dof_to_node_map.T mapping of the reverse
        product. Collective."""
        x, y = dr_dxmesh.createVecRight(), dr_dxmesh.createVecLeft()
        set_petsc_vec_array(x, np.asarray(self.mesh.dof_to_node_map @ np.asarray(node_motions),
                                          dtype=np.float64).reshape(-1))
        dr_dxmesh.mult(x, y)
        local_size = self.sim_model.u_vec.x.petsc_vec.local_size
        out = np.array(y.getArray()[:local_size], copy=True)
        x.destroy()
        y.destroy()
        return out

    # ---- forward mode: stored direct sensitivities -------------------------
    def _answers_from_sensitivities(self, input_vals, u_vec):
        """Whether csdl's reverse request at this state is answered from the
        stored forward sensitivities: always in forward mode, except by the
        adjoint of a reduced model -- of the ROM solution accepted at this
        state (unless the ROM has sensitivity_gradients: then by the nearest
        snapshot's sensitivities or by the ROM's reduced ones, or, with 'full',
        by the full-order adjoint at the ROM solution), or inside
        rom_adjoint_shadow(). Collective."""
        if self.derivative_mode != 'forward' or self._rom_adjoint_shadow:
            return False
        return not self._at_rom_solution(input_vals, u_vec) or \
            self.reduced_order_model.sensitivity_gradients == 'reduced' or \
            self.reduced_order_model.nearest_sensitivities() is not None

    def _at_rom_solution(self, input_vals, u_vec):
        """Whether this state is the ROM solution accepted at this design. Collective."""
        adjoint = None if self.reduced_order_model is None else self.reduced_order_model.adjoint
        if adjoint is None or not adjoint.accepted:
            return False
        shape_parameters = input_vals['shape_parameters'] if 'shape_parameters' in input_vals else None
        return adjoint.matches(self._parameter_vector(shape_parameters, input_vals['alpha'][0]), u_vec)

    def _forward_state_key(self, input_vals, u_vec):
        """What the tangent operator and the sensitivities depend on: the state,
        alpha, the mesh motion, and the shape parameters (through dW/dp)."""
        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        shape_parameters = input_vals['shape_parameters'] if 'shape_parameters' in input_vals else None
        return (self._adjoint_state_key(u_vec, input_vals['alpha'][0], mesh_node_motions),
                None if shape_parameters is None else np.array(shape_parameters, dtype=np.float64, copy=True))

    def _forward_keys_equal(self, key0, key):
        (u0, alpha0, motions0), p0 = key0
        (u, alpha, motions), p = key
        same = (alpha == alpha0 and np.array_equal(u0, u)
                and (motions0 is None) == (motions is None)
                and (motions is None or np.array_equal(motions0, motions))
                and (p0 is None) == (p is None) and (p is None or np.array_equal(p0, p)))
        return bool(self.mesh.mesh.comm.allreduce(int(same), op=MPI.MIN))

    def _release_forward_ksp(self):
        """Free the tangent KSP (and a matrix-free operator's matrices); the
        stored sensitivities stay. Returns whether anything was freed."""
        cache = self._forward_cache
        if cache is None or cache.get('ksp') is None:
            return False
        self.sim_model.destroy_adjoint_operator(cache['ksp'])
        cache['ksp'] = None
        return True

    # GMRES restart length of the tangent KSP's column-by-column solves
    _TANGENT_GMRES_RESTART = 200

    def _block_tangent_unavailable_reason(self):
        """Why the tangent solves cannot use a block Krylov method (see
        forward_block_krylov), or None when they can."""
        if not self.forward_block_krylov:
            return "forward_block_krylov is off"
        if not hpddm_available():
            return "this PETSc build has no HPDDM (configure PETSc with --download-hpddm)"
        if self.sim_model.direct_linear_solver:
            return "direct_linear_solver is set"
        if not self.sim_model.has_condensed_jacobian and self.sim_model.krylov_diagonal_scale:
            return "HPDDM does not support the Krylov diagonal scaling (krylov_diagonal_scale)"
        ksp_type = (self.forward_ksp_options or {}).get("ksp_type")
        if ksp_type not in (None, PETSc.KSP.Type.HPDDM):
            return "forward_ksp_options selects ksp_type {}".format(ksp_type)
        return None

    def _forward_ksp(self, state_key, n_block=0):
        """The KSP of dR/du x = b at the current linearization point (call
        _linearize first): built once per state and kept, with its
        preconditioner, for all the tangent solves at that state. The same
        Krylov method and preconditioner as the adjoint: FGMRES right-
        preconditioned with ASM/ILU of the compact A_UU for a condensed
        Jacobian (matrix-free with adjoint_matrix_free), else the model's
        Krylov settings on the assembled dR/du; forward_ksp_options override
        them. n_block > 0 converts that KSP to the block method (see
        _convert_to_block_ksp). A KSP already built for the state is returned
        as it is. Collective."""
        cache = self._forward_cache
        if cache is not None and self._forward_keys_equal(cache['key'], state_key):
            if cache.get('ksp') is not None:
                return cache['ksp']
        else:
            self._release_forward_ksp()
            cache = self._forward_cache = {'key': state_key, 'ksp': None, 'S': None, 'layout': None}

        ksp_options = self.forward_ksp_options
        if self.sim_model.has_condensed_jacobian:
            with _PROF.phase("setup:tangent_solver"):
                ksp = self.sim_model.linearized_solver(
                    transpose=False, prefix="fwd_", rtol=self.linear_solver_rtol,
                    atol=self.linear_solver_atol, max_it=self.linear_solver_max_it,
                    gmres_restart=self._TANGENT_GMRES_RESTART,
                    matrix_free=self.adjoint_matrix_free, ksp_options=ksp_options,
                    pc_operator=self.forward_preconditioner_operator,
                    pc_block_size=self.forward_preconditioner_block_size)
        else:
            A = self.sim_model.assemble_dRdu_mat()
            ksp = PETSc.KSP().create(self.mesh.mesh.comm)
            ksp.setOptionsPrefix("fwd_")
            ksp.setOperators(A)
            self.sim_model.apply_krylov_solver_settings(
                ksp, max_it=self.linear_solver_max_it, gmres_restart=self._TANGENT_GMRES_RESTART,
                monitor_convergence=False, rtol=self.linear_solver_rtol,
                atol=self.linear_solver_atol)
            self.sim_model._apply_ksp_options(ksp, ksp_options)
        if n_block > 0:
            self._convert_to_block_ksp(ksp)
        cache['ksp'] = ksp
        return ksp

    # HPDDM's preconditioning variant that runs the column solver's method
    _HPDDM_VARIANTS = {PETSc.PC.Side.LEFT: "left", PETSc.PC.Side.RIGHT: "right"}

    def _convert_to_block_ksp(self, ksp):
        """Turn the tangent KSP, configured for column-by-column solves, into
        KSPHPDDM with the block method forward_block_type, keeping the column
        solver's configuration:

        * the preconditioner: the same PC object, with every option of the
          options database (ASM overlap, sub-ILU levels and ordering, ...) --
          HPDDM applies it to a block of vectors with PCMatApply;
        * the tolerances and iteration budget (rtol, atol, divtol, max_it);
        * the restart length, read from the column KSP, unless
          forward_block_restart sets one -- HPDDM's own default would be 30;
        * the preconditioning side, as the matching HPDDM variant: 'flexible'
          for FGMRES (right-preconditioned, the preconditioner may vary), else
          'right' or 'left' as the column method had it; the convergence test
          then uses the same (unpreconditioned for right) residual norm.

        HPDDM adds only its own settings: the method and the deflation
        tolerance. Collective."""
        restart = self.forward_block_restart
        if restart is None:
            # what _forward_ksp configured the column KSP with (petsc4py cannot read it back)
            restart = (self.forward_ksp_options or {}).get("ksp_gmres_restart", self._TANGENT_GMRES_RESTART)
        if ksp.getType() == PETSc.KSP.Type.FGMRES:
            variant = "flexible"
        else:
            variant = self._HPDDM_VARIANTS[ksp.getPCSide()]
        tolerances = ksp.getTolerances()
        # what _revert_to_column_ksp restores
        self._column_ksp_type = ksp.getType()
        # every option the column KSP was configured with stays in the options database;
        # setFromOptions re-reads them with the HPDDM type and settings added
        self.sim_model._apply_ksp_options(ksp, {
            **(self.forward_ksp_options or {}),
            "ksp_type": PETSc.KSP.Type.HPDDM,
            "ksp_hpddm_type": self.forward_block_type,
            "ksp_hpddm_variant": variant,
            "ksp_gmres_restart": int(restart),
            "ksp_hpddm_deflation_tol": self.forward_block_deflation_tol,
            **({"ksp_hpddm_recycle": int(self.forward_block_recycle)} if self.forward_block_recycle else {}),
            **(self.forward_block_options or {}),
        })
        if ksp.getTolerances() != tolerances:
            raise RuntimeError("the block tangent KSP lost the column solver's tolerances: {} != {}".format(
                ksp.getTolerances(), tolerances))

    def _revert_to_column_ksp(self, ksp):
        """Turn a KSP that _convert_to_block_ksp converted back into the column
        solver's Krylov method, keeping its preconditioner -- set up, with its
        factors -- for the column-by-column repeat of a failed block solve."""
        restart = (self.forward_ksp_options or {}).get("ksp_gmres_restart", self._TANGENT_GMRES_RESTART)
        tolerances = ksp.getTolerances()
        self.sim_model._apply_ksp_options(ksp, {
            **(self.forward_ksp_options or {}),
            "ksp_type": self._column_ksp_type,
            "ksp_gmres_restart": int(restart),
        })
        if ksp.getType() != self._column_ksp_type or ksp.getTolerances() != tolerances:
            raise RuntimeError("could not restore the column tangent KSP: {} {}".format(
                ksp.getType(), ksp.getTolerances()))

    def _tangent_solve(self, B, state_key, X0=None):
        """Solve dR/du X = B for the (n_owned, k) right-hand sides B on one
        KSP, whose operator is set up and preconditioner factored once.

        With more than one nonzero column and a PETSc build with HPDDM (see
        forward_block_krylov), the columns are solved together by the block
        Krylov method forward_block_type (KSPMatSolve), in blocks of at most
        forward_block_max_columns; otherwise one Krylov solve per column. Both
        accept a solution by the Krylov method's convergence (the KSP's rtol,
        atol and max_it on its residual estimates -- per column for the block
        method). A block whose solve diverges, whose result is not finite or
        whose true residuals fail the check below is repeated column by
        column (from its result where that is better than the start). X0:
        initial guesses (n_owned, k), e.g. the previous design's
        sensitivities, or None for zero.

        Every column's true residual ||B_j - dR/du X_j|| is checked at the
        end, whichever way it was solved: it has to be finite and at most
        forward_block_true_residual_factor x linear_residual_accept_limit
        x max(1, ||B_j||), else ValueError. (The block method solves columns
        of norm above one scaled to unit norm, so its tolerances hold relative
        to their norm, see _block_tangent_solve.) (A column solve also raises when its own residual
        norm exceeds linear_residual_accept_limit.)

        Returns (X, iterations per column): for a block solve every column is
        counted with its block's iteration count, so the sum is the number of
        single-vector operator applications it took (deflated columns stop
        earlier, so an upper bound). The method used is in
        self._last_tangent_method, timings, iterations, residuals and memory
        in self._tangent_record. Collective."""
        comm = self.mesh.mesh.comm
        local_sq = np.ascontiguousarray(np.sum(np.asarray(B, dtype=np.float64) ** 2, axis=0))
        col_sq = np.empty_like(local_sq)
        comm.Allreduce(local_sq, col_sq, op=MPI.SUM)
        nonzero = [int(j) for j in np.flatnonzero(col_sq > 0.0)]    # global norms: every rank agrees

        rss0, _ = _process_memory_gib()
        self._tangent_record = rec = dict(
            n_rhs=int(B.shape[1]), n_nonzero=len(nonzero), setup_time=0.0, solve_time=0.0,
            block_iterations=[], block_columns=[], fallback_columns=[], set_up=False,
            rss_start_gib=comm.allreduce(rss0, op=MPI.SUM))
        X = np.zeros_like(B, dtype=np.float64)
        iterations = [0] * B.shape[1]
        residuals = {}                      # column -> (true residual norm, right-hand side norm)
        todo = nonzero
        method = "columns"
        reason = self._block_tangent_unavailable_reason() if len(nonzero) > 1 else "one right-hand side"
        if reason is None:
            ksp = self._forward_ksp(state_key, n_block=len(nonzero))
            if ksp.getType() != PETSc.KSP.Type.HPDDM:
                reason = "the tangent KSP of this state was built for single solves"
            else:
                m = int(self.forward_block_max_columns or len(nonzero))
                failed = []
                X0_columns = np.zeros_like(X) if X0 is None else np.array(X0, dtype=np.float64)
                for first in range(0, len(nonzero), m):
                    block = nonzero[first:first + m]
                    Xb, its, ok, improved, rnorms, bnorms = self._block_tangent_solve(ksp, B, block, X0)
                    rec['block_iterations'].append(its)
                    rec['block_columns'].append(len(block))
                    if ok:
                        X[:, block] = Xb[:, block]
                        for j, r, b in zip(block, rnorms, bnorms):
                            iterations[j] = its
                            residuals[j] = (r, b)
                    else:
                        failed += block
                        # (a breakdown can return a result far worse than the starting guess,
                        # which the column solver's divergence test would stop at)
                        if improved:
                            X0_columns[:, block] = Xb[:, block]
                todo = failed
                method = "block {}".format(self.forward_block_type)
                if failed:
                    PETSc.Sys.Print("fwd_ block solve failed for {} of {} columns: solving them column by "
                                    "column from its result".format(len(failed), len(nonzero)))
                    self._revert_to_column_ksp(ksp)
                    reason = "the block solve failed"
                    X0 = X0_columns
                    method += " + columns"
                    rec['fallback_columns'] = list(failed)
        if todo:
            if len(nonzero) > 1 and reason != self._last_block_fallback_reason:
                PETSc.Sys.Print("fwd_ tangent solves column by column: {}".format(reason))
                self._last_block_fallback_reason = reason
            Xc, its = self._column_tangent_solve(B, state_key, X0, todo)
            for j in todo:
                X[:, j] = Xc[:, j]
                iterations[j] = its[j]

        # the true residual of every column, whichever way it was solved
        missing = [j for j in nonzero if j not in residuals]
        if missing:
            A = self._forward_ksp(state_key).getOperators()[0]
            rnorms, bnorms = self._true_residual_norms(A, B, X, missing)
            residuals.update((j, (r, b)) for j, r, b in zip(missing, rnorms, bnorms))
        rnorms = np.array([residuals[j][0] for j in nonzero])
        bnorms = np.array([residuals[j][1] for j in nonzero])
        rel = np.divide(rnorms, bnorms, out=np.full_like(rnorms, np.inf), where=bnorms > 0)
        limit = self.forward_block_true_residual_factor * self.linear_residual_accept_limit
        limits = self._tangent_residual_limits(bnorms)
        rss1, hwm = _process_memory_gib()
        rec.update(method=method, iterations=list(iterations),
                   true_residuals=rnorms.tolist(), relative_true_residuals=rel.tolist(),
                   rss_end_gib=comm.allreduce(rss1, op=MPI.SUM),
                   peak_rss_gib_sum=comm.allreduce(hwm, op=MPI.SUM),
                   peak_rss_gib_max_rank=comm.allreduce(hwm, op=MPI.MAX))
        del rec['set_up']
        self._last_tangent_method = method
        if len(nonzero):
            PETSc.Sys.Print("fwd_ tangent check: true residual norms max {:.3e} (limit {:.1e}), relative "
                            "max {:.1e}, {} columns".format(rnorms.max(), limit, rel.max(), len(nonzero)))
        bad = [j for j, r, lim in zip(nonzero, rnorms, limits) if not (np.isfinite(r) and r <= lim)]
        if bad:
            raise ValueError(
                "tangent solve: the true residual norm of column(s) {} is above forward_block_true_residual_factor"
                " x linear_residual_accept_limit = {:.1e} (times the right-hand side's norm where that is above "
                "one): {}".format(bad, limit, ", ".join("{:.3e}".format(residuals[j][0]) for j in bad)))
        return X, iterations

    def _tangent_column_scales(self, B, columns):
        """max(1, ||B_j||) for the given columns: the block solve divides the
        columns by these. Collective."""
        sq = np.ascontiguousarray(np.sum(np.asarray(B[:, columns], dtype=np.float64) ** 2, axis=0))
        out = np.empty_like(sq)
        self.mesh.mesh.comm.Allreduce(sq, out, op=MPI.SUM)
        return np.maximum(1.0, np.sqrt(out))

    def _tangent_residual_limits(self, bnorms):
        """The largest accepted true residual norm of each tangent column:
        forward_block_true_residual_factor x linear_residual_accept_limit,
        times the right-hand side's norm where that is above one (the columns
        the block solve scales), i.e. absolute for columns of norm up to one
        and relative above."""
        limit = self.forward_block_true_residual_factor * self.linear_residual_accept_limit
        return limit * np.maximum(1.0, np.asarray(bnorms, dtype=np.float64))

    @staticmethod
    def _true_residual_norms(A, B, X, columns):
        """(||B_j - A X_j||, ||B_j||) for the given columns. Collective."""
        b, x, r = A.createVecLeft(), A.createVecRight(), A.createVecLeft()
        rnorms, bnorms = [], []
        for j in columns:
            set_petsc_vec_array(x, X[:, j])
            set_petsc_vec_array(b, B[:, j])
            A.mult(x, r)
            r.aypx(-1.0, b)
            rnorms.append(r.norm())
            bnorms.append(b.norm())
        for v in (b, x, r):
            v.destroy()
        return np.array(rnorms), np.array(bnorms)

    def _set_up_tangent_ksp(self, ksp):
        """Set up the tangent KSP's preconditioner -- ILU or LU factors; ASM
        factors its blocks only in setUpOnBlocks (else in the first solve) --
        once per tangent solve, timed, and record its memory in
        self._tangent_record: the summed resident-size growth of the ranks and
        the MUMPS factor statistics (mumps_factor_statistics). Returns the
        setup time (0 when it was set up already). Collective."""
        rec = self._tangent_record
        if rec is None or rec.get('set_up'):
            return 0.0
        comm = self.mesh.mesh.comm
        rss0, _ = _process_memory_gib()
        t0 = perf_counter()
        with _PROF.phase("setup:tangent_solver"):
            ksp.setUp()
            ksp.getPC().setUpOnBlocks()
        setup_time = perf_counter() - t0
        rss1, _ = _process_memory_gib()
        rec['set_up'] = True
        rec['setup_time'] += setup_time
        rec['rss_before_setup_gib'] = comm.allreduce(rss0, op=MPI.SUM)
        rec['setup_rss_gib'] = comm.allreduce(rss1 - rss0, op=MPI.SUM)
        rec['mumps'] = mumps_factor_statistics(ksp.getPC(), comm)
        if rec['mumps'] is not None:
            mu = rec['mumps']
            PETSc.Sys.Print("fwd_ MUMPS factors: {:.4g} entries full-rank, {:.4g} with BLR ({:.1%}), "
                            "{:.0f} MB in total, {:.0f} MB on the busiest process".format(
                                mu['entries_full_rank'], mu['entries_blr'],
                                mu['entries_blr'] / max(mu['entries_full_rank'], 1.0),
                                mu['mb_total'], mu['mb_max_process']))
        return setup_time

    def _block_tangent_solve(self, ksp, B, columns, X0):
        """The columns `columns` of B in one KSPMatSolve on the KSPHPDDM ksp.
        Returns (X, block iterations, ok, improved, true residual norms, right-
        hand side norms): X has B's shape with only these columns filled; ok
        whether the block method converged (HPDDM's convergence test on every
        column's residual estimate, with the column solver's tolerances) to a
        finite result whose true residuals ||B_j - A X_j|| are all within
        _tangent_residual_limits -- the block method's estimates can drift far from them; improved whether
        every column's true residual is below its right-hand side's norm, i.e.
        X is a better start for column solves than zero. Collective."""
        A = ksp.getOperators()[0]
        comm = self.mesh.mesh.comm
        k = len(columns)
        # Columns with a norm above one are scaled to unit norm (their initial
        # guesses with them): HPDDM's deflation and convergence tests do not
        # treat columns of very different norms (alpha's ~1e5 next to the
        # shape columns' ~0.1) independently, which made the block method
        # stall or need several times more iterations. The KSP's absolute
        # tolerance then holds for the unscaled columns and relative to the
        # norm for the scaled ones (see _tangent_residual_limits).
        scale = self._tangent_column_scales(B, columns)
        sizes = (A.getSizes()[0], (None, k))
        Bm = PETSc.Mat().createDense(sizes, comm=comm)
        Bm.setUp()
        Bm.getDenseArray()[:] = B[:, columns] / scale
        Bm.assemble()
        Xm = Bm.duplicate()
        if X0 is not None:
            Xm.getDenseArray()[:] = X0[:, columns] / scale
        Xm.assemble()
        ksp.setInitialGuessNonzero(X0 is not None)
        setup_time = self._set_up_tangent_ksp(ksp)
        t0 = perf_counter()
        with _PROF.phase("solve:tangent"):
            ksp.matSolve(Bm, Xm)
        solve_time = perf_counter() - t0
        if self._tangent_record is not None:
            self._tangent_record['solve_time'] += solve_time
        its = int(ksp.getIterationNumber())
        converged = ksp.getConvergedReason()

        X = np.zeros_like(B, dtype=np.float64)
        X[:, columns] = Xm.getDenseArray() * scale
        for v in (Bm, Xm):
            v.destroy()
        rnorms, bnorms = self._true_residual_norms(A, B, X, columns)
        ok = (converged > 0 and bool(np.isfinite(rnorms).all())
              and bool(np.all(rnorms <= self._tangent_residual_limits(bnorms))))
        PETSc.Sys.Print("fwd_ block solve ({}, {} right-hand sides): {} block iterations, "
                        "max true residual norm {:.3e} [{}]; preconditioner setup {:.2f} s, "
                        "Krylov solve {:.2f} s".format(
                            self.forward_block_type, k, its, rnorms.max(),
                            ksp_converged_reason_name(converged), setup_time, solve_time))
        PETSc.Sys.Print("fwd_ block solve true residuals / |b| per column: {}".format(
            " ".join("{:.1e}".format(r / b) if b > 0 else "-" for r, b in zip(rnorms, bnorms))))
        # whether every column's residual is below its right-hand side's (the zero guess's)
        improved = bool(np.all(rnorms < bnorms))
        return X, its, ok, improved, rnorms, bnorms

    def _column_tangent_solve(self, B, state_key, X0, nonzero):
        """One Krylov solve per nonzero column of B on the state's tangent
        KSP (PETSc's own KSPMatSolve does the same for a non-block method; the
        loop is written out for the per-column warm starts, residual checks
        and logging). Returns (X, iterations per column). Collective."""
        ksp = self._forward_ksp(state_key)
        setup_time = self._set_up_tangent_ksp(ksp)
        A = ksp.getOperators()[0]
        b, x = A.createVecLeft(), A.createVecRight()
        X = np.zeros_like(B, dtype=np.float64)
        iterations = []
        nonzero = set(int(j) for j in nonzero)
        t0 = perf_counter()
        for j in range(B.shape[1]):
            if j not in nonzero:
                iterations.append(0)
                continue
            set_petsc_vec_array(b, B[:, j])
            if X0 is not None:
                set_petsc_vec_array(x, X0[:, j])
                ksp.setInitialGuessNonzero(True)
            else:
                x.zeroEntries()
                ksp.setInitialGuessNonzero(False)
            with _PROF.phase("solve:tangent"):
                ksp.solve(b, x)
            hpddm = ksp.getType() == PETSc.KSP.Type.HPDDM
            if hpddm:
                # an HPDDM KSP (a block-solve KSP, or one forward_ksp_options select) does not
                # report the right-preconditioned residual norm, so form ||b - A x|| for the log;
                # it is accepted on its convergence test, as the block solves (FGMRES's
                # residual estimate, which the other columns accept, can sit below a true
                # residual too)
                r = A.createVecLeft()
                A.mult(x, r)
                r.aypx(-1.0, b)
                rnorm = r.norm()
                r.destroy()
            else:
                rnorm = ksp.getResidualNorm()
            iterations.append(int(ksp.getIterationNumber()))
            PETSc.Sys.Print("fwd_ solve {}/{}: {} iterations, residual norm {} [{}]".format(
                j + 1, B.shape[1], iterations[-1], rnorm,
                ksp_converged_reason_name(ksp.getConvergedReason())))
            rejected = (not (ksp.getConvergedReason() > 0 and np.isfinite(rnorm)) if hpddm
                        else rnorm > self.linear_residual_accept_limit)
            if rejected:
                b.destroy()
                x.destroy()
                raise ValueError(
                    "tangent solve residual norm is too high: {:.6e} > "
                    "linear_residual_accept_limit {:.1e}".format(rnorm, self.linear_residual_accept_limit))
            X[:, j] = x.getArray()
        b.destroy()
        x.destroy()
        solve_time = perf_counter() - t0
        if self._tangent_record is not None:
            self._tangent_record['solve_time'] += solve_time
        PETSc.Sys.Print("fwd_ column solves: preconditioner setup {:.2f} s, Krylov solves {:.2f} s".format(
            setup_time, solve_time))
        return X, iterations

    def _forward_sensitivities(self, input_vals, u_vec):
        """
        The stored forward sensitivities of the state at an evaluation's
        linearization point (call _linearize first): (S, layout), S the
        (n_owned, n_q) owned rows of du/dq for the design inputs q -- the flat
        shape parameters p (with a shape parameterization), then alpha -- and
        layout [(input name, column slice, input shape), ...].

        The direct method: dR/du S = -dR/dq, one right-hand side per design
        input, solved iteratively by _tangent_solve. The shape columns chain
        the whole map p -> wall -> mesh -> residual:
            dR/dp_j = dR/dx (dX/dW dW/dp_j),
        dW/dp from the shape parameterization (deform_mesh's
        wall_displacement_jacobian_function) and dX/dW from the mesh warper's
        forward derivative. Computed once per state and kept until the next
        flow solve, so every output row of the design reuses it. At an accepted
        ROM solution (sensitivity_gradients) it is instead the stored S of the
        nearest snapshot, and nothing is solved, or ('reduced') the ROM's own S from
        the same right-hand sides (_reduced_sensitivities). Collective.
        """
        at_rom = self._at_rom_solution(input_vals, u_vec)
        if at_rom and self.reduced_order_model.sensitivity_gradients != 'reduced':
            layout, n_p = [], 0
            if 'shape_parameters' in input_vals:
                shape_parameters = np.asarray(input_vals['shape_parameters'])
                n_p = shape_parameters.size
                layout.append(('shape_parameters', slice(0, n_p), shape_parameters.shape))
            return self.reduced_order_model.nearest_sensitivities(), layout + [('alpha', slice(n_p, n_p + 1), (1,))]
        state_key = self._forward_state_key(input_vals, u_vec)
        cache = self._forward_cache
        if (cache is not None and cache.get('S') is not None
                and self._forward_keys_equal(cache['key'], state_key)):
            return cache['S'], cache['layout']

        pre_time = perf_counter()
        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        B, layout, phase = self._tangent_right_hand_sides(input_vals, u_vec)
        rhs_time = perf_counter() - pre_time
        if at_rom:
            return self._reduced_sensitivities(B, layout, state_key, rhs_time)

        warm = self._forward_warm
        X0 = warm if (self.forward_warm_start and warm is not None and warm.shape == B.shape) else None
        t0 = perf_counter()
        S, iterations = self._tangent_solve(B, state_key, X0)
        phase['linear_solve'] = perf_counter() - t0
        phase['pc_setup'] = float((self._tangent_record or {}).get('setup_time', 0.0))

        cache = self._forward_cache
        cache['S'], cache['layout'] = S, layout
        self._forward_warm = S
        if self.release_solver_memory:
            self._release_forward_ksp()
            self.sim_model.release_solver()
        PETSc.garbage_cleanup()

        walltime = perf_counter() - pre_time
        method = self._last_tangent_method
        record = dict(self._tangent_record or {}, eval_idx=self.eval_idx - 1, rhs_time=rhs_time,
                      walltime=walltime, warm_start=X0 is not None, phase_times=dict(phase))
        for name, seconds in phase.items():
            if name != 'wall_jacobian' or mesh_node_motions is not None:
                self._record_derivative_time(name, seconds)
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.forward_sensitivity_solves += [
                (self.eval_idx - 1, B.shape[1], iterations, walltime)]
            self.data_store.forward_sensitivity_methods += [method]
            self.data_store.forward_sensitivity_stats += [record]
        PETSc.Sys.Print("forward sensitivities: {} right-hand sides ({}, {}), Krylov iterations {} "
                        "(total {}), {:.2f} s ({:.2f} s right-hand sides: IDWarp JVP {:.2f} s, dR/dx {:.2f} s, "
                        "wall Jacobian {:.2f} s, dR/dalpha {:.2f} s; linear solve {:.2f} s, of it preconditioner "
                        "setup {:.2f} s)".format(
                            B.shape[1], method, "warm start" if X0 is not None else "zero initial guess",
                            iterations, sum(iterations), walltime, rhs_time, phase['idwarp_jvp'],
                            phase['rhs_dRdx'], phase['wall_jacobian'], phase['rhs_dRdalpha'],
                            phase['linear_solve'], phase['pc_setup']))
        self._add_snapshot_sensitivities(input_vals, S)
        return S, layout

    def _reduced_sensitivities(self, B, layout, state_key, rhs_time):
        """sensitivity_gradients='reduced': du/dq at the accepted ROM solution from the ROM's tangent
        equations (LSPGAdjoint.tangent) with the right-hand sides B; kept like the full-order S until the
        next flow solve, but neither a ROM snapshot nor an initial guess. Collective."""
        t0 = perf_counter()
        with _PROF.phase("rom:tangent"):
            S = self.reduced_order_model.adjoint.tangent(self.sim_model, B)
        self._forward_cache = {'key': state_key, 'ksp': None, 'S': S, 'layout': layout}
        PETSc.Sys.Print("reduced forward sensitivities: {} right-hand sides {:.2f} s, reduced solve {:.2f} s".format(
            B.shape[1], rhs_time, perf_counter() - t0))
        return S, layout

    def _record_rom_residual_gradient(self, input_vals, u_vec):
        """record_rom_residual_gradient: last_rom_residual_gradient = (parameter vector, d(eta^2 / 2)/d(it)) at the
        accepted ROM solution, eta its relative residual (LSPGAdjoint.residual_gradient, with the state's change that the
        output gradients use: with sensitivity_gradients='nearest' the nearest snapshot's). Collective."""
        t0 = perf_counter()
        adjoint = self.reduced_order_model.adjoint
        self._linearize(input_vals, u_vec)
        with _PROF.phase("rom:residual_gradient"):
            B = self._tangent_right_hand_sides(input_vals, u_vec)[0]
            self._linearize(input_vals, u_vec)
            self.last_rom_residual_gradient = (adjoint.parameter_vector.copy(),
                                               adjoint.residual_gradient(
                                                   self.sim_model, B, self.reduced_order_model.nearest_sensitivities()))
        self._record_derivative_time("rom_residual_gradient", perf_counter() - t0)
        PETSc.Sys.Print("ROM residual gradient: |d(eta^2/2)| = {:.3e} at eta {:.3e}, {:.2f} s".format(
            np.linalg.norm(self.last_rom_residual_gradient[1]), self.last_rom_result.eta, perf_counter() - t0))

    def _tangent_right_hand_sides(self, input_vals, u_vec):
        """(B, layout, phase times): the right-hand sides -dR/dq of the tangent system at the model's
        state, one column per design input (_forward_sensitivities). Collective."""
        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        alpha = input_vals['alpha'][0]
        phase = dict(wall_jacobian=0.0, idwarp_jvp=0.0, rhs_dRdx=0.0, rhs_dRdalpha=0.0)

        columns, layout = [], []
        if mesh_node_motions is not None:
            if self._wall_jacobian_fn is None:
                raise RuntimeError("the tangent right-hand sides with a shape parameterization need the mesh node motions "
                                   "of deform_mesh() (in reverse mode: with record_rom_residual_gradient set before)")
            shape_parameters = np.asarray(input_vals['shape_parameters'], dtype=np.float64)
            t0 = perf_counter()
            with _PROF.phase("mesh:wall_jacobian"):
                W, dW_dp = self._wall_jacobian_fn(shape_parameters)
            phase['wall_jacobian'] += perf_counter() - t0
            t0 = perf_counter()
            dX_dp = self.mesh_warper.jacvec_forward(W, dW_dp.T.reshape((-1,) + W.shape), shape_parameters)
            phase['idwarp_jvp'] += perf_counter() - t0
            t0 = perf_counter()
            with _PROF.phase("assemble:tangent_rhs"):
                dr_dxmesh, destroy = self._dR_dx_operator(u_vec, alpha, mesh_node_motions)
                columns += [-self._dR_dx_apply(dr_dxmesh, dX) for dX in dX_dp]
                if destroy:
                    destroy_chained_operator(dr_dxmesh)
            del dX_dp
            phase['rhs_dRdx'] += perf_counter() - t0
            layout.append(('shape_parameters', slice(0, dW_dp.shape[1]), shape_parameters.shape))
        n_p = len(columns)
        t0 = perf_counter()
        with _PROF.phase("assemble:tangent_rhs"):
            columns.append(-self._dR_dalpha_local(u_vec, alpha, mesh_node_motions))
        phase['rhs_dRdalpha'] += perf_counter() - t0
        layout.append(('alpha', slice(n_p, n_p + 1), (1,)))
        return np.column_stack(columns), layout, phase

    def _add_snapshot_sensitivities(self, input_vals, S):
        """The forward sensitivities S of a design the FOM solved and converged, whose state
        snapshot the ROM holds, for the ROM's mode_derivatives."""
        rom, fom = self.reduced_order_model, self._fom_design
        if rom is None or not rom.mode_derivatives or fom is None or not fom[1]:
            return
        shape_parameters = input_vals['shape_parameters'] if 'shape_parameters' in input_vals else None
        if np.array_equal(self._parameter_vector(shape_parameters, input_vals['alpha'][0]), fom[0]):
            rom.add_snapshot_sensitivities(fom[0], S)

    def _stored_sensitivity_products(self, input_vals, u_vec, d_inputs, g):
        """d_inputs[q] = -S_q^T g for csdl's reverse request with cotangent g
        on u_vec (forward mode; see compute_jacvec_product). One Allreduce of
        n_q numbers. Collective."""
        S, layout = self._forward_sensitivities(input_vals, u_vec)
        local = np.ascontiguousarray(S.T @ np.asarray(g, dtype=np.float64))
        total = np.empty_like(local)
        self.mesh.mesh.comm.Allreduce(local, total, op=MPI.SUM)
        for name, columns, shape in layout:
            d_inputs[name] = -total[columns].reshape(shape)
        PETSc.Sys.Print("d_inputs from the stored forward sensitivities: {}".format(-total))
