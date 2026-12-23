import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import dolfinx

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
from dragonfly_sim.utils.memory_log import memory_log, rss_gib, peak_rss_gib
from dragonfly_sim.core.postprocessor import DG_postprocessor


def _process_memory_gib():
    """(resident size, peak resident size) of this process in GiB, from
    /proc/self/status (Linux); (nan, nan) where it is unavailable."""
    return rss_gib(), peak_rss_gib()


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
                 reduced_order_model=None, derivative_mode='reverse', mesh_warp_err_tol=None,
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
        Forward mode does not yet support a reduced_order_model.
        mesh_warp_err_tol: the kd-tree pruning tolerance of the IDW mesh warp
        (IDWarp_jax err_tol); None keeps IDWarp_jax's default.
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
        flow model's max_newton_iterations).
        """
        super().__init__()
        self.mesh_warp_err_tol = None if mesh_warp_err_tol is None else float(mesh_warp_err_tol)
        if fom_restart not in ('warm', 'cold', None):
            raise ValueError("fom_restart must be 'warm', 'cold' or None, not {!r}".format(fom_restart))
        self.fom_restart = fom_restart
        self.fom_restart_cfl0 = float(fom_restart_cfl0)
        self.fom_restart_max_steps = None if fom_restart_max_steps is None else int(fom_restart_max_steps)
        self.fom_restarts = 0               # how many full-order solves were solved a second time

        if derivative_mode not in ('reverse', 'forward'):
            raise ValueError("derivative_mode must be 'reverse' or 'forward', got {!r}".format(
                derivative_mode))
        if derivative_mode == 'forward' and reduced_order_model is not None:
            raise NotImplementedError("derivative_mode='forward' does not support a reduced-order "
                                      "model yet: use derivative_mode='reverse' with a ROM")
        self.derivative_mode = derivative_mode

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
        # (parameter vector, converged) of the last evaluation if the FOM
        # solved it, else None: a re-evaluation of that design skips the ROM
        # (see _solve)
        self._fom_design = None

        # Naming suffix for exported files
        self.filename_suffix = filename_suffix

        # Free the flow solver's matrices after every forward solve and the
        # condensed dR/dU after every condensed adjoint
        # (sim_model.release_solver), so the two never coexist; they are
        # rebuilt when next needed. For memory-bound runs (3D RANS).
        self.release_solver_memory = False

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
        # solver's. The block Krylov basis takes (number of right-hand sides) times the
        # column solver's memory
        self.forward_block_restart = None
        # HPDDM's -ksp_hpddm_deflation_tol: drops right-hand-side directions that are
        # (nearly) linearly dependent on the others. Shape columns often are -- FFD
        # control points whose wall motions are combinations of others' -- and without
        # it the block method breaks down at its first iteration
        self.forward_block_deflation_tol = 1e-8
        # HPDDM's -ksp_hpddm_recycle for the recycling block method (forward_block_type
        # 'bgcrodr'): the number of harmonic Ritz vectors kept across restarts. 0: HPDDM's
        # default (20 for GCRODR methods, unused by 'bgmres'). With it or an inner GMRES the
        # block solve is for an orthonormal basis of the right-hand sides, see _block_tangent_solve
        self.forward_block_recycle = 0
        # Precondition the block method with an inner solve: up to this many iterations (one
        # cycle, no restarts) of block GMRES on the full tangent operator, itself with the
        # preconditioner configured above, down to forward_block_inner_rtol relative. The outer
        # method then takes few iterations, so it stores few vectors, but it has to be HPDDM's
        # 'flexible' variant, because the preconditioner changes from one iteration to the next.
        # 0: the configured preconditioner itself
        self.forward_block_inner_iterations = 0
        self.forward_block_inner_rtol = 0.1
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
        # one block. The block Krylov basis holds (columns per block) x (restart + 1)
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
        # [iterations of the inner GMRES in the last block solve], see _nest_inner_gmres
        self._inner_iteration_count = [0]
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

        memory_log.mark("boundaries tagged")
        if self.shape_parameterized:
            # The JAX-based IDWarp implementation as mesh warper
            self.mesh_warper = IDWarp_jax(self.mesh, wall_meshtag_val=self.WALL_TAG,
                                          anchor_meshtag_vals=(self.FARFIELD_TAG,),
                                          **({} if self.mesh_warp_err_tol is None
                                             else {"err_tol": self.mesh_warp_err_tol}))

            self.mesh_warper.derivative_timer = self._record_derivative_time
            PETSc.Sys.Print("Initialized mesh warping object")
            memory_log.mark("mesh warper set up")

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

        if self.reduced_order_model is not None:
            self.reduced_order_model.set_up(self.sim_model)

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
        if self.derivative_mode == 'forward':
            # what the forward sensitivities seed the flow with: dW/dp, as a
            # numerical function outside the graph, and the warp's forward
            # derivative; both compiled now, not inside a csdl callback
            self._wall_jacobian_fn = shape.wall_displacement_jacobian_function()
            self.mesh_warper.prepare_forward()
            self._deform_mesh_output = motions
        return motions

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
            # (_forward_sensitivities), so the derivative goes to
            # shape_parameters and none through mesh_node_motions, which would
            # count it twice. That requires the motions to be the warp of the
            # shape's wall displacement, i.e. deform_mesh()'s output.
            if mesh_node_motions is not self._deform_mesh_output:
                raise ValueError("derivative_mode='forward' needs the mesh_node_motions returned by "
                                 "this model's deform_mesh()")
            self.declare_derivative_parameters(of='u_vec', wrt='mesh_node_motions', dependent=False)
        elif mesh_node_motions is not None:
            # We have declared shape_parameters as an input here, just for logging and computation purposes,
            # not because we actually need it; mesh_node_motions carries the effect of the shape_parameters.
            self.declare_derivative_parameters(of='u_vec', wrt='shape_parameters', dependent=False)

        return u_vec

    def solve_forward(self, alpha=None):
        """
        One flow solve on the current (undeformed) mesh, without CSDL: set
        alpha (radians; default: the boundary dictionary's), solve, print the
        coefficients. Warm-starts from the previous solve. Call set_up_sim()
        first. Returns (u_vec array, converged, forces), forces being
        DG_postprocessor.forces_and_coefficients (L, D, c_l, c_d, the moments, and
        the friction drag for a viscous model).
        """
        if alpha is not None:
            self.sim_model.set_angle_of_attack(alpha)
            self.postprocessor.set_angle_of_attack(alpha)
        self.sim_model.compute_weakform()
        solution, converged = self._solve(
            self._parameter_vector(None, self.sim_model.farfield_conditions['alpha']))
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

    def solve_residual_equations(self, input_vals, output_vals):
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
        if (self.write_once_per_design and self._last_written_design is not None
                and np.array_equal(design, self._last_written_design)):
            PETSc.Sys.Print("Same design as the last written frame: not writing eval_idx {}".format(
                self.eval_idx))
        else:
            PETSc.Sys.Print("Writing aligned output frame at eval_idx {} (FOM solution)".format(
                self.eval_idx))
            # we write the deformation and the solution outputs to the same time step indices
            if mesh_node_motions is not None:
                self.mesh.write_deformation_output(mesh_node_motions, self.eval_idx)
            self.sim_model.write_solution_output(self.eval_idx,
                                                 solution_array=solution_output)
            self._last_written_design = design

        # Explicitly collect garbage and cleanup PETSc objects
        gc.collect()
        PETSc.garbage_cleanup(self.mesh.mesh.comm)

        self._log_memory("after Euler PDE solve")

        self.eval_idx += 1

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
        snapshots), from the warm start projected onto the basis, and its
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
        accept it.
        """
        # the forward solve needs the memory of the last design's adjoint operators
        self._release_adjoint_cache()
        rom = self.reduced_order_model
        if rom is None:
            return self._run_fom_solve()
        rom.discard_adjoint()

        repeat = self._fom_design is not None and np.array_equal(parameter_vector, self._fom_design[0])
        rom_result = rom_forces = None
        if repeat:
            PETSc.Sys.Print("Re-evaluating the design the FOM solved last: skipping the ROM")
        else:
            self.sim_model.interpolate_solution_vector(self.previous_solution)
            rom_result = rom.solve(self.sim_model, parameter_vector)
            if rom_result is not None:
                rom_forces = self._log_rom_solve(rom_result)
        accept_rom = rom_result is not None and rom_result.accepted
        if accept_rom and not rom.run_fom_every_evaluation:
            PETSc.Sys.Print("Accepting ROM solution")
            self._fom_design = None
            return rom_result.solution, True

        solution_fom, fom_converged = self._run_fom_solve()
        if rom_forces is not None and fom_converged:
            self._log_rom_error(rom_forces)
        if accept_rom:
            PETSc.Sys.Print("Accepting ROM solution (FOM run for comparison)")
            self._fom_design = None
            return rom_result.solution, True

        PETSc.Sys.Print("Accepting FOM solution")
        finite = self.mesh.mesh.comm.allreduce(bool(np.all(np.isfinite(solution_fom))), op=MPI.LAND)
        converged = fom_converged and finite
        if converged and repeat and self._fom_design[1]:
            PETSc.Sys.Print("The snapshot of this design is already stored")
        elif converged:
            self.sim_model.set_u_vec(solution_fom)
            rom.add_snapshot(self.sim_model, parameter_vector)
            sigma = rom.snapshot_singular_values()
            if self.mesh.mesh.comm.Get_rank() == 0 and sigma is not None:
                self.data_store.global_snapshot_sing_vals_per_iteration += [(self.eval_idx, sigma)]
        else:
            PETSc.Sys.Print("Not adding a ROM snapshot: the FOM solve did not converge")
        self._fom_design = (np.array(parameter_vector, dtype=float), converged)
        return solution_fom, fom_converged

    def _log_rom_solve(self, result):
        # coefficients of the ROM solution, logged like the FOM's
        _, cl = self.postprocessor.compute_cl(result.solution)
        _, cd = self.postprocessor.compute_cd(result.solution)
        cms = self._moment_coefficients(result.solution)
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.ROM_walltime += [(self.eval_idx, result.walltime)]
            self.data_store.rom_relative_residuals += [(self.eval_idx, result.eta)]
            self.data_store.ROM_force_coefficients += [(self.eval_idx, cd, cl) + cms]
            self.data_store.ROM_meets_threshold += [(self.eval_idx, result.accepted)]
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

    def _moment_coefficients(self, solution):
        # the coefficient of every moment of the postprocessor, in order
        return tuple(self.postprocessor.compute_moment(solution, spec)[1]
                     for spec in self.postprocessor.moment_specs)

    def _moment_log_string(self, coefficients):
        return "".join(", c_m_{}: {}".format(spec.name, c)
                       for spec, c in zip(self.postprocessor.moment_specs, coefficients))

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

    def _fom_restart(self, initial_condition, residual_norm):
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
            # start at fom_restart_cfl0, not at the previous solve's final CFL
            sim.ptc_settings = {**(saved[1] or {}), 'cfl0': self.fom_restart_cfl0}
            sim.ptc_warm_start = False
        try:
            residual_norm = sim.solve_system().norm()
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

    def _run_fom_solve(self):
        # Run the FOM model and output its solution

        # store pre-FOM time stamp for performance profiling
        fom_pre_time = perf_counter()

        # use the most recent converged solution as warm start
        initial_condition = self.previous_solution
        self.sim_model.interpolate_solution_vector(initial_condition)

        # solve the FOM
        # an incoming state that already meets the convergence criterion
        # needs no solver (SNES, KSP/PC, matrices): skip building it
        if self.sim_model.incoming_state_converged():
            residual_norm = self.sim_model.residual_vec_physical.norm()
        else:
            self.sim_model.set_up_solver()
            residual_norm = self.sim_model.solve_system().norm()
            if self._restart_needed(initial_condition):
                residual_norm = self._fom_restart(initial_condition, residual_norm)
        fom_converged = self.sim_model.solver_converged
        eta = self.sim_model.relative_residual_norm(residual_norm)
        solution_fom = self.sim_model.u_vec.x.petsc_vec.getArray().copy()
        memory_log.mark("flow solved")
        if self.release_solver_memory:
            self.sim_model.release_solver()
            memory_log.mark("flow solver released")

        self._log_memory("after FOM solve, before doing anything else")

        # store post-FOM time stamp for performance profiling
        fom_post_time = perf_counter()
        PETSc.Sys.Print("FOM wall time: {}".format(fom_post_time - fom_pre_time))

        L_fom, cl_fom = self.postprocessor.compute_cl(solution_fom)
        D_fom, cd_fom = self.postprocessor.compute_cd(solution_fom)
        cms_fom = self._moment_coefficients(solution_fom)
        self._last_fom_coefficients = (cd_fom, cl_fom) + cms_fom

        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.FOM_walltime += [(self.eval_idx, fom_post_time - fom_pre_time)]
            self.data_store.fom_relative_residuals += [(self.eval_idx, eta)]
            self.data_store.FOM_force_coefficients += [(self.eval_idx, cd_fom, cl_fom) + cms_fom]
        PETSc.Sys.Print("FOM coefficients: c_d: {}, c_l: {}".format(cd_fom, cl_fom) + self._moment_log_string(cms_fom))
        PETSc.Sys.Print("FOM relative residual norm eta: {} (||r||: {})".format(
            eta, residual_norm))

        return solution_fom, fom_converged

    def apply_inverse_jacobian(self, input_vals, outputs, d_outputs, d_residuals, mode):
        pre_apply_inverse_jacobian_time = perf_counter()
        # Here we solve the adjoint equation when calculating derivatives for optimization
        print("starting apply_inverse_jacobian in DG_windtunnel_model...")

        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        shape_parameters = input_vals['shape_parameters'] if 'shape_parameters' in input_vals else None
        alpha = input_vals['alpha'][0]
        u_vec = outputs['u_vec'] # numpy array

        if mode == 'rev' and self.derivative_mode == 'forward':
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

            rom = self.reduced_order_model
            if (rom is not None and rom.adjoint is not None
                    and rom.adjoint.matches(self._parameter_vector(shape_parameters, alpha), u_vec)):
                # The accepted solution is the ROM's: the adjoint of its
                # projected (LSPG) equations, lifted to the full state, which
                # compute_jacvec_product then uses like the full-order one
                d_residuals['u_vec'] = rom.adjoint.solve(self.sim_model, d_outputs['u_vec'])
                self._log_adjoint("rom", pre_apply_inverse_jacobian_time)
                return

            if self.sim_model.has_condensed_jacobian:
                self._condensed_adjoint(d_outputs, d_residuals,
                                        self._adjoint_state_key(u_vec, alpha, mesh_node_motions))
                if self.release_solver_memory:
                    self.sim_model.release_solver()
                PETSc.garbage_cleanup()
                self._log_adjoint("fom", pre_apply_inverse_jacobian_time)
                return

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

            self._log_adjoint("fom", pre_apply_inverse_jacobian_time)
        else:
            raise ValueError("mode must be 'fwd' or 'rev', got {!r}".format(mode))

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
        if self.mesh.mesh.comm.Get_rank() == 0:
            self.data_store.adjoint_solves += [(self.eval_idx - 1, kind, walltime)]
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
            ksp = self.sim_model.linearized_solver(
                transpose=True, prefix="adj_", rtol=self.linear_solver_rtol,
                atol=self.linear_solver_atol, max_it=self.linear_solver_max_it,
                release_operands=True, matrix_free=self.adjoint_matrix_free,
                ksp_options=self.adjoint_ksp_options, pc_operator=self.adjoint_preconditioner_operator)
            self._adjoint_cache = {'key': state_key, 'ksp': ksp}
            self._adjoint_request = 0
            memory_log.mark("adjoint operator assembled")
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
        ksp.setUp()
        ksp.getPC().setUpOnBlocks()
        setup_time = perf_counter() - pre_setup
        if request == 0:
            memory_log.mark("adjoint preconditioner set up")
        pre_solve = perf_counter()
        ksp.solve(rhs, sol)
        solve_time = perf_counter() - pre_solve
        PETSc.Sys.Print("adj_ timing: preconditioner setup {:.2f} s, Krylov solve {:.2f} s".format(
            setup_time, solve_time))
        memory_log.mark("adjoint {} solved".format(request))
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

    def _release_adjoint_cache(self):
        """Free what the adjoint of the last state keeps: the transposed matrices
        and KSP, the cached jacvec operators and the derived fields' cached
        Jacobians."""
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
            self.sim_model._return_freed_memory()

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
        d_inputs = (dR/dinputs)^T d_residuals. With derivative_mode='forward'
        it is instead the contraction of d_residuals (passed through by
        apply_inverse_jacobian) with the stored sensitivities S = du/dq,
        d_inputs[q] = -S_q^T d_residuals: csdl negates d_inputs, so the input
        cotangent it receives is S^T g, exactly the adjoint method's.

        mode 'fwd': d_residuals = (dR/dinputs) d_inputs, the tangent
        (OpenMDAO's apply_linear in fwd mode).
        """
        pre_compute_jacvec_product_time = perf_counter()
        print("starting compute_jacvec_product in DG_windtunnel_model...")

        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        alpha = input_vals['alpha'][0]
        u_vec = outputs['u_vec'] # numpy array

        # apply the input mesh node motions to the mesh of the sim model,
        # apply the angle of attack and compute the weak form
        self._linearize(input_vals, None)

        if mode == 'rev' and self.derivative_mode == 'forward':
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
        tolerance. With forward_block_inner_iterations the preconditioner is
        wrapped in an inner block GMRES (_nest_inner_gmres), which needs the
        'flexible' variant. Collective."""
        inner = int(self.forward_block_inner_iterations or 0)
        restart = self.forward_block_restart
        if restart is None:
            # what _forward_ksp configured the column KSP with (petsc4py cannot read it back)
            restart = (self.forward_ksp_options or {}).get("ksp_gmres_restart", self._TANGENT_GMRES_RESTART)
        if inner or ksp.getType() == PETSc.KSP.Type.FGMRES:
            variant = "flexible"
        else:
            variant = self._HPDDM_VARIANTS[ksp.getPCSide()]
        tolerances = ksp.getTolerances()
        # what _revert_to_column_ksp restores
        self._column_ksp_type = ksp.getType()
        # every option the column KSP was configured with stays in the options database;
        # setFromOptions re-reads them with the HPDDM type and settings added
        options = {
            **(self.forward_ksp_options or {}),
            "ksp_type": PETSc.KSP.Type.HPDDM,
            "ksp_hpddm_type": self.forward_block_type,
            "ksp_hpddm_variant": variant,
            "ksp_gmres_restart": int(restart),
            "ksp_hpddm_deflation_tol": self.forward_block_deflation_tol,
            **({"ksp_hpddm_recycle": int(self.forward_block_recycle)} if self.forward_block_recycle else {}),
            **(self.forward_block_options or {}),
        }
        if inner:
            if options["ksp_hpddm_variant"] != "flexible":
                raise ValueError("forward_block_inner_iterations needs ksp_hpddm_variant 'flexible' (the inner solve "
                                 "is a varying preconditioner), not {!r}".format(options["ksp_hpddm_variant"]))
            options.update(self._nest_inner_gmres(ksp, inner))
        self.sim_model._apply_ksp_options(ksp, options)
        if ksp.getTolerances() != tolerances:
            raise RuntimeError("the block tangent KSP lost the column solver's tolerances: {} != {}".format(
                ksp.getTolerances(), tolerances))

    def _nest_inner_gmres(self, ksp, iterations):
        """Replace ksp's preconditioner by a PCKSP: up to `iterations`
        iterations of block GMRES on ksp's operator, preconditioned from the
        right by the preconditioner ksp had. Returns the inner solver's
        options, for the _apply_ksp_options call that configures ksp. The inner
        solver and the new PC have their own options prefix; the moved
        preconditioner keeps its prefix, so its options still apply.
        Collective."""
        configured = ksp.getPC()
        prefix = ksp.getOptionsPrefix() + self._INNER_PREFIX
        nested = PETSc.PC().create(ksp.getComm())
        nested.setOptionsPrefix(prefix)
        nested.setOperators(*ksp.getOperators())
        nested.setType(PETSc.PC.Type.KSP)
        nested.setUseAmat(True)
        inner = nested.getKSP()
        inner.setOptionsPrefix(prefix)          # (sets its default PC's prefix: before setPC)
        inner.setPC(configured)
        count = self._inner_iteration_count = [0]

        def monitor(_, its, rnorm):
            count[0] += its > 0

        inner.setMonitor(monitor)
        ksp.setPC(nested)
        return {self._INNER_PREFIX + key: value for key, value in {
            "ksp_type": PETSc.KSP.Type.HPDDM,
            "ksp_hpddm_type": "bgmres",
            "ksp_hpddm_variant": "right",
            "ksp_hpddm_orthogonalization": "mgs",
            "ksp_hpddm_deflation_tol": self.forward_block_deflation_tol,
            "ksp_gmres_restart": iterations,
            "ksp_max_it": iterations,
            "ksp_rtol": self.forward_block_inner_rtol,
            "ksp_atol": 1e-50,
        }.items()}

    # options prefix, after the tangent KSP's, of the inner solver of _nest_inner_gmres
    _INNER_PREFIX = "inner_"

    def _configured_pc(self, ksp):
        """The tangent KSP's configured preconditioner: its PC, or the one that
        _nest_inner_gmres moved into the inner solver."""
        pc = ksp.getPC()
        nested = pc.getOptionsPrefix() == (ksp.getOptionsPrefix() or "") + self._INNER_PREFIX
        return pc.getKSP().getPC() if nested else pc

    def _revert_to_column_ksp(self, ksp):
        """Turn a KSP that _convert_to_block_ksp converted back into the column
        solver's Krylov method, keeping its preconditioner -- set up, with its
        factors, and without the inner solve -- for the column-by-column repeat
        of a failed block solve."""
        pc = self._configured_pc(ksp)
        if pc != ksp.getPC():
            ksp.setPC(pc)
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
        counted with its block's iteration count, those of the inner solves
        (forward_block_inner_iterations) included, so the sum is the number of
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
            block_iterations=[], block_inner_iterations=[], block_columns=[], fallback_columns=[], set_up=False,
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
                            iterations[j] = its + rec['block_inner_iterations'][-1]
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

    @staticmethod
    def _apply_to_columns(A, X):
        """A X for rank-local columns X (n_owned, k). Collective."""
        x, y = A.createVecRight(), A.createVecLeft()
        out = np.empty((y.getLocalSize(), X.shape[1]))
        for j in range(X.shape[1]):
            set_petsc_vec_array(x, X[:, j])
            A.mult(x, y)
            out[:, j] = y.getArray()
        x.destroy()
        y.destroy()
        return out

    def _orthonormal_columns(self, B, cutoff):
        """(Q, C) with B = Q C up to `cutoff` per column: Q the rank-local rows
        of an orthonormal basis of the columns of the distributed B (n_owned,
        k), C its (rank, k) coefficients, the same on every rank. From the SVD
        of the ranks' stacked QR factors, so it resolves dependent columns to
        rounding error, unlike B^T B. At least one column. Collective."""
        comm = self.mesh.mesh.comm
        q, r = np.linalg.qr(B)
        parts = comm.gather(r, root=0)
        U, sigma, Vt = comm.bcast(np.linalg.svd(np.vstack(parts), full_matrices=False)
                                  if comm.rank == 0 else None, root=0)
        dropped = np.sqrt(np.cumsum(sigma[::-1] ** 2))[::-1]        # norm of what a cut before i drops
        n = max(1, int(np.sum(dropped > max(cutoff, 1e-14 * dropped[0]))))
        first = comm.exscan(r.shape[0]) or 0
        return q @ U[first:first + r.shape[0], :n], sigma[:n, None] * Vt[:n]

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
        pc = self._configured_pc(ksp)
        memory_log.mark("tangent operator assembled")
        t0 = perf_counter()
        ksp.setUp()
        pc.setUpOnBlocks()
        setup_time = perf_counter() - t0
        memory_log.mark("tangent preconditioner set up")
        rss1, _ = _process_memory_gib()
        rec['set_up'] = True
        rec['setup_time'] += setup_time
        rec['rss_before_setup_gib'] = comm.allreduce(rss0, op=MPI.SUM)
        rec['setup_rss_gib'] = comm.allreduce(rss1 - rss0, op=MPI.SUM)
        rec['mumps'] = mumps_factor_statistics(pc, comm)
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
        rhs = B[:, columns] / scale
        guess = start = None if X0 is None else X0[:, columns] / scale
        combine = None
        if "gcrodr" in self.forward_block_type or self.forward_block_inner_iterations:
            # Solve for an orthonormal basis of the initial residuals instead of for linearly
            # dependent columns. HPDDM's (B)GCRODR diverges on those: it re-estimates the block's
            # rank at every restart, but the vectors it recycles keep the rank they were made
            # with. With an inner GMRES the block method broke down on them at its first iteration.
            if start is not None:
                rhs = rhs - self._apply_to_columns(A, start)
                guess = None
            rhs, combine = self._orthonormal_columns(rhs, 0.1 * ksp.getTolerances()[1])
        sizes = (A.getSizes()[0], (None, rhs.shape[1]))
        Bm = PETSc.Mat().createDense(sizes, comm=comm)
        Bm.setUp()
        Bm.getDenseArray()[:] = rhs
        Bm.assemble()
        Xm = Bm.duplicate()
        if guess is not None:
            Xm.getDenseArray()[:] = guess
        Xm.assemble()
        ksp.setInitialGuessNonzero(guess is not None)
        setup_time = self._set_up_tangent_ksp(ksp)
        self._inner_iteration_count[0] = 0
        t0 = perf_counter()
        ksp.matSolve(Bm, Xm)
        solve_time = perf_counter() - t0
        memory_log.mark("tangent block solved")
        inner = int(self._inner_iteration_count[0])
        if self._tangent_record is not None:
            self._tangent_record['solve_time'] += solve_time
            self._tangent_record['block_inner_iterations'].append(inner)
        its = int(ksp.getIterationNumber())
        converged = ksp.getConvergedReason()

        X = np.zeros_like(B, dtype=np.float64)
        solution = Xm.getDenseArray()
        if combine is not None:
            solution = solution @ combine + (0.0 if start is None else start)
        X[:, columns] = solution * scale
        for v in (Bm, Xm):
            v.destroy()
        rnorms, bnorms = self._true_residual_norms(A, B, X, columns)
        ok = (converged > 0 and bool(np.isfinite(rnorms).all())
              and bool(np.all(rnorms <= self._tangent_residual_limits(bnorms))))
        PETSc.Sys.Print("fwd_ block solve ({}, {} right-hand sides{}): {} block iterations{}, "
                        "max true residual norm {:.3e} [{}]; preconditioner setup {:.2f} s, "
                        "Krylov solve {:.2f} s".format(
                            self.forward_block_type, k,
                            "" if combine is None else " of rank {}".format(combine.shape[0]), its,
                            " (+ {} of the inner GMRES)".format(inner) if inner else "", rnorms.max(),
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
        flow solve, so every output row of the design reuses it. Collective.
        """
        state_key = self._forward_state_key(input_vals, u_vec)
        cache = self._forward_cache
        if (cache is not None and cache.get('S') is not None
                and self._forward_keys_equal(cache['key'], state_key)):
            return cache['S'], cache['layout']

        pre_time = perf_counter()
        mesh_node_motions = input_vals['mesh_node_motions'] if 'mesh_node_motions' in input_vals else None
        alpha = input_vals['alpha'][0]
        phase = dict(wall_jacobian=0.0, idwarp_jvp=0.0, rhs_dRdx=0.0, rhs_dRdalpha=0.0)
        memory_log.mark("sensitivities: start")

        columns, layout = [], []
        if mesh_node_motions is not None:
            if self._wall_jacobian_fn is None:
                raise RuntimeError("derivative_mode='forward' with a shape parameterization needs the "
                                   "mesh node motions of deform_mesh()")
            shape_parameters = np.asarray(input_vals['shape_parameters'], dtype=np.float64)
            t0 = perf_counter()
            W, dW_dp = self._wall_jacobian_fn(shape_parameters)
            phase['wall_jacobian'] += perf_counter() - t0
            memory_log.mark("sensitivities: wall Jacobian", wall_jacobian=dW_dp)
            t0 = perf_counter()
            dr_dxmesh, destroy = self._dR_dx_operator(u_vec, alpha, mesh_node_motions)
            phase['rhs_dRdx'] += perf_counter() - t0
            memory_log.mark("sensitivities: dR/dx operator", wall_jacobian=dW_dp)
            for j in range(dW_dp.shape[1]):
                t0 = perf_counter()
                dX = self.mesh_warper.jacvec_forward(W, dW_dp[:, j].reshape(W.shape))
                t1 = perf_counter()
                columns.append(-self._dR_dx_apply(dr_dxmesh, dX))
                phase['idwarp_jvp'] += t1 - t0
                phase['rhs_dRdx'] += perf_counter() - t1
            t0 = perf_counter()
            if destroy:
                destroy_chained_operator(dr_dxmesh)
            phase['rhs_dRdx'] += perf_counter() - t0
            layout.append(('shape_parameters', slice(0, dW_dp.shape[1]), shape_parameters.shape))
        n_p = len(columns)
        t0 = perf_counter()
        columns.append(-self._dR_dalpha_local(u_vec, alpha, mesh_node_motions))
        phase['rhs_dRdalpha'] += perf_counter() - t0
        layout.append(('alpha', slice(n_p, n_p + 1), (1,)))
        B = np.column_stack(columns)
        rhs_time = perf_counter() - pre_time
        memory_log.mark("sensitivities: right-hand sides (mesh-warp JVPs)", right_hand_sides=(columns, B))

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
        memory_log.mark("sensitivities: stored, tangent solver released")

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
        return S, layout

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
