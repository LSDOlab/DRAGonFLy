"""
RANS shape optimization of ONERA's OAT15A airfoil with trust-region model management (TRMM,
utils/trust_region_optimization): the problem of airfoil_opt_rans_pod.py (DPW8 case 1a, Rizzi grid 2 cut
at 200 chords, the 15 FFD control-point motions and alpha; minimum drag with the lift and pitching moment
not below their baseline values), solved by a trust-region iteration instead of a single SLSQP run.

Every iteration has a center with the full-order solution and adjoints (also ROM snapshots); SLSQP
minimizes a model of the objective and constraints within a box of radius Delta around it (scaled design
variables: the control-point motions span [-1, 1], alpha in degrees); the full-order model at the result
decides by the ratio rho of the actual to the predicted decrease of the L1 merit whether it becomes the
next center, and how Delta changes. --model chooses the subproblem's model:

  fom     the full-order model itself (no ROM): the trust region only globalizes SLSQP; the reference
  paired  the paired hybrid ROM (concatenated state and per-output adjoint bases, test space
          [S^2 A V_s, Psi], trial directions W^-1 A^T Psi), first-order corrected at the center
  dual    plain LSPG with the dual-corrected outputs and adjoint (adjoint_solve='dual_corrected', a
          per-output adjoint basis), first-order corrected at the center

Within a subproblem a ROM solution is accepted at any finite residual: rho, not eta, judges the model.
Before the ROM has two snapshots (the first iteration) the model is the linear Taylor model at the center.
The final design is the last center, whose values are full order.

--method trrb runs the trust-region reduced-basis method of Keil, Mechelli, Ohlberger, Schindler and Volkwein
(ESAIM: M2AN 2021; utils/trust_region_reduced_basis) instead: the model is the ROM itself on a global basis
of every full-order state and adjoint (the Lagrangian reduced basis of the paper), enriched at every trial
point; the trust region bounds the ROM's estimated relative error (--indicator), the subproblem is projected
BFGS within it, and the lift and moment constraints enter through an augmented Lagrangian. --delta0 is then
that relative error (default 0.1). --constraints sqp makes the subproblem SLSQP on the ROM's drag, lift and
moment within a step box (cut back to the trust region) with an L1 merit, and --acceptance ratio accepts a
step on rho >= 0.1 instead of Algorithm 1's sufficient decrease (sqp's only test). With --model frozen,
--hyper-reduction mdeim gives the ROM's Newton loop the Jacobian of an MDEIM (core/hyper_reduction.py), trained on
the Jacobians of the full-order Newton iterates and rebuilt at every center like the ROM's basis; the residual
and the frozen test basis stay exact, so the ROM's solutions and adjoints are those without it, reached by a
cheaper Newton loop. --model lspg is the plain LSPG ROM on the local weighted state basis alone (--rb-size vectors in
total), rebuilt at every design the subproblem evaluates and never frozen, with its reduced adjoint;
--mode-derivatives gives half of the --rb-size vectors to the derivatives of the POD modes towards the design
(ReducedOrderModel mode_derivatives), from the state sensitivities of forward mode (derivative_mode='forward', the block
GMRES tangent solves with an HPDDM build), which replace the full-order adjoints; the subproblem's gradients then take
those of the nearest snapshot (sensitivity_gradients). With --derivative-directions sensitivity_modes that half, and the
vectors the snapshots cannot fill, are the leading modes of the state sensitivities at the center of the trust region
instead. With --hyper-reduction mdeim its MDEIM is rebuilt after every full-order solve and projected onto every new
basis. With --model frozen --basis local_weighted, --mode-derivatives gives half of the --rb-size vectors, and those the snapshots cannot fill, to the leading modes of the center's state
sensitivities, also in forward mode; the subproblem's gradients are then those of the frozen ROM. --trust-region wing (the default of --model lspg) takes the
trust-region settings of wing_opt_rans_pod.py. --adjoint-errors also compares every
accepted ROM adjoint with the full-order one (compute_all_adjoint_errors; a full-order adjoint solve per
output row, recorded as 'adjoint_fom_reference'). The DataStore, with data_store.trust_region_iterations,
is written to Result_dicts/TRMM_<suffix>.npy.

    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_trmm.py --model dual
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_trmm.py --model paired
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_trmm.py --model fom
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_trmm.py --method trrb --model lspg --constraints sqp \\
        --rb-size 15 --hyper-reduction mdeim --subproblem-maxiter 5 --mesh-warp rom [--mode-derivatives]
"""
import argparse
import os
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl
from modopt import CSDLAlphaProblem

from dragonfly_sim.utils.mesh_manager_utils import airfoil_inner_bdry_function
from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.utils.solver_utils import hpddm_available
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.core.reduced_order_model import ReducedOrderModel
from dragonfly_sim.core.hyper_reduction import HyperReductionComparison
from dragonfly_sim.utils.dv_sensitivity import attach_total_derivative_probe
from dragonfly_sim.utils.trust_region_optimization import TrustRegionModelManagement
from dragonfly_sim.utils.trust_region_reduced_basis import TrustRegionReducedBasis
from dragonfly_sim.core.postprocessor import DG_postprocessor
from dragonfly_sim.core.shape_design import FFDShapeParameterization, ControlPointMotions

MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "meshes")
# --trust-region wing: the trust-region arguments of wing_opt_rans_pod.py that differ from the class defaults (the
# defaults of its options, documented there), and its restart of failed warm-started full-order solves
WING_TRUST_REGION = dict(radius0=0.03, radius_max=0.1, radius_expand=1.5, radius_expand_rho=0.5, radius_shrink=0.7,
                         radius_shrink_failed=0.25, trial_max_steps=60, estimate_mode='diagnostic',
                         trial_adjoints='accepted', merit_weight=2.0, merit_weight_update='center',
                         max_subproblem_evaluations=100)
WING_PTC_WARM_CFL_MAX = 1e4
GRID_FILE = os.path.join("ONERA-ONERA-OAT15A-Rizzi", "ONERA-ONERA-OAT15A-Rizzi", "grid{0}", "OAT15A_Rizzi_{0}.cgns")


def make_parser():
    parser = argparse.ArgumentParser(description="RANS OAT15A drag minimization with trust-region model management")
    parser.add_argument("--model", choices=["fom", "paired", "dual", "frozen", "lspg"], default="dual",
                        help="the subproblem's model: the full-order model, the paired hybrid ROM, the "
                             "dual-corrected ROM (default dual) or the ROM frozen at the center (Petrov-Galerkin "
                             "with LSPG's test basis there and the center's adjoints as frozen dual; --method trrb), "
                             "or plain LSPG on the local weighted state basis, rebuilt at every design (lspg)")
    parser.add_argument("--mode-derivatives", action="store_true",
                        help="--model lspg: forward-mode derivatives, whose state sensitivities give the derivatives of "
                             "the POD modes, half of the --rb-size vectors; --model frozen --basis local_weighted: the "
                             "leading modes of the center's sensitivities instead (--derivative-directions)")
    parser.add_argument("--derivative-directions", choices=["pod_modes", "sensitivity_modes"], default=None,
                        help="--mode-derivatives: the derivatives of the POD modes, towards the design (--model lspg, its "
                             "default) or the leading modes of those along every parameter (frozen), or the leading modes "
                             "of the center's state sensitivities (frozen's default; ReducedOrderModel "
                             "derivative_directions)")
    parser.add_argument("--rom-gradients", choices=["nearest", "reduced", "full"], default="nearest",
                        help="--model lspg --mode-derivatives (full: also without, and frozen): the gradients at the ROM's solutions, from the state "
                             "derivatives stored at the nearest snapshot (default), from those of the ROM's own reduced "
                             "tangent equations, or from full-order adjoints at the ROM's solution "
                             "(ReducedOrderModel sensitivity_gradients)")
    parser.add_argument("--centering", choices=["auto", "none"], default="auto",
                        help="--model lspg: the offset the snapshots are centred on, the warm start (auto, default) or none, "
                             "as in project-sandbox: --mode-derivatives then appends derivatives of the POD modes only, not "
                             "the offset's derivative, a combination of the state derivatives")
    parser.add_argument("--block-restart", type=int, default=100,
                        help="--mode-derivatives with an HPDDM build: restart length of the block GMRES tangent solves; "
                             "their basis holds 16 x (restart + 1) state vectors (default 100: 1.3 GB on grid 2)")
    parser.add_argument("--grid", type=int, default=2, help="Rizzi grid level (default 2)")
    parser.add_argument("--farfield-radius", type=float, default=200.0,
                        help="cut the grid at this many chords from mid-chord (0: the full grid; default 200)")
    parser.add_argument("--mesh-dir", default=MESH_DIR, help="the directory holding ONERA-ONERA-OAT15A-Rizzi/")
    parser.add_argument("--adjoint-rb-size", type=int, default=5,
                        help="adjoint basis vectors per output row (default 5)")
    parser.add_argument("--method", choices=["trmm", "trrb"], default="trmm",
                        help="trust-region model management (default) or the TR-RB method of Keil et al.")
    parser.add_argument("--indicator", choices=["ncd", "residual"], default=None,
                        help="--method trrb: the error estimate of the trust region, the NCD-corrected output's "
                             "(||r_pr|| ||r_du||, --model dual; its default) or the ROM's relative residual "
                             "(--model frozen's default)")
    parser.add_argument("--local-basis", action="store_true",
                        help="--method trrb --model dual: the local weighted POD basis of trmm's dual ROM (10 state "
                             "and 5 adjoint vectors per output) instead of the global basis of every snapshot")
    parser.add_argument("--basis", choices=["global", "local_weighted"], default="global",
                        help="--model frozen: the state basis built at every center, the global POD basis of the "
                             "snapshots (default) or the local weighted one (design-distance weights about the "
                             "center, as trmm's dual ROM)")
    parser.add_argument("--rb-size", type=int, default=60,
                        help="--model frozen or lspg: basis vectors, at most (default 60: every snapshot)")
    parser.add_argument("--hyper-reduction", choices=["none", "mdeim", "ecsw"], default="none",
                        help="--model frozen or lspg: the Jacobian of the ROM's Newton loop exact (default) or from an "
                             "MDEIM trained on the full-order Newton Jacobians, rebuilt at every center (the residual "
                             "stays exact; HyperReductionComparison drive='mdeim'). ecsw, --model frozen: residual and "
                             "Jacobian on a few weighted cells, fitted at every center (drive='ecsw')")
    parser.add_argument("--ecsw-tol", type=float, default=1e-2,
                        help="--hyper-reduction ecsw: relative misfit of the cell weights (default 1e-2)")
    parser.add_argument("--mdeim-modes", type=int, default=10, help="--hyper-reduction mdeim: basis width (default 10)")
    parser.add_argument("--mdeim-points", type=int, default=None,
                        help="--hyper-reduction mdeim: sampled entries (default: one per basis vector)")
    parser.add_argument("--mdeim-max-rank", type=int, default=15,
                        help="--hyper-reduction mdeim: stored snapshot rank (default 15)")
    parser.add_argument("--mdeim-snapshots-per-solve", type=int, default=4,
                        help="--hyper-reduction mdeim: Newton Jacobians harvested per full-order solve, besides the "
                             "converged one (default 4)")
    parser.add_argument("--freeze-basis", action="store_true",
                        help="--model dual with a local weighted basis: build the basis once per trust-region "
                             "iteration, at the center, instead of at every design (ReducedOrderModel freeze_basis)")
    parser.add_argument("--constraints", choices=["augmented_lagrangian", "sqp"], default="augmented_lagrangian",
                        help="--method trrb: the constraints through an augmented Lagrangian (default) or SLSQP "
                             "subproblems on the ROM's outputs")
    parser.add_argument("--trust-region", choices=["class", "wing"], default=None,
                        help="--method trrb: the trust-region settings, TrustRegionReducedBasis' defaults (default) or "
                             "those of wing_opt_rans_pod.py (WING_TRUST_REGION; the default with --model lspg)")
    parser.add_argument("--acceptance", choices=["sufficient_decrease", "ratio"], default=None,
                        help="--method trrb: Algorithm 1's sufficient decrease test (the augmented Lagrangian's "
                             "default) or rho >= 0.1 (sqp's default and only test)")
    parser.add_argument("--delta0", type=float, default=None,
                        help="initial trust-region radius: inf-norm in the scaled design variables (trmm, default "
                             "0.25) or the estimated relative error (trrb, default 0.1)")
    parser.add_argument("--delta-max", type=float, default=None,
                        help="largest trust-region radius (default 2; trrb: largest estimated error, default 1)")
    parser.add_argument("--error-estimate", choices=["diagnostic", "bound", "penalty", "constraint"], default=None,
                        help="--method trrb --constraints sqp: whether the calibrated error estimate only is reported, cuts "
                             "the step back to --delta0's trust region, enters the subproblem's objective as a term in the "
                             "ROM's squared residual, or is a constraint of the subproblem (TrustRegionReducedBasis estimate_mode; default: --trust-region's)")
    parser.add_argument("--subproblem-maxiter", type=int, default=20,
                        help="SLSQP iterations per subproblem (default 20)")
    parser.add_argument("--max-iterations", type=int, default=50, help="trust-region iterations (default 50)")
    parser.add_argument("--max-full-order", type=int, default=150,
                        help="full-order solves of new designs, at most (default 150)")
    parser.add_argument("--write-every-iteration", action="store_true",
                        help="write the DataStore (Result_dicts/TRMM_<suffix>.npy) after every trust-region "
                             "iteration, replacing the previous one, instead of only at the end")
    parser.add_argument("--mesh-warp", choices=["full", "rom"], default="full",
                        help="the mesh warp: the full IDW warp (default), or its reduced-order model "
                             "(DG_windtunnel_model(mesh_warp_rom=True), core/meshwarping_rom.py)")
    parser.add_argument("--warp-rom-tol", type=float, default=1.0,
                        help="--mesh-warp rom: bound on the indicator, a conservative estimate of the interior motion "
                             "error over the local node spacing (default 1)")
    parser.add_argument("--warp-rom-basis", choices=["global", "local_weighted"], default="global",
                        help="--mesh-warp rom: the POD basis of the warp snapshots (default global)")
    parser.add_argument("--warp-rom-rb-size", type=int, default=None,
                        help="--mesh-warp rom: basis width (default: every direction for global, 20 for "
                             "local_weighted)")
    parser.add_argument("--warp-rom-seed-random", type=int, default=10,
                        help="--mesh-warp rom: Latin-hypercube seed designs on top of the +-bound ones (default 10)")
    parser.add_argument("--evaluate-at", default=None,
                        help="instead of optimizing, evaluate the full-order values and gradients at the design x of "
                             "this .npz (a run's final_center.npz), write them to evaluated_center.npz and stop: "
                             "e.g. a --mesh-warp rom run's final design with --mesh-warp full")
    parser.add_argument("--adjoint-errors", action="store_true",
                        help="compare every accepted ROM adjoint with the full-order one (compute_all_adjoint_errors)")
    return parser


def mesh_warp_kwargs(args):
    """DG_windtunnel_model's mesh warp switch and options from --mesh-warp and --warp-rom-*."""
    if getattr(args, "mesh_warp", "full") != "rom":
        return {}
    basis = getattr(args, "warp_rom_basis", "global")
    rb_size = getattr(args, "warp_rom_rb_size", None)
    if rb_size is None and basis == "local_weighted":
        rb_size = 20
    return dict(mesh_warp_rom=True,
                mesh_warp_rom_options=dict(tol=getattr(args, "warp_rom_tol", 1.0), basis_mode=basis,
                                           rb_size=rb_size, seed_random=getattr(args, "warp_rom_seed_random", 10)))


def wing_trust_region(args):
    """Whether --trust-region (or its default) asks for wing_opt_rans_pod.py's settings."""
    choice = getattr(args, "trust_region", None)
    return choice == "wing" or (choice is None and args.model == "lspg")


def build(args):
    """The problem of the command line `args`: a SimpleNamespace of prob, windtunnel, rom (None for 'fom'),
    sim and the baseline D, L, M_pitch (nondimensional)."""

    mesh_path = os.path.join(args.mesh_dir, GRID_FILE.format(args.grid))
    radius = args.farfield_radius if args.farfield_radius > 0 else None
    mesh_from_file, mesh_info = load_dolfinx_mesh(mesh_path, MPI.COMM_WORLD, farfield_radius=radius)
    PETSc.Sys.Print("Rizzi grid {}{}: {} cells".format(
        args.grid, "" if radius is None else " cut at {:g} chords".format(radius), mesh_info["n_cells"]))

    # DPW8 test case 1a. The RANS model's Re is per unit length of the mesh, whose chord is 1
    M_0, attack, Re, T_inf = 0.73, np.radians(1.5), 3e6, 271.0
    boundary_dict = {'rho': 1.0, 'M': M_0, 'p': 1.0, 'alpha': attack}

    # vertical motions of the control points of an FFD block around the airfoil, +/- 0.01 chords
    shape = FFDShapeParameterization([5, 3], [2, 2], layers=[ControlPointMotions({1: 0.01})])

    recorder = csdl.Recorder(inline=False)
    recorder.start()

    # the ROMs of airfoil_opt_rans_pod.py (--adjoint-bases per_output; --dual-corrected for 'dual'). The
    # trust region sets eta_threshold per evaluation: 0 at the centers and trial points, inf in the subproblems
    rom = None
    if args.model == "paired":
        rom = ReducedOrderModel(rb_size=10, basis_mode='local_weighted', eta_threshold=0.0,
                                distance_weighting='total_derivative', cubic_cutoff=0.8, adjoint_max_rank=60,
                                adjoint_snapshots='concatenate', test_space='hybrid', hybrid_trial='paired',
                                adjoint_bases='per_output', adjoint_rb_size=args.adjoint_rb_size)
    elif args.model == "dual" and getattr(args, "method", "trmm") == "trrb" and not getattr(args, "local_basis", False):
        # the Lagrangian reduced basis of TR-RB: every state and adjoint snapshot, no truncation or weighting
        rom = ReducedOrderModel(rb_size=60, basis_mode='global', max_rank=60, eta_threshold=0.0, min_snapshots=1,
                                adjoint_snapshots='separate', adjoint_solve='dual_corrected',
                                adjoint_bases='per_output', adjoint_rb_size=60, adjoint_max_rank=60)
    elif args.model == "frozen":
        weighting = dict(distance_weighting='total_derivative', cubic_cutoff=0.8) \
            if getattr(args, "basis", "global") == "local_weighted" else {}
        rom = ReducedOrderModel(rb_size=getattr(args, "rb_size", 60), basis_mode=getattr(args, "basis", "global"),
                                max_rank=60, eta_threshold=0.0, min_snapshots=1, test_space='frozen',
                                mode_derivatives=getattr(args, "mode_derivatives", False),
                                sensitivity_gradients=getattr(args, "rom_gradients", "nearest") == "full" and "full",
                                derivative_directions=getattr(args, "derivative_directions", None), **weighting)
    elif args.model == "lspg":
        # the state basis alone, rebuilt at every design; with derivatives, half of the vectors are the modes'
        rom = ReducedOrderModel(rb_size=args.rb_size, basis_mode='local_weighted', eta_threshold=0.0, min_snapshots=1,
                                max_rank=60, distance_weighting='total_derivative', cubic_cutoff=0.8,
                                centering=None if getattr(args, "centering", "auto") == "none" else "auto",
                                mode_derivatives=args.mode_derivatives,
                                sensitivity_gradients=(args.mode_derivatives or getattr(args, "rom_gradients", "nearest") == "full")
                                and getattr(args, "rom_gradients", "nearest"),
                                derivative_directions=args.derivative_directions)
    elif args.model == "dual":
        # TR-RB starts with one snapshot
        rom = ReducedOrderModel(rb_size=10, basis_mode='local_weighted', eta_threshold=0.0,
                                distance_weighting='total_derivative', cubic_cutoff=0.8, adjoint_max_rank=60,
                                adjoint_snapshots='separate', adjoint_solve='dual_corrected',
                                adjoint_bases='per_output', adjoint_rb_size=args.adjoint_rb_size,
                                min_snapshots=1 if getattr(args, "method", "trmm") == "trrb" else 2,
                                freeze_basis=getattr(args, "freeze_basis", False))

    hyper_reduction = None
    if getattr(args, "hyper_reduction", "none") == "mdeim":
        if args.model not in ("frozen", "lspg"):
            raise SystemExit("--hyper-reduction mdeim needs --model frozen or lspg")
        hyper_reduction = HyperReductionComparison(
            methods=("mdeim",), drive="mdeim", mdeim_n_modes=args.mdeim_modes, mdeim_n_points=args.mdeim_points,
            mdeim_max_rank=args.mdeim_max_rank, mdeim_max_snapshots_per_solve=args.mdeim_snapshots_per_solve)
    elif getattr(args, "hyper_reduction", "none") == "ecsw":
        if args.model != "frozen":
            raise SystemExit("--hyper-reduction ecsw needs --model frozen")
        hyper_reduction = HyperReductionComparison(methods=("ecsw",), drive="ecsw", ecsw_tol=args.ecsw_tol)

    suffix = "airfoil_opt_rans_{}_rizzi{}{}_{}".format(getattr(args, "method", "trmm"), args.grid,
                                                       "" if radius is None else "_r{:g}".format(radius), args.model)
    if args.model == "lspg" or getattr(args, "mode_derivatives", False):
        suffix += "{}{}".format(args.rb_size, "" if not args.mode_derivatives else "_sensitivity_modes"
                                if rom.derivative_directions == "sensitivity_modes" else "_mode_derivatives")
    csdl_flow_model = DG_windtunnel_model(mesh_from_file, boundary_dict, shape,
                                          moments=[("pitch", (0.25, 0.), "pitch")],
                                          mesh_inner_bdry_function=airfoil_inner_bdry_function,
                                          poly_order=0, gamma=1.4,
                                          filename_suffix=suffix,
                                          asm_overlap=1, ilu_levels=2,
                                          model_class=CompressibleRANSModel,
                                          model_kwargs={'Re': Re, 'T_inf_dim': T_inf},
                                          reduced_order_model=rom, hyper_reduction=hyper_reduction,
                                          compute_all_adjoint_errors=args.adjoint_errors and rom is not None,
                                          derivative_mode="forward" if getattr(args, "mode_derivatives", False)
                                          else "reverse",
                                          profile_phases=True, **mesh_warp_kwargs(args))
    csdl_flow_model.max_newton_iterations = 400
    csdl_flow_model.linear_solver_atol = 1e-9
    csdl_flow_model.linear_residual_accept_limit = 1e-8
    # keep the flow solver between solves: the subproblems' ROM solves reuse it (rebuilding it took about half
    # of each ROM solve), and a 2D grid has the memory for it
    csdl_flow_model.release_solver_memory = False
    csdl_flow_model.write_mesh_deformation = False
    csdl_flow_model.write_once_per_design = True
    # --error-estimate penalty needs the gradient of the ROM's residual (in reverse mode set before the graph is built)
    csdl_flow_model.record_rom_residual_gradient = getattr(args, "error_estimate", None) in ("penalty", "constraint")
    csdl_flow_model.set_up_sim()
    # no solution frames: the subproblems evaluate hundreds of designs each, and a frame per design fills
    # gigabytes
    csdl_flow_model.sim_model.export_solutions = False
    if wing_trust_region(args):
        csdl_flow_model.sim_model.ptc_warm_start_cfl_max = WING_PTC_WARM_CFL_MAX
    csdl_flow_model.set_adjoint_options(cell_centre_matrix=True, cache_jacobians=True, structured_gradient=True,
                                        cache_jacvec_operators=True)
    csdl_flow_model.adjoint_ksp_options = {"ksp_type": "dgmres", "ksp_gmres_restart": 200, "ksp_dgmres_eigen": 30,
                                           "ksp_dgmres_max_eigen": 60, "ksp_pc_side": "right",
                                           "ksp_norm_type": "unpreconditioned"}
    csdl_flow_model.forward_block_restart = getattr(args, "block_restart", None)
    # the preconditioner (ASM with ILU) is fixed, so right-preconditioned block GMRES makes the same iterates as the
    # flexible method, which would hold a second block Krylov basis
    csdl_flow_model.forward_block_options = {"ksp_hpddm_variant": "right"}
    if csdl_flow_model.derivative_mode == "forward" and not hpddm_available():
        # without HPDDM's block GMRES, the adjoint's DGMRES column by column
        csdl_flow_model.forward_ksp_options = csdl_flow_model.adjoint_ksp_options

    coefficients = DG_postprocessor(csdl_flow_model.mesh, csdl_flow_model.sim_model, csdl_flow_model.WALL_TAG,
                                    moments=csdl_flow_model.moments)
    csdl_flow_model.use_postprocessor(coefficients)

    # The baseline (undeformed airfoil, alpha 1.5 deg), from the free stream: the constraint limits. The
    # first center is the same design and starts from this converged state
    u_baseline, baseline_converged, _ = csdl_flow_model.solve_forward(attack, snapshot=False)
    if not baseline_converged:
        raise RuntimeError("the baseline flow solve did not converge: no baseline lift and moment for the constraints")
    baseline = coefficients.forces_and_coefficients(u_baseline)
    L_baseline, M_baseline, D_baseline = baseline["L"], baseline["moments"]["pitch"]["M"], baseline["D"]
    PETSc.Sys.Print("Baseline (nondimensional): D {:.8f}, L {:.8f}, M_pitch {:.8f}".format(
        D_baseline, L_baseline, M_baseline))

    shape_param_vector = shape.declare_design_variables()
    alpha = csdl.Variable(name='alpha', value=np.array([attack]))
    alpha.set_as_design_variable(lower=np.radians(0.5), upper=np.radians(2.5), scaler=1. / np.radians(1.))

    mesh_nodes_deformation = csdl_flow_model.deform_mesh()
    u_vec = csdl_flow_model.evaluate(mesh_nodes_deformation, shape_param_vector, alpha)
    outputs = coefficients.evaluate(u_vec, mesh_nodes_deformation, alpha, shape_param_vector)

    D, L, M_pitch = outputs.D, outputs.L, outputs.M_pitch
    D.add_name('drag')
    D.set_as_objective(scaler=1. / D_baseline)
    L.add_name('L_limit')
    L.set_as_constraint(lower=L_baseline, scaler=1. / L_baseline)
    M_pitch.add_name('pitch_limit')
    M_pitch.set_as_constraint(lower=M_baseline, scaler=1. / abs(M_baseline))

    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    if rom is not None and rom.basis_mode == 'local_weighted':
        # the design-distance weights of the local_weighted bases. A basis rebuilt at every design (lspg) keeps the
        # weights of the last full-order gradients: the ROM's would change the model within a subproblem
        def on_norms(norms):
            if args.model != "lspg" or not csdl_flow_model.last_solve_rom_accepted:
                rom.set_distance_sensitivities(norms)
        attach_total_derivative_probe(sim, printer=PETSc.Sys.Print, on_norms=on_norms, max_entries=32)

    prob = CSDLAlphaProblem(problem_name='airfoil_shape_opt', simulator=sim)
    return SimpleNamespace(prob=prob, windtunnel=csdl_flow_model, rom=rom, sim=sim, D_baseline=D_baseline,
                           L_baseline=L_baseline, M_baseline=M_baseline)


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.mode_derivatives and not (args.model == "lspg" or (args.model == "frozen" and args.basis == "local_weighted")):
        parser.error("--mode-derivatives needs --model lspg, or frozen with --basis local_weighted")
    if args.derivative_directions is not None and not args.mode_derivatives:
        parser.error("--derivative-directions needs --mode-derivatives")
    if args.model == "frozen" and args.method != "trrb":
        parser.error("--model frozen needs --method trrb (the trust region freezes it at every center)")
    problem = build(args)
    prob, csdl_flow_model, rom = problem.prob, problem.windtunnel, problem.rom
    D_baseline, L_baseline, M_baseline = problem.D_baseline, problem.L_baseline, problem.M_baseline
    mesh_from_file = csdl_flow_model.mesh.mesh
    data_store_file = "TRMM_{}.npy".format(csdl_flow_model.filename_suffix)
    checkpoint = data_store_file if getattr(args, "write_every_iteration", False) else None
    if args.method == "trrb":
        if rom is None:
            raise SystemExit("--method trrb needs a ROM (--model dual, frozen or lspg)")
        indicator = args.indicator or ("ncd" if args.model == "dual" else "residual")
        trmm = TrustRegionReducedBasis(prob, csdl_flow_model, indicator=indicator,
                                       output_names=("D", "L", "M_pitch"),
                                       output_scales=(1.0 / D_baseline, 1.0 / L_baseline, 1.0 / abs(M_baseline)),
                                       delta0=0.1 if args.delta0 is None else args.delta0,
                                       constraints=args.constraints, acceptance=args.acceptance,
                                       max_subproblem_iterations=args.subproblem_maxiter,
                                       max_iterations=args.max_iterations, max_full_order=args.max_full_order,
                                       data_store_file=checkpoint, printer=PETSc.Sys.Print,
                                       delta_max=1.0 if args.delta_max is None else args.delta_max,
                                       **dict(WING_TRUST_REGION if wing_trust_region(args) else {},
                                              **({} if args.error_estimate is None else
                                                 dict(estimate_mode=args.error_estimate))))
    else:
        trmm = TrustRegionModelManagement(prob, csdl_flow_model, model='fom' if rom is None else 'rom',
                                          delta0=0.25 if args.delta0 is None else args.delta0,
                                          delta_max=2.0 if args.delta_max is None else args.delta_max, subproblem_maxiter=args.subproblem_maxiter,
                                          ftol=1e-6, max_iterations=args.max_iterations,
                                          max_full_order=args.max_full_order, data_store_file=checkpoint,
                                          printer=PETSc.Sys.Print)
    if getattr(args, "evaluate_at", None):
        x = np.load(args.evaluate_at)["x"]
        out = trmm._full_order(x, None, required=True) if args.method == "trrb" else \
            trmm._evaluate(x, 0.0, derivatives=True)
        PETSc.Sys.Print("Evaluated at {} ({} mesh warp): f {!r}, c {!r}\ng {!r}\nJ {!r}".format(
            args.evaluate_at, getattr(args, "mesh_warp", "full"), out["f"], out["c"], out.get("g"), out.get("J")))
        PETSc.Sys.Print(csdl_flow_model.mesh_warper.rom_summary())
        if mesh_from_file.comm.Get_rank() == 0:
            np.savez("evaluated_center.npz", x=x, f=out["f"], c=out["c"], g=out.get("g"), J=out.get("J"))
        return
    PETSc.Sys.Print("Solving optimization problem ({}, {} model)...".format(
        "TR-RB" if args.method == "trrb" else "trust-region model management", args.model))
    try:
        x_final = trmm.solve()
        PETSc.Sys.Print("Trust-region iterations:\n" + trmm.summary())
        PETSc.Sys.Print(csdl_flow_model.mesh_warper.rom_summary())
        c = trmm.center
        PETSc.Sys.Print("Final center x: {!r}".format(np.asarray(trmm.x)))
        if mesh_from_file.comm.Get_rank() == 0:
            np.savez("final_center.npz", x=np.asarray(trmm.x), f=c.get('f'), c=c.get('c'), g=c.get('g'),
                     J=c.get('J'))
        # the final center's full-order values, unscaled (objective D / D_baseline, constraints L / L_baseline
        # and M_pitch / |M_baseline|)
        D_fom = trmm.center['f'] * D_baseline
        L_fom, M_fom = trmm.center['c'][0] * L_baseline, trmm.center['c'][1] * abs(M_baseline)
        PETSc.Sys.Print("Final design, full order (nondimensional): D {:.8f} (D / D_baseline {:.6f}), L {:.8f} "
                        "(L / L_baseline - 1 {:+.3e}), M_pitch {:.8f} (M_pitch / |M_baseline| - "
                        "M_baseline / |M_baseline| {:+.3e}); {} after {} iterations and {} full-order solves".format(
                            D_fom, D_fom / D_baseline, L_fom, L_fom / L_baseline - 1.0, M_fom,
                            (M_fom - M_baseline) / abs(M_baseline), trmm.reason, len(trmm.iterations),
                            trmm.n_full_order))
    finally:
        # the DataStore also when the run stops early
        if mesh_from_file.comm.Get_rank() == 0:
            csdl_flow_model.data_store.write_store_to_numpy_file(save_filename=data_store_file)


if __name__ == '__main__':
    main()
