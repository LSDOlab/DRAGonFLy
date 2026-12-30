"""
RANS shape optimization of ONERA's OAT15A airfoil with the POD ROM and the DEIM / MDEIM
comparison: the 2D counterpart of wing_opt_rans_pod.py, with the same ROM, hyper-reduction and
diagnostic settings, small enough to run on a workstation. It is meant to reproduce, and then
take apart, the behaviour of the wing runs: reduced adjoints (ROM, DEIM, MDEIM) far from the
full-order ones, also with the full-order adjoints as ROM snapshots.

The case is DPW8 test case 1a: M 0.73, Re 3e6 (chord), static temperature 271 K, alpha 1.5 deg,
transonic with a shock on the upper surface; SA-neg RANS at p = 0 with MUSCL. The grid is one of
ONERA's Rizzi grids (meshes/ONERA-ONERA-OAT15A-Rizzi/, reduced to a 2D quad mesh with chord 1 by
utils/mesh_io_utils), cut at --farfield-radius chords from mid-chord (200 by default): the full
grids reach ~7e4 chords, and the round-off in the residual rows of their largest cells sets a floor
under the residual norm (examples/ONERA-OAT15A/farfield_truncation.py). Rizzi grid 2 cut at 200
chords has 20,236 cells (101k unknowns), grid 1 9,748.

Design variables: the vertical motions of the 15 control points of a 5 x 3 FFD block around the
airfoil (+/- 0.01 chords) and the angle of attack. Objective: the drag; constraints: the lift and
the pitching moment about the quarter chord may not fall below their values on the baseline
(three output rows, so three adjoints per design). The baseline is solved first, from the free
stream; the optimization starts there.

The ROM is the wing example's: local_weighted POD with rb_size 10, by default never accepted
(eta_threshold 1e-15, so that every design gets a full-order solve and adjoint to compare with),
the full-order adjoints as snapshots, concatenated to the state basis, and the hybrid test space.
--eta-threshold lets the ROM drive the optimizer: a ROM solution with eta = ||R||/||u|| below it is
accepted, with the ROM's outputs and adjoint, and no full-order solve or snapshot of that design. The
ROMs reach a given output accuracy at very different eta: on the 30-iteration runs a relative output
error of ~1e-3 (median; worst ~5e-3) took eta < 1e-7 for the plain LSPG solve of --dual-corrected and
eta < 1e-5 for the paired hybrid, whose Petrov-Galerkin solve does not minimize the residual.
--eta-schedule gives a threshold per stage instead, loosest first (e.g. 1e-6,1e-7,1e-8 with
--dual-corrected, 1e-4,1e-5,1e-6 for the paired hybrid). A ROM-driven optimization runs in
utils/staged_optimization.StagedROMOptimization: every SLSQP run starts from a full-order
evaluation (solution and adjoints), the next stage starts when SLSQP returns, and a run is
restarted from its last iterate when the line search shrinks its step after a ROM evaluation.
--maxiter bounds the major iterations of all runs together. The final design is then solved
again with the full-order model, so that its outputs are the full-order ones.
DEIM and MDEIM run beside it with the wing example's settings. --test-space lspg keeps the
concatenated basis but solves plain LSPG (test basis S^2 A V) with its adjoint, --test-space galerkin
the Galerkin equations V^T R = 0 with their adjoint psi = V z, in the trial space; --adjoint-snapshots none
leaves the adjoint snapshots out, so the basis is the state's alone; --hybrid-state-test
orthonormal uses an orthonormal basis of the hybrid's state test span. --dual-corrected solves plain
LSPG on a state basis of rb_size 10 with a separate adjoint basis (5 vectors, or --adjoint-rb-size) for
the dual ROM of adjoint_solve='dual_corrected': the outputs of an accepted solve are corrected by
-psi_d^T R(u_r) (ROM_output_corrections), so the optimizer gets the values of the outputs that the
dual-corrected adjoint differentiates; at a rejected solve the corrections are recorded
(output_corrections).
--paired-update newton or solution re-pairs the paired trial directions with the Jacobian at every Newton
iteration or at the ROM's solution instead of the warm start; --paired-update solution_offset re-pairs
them at the ROM's solution for its adjoint only, with the trial space's offset moved to the solution, which
leaves the solution, its residual and the test space as they are. --adjoint-bases per_output builds an
adjoint basis of 5 vectors (or --adjoint-rb-size) per output row instead of one for all rows, all of
them in the basis (so the hybrid's has up to 5 + 3 * 5 columns, the dual ROM's up to 3 * 5).
--mode-derivatives computes the optimizer's derivatives in forward mode (derivative_mode='forward': 16 tangent
systems per design instead of three adjoints) and appends the derivatives of the POD modes towards each design,
from those state sensitivities, to the state basis (ReducedOrderModel mode_derivatives: 5 + 5 vectors, LSPG or
--test-space galerkin); no adjoint is solved, so it runs without adjoint snapshots, hyper-reduction and adjoint
errors. To compare with: --adjoint-snapshots none --test-space lspg --hyper-reduction none, the state basis alone.
--basis-mode global
builds the POD bases, state and adjoint, from all snapshots unweighted. --total-derivatives evaluates
the optimizer's total derivatives a second time per design with the rejected ROM's adjoint
(rom_adjoint_total_derivatives). compute_all_adjoint_errors records,
per design and output row, the errors of the reduced adjoints and of their derivative contributions
(adjoint_errors, adjoint_derivative_errors, deim_/mdeim_adjoint_errors, ...) and where the ROM
adjoint's error comes from (adjoint_space_errors: the distance of the full-order adjoint to the
reduced adjoint space, to the adjoint basis and to the stored adjoint snapshots). The DataStore is
written to SLSQP_POD_<suffix>.npy; examples/hyperreduction_comparison.py summarizes it.

    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_pod.py
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_pod.py --grid 1 --maxiter 10
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_pod.py --test-space lspg
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_pod.py --paired-update newton
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_pod.py --dual-corrected
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_pod.py --dual-corrected --basis-mode global
    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_pod.py --mode-derivatives
"""
import argparse
import os

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl
from modopt import CSDLAlphaProblem, SLSQP

from dragonfly_sim.utils.mesh_manager_utils import airfoil_inner_bdry_function
from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.utils.solver_utils import hpddm_available
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.core.reduced_order_model import ReducedOrderModel
from dragonfly_sim.core.hyper_reduction import HyperReductionComparison
from dragonfly_sim.utils.dv_sensitivity import attach_total_derivative_probe, attach_rom_adjoint_derivative_comparison
from dragonfly_sim.utils.staged_optimization import StagedROMOptimization
from dragonfly_sim.core.postprocessor import DG_postprocessor
from dragonfly_sim.core.shape_design import FFDShapeParameterization, ControlPointMotions

MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "meshes")
GRID_FILE = os.path.join("ONERA-ONERA-OAT15A-Rizzi", "ONERA-ONERA-OAT15A-Rizzi", "grid{0}", "OAT15A_Rizzi_{0}.cgns")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="RANS OAT15A drag minimization with the POD ROM and DEIM / MDEIM")
    parser.add_argument("--grid", type=int, default=2, help="Rizzi grid level (default 2)")
    parser.add_argument("--farfield-radius", type=float, default=200.0,
                        help="cut the grid at this many chords from mid-chord (default 200; 0: the full grid)")
    parser.add_argument("--mesh-dir", default=MESH_DIR, help="the directory holding ONERA-ONERA-OAT15A-Rizzi/")
    parser.add_argument("--hyper-reduction", choices=["both", "deim", "mdeim", "none"], default="both",
                        help="run DEIM and/or MDEIM beside the ROM for comparison (default both)")
    parser.add_argument("--adjoint-max-rank", type=int, default=60,
                        help="directions the ROM's adjoint snapshot matrix keeps (the wing example's 60; the "
                             "default of ReducedOrderModel, 3 * rb_size // 2 = 15, was the wing runs' first setting)")
    parser.add_argument("--test-space", choices=["hybrid", "lspg", "galerkin"], default="hybrid",
                        help="test space of the ROM with the concatenated basis (default hybrid: [S^2 A V_s, Psi]; "
                             "lspg: S^2 A V, the plain LSPG solve and its adjoint; galerkin: V, the Galerkin "
                             "solve and its adjoint)")
    parser.add_argument("--adjoint-snapshots", choices=["concatenate", "none"], default="concatenate",
                        help="the full-order adjoints as snapshots of an adjoint basis concatenated to the state "
                             "basis (default), or none: the state basis alone")
    parser.add_argument("--hybrid-state-test", choices=["normal_equations", "orthonormal"],
                        default="normal_equations",
                        help="state part of the hybrid test basis: S^2 A V_s (default) or S Q, an orthonormal "
                             "basis of the same span")
    parser.add_argument("--hybrid-trial", choices=["adjoint", "paired"], default="paired",
                        help="trial directions of the hybrid's adjoint part: W^-1 A^T Psi, paired with the adjoint "
                             "test directions (default), or the adjoint basis itself (the first, unstable variant)")
    parser.add_argument("--paired-update", choices=["warm_start", "newton", "solution", "solution_offset"],
                        default="warm_start",
                        help="where the paired trial directions W^-1 A^T Psi take the Jacobian: the warm start "
                             "(default), every Newton iteration, the ROM's solution, re-solved, or the ROM's "
                             "solution for the adjoint only, with the offset moved there "
                             "(ReducedOrderModel paired_update)")
    parser.add_argument("--adjoint-bases", choices=["shared", "per_output"], default="shared",
                        help="one adjoint basis for all output rows (default), or one of --adjoint-rb-size "
                             "vectors per output row, together in the basis (ReducedOrderModel adjoint_bases)")
    parser.add_argument("--adjoint-rb-size", type=int, default=None,
                        help="width of the adjoint basis (per output row with --adjoint-bases per_output; "
                             "default 5): concatenated to the 5 state vectors, or the dual ROM's with "
                             "--dual-corrected")
    parser.add_argument("--dual-corrected", action="store_true",
                        help="plain LSPG on the state basis with a separate adjoint basis for the dual ROM of "
                             "adjoint_solve='dual_corrected' (instead of the concatenated basis)")
    parser.add_argument("--basis-mode", choices=["local_weighted", "global"], default="local_weighted",
                        help="the POD bases' mode, state and adjoint (default local_weighted)")
    parser.add_argument("--mode-derivatives", action="store_true",
                        help="forward-mode derivatives, whose state sensitivities give the derivatives of the POD "
                             "modes appended to the state basis (instead of the adjoint snapshots; no "
                             "hyper-reduction; --test-space galerkin, else lspg)")
    parser.add_argument("--total-derivatives", action="store_true",
                        help="also evaluate the total derivatives with the ROM adjoint at every rejected design "
                             "(rom_adjoint_total_derivatives; one more evaluation per design)")
    parser.add_argument("--eta-threshold", type=float, default=1e-15,
                        help="accept the ROM solution when eta = ||R||/||u|| is below this (default 1e-15: never, "
                             "every design gets a full-order solve; ~1e-7 with --dual-corrected and ~1e-5 for the "
                             "paired hybrid give output errors of ~1e-3)")
    parser.add_argument("--eta-schedule", type=lambda s: [float(v) for v in s.split(",")], default=None,
                        help="comma-separated eta thresholds, one per stage of the ROM-driven optimization, "
                             "loosest first (instead of --eta-threshold; utils/staged_optimization)")
    parser.add_argument("--maxiter", type=int, default=30,
                        help="SLSQP major iterations, of all runs together when the ROM drives (default 30)")
    args = parser.parse_args()
    if args.mode_derivatives:
        if args.dual_corrected or args.total_derivatives or args.basis_mode == "global":
            parser.error("--mode-derivatives goes without --dual-corrected, --total-derivatives and --basis-mode global")
        args.adjoint_snapshots, args.hyper_reduction = "none", "none"
        args.test_space = "galerkin" if args.test_space == "galerkin" else "lspg"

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

    # The ROM and the comparison of wing_opt_rans_pod.py (see there), with three adjoints per design
    if args.dual_corrected:
        # the forward solve sees the state basis only; by default the dual ROM gets the paired hybrid's 5
        # adjoint vectors
        adjoint_kw = dict(adjoint_snapshots='separate', adjoint_solve='dual_corrected',
                          adjoint_rb_size=5 if args.adjoint_rb_size is None else args.adjoint_rb_size,
                          adjoint_bases=args.adjoint_bases)
    else:
        adjoint_kw = dict(adjoint_snapshots=None if args.adjoint_snapshots == "none" else 'concatenate',
                          test_space=args.test_space,
                          hybrid_state_test=args.hybrid_state_test,
                          hybrid_trial=args.hybrid_trial if args.test_space == "hybrid" else "adjoint")
        if adjoint_kw['hybrid_trial'] == 'paired':
            adjoint_kw['paired_update'] = args.paired_update
        adjoint_kw['adjoint_bases'] = args.adjoint_bases
        adjoint_kw['adjoint_rb_size'] = args.adjoint_rb_size
    eta_schedule = args.eta_schedule if args.eta_schedule is not None else [args.eta_threshold]
    rom = ReducedOrderModel(rb_size=10, basis_mode=args.basis_mode, eta_threshold=eta_schedule[0],
                            distance_weighting='total_derivative', cubic_cutoff=0.8,
                            adjoint_max_rank=args.adjoint_max_rank, mode_derivatives=args.mode_derivatives,
                            **adjoint_kw)
    hr_methods = {"none": (), "deim": ("deim",), "mdeim": ("mdeim",), "both": ("deim", "mdeim")}[
        args.hyper_reduction]
    hyper_reduction = HyperReductionComparison(methods=hr_methods, deim_n_modes=100,
                                               deim_max_snapshots_per_solve=10, mdeim_n_modes=4,
                                               mdeim_max_rank=6, mdeim_max_snapshots_per_solve=1) \
        if hr_methods else None

    suffix = "airfoil_opt_rans_pod_rizzi{}{}_{}{}".format(
        args.grid, "" if radius is None else "_r{:g}".format(radius), args.test_space,
        "_orthonormal" if args.test_space == "hybrid" and args.hybrid_state_test == "orthonormal" else "")
    if args.dual_corrected:
        suffix = "airfoil_opt_rans_pod_rizzi{}{}_dual_corrected".format(
            args.grid, "" if radius is None else "_r{:g}".format(radius))
    elif args.test_space == "hybrid" and args.hybrid_trial == "paired":
        suffix += "_paired" + ("" if args.paired_update == "warm_start" else "_" + args.paired_update)
    if args.adjoint_snapshots == "none" and not args.dual_corrected:
        suffix += "_mode_derivatives" if args.mode_derivatives else "_state_basis"
    if args.adjoint_bases == "per_output":
        suffix += "_per_output"
    if args.adjoint_rb_size is not None:
        suffix += "_adjoint{}".format(args.adjoint_rb_size)
    if args.basis_mode == "global":
        suffix += "_global"
    rom_drives = args.eta_schedule is not None or args.eta_threshold > 1e-15
    if rom_drives:
        suffix += "_eta" + "-".join("{:g}".format(eta) for eta in eta_schedule)
    csdl_flow_model = DG_windtunnel_model(mesh_from_file, boundary_dict, shape,
                                          moments=[("pitch", (0.25, 0.), "pitch")],
                                          mesh_inner_bdry_function=airfoil_inner_bdry_function,
                                          poly_order=0, gamma=1.4,
                                          filename_suffix=suffix,
                                          asm_overlap=1, ilu_levels=2,
                                          model_class=CompressibleRANSModel,
                                          model_kwargs={'Re': Re, 'T_inf_dim': T_inf},
                                          reduced_order_model=rom,
                                          compute_all_adjoint_errors=not args.mode_derivatives,
                                          derivative_mode="forward" if args.mode_derivatives else "reverse",
                                          profile_phases=True,
                                          hyper_reduction=hyper_reduction)
    csdl_flow_model.max_newton_iterations = 400
    csdl_flow_model.linear_solver_atol = 1e-9
    csdl_flow_model.linear_residual_accept_limit = 1e-8
    csdl_flow_model.release_solver_memory = True
    csdl_flow_model.write_mesh_deformation = False
    csdl_flow_model.write_once_per_design = True
    csdl_flow_model.set_up_sim()
    csdl_flow_model.set_adjoint_options(cell_centre_matrix=True, cache_jacobians=True, structured_gradient=True,
                                        cache_jacvec_operators=True)
    csdl_flow_model.adjoint_ksp_options = {"ksp_type": "dgmres", "ksp_gmres_restart": 200, "ksp_dgmres_eigen": 30,
                                           "ksp_dgmres_max_eigen": 60, "ksp_pc_side": "right",
                                           "ksp_norm_type": "unpreconditioned"}
    if args.mode_derivatives and not hpddm_available():
        # without HPDDM's block GMRES, the adjoint's DGMRES column by column
        csdl_flow_model.forward_ksp_options = csdl_flow_model.adjoint_ksp_options

    coefficients = DG_postprocessor(csdl_flow_model.mesh, csdl_flow_model.sim_model, csdl_flow_model.WALL_TAG,
                                    moments=csdl_flow_model.moments)
    csdl_flow_model.use_postprocessor(coefficients)

    # The baseline (undeformed airfoil, alpha 1.5 deg), from the free stream: the constraint limits. The
    # first optimization evaluation is the same design and starts from this converged state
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
    if args.total_derivatives:
        # first: the probe below then sees the optimizer's (full-order) derivatives
        attach_rom_adjoint_derivative_comparison(sim, csdl_flow_model, csdl_flow_model.data_store,
                                                 printer=PETSc.Sys.Print)
    attach_total_derivative_probe(sim, printer=PETSc.Sys.Print, on_norms=rom.set_distance_sensitivities,
                                  max_entries=32)

    prob = CSDLAlphaProblem(problem_name='airfoil_shape_opt', simulator=sim)
    turn_off_outputs = mesh_from_file.comm.Get_rank() != 0
    PETSc.Sys.Print("Solving optimization problem...")
    optimizer = None
    try:
        if rom_drives:
            staged = StagedROMOptimization(prob, csdl_flow_model, eta_schedule, ftol=1e-6, maxiter=args.maxiter,
                                           printer=PETSc.Sys.Print, turn_off_outputs=turn_off_outputs)
            x_final = staged.solve()
            PETSc.Sys.Print("Staged optimization runs:\n" + staged.summary())
            # the final design with the full-order model (a ROM solution is never accepted below eta 0)
            rom.eta_threshold = 0.0
            PETSc.Sys.Print("Full-order check of the final design...")
            prob.check_if_warm_and_run_model(x_final, force_rerun=True)
            D_fom, L_fom, M_fom = (float(np.asarray(sim[v]).ravel()[0]) for v in (D, L, M_pitch))
            PETSc.Sys.Print("Final design, full order (nondimensional): D {:.8f} (D / D_baseline {:.6f}), L {:.8f} "
                            "(L / L_baseline - 1 {:+.3e}), M_pitch {:.8f} (M_pitch / |M_baseline| - "
                            "M_baseline / |M_baseline| {:+.3e}); ROM optimizer objective {:.6f}".format(
                                D_fom, D_fom / D_baseline, L_fom, L_fom / L_baseline - 1.0, M_fom,
                                (M_fom - M_baseline) / abs(M_baseline), staged.fun))
        else:
            optimizer = SLSQP(prob, solver_options={'ftol': 1e-6, 'maxiter': args.maxiter},
                              turn_off_outputs=turn_off_outputs)
            optimizer.solve()
    finally:
        # the DataStore also when the run stops early
        if mesh_from_file.comm.Get_rank() == 0:
            csdl_flow_model.data_store.write_store_to_numpy_file(
                save_filename="SLSQP_POD_{}.npy".format(csdl_flow_model.filename_suffix))
    if optimizer is not None:
        optimizer.print_results()
