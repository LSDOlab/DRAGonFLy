"""
Fuel-burn minimization of the Simple Transonic Wing with the SA-neg RANS model, with its total derivatives from
forward-mode (direct) sensitivities solved by block GMRES, and a benchmark of that approach: wall time and memory of
the block tangent solves and of their block-low-rank (BLR) LU preconditioner.

The optimization problem is the one of wing_opt_rans.py on the hyperreduction_test branch -- the same design
variables and bounds, objective, constraints, scalers, flow model, mesh and mesh warp (err_tol 5e-4); keep the two in
step: the FFD block, WingShape, the fuel-burn inputs and the constraints are copies. Planform (sweep, aspect ratio,
span, taper) and section (thickness and camber modes and twist at the FFD's spanwise stations) design variables plus
the angle of attack, at cruise at 10,400 m (rho 0.3926 kg/m^3, T 220.55 K, p 24857 Pa) and M 0.77:

  * objective: the fuel burn from STW_fuelburn (STW_opt.py): the wing mass (Raymer's transport wing-weight equation,
    from the take-off mass, area, aspect ratio, root t/c, taper and quarter-chord sweep) coupled to the take-off mass
    through the Breguet cruise and climb segments, which use the CFD lift and drag (plus a fixed fuselage drag);
  * the lift equals the mid-cruise weight g sqrt(M_cruise_start M_landing);
  * the wing loading (take-off gross mass over wing area) is at most 650 kg/m^2;
  * 85% of the wing volume between the spars (15% and 65% chord) plus an auxiliary 2.763 m^3 holds the fuel burn plus
    the reserve fuel (804 kg/m^3);
  * the pitching moment about the mean aerodynamic chord's quarter chord (which moves with the planform) may not fall
    below, and the root bending moment may not exceed, their values on the undeformed wing.

The flow model is CompressibleRANSModel (p = 0, Green-Gauss gradients condensed out of Newton, MUSCL, pseudo-transient
continuation from the free stream); the drag includes the wall friction; the wing wall is adiabatic no-slip, the
y = 0 symmetry plane slip. Warm-started PTC solves are handled as on the hyperreduction_test branch: their initial CFL
is capped (--ptc-warm-cfl-max), a failed one is solved once more (--fom-restart), and only converged solutions become
the next warm start. Not carried over from that branch: the IDW weight cache and the phase profiling -- solver
settings, not part of the problem.

Derivatives (--derivative-mode forward, the default): DG_windtunnel_model(derivative_mode='forward') computes the
sensitivities S = du/dq of the flow state to all n_q = 44 shape parameters and alpha once per design -- n_q tangent
solves dR/du S = -dR/dq on one operator and preconditioner -- and answers the reverse requests of every output (fuel
burn, the five constraints) from S. The tangent solves (see DG_windtunnel_model._tangent_solve):

  * block GMRES (PETSc KSPHPDDM bgmres, KSPMatSolve) on all right-hand sides together, or in blocks of
    --block-max-columns; needs a PETSc built with HPDDM: install_hpddm_env.sh in the repository root. The script
    stops if it is missing, instead of silently solving one column at a time (--columns does that on purpose).
    For when a restart length that fits in memory stagnates: --block-recycle K, block GCRO-DR, which keeps K block
    vectors across restarts; --block-inner-iterations M, an inner block GMRES as the preconditioner;
  * preconditioner (--tangent-pc): 'blr' (default) the MUMPS block-low-rank LU of the full second-order Jacobian,
    eps --blr-eps (1e-4: the best of the OAT15A study, reports/forward_derivatives); 'lu' the exact MUMPS LU; 'compact'
    ASM/ILU(2) of the first-order A_UU, the adjoint's default (many more iterations);
  * warm start: each design starts from the previous design's sensitivities;
  * residual check: after the solve, every column's true residual ||b_j - dR/du s_j|| is computed and has to be at
    most --true-residual-factor x linear_residual_accept_limit (10 x 1e-8). A block whose columns fail it (block
    GMRES's deflation can report convergence for a column whose true residual is 1e-4 relative) is repeated column
    by column with the same factored preconditioner, and a column that still fails stops the run with an error --
    the optimizer never gets derivatives from an unconverged solve.

--derivative-mode reverse runs the reference adjoint (DGMRES(200) on ASM/ILU(2), as on the hyperreduction_test
branch, or with --adjoint-pc blr/lu the same MUMPS preconditioner as the tangent solves) for comparison. An adjoint
solve stops at a residual norm of 1e-9 or after --adjoint-max-it iterations (2000), and is then accepted if the residual
norm is at most --adjoint-accept-residual (1e-6); a larger one raises an error.

Benchmark output. Per design the log has the tangent solve lines (fwd_ ...), and at the end a table and a JSON file
(--out-dir, rank 0) with, per evaluation: the flow solve (compute_optimization_functions) and derivative
(compute_optimization_derivatives) wall times; the right-hand-side time (IDWarp JVPs and dR/dx), preconditioner
setup (assembly of the full operator excluded) and Krylov solve times; block iterations; every column's true
residual; the MUMPS factor entries full-rank and with BLR (INFOG(29), INFOG(35)), MUMPS memory in total and on the
busiest process (INFOG(22), INFOG(21)); the summed resident size of the ranks before and after the preconditioner
setup and at the end, and the peak resident size (total and busiest rank). The DataStore (with
forward_sensitivity_stats) is saved as SLSQP_<suffix>.npy as before. Run it under examples/memory_guard.py to log the
memory of the whole process group over time.

Modes:
  * optimization (default): SLSQP, --maxiter, --ftol, as on the hyperreduction_test branch;
  * --benchmark-designs N: evaluate the functions and derivatives at N designs without the optimizer -- the initial
    design (cold) and N - 1 perturbed ones (warm-started; each design variable moved by --perturbation of its bound
    range, alternating in sign, then clipped) -- and save them (designs_<suffix>.npz) for --compare-to: the
    relative difference of the derivatives to those of another run (e.g. forward vs reverse mode) per design.

    OMP_NUM_THREADS=1 mpirun -n 32 python wing_opt_rans.py --benchmark-designs 4
    OMP_NUM_THREADS=1 mpirun -n 32 python wing_opt_rans.py --benchmark-designs 4 --derivative-mode reverse \
        --compare-to <out-dir>/designs_<forward run's suffix>.npz
    OMP_NUM_THREADS=1 mpirun -n 32 python wing_opt_rans.py --maxiter 150      # the optimization

Memory (L3, 181,152 cells, 1.09M unknowns): on the hyperreduction_test branch one assembly of the condensed dR/dU
took more than 33 GB on 4 ranks. The BLR factors of the full operator add to that (OAT15A 2D: ~2.5 GB of MUMPS
memory at 317k unknowns, growing faster than linearly; in 3D faster still), and the block Krylov basis holds
n_q x (2 x --block-restart + 1) vectors of 1.09M entries, the flexible GMRES basis and its preconditioned vectors
(45 x 81 x 8.7 MB = 32 GB at restart 40, over all ranks; fewer with --block-max-columns, about half with
--block-variant right, the default of --tangent-pc compact). --block-recycle K adds n_q x 2 K vectors and
--block-inner-iterations M n_q x (M + 1). Plan on a large-memory node.
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl

from modopt import CSDLAlphaProblem
from modopt import COBYLA, SLSQP, PySLSQP

from dragonfly_sim.utils.mesh_manager_utils import wing_inner_bdry_function
from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.utils.solver_utils import hpddm_available
from dragonfly_sim.utils.memory_log import memory_log, rss_gib, peak_rss_gib
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.core.postprocessor import DG_postprocessor

from dragonfly_sim.utils.ffd_dv_utils import spanwise_linear_bounds
from dragonfly_sim.core.shape_design import (FFDShapeParameterization, WingShape,
                                             ControlPointMotions, _section_mode_profiles)

from STW_opt import STW_fuelburn


def mac_quarter_chord(semi_span, taper_ratio, sweep, tan, baseline):
    """x, y, z of the quarter chord of the mean aerodynamic chord of the
    trapezoidal half wing (quarter-chord sweep, root quarter chord at
    baseline['x_ref_root']). z is on the chord plane of the baseline fit, at
    the same fraction of the semi-span (span changes stretch y, not z). Works on
    numbers (tan = np.tan) and csdl variables (tan = csdl.tan)."""
    y_mac = semi_span / 3. * (1. + 2. * taper_ratio) / (1. + taper_ratio)
    x_mac = baseline['x_ref_root'] + y_mac * tan(sweep)
    z_slope, z_root = baseline['z_chord_plane']
    z_mac = z_root + z_slope * baseline['semi_span'] * y_mac / semi_span
    return x_mac, y_mac, z_mac


def transfer_pitch_moment(M_ref, point_ref, x_new, z_new, L, D, alpha, cos, sin):
    """The moment about the y direction through (x_new, ., z_new) of a wall
    force whose moment about point_ref is M_ref: M = M_ref + dx F_z - dz F_x,
    with the force from the lift (direction (-sin a, 0, cos a)) and the drag
    (direction (cos a, 0, sin a))."""
    F_x = D * cos(alpha) - L * sin(alpha)
    F_z = D * sin(alpha) + L * cos(alpha)
    return M_ref + (x_new - point_ref[0]) * F_z - (z_new - point_ref[2]) * F_x


# Meshes are read from the repository's meshes/ directory
MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "meshes")



def tangent_preconditioner(kind, blr_eps, ordering, extra, asm_overlap=None, mumps_options=(), factor_precision=None,
                           hpddm_overlap=2, hpddm_nsv=10):
    """(preconditioner operator, PETSc options) of a tangent / adjoint preconditioner kind:

      'compact'  ASM/ILU of A_UU, the model's default;
      'lu'       MUMPS LU of the full second-order Jacobian, one factor distributed over all ranks;
      'blr'      its block-low-rank LU, accuracy blr_eps;
      'asm-lu'   ASM on the full Jacobian, one subdomain per rank (overlap asm_overlap, default the model's), each
                 factored by a sequential MUMPS LU -- memory and factorization time per rank bounded by the
                 subdomain, no global factor, but more Krylov iterations (no coarse space);
      'asm-blr'  as 'asm-lu' with BLR subdomain factors, accuracy blr_eps;
      'hpddm'    PCHPDDM on the full Jacobian: one subdomain per rank with harmonic overlap hpddm_overlap, MUMPS LU of
                 the subdomains, and a two-level coarse correction from hpddm_nsv right singular vectors per subdomain
                 (-pc_hpddm_levels_1_svd_nsv: the algebraic coarse space for nonsymmetric operators; the eps_nev form
                 is for SPD operators and breaks down on the RANS Jacobian), coarse problem by MUMPS LU. Needs a PETSc
                 whose SLEPc built libhpddm_petsc (install_hpddm_env.sh);
      'hpddm-blr'  as 'hpddm' with BLR subdomain factors, accuracy blr_eps.

    ordering ('lu', 'blr'): 'metis' (sequential analysis, ICNTL(7) = 5, as in the OAT15A study) or 'parmetis'
    (parallel analysis, ICNTL(28) = 2, ICNTL(29) = 2: the graph is not gathered on one rank); subdomain factors always
    use METIS. mumps_options: MUMPS controls as KEY=VALUE without prefix (e.g. icntl_37=1, icntl_23=4000), applied to
    the global or the subdomain factors. factor_precision 'single': MUMPS factors in single precision (PETSc's
    -pc_precision; the Krylov method stays in double). extra: further PETSc options (KEY=VALUE), applied last."""
    options = {}
    if kind == "compact":
        operator, prefix = "compact", None
    elif kind in ("lu", "blr"):
        operator, prefix = "full", ""
        options = {"pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
        if ordering == "metis":
            options["mat_mumps_icntl_7"] = 5
        else:
            options.update(mat_mumps_icntl_28=2, mat_mumps_icntl_29=2)
    elif kind in ("asm-lu", "asm-blr"):
        operator, prefix = "full", "sub_"
        options = {"pc_type": "asm", "sub_pc_type": "lu", "sub_pc_factor_mat_solver_type": "mumps",
                   "sub_mat_mumps_icntl_7": 5}
        if asm_overlap is not None:
            options["pc_asm_overlap"] = asm_overlap
    elif kind in ("hpddm", "hpddm-blr"):
        operator, prefix = "full", "pc_hpddm_levels_1_sub_"
        options = {"pc_type": "hpddm", "pc_hpddm_harmonic_overlap": hpddm_overlap,
                   "pc_hpddm_levels_1_svd_nsv": hpddm_nsv, "pc_hpddm_levels_1_sub_pc_type": "lu",
                   "pc_hpddm_levels_1_sub_pc_factor_mat_solver_type": "mumps",
                   "pc_hpddm_levels_1_sub_mat_mumps_icntl_7": 5, "pc_hpddm_coarse_pc_type": "lu",
                   "pc_hpddm_coarse_pc_factor_mat_solver_type": "mumps"}
    else:
        raise ValueError("unknown preconditioner kind {!r}".format(kind))
    if prefix is not None:
        if kind.endswith("blr"):
            # BLR factorization and BLR forward/backward solves
            options.update({prefix + "mat_mumps_icntl_35": 2, prefix + "mat_mumps_cntl_7": blr_eps})
        for kv in mumps_options or []:
            key, _, value = kv.partition("=")
            options[prefix + "mat_mumps_" + key.lstrip("-")] = value
        if factor_precision:
            options[prefix + "pc_precision"] = factor_precision
    for kv in extra or []:
        key, _, value = kv.partition("=")
        options[key.lstrip("-")] = value
    return operator, options


def use_fd_warp_derivative():
    """Replace the IDWarp forward derivative (idwarp-jax's deform_jvp, which runs op by op and whose compilation
    needed several GiB per rank on a 63k-cell 2D grid) by a central difference of the compiled forward warp: two
    warps per shape column, accurate to about 1e-10 relative (step 1e-6 of the largest wall motion of the column; the
    warp is smooth). For when the JVP does not fit in memory."""
    from dragonfly_sim.core import meshwarping as mw

    def jacvec_forward(self, bdry_motions, d_bdry_motions):
        bdry = np.asarray(bdry_motions, dtype=np.float64)
        d = np.asarray(d_bdry_motions, dtype=np.float64)
        scale = float(np.abs(d).max())
        if scale == 0.0:
            return self._assemble_motions(self._project(d), np.zeros_like(self._Xv0))
        h = 1e-6 / scale
        Xp = self._warp(self._Xs0 + self._expand(self._project(bdry + h * d)), mw._NO_PITCH)
        Xm = self._warp(self._Xs0 + self._expand(self._project(bdry - h * d)), mw._NO_PITCH)
        return self._assemble_motions(self._project(d), (np.asarray(Xp) - np.asarray(Xm)) / (2.0 * h))

    mw.IDWarp_jax.prepare_forward = lambda self: None
    mw.IDWarp_jax.jacvec_forward = jacvec_forward


def memory_gib(comm):
    """(summed resident size of the ranks, summed peak resident size, largest peak resident size of one rank)
    [GiB], from /proc/self/status. Collective."""
    rss, hwm = rss_gib(), peak_rss_gib()
    return comm.allreduce(rss, op=MPI.SUM), comm.allreduce(hwm, op=MPI.SUM), comm.allreduce(hwm, op=MPI.MAX)


class EvaluationLog:
    """Wall time and memory of every function and derivative evaluation of the simulator -- the calls the optimizer
    makes -- with the forward-sensitivity record of the tangent solves each derivative evaluation ran
    (data_store.forward_sensitivity_stats, on rank 0) and the number of adjoint solves (reverse mode)."""

    def __init__(self, sim, flow_model, comm):
        self.sim, self.flow_model, self.comm = sim, flow_model, comm
        self.records = []
        for name in ("compute_optimization_functions", "compute_optimization_derivatives"):
            setattr(sim, name, self._timed(name, getattr(sim, name)))

    def _timed(self, name, method):
        def call(*args, **kwargs):
            store = self.flow_model.data_store
            n_fwd = len(store.forward_sensitivity_stats)
            n_adj = len(store.adjoint_solves)
            t0 = time.perf_counter()
            result = method(*args, **kwargs)
            walltime = time.perf_counter() - t0
            memory_log.mark("{} evaluated".format(name.replace("compute_optimization_", "")))
            rss, peak_sum, peak_max = memory_gib(self.comm)
            record = dict(call=name.replace("compute_optimization_", ""), index=len(self.records),
                          walltime=walltime, rss_gib=rss, peak_rss_gib_sum=peak_sum, peak_rss_gib_max_rank=peak_max)
            if self.comm.rank == 0:
                record["tangent"] = store.forward_sensitivity_stats[n_fwd:]
                record["adjoint_solves"] = len(store.adjoint_solves) - n_adj
            self.records.append(record)
            PETSc.Sys.Print("[benchmark] {} {}: {:.2f} s, resident {:.2f} GiB (peak {:.2f} GiB, busiest rank "
                            "{:.2f} GiB)".format(record["call"], record["index"], walltime, rss, peak_sum, peak_max))
            return result
        return call

    def summary(self):
        """A table of the derivative evaluations (rank 0). Block iterations: one number per block, with those of the
        inner GMRES as (+n)."""
        head = ("{:>4s} {:>9s} {:>9s} {:>8s} {:>8s} {:>8s} {:>11s} {:>9s} {:>9s} {:>7s} {:>9s} {:>9s} {:>9s}"
                .format("eval", "funcs [s]", "derivs[s]", "rhs [s]", "pc [s]", "solve[s]", "block its",
                        "max rel r", "MUMPS MB", "BLR %", "MB/proc", "peak GiB", "rank GiB"))
        lines = [head]
        last_functions = None
        for r in self.records:
            if r["call"] == "functions":
                last_functions = r["walltime"]
                continue
            for t in (r.get("tangent") or [{}]):
                mumps = t.get("mumps") or {}
                its = t.get("block_iterations") or []
                inner = t.get("block_inner_iterations") or [0] * len(its)
                rel = t.get("relative_true_residuals") or [float("nan")]
                lines.append("{:>4d} {:>9.1f} {:>9.1f} {:>8.1f} {:>8.1f} {:>8.1f} {:>11s} {:>9.1e} {:>9.0f} {:>7.1f} "
                             "{:>9.0f} {:>9.1f} {:>9.1f}".format(
                                 r["index"], last_functions or float("nan"), r["walltime"],
                                 t.get("rhs_time", float("nan")), t.get("setup_time", float("nan")),
                                 t.get("solve_time", float("nan")),
                                 "/".join("{}(+{})".format(i, n) if n else str(i) for i, n in zip(its, inner))
                                 + ("+cols" if t.get("fallback_columns") else "")
                                 if its else str(sum(t.get("iterations", [])) or "-"),
                                 max(rel), mumps.get("mb_total", float("nan")),
                                 100.0 * mumps["entries_blr"] / mumps["entries_full_rank"] if mumps else float("nan"),
                                 mumps.get("mb_max_process", float("nan")), r["peak_rss_gib_sum"],
                                 r["peak_rss_gib_max_rank"]))
        return "\n".join(lines)


def benchmark_designs(sim, n_designs, perturbation):
    """The design vectors of the benchmark: the initial design, then designs with every variable moved by
    perturbation x its bound range (variables without finite bounds stay), in a pattern that changes from design to
    design, clipped to the bounds."""
    (scaler, lower, upper, x0, *_), _, _ = sim.get_optimization_metadata()
    x0, lower, upper = (np.asarray(v, dtype=np.float64).ravel() for v in (x0, lower, upper))
    span = np.where(np.isfinite(upper - lower), upper - lower, 0.0)
    idx = np.arange(x0.size)
    designs = [x0.copy()]
    for k in range(1, n_designs):
        x = x0 + perturbation * span * np.cos(1.3 * k * idx + 0.7 * k)
        designs.append(np.clip(x, lower, upper))
    return designs


def add_problem_arguments(parser):
    """The command-line arguments of the problem and of its derivative solvers (also used by
    wing_derivative_study.py)."""
    parser.add_argument("--mesh", default=os.path.join(MESH_DIR, "wing_vol_L3.cgns"),
                        help="the volume mesh (default: meshes/wing_vol_L3.cgns of the repository)")
    parser.add_argument("--span-sections", type=int, default=5,
                        help="spanwise FFD sections, the stations of the thickness / camber / twist variables (root to "
                             "tip; default 5: 4 planform + 8 per section + alpha = 45 design variables; 3 gives 29)")
    parser.add_argument("--warp-err-tol", type=float, default=5e-4,
                        help="kd-tree pruning tolerance of the IDW warp (IDWarp_jax err_tol; default 5e-4, as on the "
                             "hyperreduction_test branch)")
    # flow solve
    parser.add_argument("--limiter", choices=["none", "vanalbada"], default="none",
                        help="MUSCL limiter (default none: unlimited). The L2 grid needs vanalbada: unlimited, the "
                             "baseline solve stalls on the high-aspect-ratio cells at the tip's trailing edge")
    parser.add_argument("--ptc-max-growth", type=float, default=None,
                        help="largest CFL growth per pseudo-time step (CFLController max_growth, default 2; at least "
                             "its min_growth, 1.5). 1.5 on the L2 grid")
    parser.add_argument("--ptc-reject-factor", type=float, default=None,
                        help="undo a pseudo-time step that raises |R| by more than this factor (CFLController "
                             "reject_factor, default 10). 2 on the L2 grid")
    parser.add_argument("--memory-log", default=None, metavar="FILE",
                        help="log the memory after every phase of the run to this JSON-lines file: resident and "
                             "proportional size, peak, heap in use and freed but kept, and the matrices and arrays by "
                             "name (dragonfly_sim/utils/memory_log.py); memory_log_report.py prints it as a table")
    # derivatives
    parser.add_argument("--derivative-mode", choices=["forward", "reverse"], default="forward",
                        help="forward: stored sensitivities from block tangent solves (default); reverse: adjoint")
    parser.add_argument("--tangent-pc", choices=["blr", "lu", "compact", "dgmres", "asm-lu", "asm-blr", "hpddm", "hpddm-blr"],
                        default="blr",
                        help="tangent-solve preconditioner: MUMPS BLR LU (default) or exact LU of the full Jacobian, "
                             "ASM/ILU(2) of the compact A_UU, or ASM on the full Jacobian with MUMPS (BLR) subdomain "
                             "LU (see tangent_preconditioner); dgmres: the reverse mode's default adjoint solver, "
                             "DGMRES(200) on ASM/ILU(2) of A_UU, one column at a time on one KSP (its deflation "
                             "space carries over from column to column; implies --columns)")
    parser.add_argument("--blr-eps", type=float, default=1e-4, help="BLR accuracy (MUMPS CNTL(7); default 1e-4)")
    parser.add_argument("--mumps-ordering", choices=["metis", "parmetis"], default="metis",
                        help="MUMPS analysis of the global factor: sequential METIS (default) or parallel ParMETIS")
    parser.add_argument("--asm-overlap", type=int, default=None,
                        help="asm-lu / asm-blr: ASM overlap (default: the model's asm_overlap, 1)")
    parser.add_argument("--hpddm-overlap", type=int, default=2,
                        help="hpddm / hpddm-blr: harmonic overlap of the subdomains (PCHPDDM's -pc_hpddm_harmonic_overlap)")
    parser.add_argument("--hpddm-nsv", type=int, default=10,
                        help="hpddm / hpddm-blr: coarse-space vectors per subdomain (-pc_hpddm_levels_1_svd_nsv)")
    parser.add_argument("--mumps-option", action="append", default=[], metavar="KEY=VALUE",
                        help="MUMPS control of the (global or subdomain) factors, without prefix, e.g. icntl_37=1 "
                             "(compress contribution blocks), icntl_49=1, icntl_14=40, icntl_23=<MB>; repeatable")
    parser.add_argument("--factor-precision", choices=["double", "single"], default=None,
                        help="precision of the MUMPS factors (single: about half the factor memory)")
    parser.add_argument("--tangent-ksp-option", action="append", default=[], metavar="KEY=VALUE",
                        help="further PETSc option of the tangent solver (no prefix), e.g. mat_mumps_icntl_14=60; "
                             "repeatable")
    parser.add_argument("--columns", action="store_true",
                        help="solve the tangent right-hand sides one at a time instead of with block GMRES")
    parser.add_argument("--block-restart", type=int, default=40,
                        help="block GMRES restart length in block iterations (default 40); the block basis holds "
                             "(columns per block) x (restart + 1) vectors with --block-variant right, x (2 x restart "
                             "+ 1) with flexible")
    parser.add_argument("--block-variant", choices=["right", "flexible"], default=None,
                        help="HPDDM preconditioning variant of the block GMRES. Both precondition from the right; "
                             "'flexible' also stores every preconditioned basis vector, about twice the memory. "
                             "Default: right with --tangent-pc compact (the same iterations as flexible), flexible "
                             "with the others (right gave wrong convergence with PCHPDDM and stalled with "
                             "single-precision MUMPS factors) and with --block-inner-iterations, which needs it")
    parser.add_argument("--block-recycle", type=int, default=0, metavar="K",
                        help="K > 0: block GCRO-DR (HPDDM bgcrodr) instead of block GMRES. It keeps K block vectors "
                             "(harmonic Ritz vectors) at every restart and passes them on to the next block of "
                             "--block-max-columns, so short restarts stagnate less; K must be below --block-restart. "
                             "Stores 2 K more vectors per column. Every rank solves the same dense eigenproblem of "
                             "size (columns per block) x --block-restart at each restart, about 1 s at 460, 10 s at "
                             "900: keep the product below about 900. Default 0: block GMRES")
    parser.add_argument("--block-inner-iterations", type=int, default=0, metavar="M",
                        help="M > 0: precondition the block method with up to M iterations of an inner block GMRES on "
                             "the full Jacobian, itself with the --tangent-pc preconditioner. Few outer iterations "
                             "remain, so --block-restart can be short (e.g. 10); the inner vectors (M + 1 per column) "
                             "are discarded after each. Default 0: no inner solve")
    parser.add_argument("--block-inner-rtol", type=float, default=0.1,
                        help="relative residual at which the inner block GMRES stops before M iterations (default 0.1)")
    parser.add_argument("--block-max-columns", type=int, default=None,
                        help="right-hand sides per block solve (default: all 45 in one block)")
    parser.add_argument("--block-orthogonalization", choices=["mgs", "cgs"], default="mgs",
                        help="HPDDM block orthogonalization (default mgs, as in the OAT15A study)")
    parser.add_argument("--true-residual-factor", type=float, default=10.0,
                        help="accept a column whose true residual norm is at most this factor x "
                             "linear_residual_accept_limit (default 10)")
    parser.add_argument("--no-warm-start", action="store_true",
                        help="start every design's tangent solves from zero instead of the previous sensitivities")
    parser.add_argument("--warp-derivative", choices=["jvp", "fd"], default="jvp",
                        help="mesh-warp derivative of the shape right-hand sides: idwarp-jax's JVP (default) or "
                             "central differences of the warp (less memory)")
    parser.add_argument("--adjoint-pc", choices=["dgmres", "blr", "lu", "asm-lu", "asm-blr", "hpddm", "hpddm-blr"], default="dgmres",
                        help="reverse mode: DGMRES(200) on ASM/ILU(2) of A_UU (default, the hyperreduction_test "
                             "setup) or FGMRES with the MUMPS (BLR) LU of the full Jacobian, global or per ASM subdomain")
    parser.add_argument("--adjoint-max-it", type=int, default=2000,
                        help="reverse mode: iteration limit of every adjoint solve (default 2000). On the L2 mesh "
                             "DGMRES needed 700-950 iterations for most outputs and more than 1000 for the others")
    parser.add_argument("--adjoint-accept-residual", type=float, default=1e-6,
                        help="reverse mode: accept an adjoint solve that stops at the iteration limit if its residual "
                             "norm is at most this (default 1e-6; the solves aim for 1e-9). The tangent solves of the "
                             "forward mode keep their own limit, see --true-residual-factor")
    # warm-started full-order solves (as on the hyperreduction_test branch)
    parser.add_argument("--ptc-warm-cfl-max", type=float, default=1e4,
                        help="largest initial CFL of a warm-started full-order PTC solve (model.ptc_warm_start_cfl_max; "
                             "default 1e4; <= 0: no cap). A converged solve ends at CFL 1e8-1e10, where a pseudo step "
                             "is a plain Newton step; the test3 FOM run's warm start at CFL 2e9 stalled at the wing tip")
    parser.add_argument("--fom-restart", choices=["warm", "cold", "off"], default="warm",
                        help="when a warm-started full-order solve does not converge, solve once more: 'warm' from the "
                             "same warm start with the CFL starting at --fom-restart-cfl0 (default), 'cold' from the "
                             "free stream, 'off' not at all (DG_windtunnel_model fom_restart)")
    parser.add_argument("--fom-restart-cfl0", type=float, default=10.0,
                        help="initial CFL of the 'warm' retry (default 10)")
    parser.add_argument("--fom-restart-max-steps", type=int, default=400,
                        help="PTC step budget of the retry (default 400, a cold solve's budget)")
    return parser


# DGMRES(200) with 30 deflated vectors instead of FGMRES(200) (examples/benchmark_adjoint_ksp.py), on ASM/ILU(2)
# of A_UU: the reverse mode's default adjoint solver, and forward mode's --tangent-pc dgmres
DGMRES_KSP_OPTIONS = {"ksp_type": "dgmres", "ksp_gmres_restart": 200, "ksp_dgmres_eigen": 30,
                      "ksp_dgmres_max_eigen": 60, "ksp_pc_side": "right", "ksp_norm_type": "unpreconditioned"}


def check_block_arguments(args):
    """Stop on --block-* arguments that do not go together. Call right after parsing: before the flow solves."""
    if args.block_recycle < 0 or args.block_inner_iterations < 0:
        raise SystemExit("--block-recycle and --block-inner-iterations cannot be negative")
    if args.block_recycle and args.block_recycle >= args.block_restart:
        raise SystemExit("--block-recycle {} must be below --block-restart {}".format(args.block_recycle,
                                                                                    args.block_restart))
    if args.block_inner_iterations and args.block_variant == "right":
        raise SystemExit("--block-inner-iterations needs --block-variant flexible: the inner solve is a "
                         "preconditioner that changes from one iteration to the next")


def configure_ptc(flow_model, args):
    """The pseudo-time controller's CFL growth and step rejection (--ptc-max-growth, --ptc-reject-factor); every
    full-order solve uses them, the retries of --fom-restart included. Call after set_up_sim()."""
    options = {"max_growth": args.ptc_max_growth, "reject_factor": args.ptc_reject_factor}
    sim_model = flow_model.sim_model
    sim_model.ptc_settings = {**sim_model.ptc_settings, **{k: v for k, v in options.items() if v is not None}}
    PETSc.Sys.Print("Flow solve: MUSCL limiter {}, PTC settings {}".format(sim_model.limiter, sim_model.ptc_settings))


def configure_fom_restart(flow_model, args):
    """Warm-started full-order solves (as on the hyperreduction_test branch): their initial CFL capped
    (--ptc-warm-cfl-max) and one more solve when they fail (--fom-restart); only converged solutions become the next
    warm start (DG_windtunnel_model._keeps_warm_start). Call after set_up_sim()."""
    flow_model.sim_model.ptc_warm_start_cfl_max = args.ptc_warm_cfl_max if args.ptc_warm_cfl_max > 0 else None
    flow_model.fom_restart = None if args.fom_restart == "off" else args.fom_restart
    flow_model.fom_restart_cfl0 = args.fom_restart_cfl0
    flow_model.fom_restart_max_steps = args.fom_restart_max_steps
    PETSc.Sys.Print("Full-order PTC: warm-start CFL cap {}, restart after a failed warm-started solve: {} (CFL0 {:g}, "
                    "{} steps)".format(flow_model.sim_model.ptc_warm_start_cfl_max, args.fom_restart,
                                       args.fom_restart_cfl0, args.fom_restart_max_steps))


def configure_derivatives(flow_model, args):
    """Set flow_model's tangent solver (forward mode: args.tangent_pc, blr_eps, mumps_ordering, tangent_ksp_option,
    columns, block_*, true_residual_factor, no_warm_start) or adjoint solver (reverse mode: args.adjoint_pc, ...).
    Can be called again between derivative evaluations to switch the solver: the next evaluation builds a new one."""
    if args.derivative_mode == "forward":
        columns = args.columns
        if args.tangent_pc == "dgmres":
            # one column at a time: DGMRES is not a block method (a ksp_type other than hpddm also turns the
            # block solve off in the model, _block_tangent_unavailable_reason)
            operator, options = "compact", dict(DGMRES_KSP_OPTIONS)
            for kv in args.tangent_ksp_option or []:
                key, _, value = kv.partition("=")
                options[key.lstrip("-")] = value
            columns = True
        else:
            operator, options = tangent_preconditioner(args.tangent_pc, args.blr_eps, args.mumps_ordering,
                                                       args.tangent_ksp_option, args.asm_overlap, args.mumps_option,
                                                       args.factor_precision, args.hpddm_overlap, args.hpddm_nsv)
        flow_model.forward_preconditioner_operator = operator
        flow_model.forward_ksp_options = options or None
        flow_model.forward_block_krylov = not columns
        flow_model.forward_block_type = "bgcrodr" if args.block_recycle else "bgmres"
        flow_model.forward_block_recycle = args.block_recycle
        flow_model.forward_block_inner_iterations = args.block_inner_iterations
        flow_model.forward_block_inner_rtol = args.block_inner_rtol
        flow_model.forward_block_restart = args.block_restart
        flow_model.forward_block_max_columns = args.block_max_columns
        variant = args.block_variant or (
            "right" if args.tangent_pc == "compact" and not args.block_inner_iterations else "flexible")
        flow_model.forward_block_options = {"ksp_hpddm_orthogonalization": args.block_orthogonalization,
                                            "ksp_hpddm_variant": variant}
        flow_model.forward_block_true_residual_factor = args.true_residual_factor
        flow_model.forward_warm_start = not args.no_warm_start
        solver = "block GMRES (HPDDM bgmres, {})".format(variant)
        if args.block_recycle:
            solver = "block GCRO-DR (HPDDM bgcrodr, {}, {} recycled block vectors)".format(variant, args.block_recycle)
        if args.block_inner_iterations:
            solver += " around an inner block GMRES (at most {} iterations, rtol {:g})".format(
                args.block_inner_iterations, args.block_inner_rtol)
        PETSc.Sys.Print("Tangent solves: {}, preconditioner of the {} Jacobian, options {}; block restart {}, "
                        "at most {} columns per block, true residual limit {:.1e}, warm start {}".format(
                            "columns" if columns else solver, operator,
                            options,
                            args.block_restart, args.block_max_columns or "all",
                            args.true_residual_factor * flow_model.linear_residual_accept_limit,
                            not args.no_warm_start))
    elif args.adjoint_pc == "dgmres":
        flow_model.adjoint_preconditioner_operator = "compact"
        flow_model.adjoint_ksp_options = dict(DGMRES_KSP_OPTIONS)
    else:
        operator, options = tangent_preconditioner(args.adjoint_pc, args.blr_eps, args.mumps_ordering,
                                                   args.tangent_ksp_option, args.asm_overlap, args.mumps_option,
                                                   args.factor_precision, args.hpddm_overlap, args.hpddm_nsv)
        flow_model.adjoint_preconditioner_operator = operator
        flow_model.adjoint_ksp_options = options
        flow_model.adjoint_warm_start = True
    if args.derivative_mode == "reverse":
        flow_model.linear_solver_max_it = args.adjoint_max_it
        flow_model.linear_residual_accept_limit = args.adjoint_accept_residual
        PETSc.Sys.Print("Adjoint solves: {}, options {}; at most {} iterations, accepted up to a residual norm of "
                        "{:.1e}".format(args.adjoint_pc, flow_model.adjoint_ksp_options, args.adjoint_max_it,
                                        args.adjoint_accept_residual))


def build_problem(args, comm, tag):
    """The fuel-burn problem of this script on args.mesh: the flow model (derivatives configured from args), the
    postprocessor, the shape, the baseline solve and the CSDL graph with its simulator. Returns a SimpleNamespace with
    sim, flow_model, coeff_model, shape, wing, mesh_info, baseline (moments and limits), constraints [(name, csdl
    variable, limit, side: +1 lower bound, -1 upper bound, 0 equality)], fuel_burn and monitors {name: csdl
    variable}: scalar and small quantities (forces, moments, planform, masses, constraint values) that the simulator
    returns as additional outputs, so they are set after every compute_optimization_functions."""
    # The Simple Transonic Wing's L3 grid: 12 structured blocks in CGNS, read with PyVista and merged
    # into one hexahedral dolfinx mesh in memory (181,152 cells). The boundary conditions in the file
    # are not used; the wall is found geometrically. wing_vol_L2.cgns and wing_vol_L1.cgns are the
    # finer levels.
    if args.memory_log:
        memory_log.enable(comm, args.memory_log)
    memory_log.mark("Python and imports")
    mesh_from_file, mesh_info = load_dolfinx_mesh(args.mesh, comm, tdim=3)
    memory_log.mark("mesh read")
    PETSc.Sys.Print("{}: {n_cells} cells, {n_points} nodes from {n_blocks} blocks"
                    .format(os.path.basename(args.mesh), **mesh_info))

    # NOTE: In the simple transonic wing mesh: - x: LE-TE wing line, flow in positive x-direction
    #                                          - y: spanwise coordinate, wing tip in positive y-direction 
    #                                          - z: vertical coordinate, lift in positive z-direction

    # Polynomial order
    poly_o = 0
    gamma = 1.4

    # Flight condition: cruise at 10,400 m. The mesh is in metres (root chord
    # 5 m, semi-span 14 m, wing area 91 m^2).
    rho_dim = 0.3926     # [kg/m^3]
    T_dim = 220.55       # [K]
    p_dim = 24857.       # [Pa]
    M_0 = 0.77
    a_dim = np.sqrt(gamma * p_dim / rho_dim)      # speed of sound, ~297.7 m/s
    V_dim = M_0 * a_dim                           # cruise speed, ~229.2 m/s
    q_inf_dim = 0.5 * rho_dim * V_dim ** 2        # dynamic pressure, ~10.3 kPa

    # The flow solver works in nondimensional units, rho_inf = p_inf = 1 with
    # lengths in metres: only the Mach number carries the flight condition,
    # and the solver's force unit is p_dim * (1 m)^2.
    rho_0 = 1.0
    p_0 = 1.0
    attack = np.radians(2.6)  # this initial angle of attack should make the initial design approximately feasible

    # Reynolds number. The RANS model's Re is per unit length of the mesh
    # (mu_inf = rho_inf U_inf / Re), i.e. per metre: rho V / mu at the flight
    # condition, with mu from Sutherland's law (~1.443e-5 Pa s at 220.55 K),
    # so ~6.2e6 per metre (Re_mac ~2.2e7 on the baseline mean aerodynamic chord
    # of 3.564 m). It stays fixed per unit length when the planform changes:
    # the physical scale of the wing is what is held. Estimated first-cell y+
    # on the L3 grid (first cell ~9e-6 m): ~2.
    mu_dim = 1.458e-6 * T_dim ** 1.5 / (T_dim + 110.4)
    Re = rho_dim * V_dim / mu_dim
    PETSc.Sys.Print("Flight condition: M {:.3f}, V {:.3f} m/s, q {:.1f} Pa, Re {:.4e} per metre"
                    .format(M_0, V_dim, q_inf_dim, Re))

    # inflow_angle is derived from alpha inside define_farfield_conditions
    # now, so that alpha is the single source of truth for the freestream
    # direction -- it has to be, since alpha is a design variable and the
    # direction has to follow it on every evaluation.
    boundary_dict = {'rho': rho_0, 'M': M_0, 'p': p_0, 'alpha': attack}

    # Angle-of-attack design-variable bounds. The lift has to carry the
    # mid-cruise weight (~52 t, c_L ~0.54 at this q and 91 m^2), more than the
    # baseline's c_l at 2 deg (~0.43), hence the wide upper bound.
    attack_lower = np.radians(1.)
    attack_upper = np.radians(5.)

    # FFD block: (chord, span, vertical). The args.span_sections spanwise sections (default 5; root to
    # tip) are the stations of the section variables, a quadratic B-spline across the span (3 sections:
    # one quadratic Bezier); the chordwise basis is a quartic Bezier (5 control points), which holds
    # the thickness and camber modes below exactly.
    ffd_bspline_deg = [4, 2, 1]
    ffd_shape = [5, getattr(args, "span_sections", 5), 2]
    if ffd_shape[1] < 3:
        raise ValueError("--span-sections must be at least 3 (quadratic spanwise B-spline)")
    ffd_block_corner_list = [[(-0.1, -1e-8, 0.32), (5.1, -1e-8, -0.3)], [(7.4, 14.1, 0.32), (9.1, 14.1, -0.3)]]

    # The shape design variables and their bounds (see shape_design.WingShape).
    # The baseline planform is measured from the mesh: quarter-chord sweep
    # 25.3 deg, AR 8.615, span 28 (semi-span 14), root chord 5.0, taper ratio
    # 0.3. Planform variables are absolute values starting at the baseline
    # (their bounds must bracket it); leave one out to keep it fixed. AR, span
    # and root chord are tied by s = AR * c_r * (1 + taper) / 4: with span, AR
    # and taper as variables the root chord follows (the derived one; see
    # WingShape's `derived`). A taper change is exact at the three FFD
    # sections and blended between them (chord error < 1% for taper 0.2-0.5).
    #
    # Section variables are deltas from the baseline, with `modes` chordwise
    # values at each of the ffd_shape[1] spanwise sections (root first,
    # all modes of a section together, with 5 sections: 5 x 4 thickness and 5 x 3 camber
    # values). With xi the local chord fraction and B_m the Bernstein
    # polynomials of degree modes - 1:
    #   thickness: relative change of t/c, sum_m tau_m B_m(xi) (0.1 in every
    #              mode: 10% thicker everywhere)
    #   camber:    change of camber over local chord, sum_m kappa_m 4 xi (1 - xi)
    #              B_m(xi) (leading and trailing edge fixed; kappa in every mode:
    #              a parabolic camber line of maximum kappa)
    #   twist:     change of the section incidence [rad], one value per section,
    #              positive nose-up, about the quarter-chord line (the sweep
    #              reference). The root is pinned at 0: alpha already sets the
    #              wing's incidence there, so the outboard sections twist relative
    #              to the root, within +-3 deg.
    # Bounds may also be per-section arrays, e.g. to pin the root:
    # {'bounds': (np.array([0., -0.1, -0.1, -0.1, -0.1]), np.array([0., 0.1, 0.1, 0.1, 0.1])), 'modes': 4}.
    n_sections = ffd_shape[1]
    twist_bound = np.radians(np.r_[0., np.full(n_sections - 1, 3.)])
    wing = WingShape(
        planform={'sweep': np.radians((20., 30.)),     # quarter-chord sweep [rad]
                  'aspect_ratio': (7.5, 12.),
                  'span': (22., 34.),                  # full span; the model is the half wing
                  'taper_ratio': (0.2, 0.4)},
        sections={'thickness': {'bounds': 0.1, 'modes': 4},
                  'camber': {'bounds': 0.1, 'modes': 3},
                  'twist': {'bounds': (-twist_bound, twist_bound)}},
        sweep_chord_fraction=0.25,
        # the STW's trapezoid ends at y = 14; the wall's largest y (the default)
        # would include the rounded tip cap and shift AR and taper slightly
        semi_span=14.0)
    # Raw control-point motions can be added on top as a second layer, e.g.
    # ControlPointMotions({2: spanwise_linear_bounds(base_bound=0.1, scale_at_root=1.0,
    #                                                scale_at_ref=1.0, y_ref=14.1)})
    shape = FFDShapeParameterization(ffd_shape, ffd_bspline_deg, ffd_block_corner_list,
                                     layers=[wing])

    recorder = csdl.Recorder(inline=False)
    recorder.start()

    csdl_flow_model = DG_windtunnel_model(mesh_from_file, boundary_dict, shape,
                                          mesh_inner_bdry_function=wing_inner_bdry_function,
                                          poly_order=poly_o, gamma=1.4,
                                          filename_suffix="wing_opt_rans_fuelburn_p=0_M=0_77_{}".format(tag),
                                          asm_overlap=1, ilu_levels=2,
                                          model_class=CompressibleRANSModel,
                                          model_kwargs={'Re': Re, 'T_inf_dim': T_dim,
                                                        'limiter': None if args.limiter == 'none' else args.limiter},
                                          derivative_mode=args.derivative_mode,
                                          mesh_warp_err_tol=args.warp_err_tol)
    PETSc.Sys.Print("Mesh warp: full IDW warp, err_tol {:.0e}".format(args.warp_err_tol))
    # Pseudo-transient continuation from the free stream needs many more steps
    # than a plain Newton solve (~60 for a 2D airfoil at M 0.7; more for a
    # transonic wing).
    csdl_flow_model.max_newton_iterations = 400
    # Linear solves (adjoint and tangent): absolute residual tolerance 1e-9 (the default is 1e-11). The
    # check that rejects a degraded solve (linear_residual_accept_limit) keeps its ten-fold
    # margin above the tolerance; in reverse mode configure_derivatives replaces it by
    # --adjoint-accept-residual.
    csdl_flow_model.linear_solver_atol = 1e-9
    csdl_flow_model.linear_residual_accept_limit = 1e-8
    # Free the solver's matrices after each forward solve and the tangent (adjoint) solver's after each
    # design's derivatives, so the two never coexist (rebuilt when next needed).
    csdl_flow_model.release_solver_memory = True
    # No per-evaluation mesh_deformation file; the solution files are still written
    csdl_flow_model.write_mesh_deformation = False
    # One solution frame per design (CSDL evaluates each design twice)
    csdl_flow_model.write_once_per_design = True
    csdl_flow_model.set_up_sim()
    memory_log.add_root("flow", csdl_flow_model)
    memory_log.mark("flow solver and shape parameterization set up")
    configure_ptc(csdl_flow_model, args)
    configure_fom_restart(csdl_flow_model, args)
    # The derived-field Jacobians, the dR/dx operator and the cell-centre matrix built once per design
    # (examples/benchmark_adjoint_options.py); the forward mode's right-hand sides use the same dR/dx operator.
    csdl_flow_model.set_adjoint_options(cell_centre_matrix=True, cache_jacobians=True, structured_gradient=True,
                                        cache_jacvec_operators=True)

    configure_derivatives(csdl_flow_model, args)

    # Moments of the wall force (see DG_postprocessor), both constrained below:
    #   root_bending: about the x direction (chordwise axis) through the origin, on the
    #                 y = 0 symmetry plane at the root;
    #   pitch:        about the y direction (spanwise axis) through the quarter chord of the
    #                 root section, from the fitted baseline planform (x of the root
    #                 quarter chord, z of the chord plane at the root).
    # The points are fixed in space. The root quarter chord stays there under every
    # planform and thickness change (the sections scale about the quarter-chord line and
    # the root does not translate), but the mean aerodynamic chord's quarter chord moves:
    # the pitching-moment constraint below is posed about that moving point, by
    # transferring this root moment with the wall force (transfer_pitch_moment).
    root_quarter_chord = (wing.baseline['x_ref_root'], 0., wing.baseline['z_chord_plane'][1])
    moments = [("root_bending", (0., 0., 0.), (1., 0., 0.)),
               ("pitch", root_quarter_chord, (0., 1., 0.))]
    PETSc.Sys.Print("Moment points: root bending about (0, 0, 0), pitch about the root quarter chord {}"
                    .format(np.round(root_quarter_chord, 6)))

    # D includes the wall friction (D_friction is its viscous part)
    csdl_coeff_model = DG_postprocessor(csdl_flow_model.mesh, csdl_flow_model.sim_model, csdl_flow_model.WALL_TAG, moments=moments, p_inf_dim=p_dim)

    # The moments of the undeformed wing at the initial flow conditions, from a forward solve on
    # the undeformed mesh: the limits of the moment constraints below (upper for root bending,
    # lower for pitching). The first
    # optimization evaluation is this same design, and starts from this converged state.
    u_baseline, baseline_converged, _ = csdl_flow_model.solve_forward(attack)
    if not baseline_converged:
        raise RuntimeError("the baseline flow solve did not converge: no baseline moments for the constraints")
    baseline_forces = csdl_coeff_model.forces_and_coefficients(u_baseline)
    baseline_moments = baseline_forces["moments"]
    PETSc.Sys.Print("Baseline moments (nondimensional): " + ", ".join(
        "{} {:.8f}".format(name, m["M"]) for name, m in baseline_moments.items()))

    # The baseline pitching moment about the baseline wing's MAC quarter chord: the lower
    # limit of the pitching-moment constraint
    wb = wing.baseline
    x_mac0, y_mac0, z_mac0 = mac_quarter_chord(wb['semi_span'], wb['taper_ratio'], wb['sweep'], np.tan, wb)
    M_pitch_mac_baseline = transfer_pitch_moment(baseline_moments["pitch"]["M"], root_quarter_chord,
                                                 x_mac0, z_mac0, baseline_forces["L"], baseline_forces["D"],
                                                 attack, np.cos, np.sin)
    PETSc.Sys.Print("Baseline MAC quarter chord ({:.6f}, {:.6f}, {:.6f}); pitching moment about it {:.8f}"
                    .format(x_mac0, y_mac0, z_mac0, M_pitch_mac_baseline))

    # Shape design variables first (all of them as one flat vector), then alpha
    shape_param_vector = shape.declare_design_variables()
    shape.print_design_variables(printer=PETSc.Sys.Print)

    # Angle of attack as a design variable. Replicated (every rank holds the same
    # scalar), which is why DG_windtunnel_model.compute_jacvec_product allreduces
    # its gradient.

    alpha = csdl.Variable(name='alpha', value=np.array([attack]))
    alpha.set_as_design_variable(lower=attack_lower, upper=attack_upper,
                                 scaler=1./np.radians(1.))

    # These are the mesh node deformations, ordered according to the global mesh node ordering
    mesh_nodes_deformation = csdl_flow_model.deform_mesh()

    u_vec = csdl_flow_model.evaluate(mesh_nodes_deformation, shape_param_vector, alpha)

    outputs = csdl_coeff_model.evaluate(u_vec, mesh_nodes_deformation, alpha, shape_param_vector)

    # c_l/c_d/c_m_<name> are MONITORED ONLY -- no gradient is supplied for them (see
    # DG_postprocessor.evaluate), so they must not become a constraint or
    # objective. L/D/M_<name> are the differentiated, nondimensional quantities used
    # below -- dimensional values are only ever printed to the console inside
    # DG_postprocessor.compute(), for monitoring.
    c_l, c_d = outputs.c_l, outputs.c_d
    L, D = outputs.L, outputs.D
    M_root_bending, M_pitch = outputs.M_root_bending, outputs.M_pitch

    # Fuel-burn model. Its inputs follow the current design variables: the
    # planform quantities (full wing area, aspect ratio, taper ratio and
    # quarter-chord sweep, as Raymer's wing-weight equation wants) from the
    # wing layer, and a wing t/c from the thickness modes of all FFD spanwise
    # sections: per section, the baseline t/c (0.121, RAE2822) scaled by the
    # relative thickness change at the maximum-thickness chord fraction (~0.38),
    # combined as the 2-norm over the sections divided by sqrt(n_sections) (the
    # RMS), so that the baseline wing keeps t/c = 0.121 in Raymer's (t/c)^-0.4.
    # The thickness variable is section-major (root section's modes first).
    planform = shape.outputs()['wing']
    S_wings = planform['area']
    AR = planform['aspect_ratio']
    taper_ratio = planform['taper_ratio']
    sweep = planform['sweep']

    tc_baseline = 0.121
    n_thickness_modes = wing.section_spec['thickness']['modes']
    n_thickness_sections = wing.variables['thickness'].size // n_thickness_modes
    max_thickness_weights = _section_mode_profiles('thickness', n_thickness_modes, np.array([0.38]))[0]
    section_thickness_modes = csdl.reshape(wing.variables['thickness'],
                                           (n_thickness_sections, n_thickness_modes))
    tc_sections = tc_baseline * (1. + csdl.matvec(section_thickness_modes, max_thickness_weights))
    tc_wing = csdl.norm(tc_sections) / np.sqrt(n_thickness_sections)

    # Dimensional lift and drag [N] of both wings: the solver's force unit is
    # p_dim * (1 m)^2, and the model is the half wing.
    L_total = 2. * p_dim * L
    D_wings = 2. * p_dim * D

    fuelburn_model = STW_fuelburn(q_inf_dim, V_cruise=V_dim)
    TOGM, LGM, cruise_start_mass, fuel_burn = fuelburn_model.evaluate(
        S_wings, AR, tc_wing, taper_ratio, sweep, L_total, D_wings)
    TOGM.add_name('take_off_gross_mass')
    LGM.add_name('landing_gross_mass')
    cruise_start_mass.add_name('cruise_start_mass')
    tc_sections.add_name('tc_sections')
    tc_wing.add_name('tc_wing')

    # The pitching moment about the current wing's MAC quarter chord
    x_mac, y_mac, z_mac = mac_quarter_chord(planform['semi_span'], taper_ratio, sweep, csdl.tan,
                                            wing.baseline)
    M_pitch_mac = transfer_pitch_moment(M_pitch, root_quarter_chord, x_mac, z_mac, L, D, alpha,
                                        csdl.cos, csdl.sin)
    x_mac.add_name('x_mac_quarter_chord')

    # Objective: the fuel burn mass [kg]. It is ~1e4 kg (the baseline value is
    # not known before the simulator runs), so the scaler brings it to O(1).
    D.add_name('drag')   # monitored only
    fuel_burn.add_name('fuel_burn')
    fuel_burn_scaler = 1e-4
    fuel_burn.set_as_objective(scaler=fuel_burn_scaler)

    # Lift constraint: the lift of both wings has to equal the mid-cruise
    # weight g sqrt(M_cruise_start M_landing), the geometric mean of the
    # cruise segment's start and end weights. As a ratio it is O(1) scaled.
    # An equality, not a lower bound: the Breguet segments use the CFD L/D,
    # and with the fixed fuselage drag a lift above the weight raises L/D, so
    # an inequality let the optimizer fly at a lift coefficient the aircraft
    # would not trim at (5.4% excess lift in the first 12 h run).
    with csdl.namespace('Constraint 2'):
        W_cruise = fuelburn_model.g * csdl.sqrt(cruise_start_mass * LGM)
        L_constraint = L_total / W_cruise
        L_constraint.add_name('L_limit')
        L_constraint.set_as_constraint(equals=1.0)

    # Wing loading: the take-off gross mass per unit wing area (both wings)
    # may not exceed 650 kg/m^2 (~634 kg/m^2 for the baseline wing at this
    # flight condition, from the fuel model alone).
    wing_loading_limit = 650.
    with csdl.namespace('Constraint 4'):
        wing_loading = TOGM / S_wings
        wing_loading.add_name('wing_loading')
        wing_loading.set_as_constraint(upper=wing_loading_limit, scaler=1./wing_loading_limit)

    # Fuel volume: the internal volume of both wings between the front and rear spar (15%
    # and 65% of the local chord), plus an auxiliary volume of 2.763 m^3, has to hold the
    # fuel burn plus the reserve fuel at a density of 804 kg/m^3. We also assume that only 
    # 85% of the available volume can be used for fuel storage. The spar-box volume is
    # the area of the section polygon between the spars (11 chordwise stations) integrated
    # with the trapezoidal rule over 15 span stations from the root to the end of the
    # trapezoid (y = 14, the tip cap beyond it is left out); the stations are embedded in
    # the FFD, so they stay at their chord fractions when the planform changes. On the L3
    # wall the baseline half-wing volume is 8.849 m^3 (8.851 m^3 with 57 x 41 stations),
    # i.e. 17.70 m^3 for both wings: with the auxiliary volume 20.46 m^3, against
    # ~17.7-19.6 m^3 of fuel (fuel burn 12-14 t plus the 2 t reserve).
    with csdl.namespace('Constraint 5'):
        wall_geometry = shape.geometry
        spar_box = wall_geometry.add_spar_box_stations(0.15, 0.65, np.linspace(0., 14., 15), n_chord=11)
        PETSc.Sys.Print("Baseline spar-box volume (both wings): {:.4f} m^3".format(
            2. * spar_box['baseline_volume']))
        V_spar_box = 2. * wall_geometry.spar_box_volume(shape.coefficients(), spar_box)
        V_spar_box.add_name('spar_box_volume')
        V_fuel_required = (fuel_burn + fuelburn_model.M_fuel_res) / 804.
        fuel_volume_ratio = ((V_spar_box * 0.85) + 2.763) / V_fuel_required  # include a 15% penalty on available fuel volume in the wing
        fuel_volume_ratio.add_name('fuel_volume_limit')
        fuel_volume_ratio.set_as_constraint(lower=1.0)

    # Moment constraints: the root bending moment may not exceed, and the pitching moment
    # about the current wing's MAC quarter chord may not fall below, its value on the
    # undeformed wing. M_<name> are the raw nondimensional moment integrals (like L), the
    # quantities to constrain; their coefficients are monitoring only.
    with csdl.namespace('Constraint 3'):
        M_root_bending.add_name('root_bending_limit')
        M_root_bending.set_as_constraint(upper=baseline_moments["root_bending"]["M"],
                                         scaler=1./abs(baseline_moments["root_bending"]["M"]))
        M_pitch_mac.add_name('pitch_mac_limit')
        M_pitch_mac.set_as_constraint(lower=M_pitch_mac_baseline,
                                      scaler=1./abs(M_pitch_mac_baseline))

    # Geometric constraints. The wing's planform quantities follow directly from
    # its variables (shape.outputs()['wing']: area, span, semi_span, root_chord,
    # tip_chord, section_chords, ...); the deformed wall itself is measured by
    # shape.geometry (shape_parameterization.WallGeometry). The half-wing volume
    # is exact as long as the root section stays on the y = 0 symmetry plane.
    # Enable by uncommenting:
    # planform = shape.outputs()['wing']
    # planform['area'].add_name('planform_area')
    # baseline_area = wing.baseline['area']
    # planform['area'].set_as_constraint(lower=0.99*baseline_area, upper=1.01*baseline_area)
    # wall_geometry = shape.geometry
    # volume = wall_geometry.enclosed_measure(shape.wall_displacement())
    # volume.add_name('volume')
    # volume.set_as_constraint(lower=wall_geometry.baseline_measure)
    # thickness_stations = wall_geometry.add_thickness_stations(
    #     np.linspace(0.1, 0.9, 5), span_stations=np.linspace(0.5, 13.5, 5))
    # thickness_ratio = wall_geometry.thickness_ratio(shape.coefficients(), thickness_stations)
    # thickness_ratio.add_name('thickness_ratio')
    # thickness_ratio.set_as_constraint(lower=0.9)


    recorder.stop()

    # what is worth logging at every design, computed with the objective and constraints (saved additional outputs)
    monitors = {"L": L, "D": D, "c_l": c_l, "c_d": c_d, "M_root_bending": M_root_bending, "M_pitch": M_pitch,
                "M_pitch_mac": M_pitch_mac, "fuel_burn": fuel_burn, "take_off_gross_mass": TOGM,
                "landing_gross_mass": LGM, "cruise_start_mass": cruise_start_mass, "L_over_W_cruise": L_constraint,
                "wing_loading": wing_loading, "fuel_volume_ratio": fuel_volume_ratio,
                "spar_box_volume": V_spar_box, "tc_wing": tc_wing, "tc_sections": tc_sections,
                "x_mac_quarter_chord": x_mac, "area": S_wings, "aspect_ratio": AR, "taper_ratio": taper_ratio,
                "sweep": sweep, "span": planform["span"], "root_chord": planform["root_chord"]}
    if getattr(outputs, "D_friction", None) is not None:
        monitors["D_friction"] = outputs.D_friction
    for var in monitors.values():
        var.save()
    memory_log.mark("optimization graph recorded")
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False, additional_outputs=list(monitors.values()))
    constraints = (  # name, csdl variable, limit, side (+1 lower bound, -1 upper bound, 0 equality)
        ("L / W_cruise", L_constraint, 1.0, 0.0),
        ("wing loading [kg/m^2]", wing_loading, wing_loading_limit, -1.0),
        ("fuel volume ratio", fuel_volume_ratio, 1.0, 1.0),
        ("M_root_bending", M_root_bending, baseline_moments["root_bending"]["M"], -1.0),
        ("M_pitch_mac", M_pitch_mac, M_pitch_mac_baseline, 1.0))
    baseline = dict(moments=baseline_moments, M_pitch_mac=M_pitch_mac_baseline, L=baseline_forces["L"],
                    D=baseline_forces["D"], root_quarter_chord=root_quarter_chord, attack=attack)
    return SimpleNamespace(sim=sim, flow_model=csdl_flow_model, coeff_model=csdl_coeff_model, shape=shape,
                           wing=wing, mesh_info=mesh_info, baseline=baseline, constraints=constraints,
                           fuel_burn=fuel_burn, monitors=monitors)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_problem_arguments(parser)
    parser.add_argument("--maxiter", type=int, default=150, help="SLSQP iterations (default 150)")
    parser.add_argument("--ftol", type=float, default=1e-6, help="SLSQP ftol (default 1e-6)")
    # benchmark
    parser.add_argument("--benchmark-designs", type=int, default=0,
                        help="evaluate this many designs (initial + perturbed) instead of optimizing")
    parser.add_argument("--perturbation", type=float, default=0.05,
                        help="benchmark design perturbation as a fraction of each variable's bound range")
    parser.add_argument("--compare-to", default=None,
                        help="designs_*.npz of another --benchmark-designs run: compare the derivatives")
    parser.add_argument("--out-dir", default="wing_opt_rans_benchmark", help="benchmark JSON / npz directory")
    args = parser.parse_args()
    check_block_arguments(args)
    comm = MPI.COMM_WORLD

    if args.derivative_mode == "forward" and not args.columns and not hpddm_available():
        raise SystemExit("this PETSc has no HPDDM, so the tangent solves would run one column at a time: activate an "
                         "environment built by install_hpddm_env.sh, or pass --columns")
    if args.warp_derivative == "fd":
        use_fd_warp_derivative()
    tag = "{}_{}{}_np{}_{}".format(
        args.derivative_mode,
        args.tangent_pc if args.derivative_mode == "forward" else args.adjoint_pc,
        "{:.0e}".format(args.blr_eps) if any("blr" in pc for pc in (args.tangent_pc, args.adjoint_pc)) else "",
        comm.size, time.strftime("%Y%m%d-%H%M%S"))
    tag = comm.bcast(tag, root=0)
    PETSc.Sys.Print("wing_opt_rans: {}; {}".format(tag, " ".join(
        "{}={}".format(k, v) for k, v in sorted(vars(args).items()))))

    problem = build_problem(args, comm, tag)
    sim, csdl_flow_model, mesh_info = problem.sim, problem.flow_model, problem.mesh_info
    log = EvaluationLog(sim, csdl_flow_model, comm)
    if comm.rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)

    def write_results():
        """The benchmark records (JSON) and the DataStore, also when the run stops early (rank 0)."""
        if comm.rank != 0:
            return
        path = os.path.join(args.out_dir, "benchmark_{}.json".format(tag))
        with open(path, "w") as f:
            json.dump(dict(tag=tag, ranks=comm.size, cells=mesh_info["n_cells"], args=vars(args),
                           evaluations=log.records), f, indent=1, default=float)
        print("Wrote {}".format(path))
        print(log.summary())
        csdl_flow_model.data_store.write_store_to_numpy_file(
            save_filename="SLSQP_{}.npy".format(csdl_flow_model.filename_suffix))

    try:
        if args.benchmark_designs > 0:
            # the functions and derivatives at fixed designs, as the optimizer asks for them
            designs = benchmark_designs(sim, args.benchmark_designs, args.perturbation)
            values = {key: [] for key in ("x", "f", "c", "df", "dc")}
            for k, x in enumerate(designs):
                PETSc.Sys.Print("=== benchmark design {} of {} ({})".format(
                    k + 1, len(designs), "initial" if k == 0 else "perturbed"))
                sim.update_design_variables(x)
                functions = sim.compute_optimization_functions()
                derivatives = sim.compute_optimization_derivatives()
                values["x"].append(x)
                for key in ("f", "c"):
                    values[key].append(np.ravel(functions[key]))
                for key in ("df", "dc"):
                    values[key].append(np.asarray(derivatives[key], dtype=np.float64))
                PETSc.Sys.Print("design {}: objective {}, constraints {}".format(
                    k + 1, np.ravel(functions["f"]), np.ravel(functions["c"])))
            if comm.rank == 0:
                path = os.path.join(args.out_dir, "designs_{}.npz".format(tag))
                np.savez(path, **{key: np.array(v) for key, v in values.items()})
                print("Wrote {}".format(path))
            if args.compare_to:
                other = np.load(args.compare_to)
                for k in range(min(len(designs), len(other["x"]))):
                    if not np.allclose(other["x"][k], values["x"][k], rtol=1e-12, atol=0.0):
                        PETSc.Sys.Print("design {}: not the same design as in {}".format(k + 1, args.compare_to))
                        continue
                    diffs = []
                    for key in ("df", "dc"):
                        a, b = values[key][k], other[key][k]
                        diffs.append("{} max |diff| / max |value| {:.2e}".format(
                            key, np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)))
                    PETSc.Sys.Print("design {} vs {}: {}".format(k + 1, os.path.basename(args.compare_to),
                                                                 ", ".join(diffs)))
        else:
            PETSc.Sys.Print("Defining optimization problem...")
            prob = CSDLAlphaProblem(problem_name='shape_opt', simulator=sim)
            # modopt writes its outputs into a timestamped folder that every rank would
            # create at once (a FileExistsError race): only rank 0 writes them
            optimizer = SLSQP(prob, solver_options={'ftol': args.ftol, 'maxiter': args.maxiter},
                              turn_off_outputs=comm.rank != 0)
            PETSc.Sys.Print("Solving optimization problem...")
            optimizer.solve()
            optimizer.print_results()
            # the final design's values, unscaled, and how far each constraint is inside its limit, relative to it
            # (negative: violated; for the lift equality, the relative mismatch)
            margins = []
            for name, var, limit, side in problem.constraints:
                value = float(np.ravel(sim[var])[0])
                margin = (value - limit) / abs(limit)
                margins.append("{} {:.8f} ({} {:+.3e})".format(name, value, "mismatch" if side == 0. else "margin",
                                                              margin if side == 0. else side * margin))
            PETSc.Sys.Print("Final design, full order: fuel burn {:.2f} kg, {}".format(
                float(np.ravel(sim[problem.fuel_burn])[0]), ", ".join(margins)))
    finally:
        write_results()


if __name__ == '__main__':
    main()
