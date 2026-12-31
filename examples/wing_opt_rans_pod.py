"""
Fuel-burn minimization of the Simple Transonic Wing with the SA-neg RANS model,
with planform (sweep, aspect ratio, span, taper) and section (thickness and
camber modes and twist at the FFD's spanwise stations) design variables plus
the angle of attack. The flight condition is cruise at 10,400 m (rho 0.3926
kg/m^3, T 220.55 K, p 24857 Pa) at M 0.77.

The fuel burn comes from STW_fuelburn (STW_opt.py): the wing mass (Raymer's
transport wing-weight equation, from the take-off mass, area, aspect ratio, root
t/c, taper and quarter-chord sweep) is coupled to the take-off mass through the
Breguet cruise and climb segments, which use the CFD lift and drag (plus a
fixed fuselage drag). The lift has to equal the mid-cruise weight
g sqrt(M_cruise_start M_landing), the wing loading (take-off gross mass
over wing area) may not exceed 650 kg/m^2, and 85% of the wing volume between
the spars (15% and 65% chord) plus an auxiliary 2.763 m^3 has to hold the fuel
burn plus the reserve fuel (804 kg/m^3).

The flow model is CompressibleRANSModel (p = 0, Green-Gauss gradients
condensed out of Newton, MUSCL, pseudo-transient continuation from the free
stream), passed to DG_windtunnel_model as model_class; the drag includes the
wall friction. The pitching moment about the mean aerodynamic chord's quarter
chord (which moves with the planform) may not fall below, and the root bending
moment may not exceed, their values on the undeformed wing. The wing wall is
adiabatic no-slip, the y = 0 symmetry plane slip. The L3 grid is wall-resolved (first cell ~9e-6, root chord 5); the
wall-merged XDMF variant coarsens exactly those layers, so it is not meant
for RANS.

The same problem as wing_opt_rans.py, solved by the trust-region reduced-basis method (TR-RB) of
examples/airfoil_opt_rans_trmm.py --method trrb --model frozen --constraints sqp (utils/trust_region_reduced_basis.py;
Keil, Mechelli, Ohlberger, Schindler and Volkwein, ESAIM: M2AN 2021). Each iteration has a center, a design the
full-order model solved, with its full-order adjoints of the fuel burn and the constraints (the CFD outputs
L, D and the two moments; the fuel model and the geometry are exact CSDL):

- The model is the POD reduced-order model (core/reduced_order_model.py) frozen at the center
  (test_space='frozen'): a local_weighted state basis of --rb-size vectors built there, Petrov-Galerkin with
  LSPG's test basis at the center, and the outputs corrected with the center's adjoints (the frozen dual). Its
  values and gradients are the full-order ones at the center, and its gradients the exact derivatives of its
  values elsewhere.
- The subproblem is SLSQP on the fuel burn and constraints from the model's drag, lift and moments within a box
  around the center. The ROM's calibrated relative error estimate (its residual) is reported but does not cut
  the step (--error-estimate diagnostic; 'bound' cuts it back to q <= delta as in Algorithm 1). The full-order model at the result decides by the ratio rho of the actual to the predicted decrease
  of the L1 merit whether it becomes the next center; every converged full-order solve, accepted or rejected,
  is also a snapshot of the state basis (the log prints the counts after each). Only an
  accepted trial point gets its full-order adjoints, once accepted (--trial-adjoints accepted): a rejected one needs
  only its values, and its adjoints took ~35% of test5's time. The lift
  equality goes to SLSQP as an equality. The merit weight starts at --merit-weight (2) and moves toward 1.5 x
  the largest least-squares multiplier at each full-order center (--merit-weight-update center), by at most 10x
  per iteration and up to 100: below the multipliers the merit's minimum is infeasible (which stalled one run
  2e-5 outside the lift and wing-loading limits), and SLSQP's own multipliers were spurious in another (8.6e4,
  which took the weight to 1e4 and stalled that run at a feasible, non-stationary design). A subproblem gets at
  most 5 SLSQP iterations (--subproblem-maxiter) and 100 ROM evaluations (--subproblem-max-evaluations).
- Convergence is a first-order test on the full-order center: the projected gradient of the Lagrangian (least-
  squares multipliers of the active constraints) over max(1, |grad f|) at most --first-order-tol and the
  violation at most --feasibility-tol. At an infeasible center without a step, a restoration step (the shortest
  step to the model's constraints) is tried; after --max-no-step iterations without a step the run stops and
  reports both values.
- One box radius r_k for every scaled variable (--radius-scaling uniform, the default; 'gradient' scales it per
  variable by the center's gradients, which on the STW gave aspect ratio and span the smallest boxes). r_k
  grows by 1.5 (--radius-expand) when an accepted step with rho >= 0.5 reached it (--radius-expand-rho) and becomes
  0.7 times the step
  on a rejection (--radius-shrink); in the 28 November run (0.75 and 0.5) it fell to 0.002-0.008 and the
  planform crept along at the box in 59 of 66 iterations. delta keeps Algorithm 1's 0.75 and 0.5. The box
  starts at 0.03 (--radius0) and never exceeds 0.1 (--radius-max): the model starts from one or two snapshots,
  and the 2 December diagnostic (examples/trrb_model_diagnostic.py) found its corrected fuel burn 7-13% off at
  steps of 0.125-0.25 (a predicted merit decrease where the full order rose) but rho 0.98 at 0.002. In test5 (3 December; x3 up to 0.25) accepted
  steps were 0.03-0.1, 8 of 16 rejections came right after a tripling and the steps of 0.25 failed badly. A trial point's full-order solve gets at most 60
  pseudo-transient steps (--trial-max-steps); a failed one sets the box to 0.25 times its step
  (--radius-shrink-failed).
- --hyper-reduction ecsw (the default) samples the ROM's equations on a few cells with nonnegative weights
  (energy-conserving sampling and weighting, Farhat et al.; core/hyper_reduction.py, HyperReductionComparison
  drive='ecsw'). The weights are fitted once per center, to the frozen test basis there, until their relative
  misfit is below --ecsw-tol; the number of cells follows from that. Every ROM solve until the next center
  assembles the residual and the Jacobian on those cells only. This changes the ROM's solution away from the
  center, unlike an MDEIM; the adjoints are the exact ones of the sampled equations, and the outputs' correction
  with the center's adjoints still reads the residual of the whole mesh. The default 1e-3 is a conservative
  choice for the first runs in 3D; in the airfoil runs 3e-3 was the best of 1e-2, 3e-3 and 1e-3 (reports/ecsw).
- --hyper-reduction mdeim gives the ROM's Newton loop the Jacobian of an MDEIM (drive='mdeim') instead, trained
  on the Jacobians of the full-order Newton iterates and rebuilt at every center like the ROM's basis. The
  residual and the frozen test basis stay exact, so the ROM's solutions and adjoints are those without it. It
  stores whole Jacobians (see Memory).

The local_weighted basis weights the snapshots by their distance to the center. The shape variables and alpha
have very different units and influence, so a total-derivative probe (utils/dv_sensitivity.py) reads the
derivatives of the drag and of the constraints that the full-order evaluations compute anyway, and weights each
parameter in that distance by ||dF/dp_j||. Before the first gradient there are none, and the distance is
unweighted.

The full IDW warp, used by every full-order evaluation, has the kd-tree pruning tolerance err_tol = 5e-4
(--warp-err-tol). On the STW L3 mesh (3 ranks; examples/
err_tol_study) a warp then takes ~4.2 s forward and ~6.0 s reverse, against ~22 s and ~30 s at 1e-5, with the same
mesh quality at designs out to the variable bounds and interior motions within ~0.27 of the local node spacing
of the 1e-5 warp's (gradients of near-wall functionals within ~3e-5 of 1e-4's).

The subproblems' ROM evaluations use the reduced warp (--mesh-warp rom, the default; core/meshwarping_rom.py),
and every full-order evaluation (the start, the trial points, and a subproblem design the ROM could not solve,
which is then repeated) the full IDW warp at --warp-err-tol, forward and reverse (utils/
trust_region_optimization.py, _evaluate). A trial point is the design the subproblem's last ROM evaluation warped
with the reduced warp; the mesh is keyed on the design and its node motions (Mesh.apply_node_motions), so the
full warp's motions replace it. --mesh-warp full uses the full IDW warp for every evaluation. On the November
L3 runs (8 ranks) a full IDW warp took ~23 s forward and ~30 s reverse, one reverse per output row of every
gradient, which summed to more than the solves; in the late-November run (--mesh-warp full, err_tol 5e-4) the reverse warps of the
subproblems' ROM gradients still took 5.8 h of 22.6 h logged, 90% of all reverse warping. The warp is exactly linear in its surface features, so the reduced warp projects
each design's features onto earlier full warps instead, forward and reverse:
- its displacement part is exact for every design: the wall moves by B (C - C0), the FFD basis at the wall times
  the control-point change, whatever the planform, section and twist maps, so the rotation-free warps of the 50
  control-point fields (one packed warp each, plus one) span it;
- its rotation part comes from full warps at seed designs (each variable at its bounds, plus --warp-rom-seed-random
  Latin-hypercube designs; evaluated outside the optimization graph); it approximates the full warp's.
A reduced warp is accepted when its mesh is valid and meets the boundary motion: at every cell corner det J / det J0
>= --warp-rom-min-jacobian-ratio and the scaled Jacobian over its baseline value >= --warp-rom-min-scaled-jacobian,
and every wall node is within 1e-14 of its prescribed motion (the rows are written directly). Otherwise the design is warped in full and
the warp added to the basis. --warp-rom-tol optionally also limits the estimated deviation from the full warp.
The seeding costs ~50 + 2 x 43 + 10 ~ 150 warps on the first evaluation (--warp-rom-seed-one-sided: ~100); the
wall rows stay exact either way, and the warp summary at the end gives the counts and times.

    OMP_NUM_THREADS=1 mpirun -n 8 python wing_opt_rans_pod.py [--hyper-reduction {ecsw,mdeim,none}] [--ecsw-tol 1e-3]
        [--rb-size 20] [--mesh-warp {full,rom}] [--warp-err-tol 5e-4]

The trust-region iterations are stored in data_store.trust_region_iterations, and the DataStore in
Result_dicts/TRRB_<suffix>.npy (also when the run stops early).

Memory. ECSW stores no Jacobian: its training matrix has one column per cell and k (k + 1) / 2 + 1 rows for k basis
vectors (six times as many below 14 vectors), at most ~0.8 GB over all ranks on the L3 grid up to 30 vectors, and
exists during the fit only.
With --hyper-reduction mdeim a snapshot is the whole Jacobian, vec(S A): the condensed RANS Jacobian couples every cell to the
cells two facets away (25 for an interior hex), ~900 nonzeros per cell, ~1.6e8 on the L3 grid (estimated), so
~1.3 GB per snapshot over all ranks. The stored basis holds --mdeim-max-rank of them (twice that while a snapshot
is added), the harvest buffer --mdeim-snapshots-per-solve + 1, and building the operators one more (plus its
sparsity), hence the small defaults: ~6 * 1.3 GB stored, ~16 GB at peak. The ROM's state snapshots are
state-sized (1.1e6 entries, max_rank 60, ~0.5 GB). The freeze at each center, the ROM's adjoints and the
full-order adjoints still assemble the exact Jacobian once per design (past 33 GB on 4 ranks, see below).
"""
import argparse
import os

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl

from modopt import CSDLAlphaProblem

from dragonfly_sim.utils.mesh_manager_utils import wing_inner_bdry_function
from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.core.reduced_order_model import ReducedOrderModel
from dragonfly_sim.core.hyper_reduction import HyperReductionComparison
from dragonfly_sim.utils.dv_sensitivity import attach_total_derivative_probe
from dragonfly_sim.utils.solver_profiling import log_evaluation_times
from dragonfly_sim.utils.trust_region_reduced_basis import TrustRegionReducedBasis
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


def wing_shape():
    """The optimization's shape parameterization: the FFD block and the WingShape layer (planform, section
    thickness and camber modes, twist). Returns (shape, wing). examples/wing_warp_benchmark.py uses it too."""
    # FFD block: (chord, span, vertical). Three spanwise sections (root, mid-span, tip) are the
    # stations of the section variables; the chordwise basis is a quartic Bezier (5 control points),
    # which holds the thickness and camber modes below exactly.
    ffd_bspline_deg = [4, 2, 1]
    ffd_shape = [5, 5, 2]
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
    # values at each of the ffd_shape[1] = 5 spanwise sections (root first,
    # all modes of a section together: 5 x 4 thickness and 5 x 3 camber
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
    return shape, wing


def add_mesh_warp_arguments(parser):
    """The mesh-warp options (full or reduced-order IDW warp). examples/wing_warp_benchmark.py uses them too."""
    parser.add_argument("--mesh-warp", choices=["full", "rom"], default="rom",
                        help="the mesh warp of the subproblems' ROM evaluations: the reduced-order IDW warp "
                             "(default; the full-order evaluations, i.e. the start and the trial points, keep the "
                             "full IDW warp), or the full IDW warp for every evaluation "
                             "(DG_windtunnel_model(mesh_warp_rom=True), "
                             "core/meshwarping_rom.py, module docstring)")
    parser.add_argument("--warp-err-tol", type=float, default=5e-4,
                        help="kd-tree pruning tolerance of the IDW warp (IDWarp_jax err_tol; default 5e-4), for the "
                             "full warps (and the reduced warp's snapshots)")
    parser.add_argument("--warp-weight-cache", choices=["on", "off"], default="on",
                        help="keep the IDW interaction weights, which do not depend on the design, with the warper's "
                             "route cache (idwarp_jax weight_cache='host'; needs its weight-cache version): the full "
                             "warps, forward and reverse, then skip computing them (default on; about twice the route "
                             "cache's memory, ~0.16 GiB per rank on 8 ranks at err_tol 5e-4)")
    parser.add_argument("--warp-rom-min-jacobian-ratio", type=float, default=0.1,
                        help="reduced warp acceptance: smallest corner det J / det J0 (default 0.1)")
    parser.add_argument("--warp-rom-min-scaled-jacobian", type=float, default=0.5,
                        help="reduced warp acceptance: smallest corner scaled Jacobian over its baseline value "
                             "(default 0.5)")
    parser.add_argument("--warp-rom-tol", type=float, default=None,
                        help="reduced warp: optional limit on its indicator, an estimate of the deviation from the "
                             "full warp over the local node spacing (default: none; it is loose by ~1e4 on L3)")
    parser.add_argument("--warp-rom-basis", choices=["global", "local_weighted"], default="global",
                        help="reduced warp: the POD basis of the rotation part (default global)")
    parser.add_argument("--warp-rom-rb-size", type=int, default=None,
                        help="reduced warp: rotation basis width (default: every direction for global, 20 for "
                             "local_weighted)")
    parser.add_argument("--warp-rom-seed-random", type=int, default=10,
                        help="reduced warp: Latin-hypercube seed designs on top of the +-bound ones (default 10)")
    parser.add_argument("--warp-rom-seed-one-sided", action="store_true",
                        help="reduced warp: seed each variable at its upper bound only (half the seed warps)")


def make_mesh_warp_kwargs(args):
    """DG_windtunnel_model's mesh-warp keyword arguments from add_mesh_warp_arguments' options."""
    # The reduced-order mesh warp (module docstring): seeded on the first warp, rotation basis global
    # unless asked otherwise
    if args.mesh_warp == "rom":
        warp_rb_size = args.warp_rom_rb_size
        if warp_rb_size is None and args.warp_rom_basis == "local_weighted":
            warp_rb_size = 20
        mesh_warp_kwargs = dict(mesh_warp_rom=True, mesh_warp_rom_options=dict(
            tol=args.warp_rom_tol, min_jacobian_ratio=args.warp_rom_min_jacobian_ratio,
            min_scaled_jacobian_ratio=args.warp_rom_min_scaled_jacobian, basis_mode=args.warp_rom_basis, rb_size=warp_rb_size,
            seed_random=args.warp_rom_seed_random, seed_one_sided=args.warp_rom_seed_one_sided))
    else:
        mesh_warp_kwargs = dict(mesh_warp_rom=False)
    mesh_warp_kwargs["mesh_warp_err_tol"] = args.warp_err_tol
    mesh_warp_kwargs["mesh_warp_weight_cache"] = args.warp_weight_cache == "on"
    return mesh_warp_kwargs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="RANS wing fuel-burn minimization with TR-RB on the frozen POD ROM")
    parser.add_argument("--basis", choices=["local_weighted", "global"], default="local_weighted",
                        help="the state basis built at every center: local weighted about the center (default) "
                             "or the global POD basis of the snapshots")
    parser.add_argument("--rb-size", type=int, default=20, help="state basis vectors, at most (default 20)")
    parser.add_argument("--hyper-reduction", choices=["ecsw", "mdeim", "none"], default="ecsw",
                        help="the ROM's equations on a few weighted cells, fitted at every center (ecsw, default), on "
                             "all cells with the Jacobian of the Newton loop from an MDEIM (mdeim), or on all cells "
                             "with the exact Jacobian (none)")
    parser.add_argument("--ecsw-tol", type=float, default=1e-3,
                        help="--hyper-reduction ecsw: relative misfit of the cell weights (default 1e-3); a smaller one "
                             "takes more cells")
    parser.add_argument("--mdeim-modes", type=int, default=4, help="--hyper-reduction mdeim: basis width (default 4)")
    parser.add_argument("--mdeim-max-rank", type=int, default=6,
                        help="--hyper-reduction mdeim: stored snapshot rank (default 6; memory, see the module docstring)")
    parser.add_argument("--mdeim-snapshots-per-solve", type=int, default=1,
                        help="--hyper-reduction mdeim: Newton Jacobians harvested per full-order solve, besides the "
                             "converged one (default 1)")
    parser.add_argument("--delta0", type=float, default=0.1,
                        help="initial trust region: the ROM's estimated relative error (default 0.1)")
    parser.add_argument("--radius-scaling", choices=["gradient", "uniform"], default="uniform",
                        help="one box radius for every (scaled) design variable (default), or half-widths per "
                             "variable from the center's full-order gradients (on the STW these gave aspect ratio "
                             "and span the smallest boxes)")
    parser.add_argument("--radius-weight-clip", type=float, default=10.0,
                        help="--radius-scaling gradient: largest ratio of a box weight to the median (default 10)")
    parser.add_argument("--radius-expand", type=float, default=1.5,
                        help="the factor the box radius grows by after a good step that reached it (default 1.5; "
                             "the class default is 2). At 3 (test5, 3 December) 8 of 16 rejections came right after a "
                             "tripling: every step >= 0.09 after one failed")
    parser.add_argument("--radius-expand-rho", type=float, default=0.5,
                        help="the box radius grows (--radius-expand) after an accepted step with rho at least this that reached "
                             "the box (default 0.5)")
    parser.add_argument("--radius-shrink", type=float, default=0.7,
                        help="the box radius after a rejection, as a fraction of the step (default 0.7)")
    parser.add_argument("--radius0", type=float, default=0.03,
                        help="initial box radius, scaled design variables (default 0.03; it was 0.25, where the "
                             "first trials of test3 and test4 were all rejected)")
    parser.add_argument("--radius-max", type=float, default=0.1,
                        help="largest box radius (default 0.1; accepted steps of test5 were 0.03-0.1 and its steps of "
                             "0.25 were catastrophic, rho -7; both failed full-order solves of the 30 November run were "
                             "at the largest steps, 0.25 and 0.34)")
    parser.add_argument("--radius-shrink-failed", type=float, default=0.25,
                        help="the box radius after a failed full-order solve at a trial point, as a fraction of the "
                             "step (default 0.25)")
    parser.add_argument("--trial-max-steps", type=int, default=60,
                        help="pseudo-transient step limit of the trial points' full-order solves, so that one that "
                             "will not converge fails early (default 60; successful trial solves took at most 26 in "
                             "the November runs, and a failed one 400 steps and 77 minutes); the start keeps 400")
    parser.add_argument("--trial-adjoints", choices=["accepted", "always"], default="accepted",
                        help="full-order adjoints only at accepted trial points, after the step is accepted "
                             "(default; the re-evaluation restarts from the converged solution), or at every trial "
                             "point (in test5 those of rejected trials took ~35%% of the run time)")
    parser.add_argument("--error-estimate", choices=["diagnostic", "bound"], default="diagnostic",
                        help="the ROM's calibrated error estimate is only reported (default), or also cuts the step "
                             "back to the trust region q <= delta (Algorithm 1; its effectivity swung between 2e3 "
                             "and 9e3 on the STW)")
    parser.add_argument("--merit-weight", type=float, default=2.0,
                        help="initial L1 merit weight of the (scaled) constraint violations (default 2)")
    parser.add_argument("--merit-weight-update", choices=["center", "multipliers", "fixed"], default="center",
                        help="move the merit weight toward 1.5 x the largest least-squares multiplier at the full-order "
                             "center (default; the L1 merit is exact only above it), raise it toward 1.5 x SLSQP's "
                             "largest multiplier (which near-dependent constraints can make spurious: 8.6e4 in the "
                             "30 November test run), or keep --merit-weight")
    parser.add_argument("--merit-weight-growth", type=float, default=10.0,
                        help="largest factor by which the merit weight changes per update (default 10)")
    parser.add_argument("--merit-weight-max", type=float, default=100.0,
                        help="largest merit weight (default 100)")
    parser.add_argument("--subproblem-max-evaluations", type=int, default=100,
                        help="ROM evaluations per subproblem, at most, over its SLSQP runs in smaller boxes and the "
                             "cut-back (default 100: about 2 per SLSQP iteration when it goes well; the 30 November "
                             "test run took up to 288)")
    parser.add_argument("--first-order-tol", type=float, default=1e-4,
                        help="convergence: the projected gradient of the Lagrangian at the full-order center, over "
                             "max(1, |grad f|), at most this (default 1e-4)")
    parser.add_argument("--feasibility-tol", type=float, default=1e-5,
                        help="convergence: the largest scaled constraint violation (default 1e-5)")
    parser.add_argument("--max-no-step", type=int, default=2,
                        help="stop after this many consecutive iterations without a step (default 2)")
    parser.add_argument("--subproblem-maxiter", type=int, default=5,
                        help="SLSQP iterations per subproblem (default 5). In test5 (3 December, 10) SLSQP reached "
                             "the box at its first or second iterate and had ~96%% of the final model decrease of the "
                             "accepted steps by iterate 5 (~81%% of the rejected ones'), at ~20 s per iteration "
                             "(cluster data/trrb_subproblem_paths.py). At 30, every subproblem of the test3 run "
                             "(2 December) ran into the limit and ended at its box, where the few-vector ROM was "
                             "furthest off (model errors 0.35-0.47 of the merit); at 10, 31 of the 40 subproblem exits "
                             "of the 30 November run were the limit")
    parser.add_argument("--max-iterations", type=int, default=100, help="trust-region iterations (default 100)")
    parser.add_argument("--max-full-order", type=int, default=150,
                        help="full-order solves of new designs, at most (default 150)")
    parser.add_argument("--write-every-iteration", action="store_true",
                        help="write the DataStore (Result_dicts/TRRB_<suffix>.npy) after every trust-region "
                             "iteration, replacing the previous one, instead of only at the end")
    add_mesh_warp_arguments(parser)
    parser.add_argument("--ptc-warm-cfl-max", type=float, default=1e4,
                        help="largest initial CFL of a warm-started full-order PTC solve, which then grows as in any "
                             "other solve (model.ptc_warm_start_cfl_max; default 1e4; <= 0: no cap). A converged solve ends at CFL 1e8-1e10, where a pseudo step "
                             "is a plain Newton step; the test3 FOM run's warm start at CFL 2e9 stalled at the wing tip")
    parser.add_argument("--fom-restart", choices=["warm", "cold", "off"], default="warm",
                        help="when a warm-started full-order solve does not converge, solve once more: 'warm' from the "
                             "same warm start with the CFL starting at --fom-restart-cfl0 (default), 'cold' from the "
                             "free stream, 'off' not at all (DG_windtunnel_model fom_restart)")
    parser.add_argument("--fom-restart-cfl0", type=float, default=10.0,
                        help="initial CFL of the 'warm' retry (default 10)")
    parser.add_argument("--fom-restart-max-steps", type=int, default=400,
                        help="PTC step budget of the retry (default 400, a cold solve's budget; the first solve's "
                             "own budget may be lower, e.g. --trial-max-steps)")
    args = parser.parse_args()

    # The Simple Transonic Wing's L3 grid: 12 structured blocks in CGNS, read with PyVista and merged
    # into one hexahedral dolfinx mesh in memory (181,152 cells). The boundary conditions in the file
    # are not used; the wall is found geometrically. wing_vol_L2.cgns and wing_vol_L1.cgns are the
    # finer levels. wing_vol_L3_xdmf_wallmerged.xdmf is the L3 mesh with its first wall layers merged
    # (fewer cells, aspect ratio max ~415 instead of ~113k); load it with mesh_name="Grid".
    mesh_from_file, mesh_info = load_dolfinx_mesh(os.path.join(MESH_DIR, "wing_vol_L3.cgns"),
                                                  MPI.COMM_WORLD, tdim=3)
    PETSc.Sys.Print("wing_vol_L3.cgns: {n_cells} cells, {n_points} nodes from {n_blocks} blocks"
                    .format(**mesh_info))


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

    shape, wing = wing_shape()

    recorder = csdl.Recorder(inline=False)
    recorder.start()

    # The POD reduced-order model, frozen at every trust-region center (test_space='frozen', module docstring):
    # rb_size state vectors from the snapshots (max_rank 60 stored directions), no adjoint snapshots (the center's
    # full-order adjoints are its frozen dual). The trust region sets eta_threshold per evaluation: 0 at the centers
    # and trial points (the full-order model), inf in the subproblems (the ROM at any finite residual: rho, not
    # eta, judges the model). distance_weighting='total_derivative' only acts once the probe below has supplied
    # weights.
    weighting = dict(distance_weighting='total_derivative', cubic_cutoff=0.8) \
        if args.basis == 'local_weighted' else {}
    rom = ReducedOrderModel(rb_size=args.rb_size, basis_mode=args.basis, max_rank=80, eta_threshold=0.0,
                            min_snapshots=1, test_space='frozen', **weighting)

    # The hyper-reduction driving the ROM's Newton loop (module docstring): the ECSW cell weights, fitted at every
    # center, or the MDEIM, whose basis follows the ROM's (local_weighted about the center) and whose
    # Jacobian-sized snapshots limit n_modes, max_rank and the harvest
    hyper_reduction = None
    if args.hyper_reduction == "ecsw":
        hyper_reduction = HyperReductionComparison(methods=("ecsw",), drive="ecsw", ecsw_tol=args.ecsw_tol)
    elif args.hyper_reduction == "mdeim":
        hyper_reduction = HyperReductionComparison(
            methods=("mdeim",), drive="mdeim", mdeim_n_modes=args.mdeim_modes, mdeim_max_rank=args.mdeim_max_rank,
            mdeim_max_snapshots_per_solve=args.mdeim_snapshots_per_solve)

    mesh_warp_kwargs = make_mesh_warp_kwargs(args)
    PETSc.Sys.Print("Mesh warp: {}, err_tol {:.0e}".format(
        "full IDW warp" if args.mesh_warp == "full" else
        "full IDW warp for the full-order evaluations, reduced-order for the ROM's, options {}".format(
            mesh_warp_kwargs["mesh_warp_rom_options"]), args.warp_err_tol))

    csdl_flow_model = DG_windtunnel_model(mesh_from_file, boundary_dict, shape,
                                          mesh_inner_bdry_function=wing_inner_bdry_function,
                                          poly_order=poly_o, gamma=1.4,
                                          filename_suffix="wing_opt_rans_fuelburn_trrb_frozen_{}{}{}{}_L3mesh_p=0_M=0_77_backup".format(
                                              args.basis, args.rb_size,
                                              "" if hyper_reduction is None else "_" + args.hyper_reduction,
                                              "_romwarp" if args.mesh_warp == "rom" else "")
                                          + "_warptol{:.0e}".format(args.warp_err_tol),
                                          asm_overlap=1, ilu_levels=2,
                                          model_class=CompressibleRANSModel,
                                          model_kwargs={'Re': Re, 'T_inf_dim': T_dim},
                                          reduced_order_model=rom,
                                          # no comparison of the ROM adjoints with full-order ones (it would
                                          # cost a full-order adjoint per output row of every ROM gradient);
                                          # the phase breakdown (assembly, linear solves, ROM, hyper-reduction) of every
                                          # solve is stored in the DataStore
                                          compute_all_adjoint_errors=False,
                                          profile_phases=True,
                                          hyper_reduction=hyper_reduction,
                                          **mesh_warp_kwargs)
    # Pseudo-transient continuation from the free stream needs many more steps
    # than a plain Newton solve (~60 for a 2D airfoil at M 0.7; more for a
    # transonic wing).
    csdl_flow_model.max_newton_iterations = 400
    # The residual tolerance stays at its default (1e-9). check_totals'
    # finite differences need a tightly converged flow, but on this wing the
    # Euler residual stalls at ~2.6e-10, and a solve that misses its tolerance
    # returns the sentinel drag (finite differences 0 for every variable).
    # Check where the RANS residual levels off before tightening it.
    # Memory (L3, p = 0, 4 ranks, measured 2026-10-07): the PTC solve peaks at
    # ~22 GB in total, but one assembly of the exact condensed Jacobian dR/dU
    # -- what the adjoint (check_totals, optimization) solves on -- went past
    # 33 GB, more than a 46 GB workstation had left. Plan the derivative runs
    # for a larger machine.
    # Adjoint linear solves: absolute residual tolerance 1e-9 (the default is 1e-11). The
    # check that rejects a degraded solve (linear_residual_accept_limit) keeps its ten-fold
    # margin above the tolerance. The transposed Jacobian and preconditioner built for a design
    # are reused by the adjoint solves of all its outputs (see DG_windtunnel_model).
    csdl_flow_model.linear_solver_atol = 1e-9
    csdl_flow_model.linear_residual_accept_limit = 1e-8
    # Adjoint speed-ups, measured in examples/benchmark_adjoint_options.py and benchmark_adjoint_ksp.py
    # (the derivative evaluation takes 498 s instead of 674 s on 6 ranks, with identical derivatives):
    # the derived-field Jacobians, the dR/dx operator and the cell-centre matrix are built once per
    # design, and the adjoint's Krylov method is DGMRES(200) with 30 deflated vectors instead of FGMRES(200).
    # They are applied after set_up_sim(), below.
    adjoint_ksp_options = {"ksp_type": "dgmres", "ksp_gmres_restart": 200, "ksp_dgmres_eigen": 30,
                           "ksp_dgmres_max_eigen": 60, "ksp_pc_side": "right",
                           "ksp_norm_type": "unpreconditioned"}
    # Free the solver's matrices after each forward solve and the adjoint's
    # after each design's adjoints, so the two never coexist (rebuilt when next needed). Unlike on the
    # 2D airfoil (airfoil_opt_rans_trmm.py) the ROM solves rebuild the Newton problem too: the exact
    # Jacobian's memory does not leave room to keep it.
    csdl_flow_model.release_solver_memory = True
    # No per-evaluation mesh_deformation file; the solution files are still written
    csdl_flow_model.write_mesh_deformation = False
    # One solution frame per design (CSDL evaluates each design twice)
    csdl_flow_model.write_once_per_design = True
    # Solution frames of the full-order solves only (the centers and trial points): the subproblems evaluate
    # hundreds of designs with the ROM
    csdl_flow_model.write_rom_solutions = False
    csdl_flow_model.set_up_sim()
    # warm-started full-order solves: a capped initial CFL, and one more solve if they fail (fom_restart)
    csdl_flow_model.sim_model.ptc_warm_start_cfl_max = args.ptc_warm_cfl_max if args.ptc_warm_cfl_max > 0 else None
    csdl_flow_model.fom_restart = None if args.fom_restart == "off" else args.fom_restart
    csdl_flow_model.fom_restart_cfl0 = args.fom_restart_cfl0
    csdl_flow_model.fom_restart_max_steps = args.fom_restart_max_steps
    PETSc.Sys.Print("Full-order PTC: warm-start initial CFL cap {}, restart after a failed warm-started solve: {} (CFL0 {:g}, "
                    "{} steps)".format(csdl_flow_model.sim_model.ptc_warm_start_cfl_max, args.fom_restart,
                                       args.fom_restart_cfl0, args.fom_restart_max_steps))
    csdl_flow_model.set_adjoint_options(cell_centre_matrix=True, cache_jacobians=True, structured_gradient=True,
                                        cache_jacvec_operators=True)
    csdl_flow_model.adjoint_ksp_options = adjoint_ksp_options

    # Moments of the wall force (see DG_postprocessor), both constrained below:
    #   root_bending: about the x direction (chordwise axis) through the origin, on the
    #                 y = 0 symmetry plane at the root;
    #   pitch:        about the y direction (spanwise axis) through the quarter chord of the
    #                 root section, from the fitted baseline planform (x of the root
    #                 quarter chord, z of the chord plane at the root).
    # The points are fixed in space. The root quarter chord stays there under every
    # planform, thickness and twist change (the sections scale and twist about the quarter-chord
    # line and the root does not translate or twist), but the mean aerodynamic chord's quarter
    # chord moves: the pitching-moment constraint below is posed about that moving point, by
    # transferring this root moment with the wall force (transfer_pitch_moment).
    root_quarter_chord = (wing.baseline['x_ref_root'], 0., wing.baseline['z_chord_plane'][1])
    moments = [("root_bending", (0., 0., 0.), (1., 0., 0.)),
               ("pitch", root_quarter_chord, (0., 1., 0.))]
    PETSc.Sys.Print("Moment points: root bending about (0, 0, 0), pitch about the root quarter chord {}"
                    .format(np.round(root_quarter_chord, 6)))

    # D includes the wall friction (D_friction is its viscous part)
    csdl_coeff_model = DG_postprocessor(csdl_flow_model.mesh, csdl_flow_model.sim_model, csdl_flow_model.WALL_TAG, moments=moments, p_inf_dim=p_dim)
    # Record the outputs of the optimization (D, L and both moments) for every FOM and ROM solve in
    # the DataStore: the moments are only known here, after set_up_sim has fitted the baseline
    csdl_flow_model.use_postprocessor(csdl_coeff_model)

    # The moments of the undeformed wing at the initial flow conditions, from a forward solve on
    # the undeformed mesh: the limits of the moment constraints below (upper for root bending,
    # lower for pitching). The first
    # optimization evaluation is this same design, and starts from this converged state.
    # snapshot=False: this solve has no shape parameters, so its parameter vector (alpha) would not match
    # the optimization's (shape parameters, then alpha); the first optimization evaluation is this same design
    # and adds the snapshot.
    u_baseline, baseline_converged, _ = csdl_flow_model.solve_forward(attack, snapshot=False)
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
    # would not trim at (5.4% excess lift in the first 12 h run of wing_opt_rans.py).
    # TR-RB's SLSQP subproblem enters it as an equality.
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

    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)

    # The probe wraps the simulator's derivative evaluation, so it sees each design's objective gradient and
    # constraint Jacobian (no extra solves) and hands their column norms to the ROM's local_weighted basis. The
    # design variables are the ROM's snapshot parameters (shape variables, then alpha), in the same order. A
    # mismatch in their number is caught here (the weights would not fit); the probe never breaks the
    # optimization itself.
    if rom.basis_mode == 'local_weighted':
        attach_total_derivative_probe(sim, printer=PETSc.Sys.Print, on_norms=rom.set_distance_sensitivities,
                                      max_entries=32)
    # the time at the end of every model evaluation, with which all of the run's wall time can be accounted for
    log_evaluation_times(sim, printer=PETSc.Sys.Print)

    PETSc.Sys.Print("Defining optimization problem...")
    prob = CSDLAlphaProblem(problem_name='shape_opt', simulator=sim)

    # The error indicator is the frozen ROM's residual (indicator='residual'), which needs no per-output estimates.
    # With --write-every-iteration the DataStore file is rewritten after every iteration, not only at the end
    data_store_file = "TRRB_{}.npy".format(csdl_flow_model.filename_suffix)
    trrb = TrustRegionReducedBasis(prob, csdl_flow_model, indicator='residual', delta0=args.delta0,
                                   constraints='sqp', acceptance='ratio',
                                   radius_scaling=None if args.radius_scaling == 'uniform' else args.radius_scaling,
                                   radius_weight_clip=args.radius_weight_clip,
                                   radius_expand_rho=args.radius_expand_rho, radius_shrink=args.radius_shrink,
                                   radius_expand=args.radius_expand,
                                   radius0=args.radius0, radius_max=args.radius_max,
                                   radius_shrink_failed=args.radius_shrink_failed,
                                   trial_max_steps=args.trial_max_steps, estimate_mode=args.error_estimate,
                                   trial_adjoints=args.trial_adjoints,
                                   merit_weight=args.merit_weight,
                                   merit_weight_update=None if args.merit_weight_update == 'fixed'
                                   else args.merit_weight_update,
                                   merit_weight_growth=args.merit_weight_growth, merit_weight_max=args.merit_weight_max,
                                   max_subproblem_evaluations=args.subproblem_max_evaluations,
                                   tau_foc=args.first_order_tol, feasibility_tol=args.feasibility_tol,
                                   max_no_step=args.max_no_step,
                                   max_subproblem_iterations=args.subproblem_maxiter,
                                   max_iterations=args.max_iterations, max_full_order=args.max_full_order,
                                   data_store_file=data_store_file if args.write_every_iteration else None,
                                   printer=PETSc.Sys.Print)

    PETSc.Sys.Print("Solving optimization problem (TR-RB, frozen {} ROM of {} vectors, {})...".format(
        args.basis, args.rb_size, {"ecsw": "ECSW cells, misfit {:.0e}".format(args.ecsw_tol),
                                   "mdeim": "MDEIM Jacobian", "none": "exact Jacobian"}[args.hyper_reduction]))
    try:
        trrb.solve()
        PETSc.Sys.Print("Trust-region iterations:\n" + trrb.summary())
        # the final center's full-order values, unscaled (each value is the scaled one over its scaler, in the
        # order the constraints are declared above), and how far each constraint is inside its limit, relative
        # to it (negative: violated; for the lift equality, the relative mismatch)
        fuel_burn_fom = trrb.center['f'] / fuel_burn_scaler
        constraints = (  # name, scaler, limit, side (+1 lower bound, -1 upper bound, 0 equality)
            ("L / W_cruise", 1.0, 1.0, 0.0),
            ("wing loading [kg/m^2]", 1. / wing_loading_limit, wing_loading_limit, -1.0),
            ("fuel volume ratio", 1.0, 1.0, 1.0),
            ("M_root_bending", 1. / abs(baseline_moments["root_bending"]["M"]),
             baseline_moments["root_bending"]["M"], -1.0),
            ("M_pitch_mac", 1. / abs(M_pitch_mac_baseline), M_pitch_mac_baseline, 1.0))
        margins = []
        for (name, scaler, limit, side), c in zip(constraints, trrb.center['c']):
            value = c / scaler
            margin = (value - limit) / abs(limit)
            margins.append("{} {:.8f} ({} {:+.3e})".format(name, value, "mismatch" if side == 0. else "margin",
                                                          margin if side == 0. else side * margin))
        PETSc.Sys.Print("Final design, full order: fuel burn {:.2f} kg, {}; {} after {} iterations and {} "
                        "full-order solves".format(fuel_burn_fom, ", ".join(margins), trrb.reason,
                                                   len(trrb.iterations), trrb.n_full_order))
    finally:
        # the warp's counts and times (full/reduced, forward/reverse, seeds), which the DataStore's phase
        # times do not hold
        PETSc.Sys.Print(csdl_flow_model.mesh_warper.rom_summary())
        # the DataStore also when the run stops early
        if mesh_from_file.comm.Get_rank() == 0:
            csdl_flow_model.data_store.write_store_to_numpy_file(save_filename=data_store_file)
