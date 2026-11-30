"""
Forward SA-neg RANS analysis of the 0_Baseline wing-body-tail configuration
(meshes/0_Baseline/geom.stp.cgns) at a given Mach number, angle of attack and
static pressure and temperature: no optimization. The lift of the wing and
the tail, and the drag (pressure and friction) of the wing, the tail and the
body are reported separately, from the mesh's own boundary patches.

Derived from wing_opt_rans.py: the same flow model (CompressibleRANSModel,
p = 0, Green-Gauss gradients condensed out of Newton, MUSCL, pseudo-transient
continuation from the free stream) and solver settings, but no FFD block,
design variables, adjoint or optimizer.

The mesh: a half model (symmetry plane y = 0) in metres, one unstructured
CGNS zone of 5.84M mixed cells (hexahedra, tetrahedra, prisms, pyramids).
load_dolfinx_mesh splits every cell into tetrahedra, conforming and without
new nodes (utils/mesh_io_utils.py:read_cgns_unstructured; a few strongly
warped cells are split from an added interior node), which gives 25.7M
tetrahedra on 4.38M nodes, and reads its BC patches as named facet tags:

    wing   Wing_upper, Wing_lower, Wing_TE
    HTP    HTP_Upper, HTP_Lower, HTP_Nose, HTP_TE        (horizontal tail)
    VTP    VTP_starboard, VTP_Nose, VTP_TE               (vertical tail)
    body   Fuselage, Belly                               (Belly: the wing-body fairing)
    far field: Farfield; symmetry plane: Symmetry

Every wall is adiabatic no-slip. Forces are integrated on the half model;
the full-aircraft forces are twice those, and the coefficients use the
full-aircraft reference area (S_REF/2 on the half model).

Size: the conversion alone peaks at ~10 GB on rank 0; the STW L3 RANS case
(181k hexahedra) peaked at ~22 GB in total, and this mesh has 140 times as
many cells. This is a cluster run, e.g.

    OMP_NUM_THREADS=1 srun -n 256 python aircraft_analysis_rans.py --mach 0.78 --alpha 2 \\
        --p 22632 --T 216.65 [--s-ref <m^2> --c-ref <m>]
    (or: python memory_guard.py --max-gib <limit> -- mpirun -n 256 python aircraft_analysis_rans.py ...)

The defaults of the options are the constants below. Output: the table on
the console, aircraft_analysis_<suffix>.csv, and the solution files.

Convergence and monitoring:
  - PTC stops at |R| < max(--atol, --rtol |R_0|), |R_0| the residual of the
    free stream (of the original run, also after a restart). The absolute
    residual norm of this mesh is not normalised and its round-off floor may
    lie above a fixed 1e-9.
  - Every --force-every accepted PTC steps the total c_l, c_d and friction
    drag are printed ("[forces]") and appended to history_<suffix>.csv
    (step, CFL, |R|, coefficients, forces in N): converged forces are the
    criterion that matters.
  - Every --checkpoint-every steps (and at the end) the state is written to
    checkpoint_<suffix>.npz (rank 0 gathers it: ~2 GB of fields and a few GB
    transient for 25.7M cells), atomically, so a job killed mid-write keeps
    the previous one. Restart with --restart checkpoint_<suffix>.npz, on any
    number of ranks: the state, PTC step, CFL and |R_0| continue; the flight
    condition must match. --max-iterations is the budget of the whole run,
    restarts included.
  - Timing: "[time]" after every accepted PTC step (its wall time, including
    rejected steps before it, the total so far, and the split into assembly,
    linear solve, positivity limiter and solver set-up from the phase
    profiler, utils/solver_profiling.py), timestamps of the set-up stages,
    and the profiler's full breakdown at the end. The profiler synchronizes
    the ranks at every phase edge (a few percent); --no-profile turns it off.

Start-up: --first-order runs with first-order face states (no MUSCL, so no
limiter) -- more robust through the impulsive start, where the positivity
limiter cuts the CFL at trailing edges and junctions. Its checkpoint records
that; --restart from it without --first-order continues second order
(from --cfl0 again: the first-order CFL does not carry over), e.g.

    ... --first-order --max-iterations 60
    ... --restart checkpoint_<suffix>.npz --max-iterations 600
"""
import argparse
import os
import csv
import time

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl
import dolfinx

import csdl_alpha as csdl

from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.utils.checkpoint import save_checkpoint, load_checkpoint
from dragonfly_sim.utils.solver_profiling import PROFILER, default_group


# Meshes are read from the repository's meshes/ directory
MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "meshes")
MESH_FILE = os.path.join(MESH_DIR, "0_Baseline", "geom.stp.cgns")

# ----------------------------------------------------------------------
# Flight condition (set these)
# ----------------------------------------------------------------------
MACH = 0.78
ALPHA_DEG = 2.0
P_STATIC = 22632.0      # static pressure [Pa]   (ISA 11,000 m)
T_STATIC = 216.65       # static temperature [K] (ISA 11,000 m)

# Air
GAMMA = 1.4
R_AIR = 287.05                                     # [J/(kg K)]
SUTHERLAND_MU0, SUTHERLAND_T0, SUTHERLAND_S = 1.716e-5, 273.15, 110.4

# Reference quantities of the full aircraft, for the coefficients. None: the
# area is estimated as the projection of the exposed wing on z = 0 (both
# sides), and the chord as that area over the wing span. A conventional
# reference area also covers the part of the wing inside the fuselage, so
# set the configuration's own values here when they are known.
S_REF = None            # [m^2]
C_REF = None            # [m]

# Mesh lengths are in metres
LENGTH_UNIT = 1.0

# Components: name -> boundary patches. "tail" is the sum of HTP and VTP.
COMPONENTS = {
    "wing": ["Wing_upper", "Wing_lower", "Wing_TE"],
    "HTP": ["HTP_Upper", "HTP_Lower", "HTP_Nose", "HTP_TE"],
    "VTP": ["VTP_starboard", "VTP_Nose", "VTP_TE"],
    "body": ["Fuselage", "Belly"],
}
FARFIELD_PATCHES = ["Farfield"]
SYMMETRY_PATCHES = ["Symmetry"]

# Flow model options. The split mesh has very flat tetrahedra in the boundary
# layers; on the STW L2 grid, unlimited MUSCL drained a poor trailing-edge
# corner cell to the pressure floor, and the van Albada limiter fixed it, so
# it is on here. None: unlimited MUSCL.
LIMITER = "vanalbada"
# Initial CFL number of the pseudo-transient continuation (the RANS model's
# default is 5). A smaller first step is easier for the first linear solve,
# whose FGMRES basis (up to 300 vectors) otherwise dominates the memory.
CFL0 = 1.0
# PTC step control (core/time_integration.py:CFLController): reject a step
# whose |R| grows more than REJECT_FACTOR-fold and grow the CFL by at most
# MAX_GROWTH per step (CFLController defaults 10 and 2). These fixed a
# transient on the STW wing. On a toy wing-body-tail they made PTC give up
# instead: some steps raise |R| ~2.3-fold whatever the CFL (a switch in the
# residual flipping), so every retry was rejected until the CFL collapsed
# ("exhausted"; step 107, |R| 2.4e-5, while 10 / 2 converged in 53 steps).
# If the run stops that way, restart from its checkpoint with
# --reject-factor 10 --max-growth 2.
REJECT_FACTOR = 2.0
MAX_GROWTH = 1.5
# A step whose positivity limiter allowed less than THETA_CUT of the Newton
# update counts as "limited" and cuts the CFL tenfold (CFLController's
# default 0.1). On the 0_Baseline mesh a handful of trailing-edge and
# junction nodes limit most early steps to theta 0.03-0.5; a lower value
# keeps those steps from cutting the CFL.
THETA_CUT = 0.1
# Convergence: |R| < max(ATOL, RTOL |R_0|)
RTOL = 1e-6
ATOL = 1e-9
# Monitoring and restart (in PTC steps)
FORCE_EVERY = 5
CHECKPOINT_EVERY = 20
# Conformity check of the tetrahedral split while reading (a sort of all
# 103M faces on rank 0, ~1 min, a few GB); the split conforms by
# construction, so it can be turned off once the mesh is known to pass.
CHECK_MESH = True


def air_properties(p, T, mach):
    """Density, speed of sound, speed and Sutherland viscosity of the free stream."""
    rho = p / (R_AIR * T)
    a = np.sqrt(GAMMA * R_AIR * T)
    U = mach * a
    mu = SUTHERLAND_MU0 * (T / SUTHERLAND_T0) ** 1.5 * (SUTHERLAND_T0 + SUTHERLAND_S) / (T + SUTHERLAND_S)
    return rho, a, U, mu


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mesh", default=MESH_FILE, help="unstructured CGNS mesh (default: %(default)s)")
    p.add_argument("--mach", type=float, default=MACH)
    p.add_argument("--alpha", type=float, default=ALPHA_DEG, help="angle of attack [deg]")
    p.add_argument("--p", type=float, default=P_STATIC, help="static pressure [Pa]")
    p.add_argument("--T", type=float, default=T_STATIC, help="static temperature [K]")
    p.add_argument("--s-ref", type=float, default=S_REF, help="reference area of the aircraft [m^2]")
    p.add_argument("--c-ref", type=float, default=C_REF, help="reference chord [m]")
    p.add_argument("--max-iterations", type=int, default=600, help="PTC step budget")
    p.add_argument("--jacobian-mode", default="matfree_pc", choices=["matfree_pc", "compact_pc"],
                   help="matfree_pc: the exact Newton operator applied matrix-free (~19 kB per tetrahedron "
                        "less memory); compact_pc: assembled (default: %(default)s)")
    p.add_argument("--cfl0", type=float, default=CFL0, help="initial PTC CFL number (default: %(default)s)")
    p.add_argument("--reject-factor", type=float, default=REJECT_FACTOR,
                   help="reject a PTC step whose |R| grows more than this factor (default: %(default)s)")
    p.add_argument("--max-growth", type=float, default=MAX_GROWTH,
                   help="largest CFL growth per PTC step (default: %(default)s)")
    p.add_argument("--theta-cut", type=float, default=THETA_CUT,
                   help="a PTC step limited to less than this fraction of its Newton update cuts the CFL "
                        "tenfold (default: %(default)s)")
    p.add_argument("--first-order", action="store_true",
                   help="first-order face states (no MUSCL, no limiter), e.g. for the start-up steps")
    p.add_argument("--no-profile", action="store_true",
                   help="no phase profiler (no per-step split, no barriers at the phase edges)")
    p.add_argument("--rtol", type=float, default=RTOL,
                   help="converged at |R| < rtol |R_0| (default: %(default)s)")
    p.add_argument("--atol", type=float, default=ATOL,
                   help="... or at |R| < atol (default: %(default)s)")
    p.add_argument("--force-every", type=int, default=FORCE_EVERY,
                   help="print and log the forces every N PTC steps (0: off; default: %(default)s)")
    p.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY,
                   help="write a checkpoint every N PTC steps (0: off; default: %(default)s)")
    p.add_argument("--restart", default=None, metavar="CHECKPOINT",
                   help="continue from a checkpoint_<suffix>.npz of this script")
    p.add_argument("--ilu-levels", type=int, default=2,
                   help="ILU fill levels of the ASM blocks (memory: 2 > 1 > 0)")
    p.add_argument("--asm-overlap", type=int, default=1, help="ASM overlap")
    p.add_argument("--no-mesh-check", action="store_true", help="skip the conformity check of the split")
    return p.parse_args()


def assemble(form, comm):
    return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(form)), MPI.SUM)


def write_checkpoint(path, u_vec, meta, comm):
    """save_checkpoint to a temporary file, then renamed over `path` on rank 0:
    a job killed while writing keeps the previous checkpoint. Collective."""
    tmp = path[:-len(".npz")] + ".tmp.npz"
    save_checkpoint(tmp, [u_vec], meta)
    if comm.rank == 0:
        os.replace(tmp, path)
    comm.Barrier()


class PTCMonitor:
    """
    The PTC step callback (model.ptc_step_callback): every `force_every`
    accepted steps the total forces are printed and appended to the history
    CSV, every `checkpoint_every` steps the state is checkpointed, and both
    happen on the converged step. Steps are numbered across restarts
    (`step_offset`).
    """

    FIELDS = ["step", "cfl", "residual", "c_l", "c_d", "c_d_friction", "L_N", "D_N", "D_friction_N"]

    def __init__(self, wt, comm, history_path, checkpoint_path, meta, force_every, checkpoint_every,
                 step_offset=0, append=False):
        self.wt, self.comm = wt, comm
        self.history_path, self.checkpoint_path, self.meta = history_path, checkpoint_path, meta
        self.force_every, self.checkpoint_every = force_every, checkpoint_every
        self.step_offset = step_offset
        self.last_checkpoint = None
        self.last_cfl = None          # the controller's CFL for the next step
        self.t_solve = self.t_last = None
        self.snap = None
        self.first_printed = False
        if comm.rank == 0 and not append:
            with open(history_path, "w", newline="") as fh:
                csv.writer(fh).writerow(self.FIELDS)

    def start(self):
        """Call right before the solve: the first step's time then includes the solver set-up."""
        self.comm.Barrier()
        self.t_solve = self.t_last = time.perf_counter()
        self.snap = PROFILER.snapshot() if PROFILER.enabled else None

    def _print_time(self, n):
        now = time.perf_counter()
        split = ""
        if self.snap is not None:
            groups = {}
            for name, (self_t, _, _) in PROFILER.delta(self.snap).items():     # collective
                g = default_group(name)
                groups[g] = groups.get(g, 0.0) + self_t
            split = "  [" + ", ".join("{} {:.1f} s".format(g, t) for g, t in
                                       sorted(groups.items(), key=lambda kv: -kv[1])) + "]"
        PETSc.Sys.Print("[time] step {:4d}  {:.1f} s  (solve {:.1f} min){}{}".format(
            n, now - self.t_last, (now - self.t_solve) / 60.0, split,
            "" if self.first_printed else "  incl. solver set-up"))
        self.first_printed = True

    def __call__(self, step, cfl, residual, controller):
        flow = self.wt.sim_model
        n = self.step_offset + step
        done = bool(flow.solver_converged)
        self.last_cfl = float(controller.cfl)
        if self.t_last is not None:
            self._print_time(n)
        if self.force_every and (n % self.force_every == 0 or done):
            f = self.wt.postprocessor.forces_and_coefficients()
            F = 2.0 * self.wt.postprocessor.force_scale     # full aircraft, N
            row = [n, cfl, residual, f["c_l"], f["c_d"], f.get("c_d_friction", 0.0),
                   F * f["L"], F * f["D"], F * f.get("D_friction", 0.0)]
            PETSc.Sys.Print("[forces] step {:4d}  CFL {:.3e}  |R| {:.6e}  c_l {:.6f}  c_d {:.6f}  "
                            "c_d,f {:.6f}".format(n, cfl, residual, row[3], row[4], row[5]))
            if self.comm.rank == 0:
                with open(self.history_path, "a", newline="") as fh:
                    csv.writer(fh).writerow(row)
        if self.checkpoint_every and (n % self.checkpoint_every == 0 or done):
            meta = dict(self.meta, step=n, cfl=float(controller.cfl), residual=float(residual),
                        residual_reference=flow.time_integrator.residual_reference, converged=done)
            t0 = time.perf_counter()
            write_checkpoint(self.checkpoint_path, flow.u_vec, meta, self.comm)
            self.last_checkpoint = n
            PETSc.Sys.Print("[checkpoint] step {} -> {} ({:.1f} s)".format(
                n, self.checkpoint_path, time.perf_counter() - t0))
        # the next step's time starts here: forces and checkpoint excluded
        self.t_last = time.perf_counter()
        if self.snap is not None:
            self.snap = PROFILER.snapshot()


if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    T_START = time.perf_counter()

    def stamp(what):
        PETSc.Sys.Print("[time] {} after {:.1f} min".format(what, (time.perf_counter() - T_START) / 60.0))

    args = parse_args()
    MESH_FILE, MACH, ALPHA_DEG, P_STATIC, T_STATIC = args.mesh, args.mach, args.alpha, args.p, args.T
    S_REF, C_REF = args.s_ref, args.c_ref
    CHECK_MESH = CHECK_MESH and not args.no_mesh_check

    # ------------------------------------------------------------------
    # Free stream
    # ------------------------------------------------------------------
    rho_dim, a_dim, U_dim, mu_dim = air_properties(P_STATIC, T_STATIC, MACH)
    q_dim = 0.5 * rho_dim * U_dim ** 2
    # The RANS model's Re is per unit length of the mesh (mu_inf = rho_inf U_inf / Re)
    Re_per_length = rho_dim * U_dim * LENGTH_UNIT / mu_dim
    attack = np.radians(ALPHA_DEG)
    PETSc.Sys.Print("Free stream: M {:.4f}, alpha {:.3f} deg, p {:.1f} Pa, T {:.2f} K".format(
        MACH, ALPHA_DEG, P_STATIC, T_STATIC))
    PETSc.Sys.Print("             rho {:.5f} kg/m^3, a {:.2f} m/s, U {:.2f} m/s, mu {:.4e} Pa s, "
                    "q {:.1f} Pa, Re {:.4e} per m".format(rho_dim, a_dim, U_dim, mu_dim, q_dim,
                                                         Re_per_length / LENGTH_UNIT))

    # ------------------------------------------------------------------
    # Mesh: mixed cells -> tetrahedra, BC patches -> facet tags
    # ------------------------------------------------------------------
    # No tetrahedron may have all its nodes on the walls: the wall distance, interpolated from
    # the nodes, would be zero in it (read_cgns_unstructured's interior_node_patches)
    wall_patch_names = [p for patches in COMPONENTS.values() for p in patches]
    mesh_from_file, mesh_info = load_dolfinx_mesh(MESH_FILE, comm, tdim=3, check_conformity=CHECK_MESH,
                                                  interior_node_patches=wall_patch_names)
    PETSc.Sys.Print("{}: {} input cells {} -> {} tetrahedra on {} nodes ({} cells split from an "
                    "added interior node, {} of them at wall corners)".format(
                        os.path.basename(MESH_FILE),
                        sum(v for k, v in mesh_info["cell_counts"].items() if k not in ("TRI_3", "QUAD_4")),
                        mesh_info["cell_counts"], mesh_info["n_cells"], mesh_info["n_points"],
                        mesh_info["n_resplit"], mesh_info["n_wall_resplit"]))
    stamp("mesh read, split and distributed")
    if mesh_info["conformity"] is not None:
        PETSc.Sys.Print("Conformity: {}".format(mesh_info["conformity"]))
    PETSc.Sys.Print("Boundary patches (tag, input faces, triangles): {}".format(mesh_info["patches"]))

    patch_names = set(mesh_from_file.facet_tag_names)
    component_patches = [p for patches in COMPONENTS.values() for p in patches]
    missing = set(component_patches + FARFIELD_PATCHES + SYMMETRY_PATCHES) - patch_names
    if missing:
        raise ValueError("patches {} are not in the mesh (it has {})".format(sorted(missing), sorted(patch_names)))
    # Every patch that is neither far field nor symmetry plane is wall
    wall_patches = sorted(patch_names - set(FARFIELD_PATCHES) - set(SYMMETRY_PATCHES))
    unassigned = set(wall_patches) - set(component_patches)
    if unassigned:
        PETSc.Sys.Print("Wall patches in no component (in the total only): {}".format(sorted(unassigned)))

    # ------------------------------------------------------------------
    # Reference quantities
    # ------------------------------------------------------------------
    tags = mesh_from_file.facet_tags
    names = mesh_from_file.facet_tag_names
    ds_patch = ufl.Measure("ds", domain=mesh_from_file, subdomain_data=tags)
    n = ufl.FacetNormal(mesh_from_file)
    wing_values = tuple(names[p] for p in COMPONENTS["wing"])
    if S_REF is None:
        # half of the projection of the half-wing's upper and lower surfaces, both sides
        S_ref_full = 2.0 * 0.5 * assemble(abs(n[2]) * ds_patch(wing_values), comm)
        PETSc.Sys.Print("S_REF not set: the exposed wing's projected area, {:.4f} m^2 (both sides; "
                        "the part inside the fuselage is not included)".format(S_ref_full * LENGTH_UNIT ** 2))
    else:
        S_ref_full = S_REF / LENGTH_UNIT ** 2
    if C_REF is None:
        x = mesh_from_file.geometry.x
        mesh_from_file.topology.create_connectivity(2, 0)
        mesh_from_file.topology.create_connectivity(2, 3)
        wing_facets = tags.indices[np.isin(tags.values, wing_values)]
        wing_nodes = dolfinx.mesh.entities_to_geometry(mesh_from_file, 2, wing_facets).ravel()
        semi_span = comm.allreduce(float(x[wing_nodes, 1].max()) if len(wing_nodes) else -np.inf, MPI.MAX)
        C_ref = S_ref_full / (2.0 * semi_span)
        PETSc.Sys.Print("C_REF not set: S_ref / span = {:.4f} m (semi-span {:.4f} m)".format(
            C_ref * LENGTH_UNIT, semi_span * LENGTH_UNIT))
    else:
        C_ref = C_REF / LENGTH_UNIT

    # ------------------------------------------------------------------
    # Flow model
    # ------------------------------------------------------------------
    # The free stream in the solver's units; alpha sets the inflow direction
    boundary_dict = {'rho': 1.0, 'M': MACH, 'p': 1.0, 'alpha': attack}

    # DG_windtunnel_model is a CSDL operation, so a recorder must be active
    recorder = csdl.Recorder(inline=False)
    recorder.start()

    suffix = "aircraft_rans_M={:.3f}_a={:.2f}".format(MACH, ALPHA_DEG).replace(".", "_")
    csdl_flow_model = DG_windtunnel_model(
        mesh_from_file, boundary_dict, shape_parameterization=None,
        wall_tags=wall_patches, symmetry_tags=SYMMETRY_PATCHES,
        poly_order=0, gamma=GAMMA,
        filename_suffix=suffix,
        asm_overlap=args.asm_overlap, ilu_levels=args.ilu_levels,
        model_class=CompressibleRANSModel,
        model_kwargs={'Re': Re_per_length, 'T_inf_dim': T_STATIC,
                      # --first-order: no MUSCL reconstruction (the limiter then has no role)
                      'muscl': not args.first_order,
                      'limiter': None if args.first_order else LIMITER,
                      'sutherland_S_dim': SUTHERLAND_S,
                      # FGMRES on the exact condensed Jacobian, applied matrix-free;
                      # ASM/ILU on its compact part (utils/gradient_condensation.py)
                      'jacobian_mode': args.jacobian_mode},
        # The half model's reference area is half the aircraft's; forces in N with p_inf
        postprocessor_kwargs={'ref_area_dim': 0.5 * S_ref_full, 'ref_chord_dim': C_ref,
                              'p_inf_dim': P_STATIC, 'L_ref_dim': LENGTH_UNIT})
    # Pseudo-transient continuation from the free stream needs many steps
    # (a few hundred for a transonic configuration)
    flow = csdl_flow_model.sim_model
    # PTC step control (see REJECT_FACTOR, MAX_GROWTH)
    flow.ptc_settings.update(cfl0=args.cfl0, reject_factor=args.reject_factor, max_growth=args.max_growth,
                             theta_cut=args.theta_cut)
    if not args.no_profile:
        csdl_flow_model.enable_profiling()
    # Convergence: |R| < max(atol, rtol |R_0|) (core/time_integration.py:solve_steady)
    csdl_flow_model.euler_residual_conv_limit = args.atol
    # Free the solver's matrices after the solve (no adjoint follows)
    csdl_flow_model.release_solver_memory = True
    csdl_flow_model.write_mesh_deformation = False
    csdl_flow_model.set_up_sim()
    stamp("flow model set up")
    flow.residual_conv_rtol = args.rtol

    # ------------------------------------------------------------------
    # Monitoring, checkpoints, restart
    # ------------------------------------------------------------------
    run_meta = dict(mesh=os.path.abspath(MESH_FILE), mach=MACH, alpha_deg=ALPHA_DEG, p=P_STATIC,
                    T=T_STATIC, jacobian_mode=args.jacobian_mode, first_order=bool(args.first_order))
    PETSc.Sys.Print("Face states: {}".format("first order (--first-order)" if args.first_order
                                             else "MUSCL, limiter {}".format(LIMITER)))
    checkpoint_path = os.path.abspath("checkpoint_{}.npz".format(suffix))
    history_path = "history_{}.csv".format(suffix)
    step_offset = 0
    if args.restart is not None:
        meta = load_checkpoint(args.restart, [flow.u_vec])
        for key in ("mach", "alpha_deg", "p", "T"):
            if not np.isclose(meta[key], run_meta[key], rtol=1e-12, atol=0.0):
                raise ValueError("--restart {}: {} is {} there, {} here".format(
                    args.restart, key, meta[key], run_meta[key]))
        step_offset = int(meta["step"])
        switches_order = bool(meta.get("first_order", False)) != bool(args.first_order)
        if switches_order:
            PETSc.Sys.Print("Restart switches from {} to {} face states: PTC restarts at --cfl0 {:.3e} "
                            "(the checkpoint's CFL belongs to the other scheme)".format(
                                "first-order" if meta.get("first_order") else "MUSCL",
                                "first-order" if args.first_order else "MUSCL", args.cfl0))
        # continue at the checkpoint's CFL (unless the scheme changes), and converge relative to
        # the original |R_0|
        if not switches_order:
            flow.ptc_settings["cfl0"] = float(meta["cfl"])
        flow.residual_reference = meta["residual_reference"]
        # the solve starts from the loaded state (DG_windtunnel_model's warm start)
        csdl_flow_model.previous_solution = flow.u_vec.x.petsc_vec.getArray().copy()
        PETSc.Sys.Print("Restart from {}: PTC step {}, CFL {:.3e}, |R| {:.6e}, |R_0| {}".format(
            args.restart, step_offset, meta["cfl"], meta["residual"], meta["residual_reference"]))
    # the PTC step budget left (set_up_sim copied the windtunnel's value into the flow model)
    csdl_flow_model.max_newton_iterations = flow.max_newton_iterations = max(args.max_iterations - step_offset, 0)
    monitor = PTCMonitor(csdl_flow_model, comm, history_path, checkpoint_path, run_meta,
                         args.force_every, args.checkpoint_every, step_offset=step_offset,
                         append=args.restart is not None and os.path.exists(history_path))
    flow.ptc_step_callback = monitor
    stamp("solve starts")
    monitor.start()

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------
    u, converged, forces = csdl_flow_model.solve_forward(attack)
    recorder.stop()
    stamp("solve ended")
    if PROFILER.enabled:
        PROFILER.report(title="Phase times of the solve (s, slowest rank)", group_map=default_group)
    steps = step_offset + getattr(flow.time_integrator, "last_steady_steps", 0)
    if args.checkpoint_every and monitor.last_checkpoint != steps and steps > step_offset:
        # the run ended between checkpoints (step budget, or PTC gave up): keep its last state
        write_checkpoint(checkpoint_path, flow.u_vec, dict(
            run_meta, step=steps,
            cfl=monitor.last_cfl if monitor.last_cfl is not None else float(flow.ptc_settings["cfl0"]),
            residual=float(flow.residual_vec_physical.norm()),
            residual_reference=flow.time_integrator.residual_reference, converged=bool(converged)), comm)
        PETSc.Sys.Print("[checkpoint] step {} -> {}".format(steps, checkpoint_path))
    if not converged:
        PETSc.Sys.Print("WARNING: the flow solve did not converge; the forces below are of the last state")

    post = csdl_flow_model.postprocessor
    groups = dict(COMPONENTS)
    groups["tail"] = COMPONENTS["HTP"] + COMPONENTS["VTP"]
    parts = post.component_forces(groups, u_dof_vec=u)
    # the components without "tail" partition the wall (or part of it)
    partition = {k: v for k, v in parts.items() if k in COMPONENTS}

    # ------------------------------------------------------------------
    # Report: forces in N (half model and full aircraft), coefficients of the aircraft
    # ------------------------------------------------------------------
    F = post.force_scale                   # solver force unit -> N
    rows = []
    for name in list(COMPONENTS) + ["tail", "sum", "wall"]:
        if name == "sum":
            r = {k: sum(p[k] for p in partition.values()) for k in partition[next(iter(partition))]}
        elif name == "wall":
            r = dict(forces)
            r["area"] = float("nan")
        else:
            r = parts[name]
        D_f = r.get("D_friction", 0.0)
        rows.append(dict(
            component=name,
            L_half_N=r["L"] * F, D_half_N=r["D"] * F,
            D_pressure_half_N=(r["D"] - D_f) * F, D_friction_half_N=D_f * F,
            L_N=2 * r["L"] * F, D_N=2 * r["D"] * F,
            c_l=r["c_l"], c_d=r["c_d"],
            c_d_pressure=r["c_d"] - r.get("c_d_friction", 0.0), c_d_friction=r.get("c_d_friction", 0.0),
            wetted_area_half_m2=r["area"] * LENGTH_UNIT ** 2))

    PETSc.Sys.Print("\nForces at M {:.3f}, alpha {:.2f} deg, p {:.0f} Pa, T {:.2f} K "
                    "(S_ref {:.3f} m^2, c_ref {:.4f} m; full aircraft = 2 x half model):".format(
                        MACH, ALPHA_DEG, P_STATIC, T_STATIC, S_ref_full * LENGTH_UNIT ** 2, C_ref * LENGTH_UNIT))
    header = "{:<6} {:>14} {:>14} {:>9} {:>9} {:>9} {:>9}".format(
        "", "L [N]", "D [N]", "c_l", "c_d", "c_d,p", "c_d,f")
    PETSc.Sys.Print(header)
    for r in rows:
        PETSc.Sys.Print("{:<6} {:>14.1f} {:>14.1f} {:>9.5f} {:>9.5f} {:>9.5f} {:>9.5f}".format(
            r["component"], r["L_N"], r["D_N"], r["c_l"], r["c_d"], r["c_d_pressure"], r["c_d_friction"]))
    mismatch = abs(rows[-2]["D_N"] - rows[-1]["D_N"]) / max(abs(rows[-1]["D_N"]), 1e-300)
    PETSc.Sys.Print("(sum: the components; wall: the whole wall; relative drag difference {:.2e})"
                    .format(mismatch))

    if comm.rank == 0:
        out = "aircraft_analysis_{}.csv".format(suffix)
        with open(out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Written {}".format(out))
