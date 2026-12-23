"""
Tangent (forward-mode) and adjoint (reverse-mode) derivative evaluations of the wing_opt_rans.py fuel-burn problem at
several points of its design space, logged for analysis elsewhere (wing_derivative_study_summary.py).

The problem -- Simple Transonic Wing, SA-neg RANS, the fuel burn objective and five constraints -- is built by
wing_opt_rans.build_problem, so it is the same graph, with the same solver settings, as the optimization, except
that the section variables sit at --span-sections spanwise FFD stations, by default 3 here (root, mid-span, tip:
4 planform + 3 x (4 thickness + 3 camber + 1 twist) shape variables + alpha = 29 design variables) instead of the
optimization's 5 (45 design variables). The design points are drawn from its bounds:

  point 0       the initial design (unless --no-baseline);
  points 1..    --sampling lhs (Latin hypercube, default) or random, in the box between the initial design and each
                bound, shrunk by --radius (1: the whole bound box; variables without finite bounds, or with equal
                bounds, stay at the initial value), with --seed. Every run with the same seed, radius, n-points and
                mesh evaluates the same points, so separate runs (Slurm array tasks, one per method) are comparable;
                --points-file reuses the exact points of an earlier run (its points.npz).

At every point the flow is solved once (compute_optimization_functions, warm-started from the last converged
point's state, its initial CFL capped by --ptc-warm-cfl-max, and solved once more per --fom-restart if it fails) and the derivatives (compute_optimization_derivatives) are evaluated once per --methods entry, all at that
flow state. Methods (all of one run share the derivative mode, which the graph depends on):

  f_blr<eps>   forward mode: block GMRES (HPDDM) on the tangent right-hand sides (one per design variable),
               MUMPS block-low-rank LU of the full Jacobian with accuracy eps (e.g. f_blr1e-4)
  f_asm-blr<eps>  ASM on the full Jacobian, one subdomain per rank (--asm-overlap), BLR subdomain factors
  f_hpddm-blr<eps>  PCHPDDM: ASM-like subdomains (harmonic overlap --hpddm-overlap) with BLR factors plus an
               algebraic coarse space (--hpddm-nsv vectors per subdomain); needs PETSc + SLEPc with PCHPDDM
               (install_hpddm_env.sh). f_asm-lu, f_hpddm-lu: exact subdomain factors
  f_lu         forward mode, exact MUMPS LU preconditioner
  f_compact    forward mode, ASM/ILU(2) of the compact (first-order) Jacobian A_UU
  f_dgmres     forward mode with the reverse mode's default adjoint solver: DGMRES(200) on ASM/ILU(2) of A_UU, one
               right-hand side at a time on one KSP (its deflation space carries over from column to column)
  f_columns-<pc>  as f_<pc>, one right-hand side at a time instead of block GMRES
  a_dgmres     reverse mode: DGMRES(200) on ASM/ILU(2) of A_UU (the optimization's default adjoint), one adjoint
               per objective / constraint row (6)
  a_blr<eps>, a_lu   reverse mode with the MUMPS (BLR) LU preconditioner of the full Jacobian
  a_asm-blr<eps>, a_hpddm-blr<eps>, ...   reverse mode with the subdomain preconditioners

Between methods the cached operators, preconditioners and sensitivities are released, so each one starts from the
same state; linear solves start from zero unless --warm-start (then the previous point's sensitivities / adjoints of
the same method, as in an optimization).

Output, in --out-dir/<run name>/ (rank 0), written as the run goes (a run that is stopped keeps what it finished;
--run-dir of an existing run continues it and skips what it has):

  meta.json       arguments, methods, ranks, host, Slurm ids, git commit, PETSc version, mesh size, the design
                  variables (names, index ranges, bounds, scalers, initial values), the constraints and objective
                  (names, bounds, scalers), the baseline moments, the points
  points.npz      x (n_points, n_dv) of all points, unscaled
  records.jsonl   one JSON line per flow solve (type "flow": point, wall time, PTC steps, residual, converged, mesh
                  validity, objective / constraint values, monitors -- forces, moments, masses, planform, ...,
                  memory) and per derivative evaluation (type "derivatives": point, method, wall time, success or
                  error, the solver record of every tangent / adjoint solve of the evaluation (iterations, setup and
                  solve times, right-hand-side time, true residuals, MUMPS factor size and memory), memory, and
                  phase_times: the evaluation's wall time split into linear_solve (pc_setup a part of it),
                  idwarp_jvp / idwarp_vjp (mesh-warp derivatives), wall_jacobian, rhs_dRdx, rhs_dRdalpha and other;
                  see phase_totals)
  point_NNN.npz   x, f, c, the monitors and, per method, df_<method> (1, n_dv) and dc_<method> (n_c, n_dv)

--time-budget-hours H: the run stops before a point (flow + all methods) or a method that would not finish within H
hours of the start, estimated from the slowest flow solve and derivative evaluation (per method) so far, times
--time-margin; the skipped work is recorded (type "skipped"), and the run dir can be continued later (--run-dir).
The first point always runs (nothing to estimate from).

Peak memory is per phase: the resident-size high-water mark of every rank is reset (/proc/self/clear_refs) before
each flow solve and derivative evaluation, then summed over the ranks (peak_rss_gib_sum) and maximised
(peak_rss_gib_max_rank).

    OMP_NUM_THREADS=1 mpirun -n 32 python wing_derivative_study.py --methods f_blr1e-4 f_lu --n-points 8
    OMP_NUM_THREADS=1 mpirun -n 32 python wing_derivative_study.py --methods a_dgmres a_blr1e-4 --n-points 8
    python wing_derivative_study_summary.py wing_derivative_study/      # afterwards, here

wing_derivative_study_L2.sbatch: forward and reverse mode at the same points on the L2 grid, in one job. L2 needs
--limiter vanalbada --ptc-max-growth 1.5 --ptc-reject-factor 2.

wing_derivative_study.sbatch runs one method per Slurm array task. All wing_opt_rans.py problem and solver arguments
(--mesh, --limiter, --ptc-max-growth, --warp-err-tol, --block-restart, --block-recycle, --block-inner-iterations,
--tangent-ksp-option, --warp-derivative, ...)
apply; --derivative-mode, --tangent-pc, --adjoint-pc and --blr-eps are set by --methods.
"""
import argparse
import copy
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

T_START = time.time()       # the time budget (--time-budget-hours) counts from here: imports and setup included
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wing_opt_rans as wor  # noqa: E402
from dragonfly_sim.utils.solver_utils import hpddm_available  # noqa: E402
from dragonfly_sim.utils.memory_log import memory_log, reset_peak_rss  # noqa: E402

METHOD_RE = re.compile(r"^(?P<mode>[fa])_(?P<columns>columns-)?(?P<asm>asm-|hpddm-)?(?P<pc>blr(?P<eps>[0-9.eE+-]+)|lu|compact|dgmres)$")


def parse_method(name):
    """{name, derivative_mode, pc, blr_eps, columns} of a --methods entry."""
    m = METHOD_RE.match(name)
    if m is None:
        raise SystemExit("unknown method {!r}: f_blr<eps>, f_lu, f_asm-blr<eps>, f_asm-lu, f_compact, "
                         "f_hpddm-blr<eps>, f_hpddm-lu, f_columns-<pc>, f_dgmres, a_dgmres, a_blr<eps>, a_lu, a_asm-blr<eps>, a_asm-lu, "
                         "a_hpddm-blr<eps>, a_hpddm-lu".format(name))
    mode = "forward" if m["mode"] == "f" else "reverse"
    pc = (m["asm"] or "") + ("blr" if m["eps"] else m["pc"])
    if pc == "hpddm-lu":
        pc = "hpddm"
    if (pc in ("asm-compact", "asm-dgmres", "hpddm-compact", "hpddm-dgmres")
            or (mode == "reverse" and (pc == "compact" or m["columns"]))):
        raise SystemExit("method {!r}: {} is not a {} method".format(name, (m["columns"] or "") + pc, mode))
    return dict(name=name, derivative_mode=mode, pc=pc, blr_eps=float(m["eps"]) if m["eps"] else None,
                columns=bool(m["columns"]))


def method_args(args, method):
    """A copy of args that configures method (wing_opt_rans.configure_derivatives)."""
    a = copy.copy(args)
    a.derivative_mode = method["derivative_mode"]
    if method["derivative_mode"] == "forward":
        a.tangent_pc = method["pc"]
        a.columns = method["columns"]
    else:
        a.adjoint_pc = method["pc"]
    if method["blr_eps"] is not None:
        a.blr_eps = method["blr_eps"]
    a.no_warm_start = not args.warm_start
    return a


def phase_totals(entries, walltime):
    """{phase: seconds} of one derivative evaluation from data_store.derivative_times entries (eval_idx, phase,
    seconds), summed per phase, plus 'other': the evaluation's wall time minus linear_solve, idwarp_jvp,
    idwarp_vjp, wall_jacobian, rhs_dRdx and rhs_dRdalpha (the operator assembly, csdl, the postprocessor and
    FFD derivatives, ...). pc_setup is a part of linear_solve."""
    totals = {}
    for _, phase, seconds in entries:
        totals[phase] = totals.get(phase, 0.0) + seconds
    parts = ("linear_solve", "idwarp_jvp", "idwarp_vjp", "wall_jacobian", "rhs_dRdx", "rhs_dRdalpha")
    out = {p: totals.get(p, 0.0) for p in parts}
    out["pc_setup"] = totals.get("pc_setup", 0.0)
    out["other"] = walltime - sum(out[p] for p in parts)
    out.update({p: t for p, t in totals.items() if p not in out})     # apply_inverse_jacobian, residual_jacvec
    return out


def design_points(sim, args, comm):
    """(n_points, n_dv) unscaled design vectors (see the module docstring), the same on every rank."""
    (_, lower, upper, x0, _), _, _ = sim.get_optimization_metadata()
    x0, lower, upper = (np.asarray(v, dtype=np.float64).ravel() for v in (x0, lower, upper))
    if args.points_file:
        x = np.load(args.points_file)["x"] if comm.rank == 0 else None
        x = comm.bcast(x, root=0)
        if x.ndim != 2 or x.shape[1] != x0.size:
            raise SystemExit("{}: x has shape {}, the problem has {} design variables".format(
                args.points_file, x.shape, x0.size))
        return x
    lo = np.where(np.isfinite(lower), x0 - args.radius * (x0 - lower), x0)
    hi = np.where(np.isfinite(upper), x0 + args.radius * (upper - x0), x0)
    n_random = args.n_points - (0 if args.no_baseline else 1)
    if args.sampling == "lhs":
        from scipy.stats import qmc
        u = qmc.LatinHypercube(d=x0.size, seed=args.seed).random(n_random) if n_random > 0 else np.zeros((0, x0.size))
    else:
        u = np.random.default_rng(args.seed).random((n_random, x0.size))
    x = lo + u * (hi - lo)
    if not args.no_baseline:
        x = np.vstack([x0, x])
    return np.clip(x, lower, upper)


def variable_table(meta, scaler, lower, upper, value=None):
    """[{name, l_ind, u_ind, lower, upper, scaler, value}] of the csdl variables of a simulator metadata map."""
    out = []
    for var, m in meta.items():
        s = slice(m["l_ind"], m["u_ind"])
        entry = dict(name=var.name, l_ind=int(m["l_ind"]), u_ind=int(m["u_ind"]), scaler=scaler[s].tolist())
        if lower is not None:
            entry.update(lower=lower[s].tolist(), upper=upper[s].tolist())
        if value is not None:
            entry["value"] = value[s].tolist()
        out.append(entry)
    return out


def git_commit():
    try:
        return subprocess.run(["git", "-C", HERE, "describe", "--always", "--dirty"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def to_json(obj):
    """obj with numpy values as plain Python ones (JSON); non-finite floats stay (json writes NaN / Infinity)."""
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_json(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


class Study:
    """The run directory: meta.json, points.npz, records.jsonl and point_NNN.npz (written on rank 0)."""

    def __init__(self, run_dir, comm):
        self.run_dir, self.comm = run_dir, comm
        self.done = set()           # (point, method) with derivatives, and (point, "flow") failed flows
        path = os.path.join(run_dir, "records.jsonl")
        if comm.rank == 0 and os.path.exists(path):
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    if r["type"] == "derivatives" and r.get("ok"):
                        self.done.add((r["point"], r["method"]))
                    elif r["type"] == "flow" and not r.get("ok"):
                        self.done.add((r["point"], "flow"))
        self.done = comm.bcast(self.done, root=0)

    def record(self, rec):
        if self.comm.rank == 0:
            with open(os.path.join(self.run_dir, "records.jsonl"), "a") as f:
                f.write(json.dumps(to_json(rec)) + "\n")

    def save_point(self, k, arrays):
        if self.comm.rank == 0:
            path = os.path.join(self.run_dir, "point_{:03d}.npz".format(k))
            old = dict(np.load(path)) if os.path.exists(path) else {}
            old.update(arrays)
            np.savez(path, **old)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    wor.add_problem_arguments(parser)
    parser.add_argument("--methods", nargs="+", default=["f_blr1e-4"],
                        help="derivative methods, all forward (f_...) or all reverse (a_...); default f_blr1e-4")
    parser.add_argument("--n-points", type=int, default=8, help="design points, including the initial one")
    parser.add_argument("--sampling", choices=["lhs", "random"], default="lhs")
    parser.add_argument("--radius", type=float, default=0.3,
                        help="fraction of the way from the initial design to each bound (default 0.3; 1 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-baseline", action="store_true", help="no initial design as point 0")
    parser.add_argument("--points-file", default=None, help="points.npz of another run: evaluate its points")
    parser.add_argument("--points", default=None,
                        help="evaluate only these point indices, e.g. 0-3 or 0,2,5 (the rest are still generated)")
    parser.add_argument("--warm-start", action="store_true",
                        help="warm-start each point's linear solves from the previous point's solutions")
    parser.add_argument("--write-solutions", action="store_true", help="write the flow solution files (.bp)")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="stop at a failed derivative evaluation instead of recording it and going on")
    parser.add_argument("--out-dir", default=os.path.join(HERE, "wing_derivative_study"))
    parser.add_argument("--run-dir", default=None,
                        help="the run directory (default: a new one in --out-dir); an existing one is continued")
    parser.add_argument("--time-budget-hours", type=float, default=None,
                        help="stop before work that would not finish within this many hours of the start (estimated "
                             "from the slowest flow / derivative evaluation so far); default: no limit")
    parser.add_argument("--time-margin", type=float, default=1.2,
                        help="safety factor on the estimated time of the next point / method (default 1.2)")
    # fewer spanwise stations than the optimization: 29 instead of 45 design variables
    parser.set_defaults(span_sections=3)
    args = parser.parse_args()
    wor.check_block_arguments(args)
    comm = MPI.COMM_WORLD

    methods = [parse_method(m) for m in args.methods]
    modes = {m["derivative_mode"] for m in methods}
    if len(modes) != 1:
        raise SystemExit("--methods mixes forward and reverse methods: the graph depends on the mode, run them "
                         "separately (same --seed / --points-file gives the same points)")
    args.derivative_mode = modes.pop()
    if (args.derivative_mode == "forward" and not hpddm_available()
            and any(not m["columns"] for m in methods)):
        raise SystemExit("this PETSc has no HPDDM, so the block tangent solves would run one column at a time: "
                         "activate an environment built by install_hpddm_env.sh, or use f_columns-<pc> methods")
    if any(m["pc"].startswith("hpddm") for m in methods):
        pc = PETSc.PC().create(PETSc.COMM_SELF)
        try:
            pc.setType("hpddm")
        except PETSc.Error:
            raise SystemExit("this PETSc has no PCHPDDM (libhpddm_petsc): use an environment built by the current "
                             "install_hpddm_env.sh (dragonfly-hpddm-slepc)")
        finally:
            pc.destroy()
    if args.warp_derivative == "fd":
        wor.use_fd_warp_derivative()

    run_dir = args.run_dir
    if run_dir is None:
        run_dir = os.path.join(args.out_dir, "{}_{}_np{}".format(time.strftime("%Y%m%d-%H%M%S"),
                                                                 "+".join(args.methods), comm.size))
    run_dir = os.path.abspath(comm.bcast(run_dir, root=0))
    if comm.rank == 0:
        os.makedirs(run_dir, exist_ok=True)
    comm.Barrier()
    tag = os.path.basename(run_dir)
    PETSc.Sys.Print("wing_derivative_study: {}; {}".format(run_dir, " ".join(
        "{}={}".format(k, v) for k, v in sorted(vars(args).items()))))

    # the flow model writes its files into the working directory
    os.chdir(run_dir)
    problem = wor.build_problem(method_args(args, methods[0]), comm, tag)
    sim, flow_model = problem.sim, problem.flow_model
    if not args.write_solutions:
        flow_model.sim_model.export_solutions = False

    # PTC steps and residual of every flow solve that runs a solver
    flow_log = {}
    solve_system = flow_model.sim_model.solve_system

    def logged_solve_system(*a, **kw):
        r = solve_system(*a, **kw)
        ti = getattr(flow_model.sim_model, "time_integrator", None)
        steps = getattr(ti, "last_steady_steps", None)
        if steps is not None and flow_log.get("steps") is not None:     # a restarted solve: both solves' steps
            steps += flow_log["steps"]
        flow_log.update(steps=steps, residual_norm=float(r.norm()))
        return r
    flow_model.sim_model.solve_system = logged_solve_system

    points = design_points(sim, args, comm)
    selected = range(len(points))
    if args.points:
        selected = []
        for part in args.points.split(","):
            a, _, b = part.partition("-")
            selected += list(range(int(a), int(b or a) + 1))
    study = Study(run_dir, comm)
    (dscaler, dlower, dupper, x0, _), (cscaler, clower, cupper, _), (oscaler, _) = sim.get_optimization_metadata()
    dv_table = variable_table(sim.dv_meta, dscaler, dlower, dupper, x0)

    if comm.rank == 0:
        meta = dict(
            tag=tag, run_dir=run_dir, args=vars(args), methods=methods, ranks=comm.size, host=platform.node(),
            slurm={k: v for k, v in os.environ.items() if k.startswith("SLURM_") and k in (
                "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST",
                "SLURM_NTASKS", "SLURM_MEM_PER_NODE", "SLURM_CPUS_PER_TASK")},
            git=git_commit(), petsc=".".join(map(str, PETSc.Sys.getVersion())), hpddm=hpddm_available(),
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
            mesh=dict(problem.mesh_info, path=os.path.abspath(args.mesh)),
            n_unknowns=int(flow_model.sim_model.u_vec.x.petsc_vec.getSize()),
            design_variables=dv_table,
            constraints=variable_table(sim.c_meta, cscaler, clower, cupper),
            objective=variable_table(sim.o_meta, oscaler, None, None),
            constraint_limits=[dict(name=n, limit=lim, side=side) for n, _, lim, side in problem.constraints],
            monitors=list(problem.monitors), baseline=problem.baseline,
            linear_solver_atol=flow_model.linear_solver_atol,
            linear_residual_accept_limit=flow_model.linear_residual_accept_limit,
            points=points, selected=list(selected))
        with open(os.path.join(run_dir, "meta.json"), "w") as f:
            json.dump(to_json(meta), f, indent=1)
        np.savez(os.path.join(run_dir, "points.npz"), x=points)
        PETSc.Sys.Print("{} design variables, {} points, evaluating {}".format(points.shape[1], len(points),
                                                                              list(selected)))

    # --time-budget-hours: the slowest flow solve and derivative evaluation (per method) so far, this run's and an
    # earlier run's of this run dir
    slowest = {}
    if comm.rank == 0 and os.path.exists(os.path.join(run_dir, "records.jsonl")):
        with open(os.path.join(run_dir, "records.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                key = "flow" if r["type"] == "flow" else r.get("method")
                if r["type"] in ("flow", "derivatives") and r.get("walltime") is not None:
                    slowest[key] = max(slowest.get(key, 0.0), r["walltime"])
    slowest = comm.bcast(slowest, root=0)

    def fits(names, k, what):
        """Whether names (flow / methods) fit in the time budget, by rank 0's clock and estimates (collective);
        records the skip when not."""
        if args.time_budget_hours is None:
            return True
        ok = None
        if comm.rank == 0:
            left = args.time_budget_hours * 3600.0 - (time.time() - T_START)
            known = [slowest[n] for n in names if n in slowest]
            need = args.time_margin * sum(known)
            ok = not known or need <= left
            if not ok:
                print("[study] time budget: {} of point {} needs ~{:.0f} s, {:.0f} s left: stopping".format(
                    what, k, need, left), flush=True)
        ok = comm.bcast(ok, root=0)
        if not ok:
            study.record(dict(type="skipped", point=k, what=what, reason="time budget",
                              elapsed=time.time() - T_START))
        return ok

    store = flow_model.data_store
    first_derivatives = True
    warm_states = {}           # --warm-start: method -> (tangent solutions, adjoints) of its last point
    for k in selected:
        todo = [m for m in methods if (k, m["name"]) not in study.done]
        if not todo or (k, "flow") in study.done:
            PETSc.Sys.Print("=== point {}: done in an earlier run".format(k))
            continue
        if not fits(["flow"] + [m["name"] for m in todo], k, "point"):
            break
        x = points[k]
        PETSc.Sys.Print("=== point {} of {}".format(k, len(points)))
        # --- the flow ---
        sim.update_design_variables(x)
        flow_log.clear()
        n_fom = len(store.FOM_walltime)
        n_restarts = flow_model.fom_restarts
        reset_peak_rss()              # so the next wor.memory_gib reports the peak since
        t0 = time.perf_counter()
        error = None
        try:
            functions = sim.compute_optimization_functions()
        except Exception as exc:          # a failed flow solve (e.g. a blown-up state) costs only this point
            error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            functions = None
        walltime = time.perf_counter() - t0
        memory_log.mark("point {}: functions evaluated".format(k))
        slowest["flow"] = max(slowest.get("flow", 0.0), walltime)
        rss, peak_sum, peak_max = wor.memory_gib(comm)
        converged = bool(getattr(flow_model.sim_model, "last_solve_converged", False))
        valid = bool(flow_model.mesh.is_valid)
        ok = error is None and converged and valid
        flow = dict(type="flow", point=k, ok=ok, error=error, walltime=walltime, converged=converged,
                    mesh_valid=valid, ptc_steps=flow_log.get("steps"), residual_norm=flow_log.get("residual_norm"),
                    fom_restarted=flow_model.fom_restarts > n_restarts, rss_gib=rss, peak_rss_gib_sum=peak_sum, peak_rss_gib_max_rank=peak_max,
                    x={v["name"]: x[v["l_ind"]:v["u_ind"]] for v in dv_table})
        if comm.rank == 0 and len(store.FOM_walltime) > n_fom:     # (the data store is kept on rank 0)
            flow.update(fom_walltime=store.FOM_walltime[-1][1],
                        fom_relative_residual=store.fom_relative_residuals[-1][1])
        arrays = dict(x=x)
        if functions is not None:
            flow.update(f=np.ravel(functions["f"]), c=np.ravel(functions["c"]))
            monitors = {n: np.ravel(np.asarray(sim[v], dtype=np.float64)) for n, v in problem.monitors.items()}
            flow["monitors"] = {n: (v[0] if v.size == 1 else v) for n, v in monitors.items()}
            arrays.update(f=np.ravel(functions["f"]), c=np.ravel(functions["c"]),
                          **{"monitor_" + n: v for n, v in monitors.items()})
        study.record(flow)
        study.save_point(k, arrays)
        PETSc.Sys.Print("[study] point {} flow: ok {}, {:.1f} s, PTC steps {}{}, peak {:.2f} GiB{}".format(
            k, ok, walltime, flow["ptc_steps"], " (restarted)" if flow["fom_restarted"] else "", peak_sum,
            "" if error is None else ", error " + error))
        if not ok:
            continue

        # --- the derivatives, once per method ---
        out_of_time = False
        for method in todo:
            if not fits([method["name"]], k, method["name"]):
                out_of_time = True
                break
            wor.configure_derivatives(flow_model, method_args(args, method))
            flow_model.adjoint_warm_start = args.warm_start
            # what the previous method kept: operators, preconditioners, stored sensitivities, warm starts
            flow_model._release_adjoint_cache()
            flow_model._forward_warm, flow_model._adjoint_warm = warm_states.get(method["name"], (None, {}))
            n_fwd = len(store.forward_sensitivity_stats)
            n_adj = len(store.adjoint_solve_stats)
            n_req = len(store.adjoint_solves)
            n_times = len(store.derivative_times)
            reset_peak_rss()
            t0 = time.perf_counter()
            error, derivatives = None, None
            try:
                derivatives = sim.compute_optimization_derivatives()
            except Exception as exc:
                if args.stop_on_error:
                    raise
                error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                flow_model._release_adjoint_cache()
            walltime = time.perf_counter() - t0
            memory_log.mark("point {}: derivatives evaluated ({})".format(k, method["name"]))
            slowest[method["name"]] = max(slowest.get(method["name"], 0.0), walltime)
            rss, peak_sum, peak_max = wor.memory_gib(comm)
            if args.warm_start:
                warm_states[method["name"]] = (flow_model._forward_warm, dict(flow_model._adjoint_warm))
            rec = dict(type="derivatives", point=k, method=method["name"], ok=error is None, error=error,
                       walltime=walltime, first_call=first_derivatives, rss_gib=rss, peak_rss_gib_sum=peak_sum,
                       peak_rss_gib_max_rank=peak_max)
            if comm.rank == 0:
                rec.update(tangent=store.forward_sensitivity_stats[n_fwd:],
                           adjoint=store.adjoint_solve_stats[n_adj:],
                           requests=[dict(kind=kind, walltime=w) for _, kind, w in store.adjoint_solves[n_req:]],
                           phase_times=phase_totals(store.derivative_times[n_times:], walltime))
            first_derivatives = False
            if derivatives is not None:
                study.save_point(k, {"df_" + method["name"]: np.asarray(derivatives["df"], dtype=np.float64),
                                     "dc_" + method["name"]: np.asarray(derivatives["dc"], dtype=np.float64)})
            study.record(rec)
            PETSc.Sys.Print("[study] point {} {}: ok {}, {:.1f} s, peak {:.2f} GiB{}".format(
                k, method["name"], error is None, walltime, peak_sum, "" if error is None else ", error " + error))
            if comm.rank == 0:
                print("[study] point {} {} times: {}".format(k, method["name"], ", ".join(
                    "{} {:.1f} s".format(n, t) for n, t in rec["phase_times"].items())), flush=True)
        if out_of_time:
            break

    if comm.rank == 0:
        with open(os.path.join(run_dir, "meta.json")) as f:
            meta = json.load(f)
        meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(run_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        store.write_store_to_numpy_file(save_folder=run_dir, save_filename="data_store.npy")
        print("Wrote {}".format(run_dir))
    # stay in run_dir: the flow model's ADIOS2 writers resolve their relative paths at interpreter exit


if __name__ == "__main__":
    main()
