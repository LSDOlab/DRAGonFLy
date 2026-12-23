"""
Tables of wing_derivative_study.py runs: per method and point the flow and derivative wall times, the tangent /
adjoint solver iterations, setup and solve times, MUMPS memory and peak memory; per method the medians; and the
agreement of the derivatives between methods at the same point (relative to --reference).

    python wing_derivative_study_summary.py <run dir or directory of run dirs> [...] [--reference f_blr1e-4]
        [--csv table.csv]

--csv writes one row per (run, point, method) -- the design variables, objective, constraints, monitors, flow and
solver numbers -- for further analysis (e.g. pandas.read_csv). Runs are matched by their points: the same point
index must have the same design vector in every run (checked).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np


def load_runs(paths):
    runs = []
    for p in paths:
        p = os.path.normpath(p)
        dirs = [p] if os.path.exists(os.path.join(p, "meta.json")) else sorted(
            os.path.dirname(m) for m in glob.glob(os.path.join(p, "*", "meta.json")))
        for d in dirs:
            with open(os.path.join(d, "meta.json")) as f:
                meta = json.load(f)
            records = []
            if os.path.exists(os.path.join(d, "records.jsonl")):
                with open(os.path.join(d, "records.jsonl")) as f:
                    records = [json.loads(line) for line in f if line.strip()]
            arrays = {int(os.path.basename(f)[6:9]): dict(np.load(f))
                      for f in sorted(glob.glob(os.path.join(d, "point_*.npz")))}
            runs.append(dict(dir=d, meta=meta, records=records, arrays=arrays))
    return runs


def solver_numbers(rec):
    """Flat numbers of one derivative record: iterations, times, residuals, MUMPS memory."""
    out = {}
    t = rec.get("tangent") or []
    a = rec.get("adjoint") or []
    if t:
        its = [i for r in t for i in (r.get("block_iterations") or [])]
        out["iterations"] = sum(its) if its else sum(sum(r.get("iterations", [])) for r in t)
        inner = [i for r in t for i in (r.get("block_inner_iterations") or [0] * len(r.get("block_iterations") or []))]
        # the inner GMRES iterations of each block solve as (+n)
        out["iterations_per_solve"] = "/".join("{}(+{})".format(i, n) if n else str(i) for i, n in zip(its, inner))
        out["fallback_columns"] = sum(len(r.get("fallback_columns") or []) for r in t)
        out["rhs_time"] = sum(r.get("rhs_time", 0.0) for r in t)
        out["setup_time"] = sum(r.get("setup_time", 0.0) for r in t)
        out["solve_time"] = sum(r.get("solve_time", 0.0) for r in t)
        rel = [v for r in t for v in (r.get("relative_true_residuals") or [])]
        out["max_rel_true_residual"] = max(rel) if rel else float("nan")
        out["warm_start"] = any(r.get("warm_start") for r in t)
        mumps = [r["mumps"] for r in t if r.get("mumps")]
    else:
        out["iterations"] = sum(r["iterations"] for r in a)
        out["iterations_per_solve"] = "/".join(str(r["iterations"]) for r in a)
        out["setup_time"] = sum(r["setup_time"] for r in a)
        out["solve_time"] = sum(r["solve_time"] for r in a)
        out["max_residual_norm"] = max((r["residual_norm"] for r in a), default=float("nan"))
        out["warm_start"] = any(r.get("warm_start") for r in a)
        out["n_solves"] = len(a)
        mumps = [r["mumps"] for r in a if r.get("mumps")]
    if mumps:
        out["mumps_mb_total"] = max(m["mb_total"] for m in mumps)
        out["mumps_mb_max_process"] = max(m["mb_max_process"] for m in mumps)
        out["blr_fraction"] = mumps[-1]["entries_blr"] / max(mumps[-1]["entries_full_rank"], 1.0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+")
    p.add_argument("--reference", default=None, help="method the derivatives are compared to (default: the first)")
    p.add_argument("--csv", default=None)
    args = p.parse_args()
    runs = load_runs(args.paths)
    if not runs:
        raise SystemExit("no runs (meta.json) under {}".format(args.paths))

    # the same points everywhere?
    points = {}
    for run in runs:
        for k, x in enumerate(np.asarray(run["meta"]["points"], dtype=float)):
            if k in points and not np.allclose(points[k], x, rtol=1e-12, atol=0.0):
                print("WARNING: point {} differs between runs ({}): derivatives not compared".format(k, run["dir"]))
                points[k] = None
            elif k not in points:
                points[k] = x

    # --- per point and method ---
    rows = []
    flows = {}
    for run in runs:
        meta = run["meta"]
        for rec in run["records"]:
            if rec["type"] == "flow":
                flows[(run["dir"], rec["point"])] = rec
        for rec in run["records"]:
            if rec["type"] != "derivatives":
                continue
            flow = flows.get((run["dir"], rec["point"]), {})
            row = dict(run=os.path.basename(run["dir"]), ranks=meta["ranks"], cells=meta["mesh"].get("n_cells"),
                       point=rec["point"], method=rec["method"], ok=rec["ok"], error=rec.get("error") or "",
                       first_call=rec.get("first_call"), deriv_time=rec["walltime"],
                       deriv_peak_gib=rec["peak_rss_gib_sum"], deriv_peak_rank_gib=rec["peak_rss_gib_max_rank"],
                       flow_time=flow.get("walltime"), ptc_steps=flow.get("ptc_steps"),
                       flow_residual=flow.get("residual_norm"), flow_peak_gib=flow.get("peak_rss_gib_sum"))
            row.update(solver_numbers(rec))
            for name, v in (flow.get("monitors") or {}).items():
                if not isinstance(v, list):
                    row["m_" + name] = v
            for i, v in enumerate(flow.get("f") or []):
                row["f{}".format(i)] = v
            for i, v in enumerate(flow.get("c") or []):
                row["c{}".format(i)] = v
            for name, v in (flow.get("x") or {}).items():
                for i, vi in enumerate(v):
                    row["x_{}_{}".format(name, i) if len(v) > 1 else "x_" + name] = vi
            rows.append(row)

    cols = ["point", "method", "ok", "flow_time", "ptc_steps", "deriv_time", "rhs_time", "setup_time", "solve_time",
            "iterations", "iterations_per_solve", "mumps_mb_total", "deriv_peak_gib"]
    fmt = {"flow_time": "{:.1f}", "deriv_time": "{:.1f}", "rhs_time": "{:.1f}", "setup_time": "{:.1f}",
           "solve_time": "{:.1f}", "mumps_mb_total": "{:.0f}", "deriv_peak_gib": "{:.2f}"}

    def cell(row, c):
        v = row.get(c)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "-"
        return fmt.get(c, "{}").format(v)
    table = [cols] + [[cell(r, c) for c in cols] for r in sorted(rows, key=lambda r: (r["method"], r["point"]))]
    widths = [max(len(t[i]) for t in table) for i in range(len(cols))]
    for t in table:
        print("  ".join(s.rjust(w) for s, w in zip(t, widths)))
    for r in rows:
        if not r["ok"]:
            print("point {} {}: {}".format(r["point"], r["method"], r["error"].splitlines()[-1] if r["error"] else ""))
    failed = [rec for run in runs for rec in run["records"] if rec["type"] == "flow" and not rec["ok"]]
    for rec in failed:
        print("point {}: flow failed (converged {}, mesh valid {}) {}".format(
            rec["point"], rec["converged"], rec["mesh_valid"], rec.get("error") or ""))
    for run in runs:
        for rec in run["records"]:
            if rec["type"] == "skipped":
                print("{}: stopped at point {} ({}): {}, {:.1f} h after the start".format(
                    os.path.basename(run["dir"]), rec["point"], rec["what"], rec["reason"], rec["elapsed"] / 3600))

    # --- medians per method (excluding the first derivative call of a run: JAX compilation) ---
    print("\nmedians per method (successful evaluations, first call of a run excluded):")
    for m in sorted({r["method"] for r in rows}):
        sel = [r for r in rows if r["method"] == m and r["ok"] and not r["first_call"]] or \
              [r for r in rows if r["method"] == m and r["ok"]]
        if not sel:
            print("  {}: no successful evaluation".format(m))
            continue
        med = {c: float(np.median([r[c] for r in sel if r.get(c) is not None])) if any(
            r.get(c) is not None for r in sel) else float("nan")
            for c in ("deriv_time", "rhs_time", "setup_time", "solve_time", "iterations", "deriv_peak_gib")}
        print("  {:14s} n={:2d}  derivatives {:7.1f} s (rhs {:6.1f}, pc setup {:6.1f}, Krylov {:6.1f}), "
              "iterations {:5.0f}, peak {:6.2f} GiB".format(m, len(sel), *(med[c] for c in (
                  "deriv_time", "rhs_time", "setup_time", "solve_time", "iterations", "deriv_peak_gib"))))

    # --- derivative agreement ---
    derivs = {}                  # (point, method) -> (df, dc)
    for run in runs:
        for k, arr in run["arrays"].items():
            for key in arr:
                if key.startswith("df_"):
                    m = key[3:]
                    derivs[(k, m)] = (arr[key], arr.get("dc_" + m))
    methods = sorted({m for _, m in derivs})
    ref = args.reference or (methods[0] if methods else None)
    if ref and len(methods) > 1:
        print("\nderivatives vs {}: max |d - d_ref| / max |d_ref| of the objective gradient, and the worst "
              "constraint row".format(ref))
        for k in sorted({k for k, _ in derivs}):
            if (k, ref) not in derivs or points.get(k) is None:
                continue
            df0, dc0 = derivs[(k, ref)]
            parts = []
            for m in methods:
                if m == ref or (k, m) not in derivs:
                    continue
                df, dc = derivs[(k, m)]
                e_f = np.abs(df - df0).max() / max(np.abs(df0).max(), 1e-300)
                e_c = max(np.abs(dc[i] - dc0[i]).max() / max(np.abs(dc0[i]).max(), 1e-300) for i in range(len(dc0)))
                parts.append("{} f {:.1e} c {:.1e}".format(m, e_f, e_c))
            if parts:
                print("  point {:3d}: {}".format(k, ", ".join(parts)))

    if args.csv:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("\nWrote {} ({} rows)".format(args.csv, len(rows)))


if __name__ == "__main__":
    main()
