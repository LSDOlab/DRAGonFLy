"""
Where does a TR-RB run's model error come from? Re-evaluates the trial points of a wing_opt_rans_pod.py run with the
model of the iteration that produced them, in variants that switch one ingredient at a time, and compares each with
the full-order model there.

wing_opt_rans_pod.py builds the problem exactly as in the run (its options follow '--'), but its
TrustRegionReducedBasis.solve is replaced by the diagnostic, which repeats the run's sequence of full-order solves
(the start, then each trial point; a trial accepted in the run becomes the center): the ROM holds the same snapshots
at each iteration, its state and MDEIM bases are rebuilt and frozen at the center as in _sqp_subproblem, and the
first-order correction is the run's. At the trial point of iteration k it evaluates, before the full-order solve:

    A  the model as the run saw it: ROM on the reduced mesh warp, MDEIM Newton Jacobian
    B  ROM on the full IDW warp, MDEIM                       (A - B: the reduced warp's share)
    C  ROM on the full IDW warp, exact Jacobian              (B - C: MDEIM's; it changes only the Newton path,
                                                              so it shows as a different or failed convergence)

and then the full-order model (full warp, as the run's trial solve; it enriches the ROM as in the run). For each
variant it reports, against the full-order values, the objective and every constraint (scaled, as the optimizer
sees them) of the raw ROM and of the first-order corrected model, the L1 merit, and the state errors in the ROM's
inner product, relative to the distance of the full-order state from the basis offset:

    best   the best approximation of the full-order state in the frozen basis (what any coefficients could reach:
           the basis' share of the error)
    rom    the ROM state (best -> rom: LSPG's choice of coefficients)

Large merit errors with a small 'best' point at the outputs or the warp; a large 'best' at the basis (too few or
the wrong snapshots); C far from the full-order values with a small 'best' at LSPG.

Usage, with the run's options and ranks (the problem must be the run's: same mesh, flight condition, bounds; the
diagnostic checks that the run's start design is the problem's):

    OMP_NUM_THREADS=1 mpirun -n 8 python trrb_model_diagnostic.py --designs designs.json [--iterations 1 2 3]
        [--out-dir trrb_diagnostic] -- [wing_opt_rans_pod.py options of the run, e.g. --rb-size 20]

designs.json is the run log's per-design records, as written by trrb_wing_log_analysis.py (a JSON with "designs":
[{"tr_iter", "status", "shape", "alpha_deg"}, ...]: tr_iter 0 the start, k the trial point of iteration k, status
"accepted" or "rejected"). The diagnostic runs in --out-dir (its solution files and DataStore go there) and writes
diagnostic.json there. Cost: the run's full-order solves with their adjoints up to the last iteration asked for,
plus three ROM solves per trial point.
"""
import argparse
import contextlib
import json
import os
import runpy
import sys

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir)]

from dragonfly_sim.utils.trust_region_reduced_basis import TrustRegionReducedBasis  # noqa: E402

CONSTRAINT_NAMES = ("lift", "wing_loading", "fuel_volume", "root_bending", "pitch_mac")
VARIANTS = (("A", "reduced warp, MDEIM", False, False),
            ("B", "full warp, MDEIM", True, False),
            ("C", "full warp, exact Jacobian", True, True))


class _DiagnosticDone(Exception):
    """Ends wing_opt_rans_pod.py after the diagnostic (its finally block still writes the DataStore)."""


@contextlib.contextmanager
def full_warp(windtunnel, on):
    """Within the block a ROM query also gets the full IDW warp (DG_windtunnel_model.mesh_warp_mode)."""
    original = getattr(windtunnel, 'mesh_warp_mode', None)
    if not on or original is None:
        yield
        return
    own = 'mesh_warp_mode' in vars(windtunnel)
    windtunnel.mesh_warp_mode = lambda reduced: original(False)
    try:
        yield
    finally:
        if own:
            windtunnel.mesh_warp_mode = original
        else:
            del windtunnel.mesh_warp_mode


@contextlib.contextmanager
def exact_jacobian(rom, on):
    """Within the block the frozen ROM's Newton loop uses the exact Jacobian instead of the MDEIM's."""
    if not on or getattr(rom, 'jacobian_hyper_reduction', None) is None:
        yield
        return
    hr, rom.jacobian_hyper_reduction = rom.jacobian_hyper_reduction, None
    try:
        yield
    finally:
        rom.jacobian_hyper_reduction = hr


def state_errors(rom, comm, u_rom, u_fom):
    """(best, rom, offset): ||u_fom - P u_fom||, ||u_rom - u_fom|| over ||u_fom - c|| in the ROM's inner product,
    P the W-orthogonal projection onto c + span V (the frozen basis and offset), and ||u_fom - c|| / ||u_fom||.
    None where the layouts do not match."""
    frozen = getattr(rom, '_frozen', None)
    if frozen is None or u_fom is None:
        return None
    V = frozen['V'].getDenseArray()
    if V.shape[0] != np.size(u_fom) or (u_rom is not None and np.size(u_rom) != np.size(u_fom)):
        return None
    c = np.zeros(V.shape[0]) if frozen['mean'] is None else frozen['mean'].getArray(readonly=True)
    W = getattr(rom, 'W', None)
    w = np.ones(V.shape[0]) if W is None else W.w.getArray(readonly=True)

    def norm(v):
        return float(np.sqrt(comm.allreduce(float(v @ (w * v)), op=MPI.SUM)))
    r = np.asarray(u_fom) - c
    G = comm.allreduce(V.T @ (w[:, None] * V), op=MPI.SUM)
    b = comm.allreduce(V.T @ (w * r), op=MPI.SUM)
    a = np.linalg.lstsq(G, b, rcond=None)[0]
    scale = norm(r)
    best = norm(r - V @ a) / scale
    err = np.nan if u_rom is None else norm(np.asarray(u_rom) - np.asarray(u_fom)) / scale
    return dict(best=best, rom=err, offset=scale / norm(np.asarray(u_fom)))


def to_x(prob, design):
    """The optimizer's (scaled) design vector of a logged design: the shape variables, then alpha."""
    x = np.r_[np.asarray(design['shape'], dtype=float), np.radians(float(design['alpha_deg']))]
    return (x + prob.x_adder) * prob.x_scaler


def diagnose(trrb, designs, iterations, out_file):
    printer, wt, rom, prob = trrb.printer, trrb.windtunnel, trrb.rom, trrb.prob
    comm = wt.mesh.mesh.comm
    start = [d for d in designs if d['tr_iter'] == 0]
    trials = sorted((d for d in designs if d['tr_iter'] >= 1 and d['tr_iter'] <= max(iterations)),
                    key=lambda d: d['tr_iter'])
    if len(start) != 1:
        raise ValueError("designs.json needs exactly one start design (tr_iter 0)")
    x_c = np.array(prob.x0, dtype=float)
    if not np.allclose(to_x(prob, start[0]), x_c, rtol=1e-6, atol=1e-9):
        raise ValueError("the run's start design is not this problem's: are the options after '--' the run's?\n"
                         "{}\n{}".format(to_x(prob, start[0]), x_c))
    frozen_rom = getattr(rom, 'test_space', None) == 'frozen' or getattr(rom, 'freeze_basis', False)
    trrb._counts, trrb._eval_budget = dict(evals=0, full_order=0, failures=0), None
    printer("DIAGNOSTIC: the start's full-order solve")
    center = trrb._full_order(x_c, None, required=True)
    rows = []
    for d in trials:
        k = d['tr_iter']
        x_t = to_x(prob, d)
        s = x_t - x_c
        diagnosed = k in iterations
        variants, corr, width = {}, None, None
        if diagnosed:
            printer("DIAGNOSTIC: iteration {} ({} in the run): the model at the center".format(k, d['status']))
            # the model of iteration k, built as _sqp_subproblem builds it
            trrb._cache = {}
            if frozen_rom:
                rom.request_freeze()
            at = trrb._rom_model(x_c, True, center)
            if at is None:
                raise RuntimeError("the model evaluation at the center failed")
            corr = dict(f0=center['f'] - at['f'], c0=center['c'] - at['c'], g=center['g'] - at['g'],
                        J=center['J'] - at['J'])
            width = None if getattr(rom, '_frozen', None) is None else rom._frozen['V'].getSize()[1]
        for key, label, full, exact in (VARIANTS if diagnosed else ()):
            printer("DIAGNOSTIC: iteration {}: variant {} ({})".format(k, key, label))
            trrb._cache = {}
            rom._last_accepted = None        # no reuse of the previous variant's solution at this design
            with full_warp(wt, full), exact_jacobian(rom, exact):
                out = trrb._rom_model(x_t, False, center)
            if out is None:
                variants[key] = dict(label=label, failed=True)
                continue
            result = getattr(wt, 'last_rom_result', None)
            f_m = out['f'] + corr['f0'] + corr['g'] @ s
            c_m = out['c'] + corr['c0'] + corr['J'] @ s
            variants[key] = dict(label=label, failed=False, rom=bool(out['rom']),
                                 eta=None if result is None else float(result.eta),
                                 converged=getattr(result, 'converged', None),
                                 iterations=getattr(result, 'iterations', None),
                                 f_raw=float(out['f']), c_raw=np.asarray(out['c'], dtype=float).tolist(),
                                 f=float(f_m), c=np.asarray(c_m, dtype=float).tolist(),
                                 merit=float(trrb.merit(f_m, c_m)),
                                 solution=None if getattr(result, 'solution', None) is None
                                 else np.array(result.solution, copy=True))
            if not out['rom']:
                printer("DIAGNOSTIC: no ROM solution: the full-order model solved it (and added a snapshot)")
        printer("DIAGNOSTIC: iteration {}: the full-order solve at the trial point".format(k))
        with trrb._trial_limits():
            trial = trrb._full_order(x_t, center['solution'])
        failed = trrb._full_order_failed()
        if diagnosed:
            u_fom = None if failed else trial.get('solution')
            rows.append(make_row(trrb, rom, comm, k, d, s, width, center, trial, failed, corr, variants, u_fom))
            report(printer, rows[-1])
            if comm.rank == 0:
                with open(out_file, "w") as fh:
                    json.dump(dict(constraints=CONSTRAINT_NAMES, merit_weight=float(trrb.merit_weight), rows=rows),
                              fh, indent=1)
        if d['status'] == 'accepted' and not failed:
            x_c, center = x_t, trial
            trrb._set_radius_weights(center)
    printer("DIAGNOSTIC: done; {}".format(out_file))
    return rows


def make_row(trrb, rom, comm, k, d, s, width, center, trial, failed, corr, variants, u_fom):
    """The diagnostic record of iteration k: the full-order values, the correction and each variant's values and
    state errors."""
    row = dict(iteration=k, status=d['status'], step_inf=float(np.max(np.abs(s))), basis_width=width,
               merit_center=float(trrb.merit(center['f'], center['c'])), fom_failed=bool(failed),
               fom=None if failed else dict(f=float(trial['f']), c=np.asarray(trial['c'], dtype=float).tolist(),
                                            merit=float(trrb.merit(trial['f'], trial['c']))),
               correction=dict(f0=float(corr['f0']), g_norm=float(np.linalg.norm(corr['g'])),
                               center_g_norm=float(np.linalg.norm(center['g'])),
                               J_norm=float(np.linalg.norm(corr['J'])),
                               center_J_norm=float(np.linalg.norm(center['J']))),
               variants={})
    for key, v in variants.items():
        v = dict(v)
        solution = v.pop('solution', None)
        v['state'] = None if failed else state_errors(rom, comm, solution, u_fom)
        row['variants'][key] = v
    return row


def report(printer, row):
    """The iteration's table: model minus full order, per output and for the merit."""
    k, fom = row['iteration'], row['fom']
    printer("DIAGNOSTIC: iteration {} ({}), step {:.3e} (inf-norm, scaled), basis width {}; first-order correction: "
            "gradient {:.3e} of {:.3e}, constraint Jacobian {:.3e} of {:.3e}".format(
                k, row['status'], row['step_inf'], row['basis_width'], row['correction']['g_norm'],
                row['correction']['center_g_norm'], row['correction']['J_norm'],
                row['correction']['center_J_norm']))
    if fom is None:
        printer("DIAGNOSTIC: the full-order solve failed; no comparison")
        return
    names = ("f",) + CONSTRAINT_NAMES
    printer("DIAGNOSTIC: full order: merit {:.6f} (center {:.6f}); {}".format(
        fom['merit'], row['merit_center'],
        ", ".join("{} {:.6f}".format(n, v) for n, v in zip(names, [fom['f']] + fom['c']))))
    for key, v in row['variants'].items():
        if v['failed']:
            printer("DIAGNOSTIC:   {} ({}): the model evaluation failed".format(key, v['label']))
            continue
        raw = np.r_[v['f_raw'], v['c_raw']] - np.r_[fom['f'], fom['c']]
        cor = np.r_[v['f'], v['c']] - np.r_[fom['f'], fom['c']]
        st = v['state']
        printer("DIAGNOSTIC:   {} ({}{}): merit error {:+.4e}; corrected - FOM: {}; raw ROM - FOM: {}; eta {}, "
                "converged {} in {} iterations; state error best {} / rom {} (offset {})".format(
                    key, v['label'], "" if v['rom'] else ", FULL-ORDER FALLBACK", v['merit'] - fom['merit'],
                    " ".join("{} {:+.3e}".format(n, e) for n, e in zip(names, cor)),
                    " ".join("{} {:+.3e}".format(n, e) for n, e in zip(names, raw)),
                    "-" if v['eta'] is None else "{:.2e}".format(v['eta']), v['converged'], v['iterations'],
                    "-" if st is None else "{:.3e}".format(st['best']),
                    "-" if st is None else "{:.3e}".format(st['rom']),
                    "-" if st is None else "{:.3e}".format(st['offset'])))


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", required=True, help="the run's per-design records (trrb_wing_log_analysis.py)")
    ap.add_argument("--iterations", type=int, nargs="+", default=None,
                    help="the iterations whose trial points to diagnose (default: all in designs.json); the solves "
                         "of the earlier ones are repeated to rebuild the ROM")
    ap.add_argument("--out-dir", default="trrb_diagnostic", help="working directory of the diagnostic")
    args = ap.parse_args(argv[:split])
    with open(args.designs) as fh:
        data = json.load(fh)
    designs = data["designs"] if isinstance(data, dict) else data
    iterations = sorted(args.iterations or {d['tr_iter'] for d in designs if d['tr_iter'] >= 1})
    script = os.path.join(HERE, "wing_opt_rans_pod.py")
    out_dir = os.path.abspath(args.out_dir)
    if MPI.COMM_WORLD.rank == 0:
        os.makedirs(out_dir, exist_ok=True)
    MPI.COMM_WORLD.Barrier()
    os.chdir(out_dir)
    out_file = os.path.join(out_dir, "diagnostic.json")

    def solve(self):
        diagnose(self, designs, iterations, out_file)
        raise _DiagnosticDone()
    TrustRegionReducedBasis.solve = solve
    sys.argv = [script] + argv[split + 1:]
    PETSc.Sys.Print("DIAGNOSTIC: iterations {}, {} with {}".format(iterations, script, sys.argv[1:]))
    try:
        runpy.run_path(script, run_name="__main__")
    except _DiagnosticDone:
        pass


if __name__ == "__main__":
    main()
