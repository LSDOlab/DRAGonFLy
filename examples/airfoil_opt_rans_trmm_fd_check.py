"""
Finite-difference check of the gradients of the trust-region subproblem model of airfoil_opt_rans_trmm.py
(--model dual or paired). The model is the ROM's objective and constraints plus a correction that is linear
in the design with its exact gradient, so its gradient error is the ROM's: this checks the ROM outputs (the
dual-corrected ones for 'dual'), accepted at any residual as in a subproblem, against central differences.

After --warmup-iterations trust-region iterations (snapshots, adjoint snapshots and distance weights as a run
has them), at the last center and at a point inside its trust region (--offset Delta along a random sign
vector), and along the alpha axis, the first control-point axis, the objective's gradient direction and
--random-directions random unit directions (2-norm, scaled design variables), it compares the gradient's
directional derivative with central differences for every step in --steps, twice:

  live    every evaluation builds its local basis at its own design, as in a subproblem: the differences
          also see the change of the basis with the design, which the reduced adjoint does not
  frozen  every evaluation builds its basis at the base point's design: the ROM the reduced adjoint
          differentiates, so the differences check the adjoint itself

Every evaluation starts from the same warm start (the center's solution, as a subproblem does) and the same
distance weights (the probe's updates after a gradient are undone). What those two change in a subproblem,
where they move with every evaluation, is reported at each point: the model value there from the ROM
solution at the point and from one at another design as warm starts, and with the weights the gradient
evaluation's probe set.

    OMP_NUM_THREADS=1 mpirun -n 4 python airfoil_opt_rans_trmm_fd_check.py --model dual
"""
import contextlib

import numpy as np
from petsc4py import PETSc

from airfoil_opt_rans_trmm import make_parser, build
from dragonfly_sim.utils.trust_region_optimization import TrustRegionModelManagement

OUTPUTS = ("D (objective)", "L (constraint)", "M_pitch (constraint)")


def main():
    parser = make_parser()
    parser.add_argument("--warmup-iterations", type=int, default=3,
                        help="trust-region iterations before the check (default 3)")
    parser.add_argument("--steps", default="1e-2,1e-3,1e-4,1e-5",
                        help="finite-difference steps, scaled design variables (default 1e-2,1e-3,1e-4,1e-5)")
    parser.add_argument("--random-directions", type=int, default=2, help="random directions (default 2)")
    parser.add_argument("--offset", type=float, default=0.5,
                        help="the inner point's distance from the center, in Delta (default 0.5)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.model == "fom":
        parser.error("--model fom has no ROM to check")
    steps = [float(s) for s in args.steps.split(",")]

    problem = build(args)
    prob, wt, rom = problem.prob, problem.windtunnel, problem.rom
    trmm = TrustRegionModelManagement(prob, wt, model='rom', delta0=0.25 if args.delta0 is None else args.delta0,
                                      delta_max=args.delta_max,
                                      subproblem_maxiter=args.subproblem_maxiter, ftol=1e-6,
                                      max_iterations=args.warmup_iterations, max_full_order=args.max_full_order,
                                      printer=PETSc.Sys.Print)
    trmm.solve()
    x_k, delta, warm = np.array(trmm.x), trmm.delta, trmm.center['solution']
    weights = None if rom.distance_sensitivities is None else rom.distance_sensitivities.copy()
    rng = np.random.default_rng(args.seed)
    lower = np.where(np.isfinite(prob.x_lower), prob.x_lower, -np.inf)
    upper = np.where(np.isfinite(prob.x_upper), prob.x_upper, np.inf)
    x_inner = np.clip(x_k + args.offset * delta * rng.choice([-1.0, 1.0], size=x_k.size), lower, upper)

    build_basis = rom._build_state_basis
    designs = []

    def recording(model, parameter_vector, rb_size):
        designs.append(np.array(parameter_vector, dtype=float))
        return build_basis(model, parameter_vector, rb_size)

    @contextlib.contextmanager
    def basis_at(parameter_vector):
        rom._build_state_basis = lambda model, _, rb_size: build_basis(model, parameter_vector, rb_size)
        try:
            yield
        finally:
            rom._build_state_basis = build_basis

    def evaluate(x, derivatives=False, start=None, distance_weights=None):
        """The ROM model at x (no correction) from the warm start `start` (default: the center's) with the
        distance weights `distance_weights` (default: the frozen ones); the probe's update is undone."""
        wt.previous_solution = warm if start is None else start
        # always solve: a re-query would reuse the last solution whatever the warm start and weights
        rom._last_accepted = None
        rom.distance_sensitivities = None if distance_weights is None and weights is None else \
            (weights if distance_weights is None else distance_weights).copy()
        out = trmm._evaluate(x, np.inf, derivatives, bypass_repeat=True)
        out['weights_after'] = None if rom.distance_sensitivities is None else rom.distance_sensitivities.copy()
        rom.distance_sensitivities = None if weights is None else weights.copy()
        if not out['rom']:
            PETSc.Sys.Print("FD check: no ROM solution at a design; its values are full order")
        return out

    results = []
    for name, x in (("center", x_k), ("inner point", x_inner)):
        rom._build_state_basis = recording
        designs.clear()
        try:
            base = evaluate(x, derivatives=True)
        finally:
            rom._build_state_basis = build_basis
        pv = designs[-1]
        values = np.concatenate([[base['f']], base['c']])
        grads = np.vstack([base['g'][None, :], base['J']])
        directions = {"alpha": np.eye(x.size)[-1], "first control point": np.eye(x.size)[0],
                      "objective gradient": base['g'] / np.linalg.norm(base['g'])}
        for i in range(args.random_directions):
            d = rng.standard_normal(x.size)
            directions["random {}".format(i + 1)] = d / np.linalg.norm(d)

        # what a subproblem's moving warm start and weights change at this design
        other = evaluate(np.clip(x + delta * directions["random 1"], lower, upper))['solution']
        sensitivity = {}
        for label, kw in (("warm start: the ROM solution here", dict(start=base['solution'])),
                          ("warm start: the ROM solution at x + Delta d", dict(start=other)),
                          ("the weights the gradient's probe set", dict(distance_weights=base['weights_after']))):
            out = evaluate(x, **kw)
            sensitivity[label] = np.concatenate([[out['f']], out['c']]) - values

        checks = []
        for dname, d in directions.items():
            ad = grads @ d
            for variant in ("live", "frozen"):
                for h in steps:
                    with (basis_at(pv) if variant == "frozen" else contextlib.nullcontext()):
                        plus, minus = evaluate(x + h * d), evaluate(x - h * d)
                    fd = (np.concatenate([[plus['f']], plus['c']]) - np.concatenate([[minus['f']], minus['c']])) \
                        / (2.0 * h)
                    checks.append(dict(direction=dname, variant=variant, step=h, fd=fd, ad=ad))
        results.append(dict(point=name, x=x, values=values, gradients=grads, sensitivity=sensitivity,
                            checks=checks))

        lines = ["", "=" * 110, "FD check of the {} model gradients at the {} (Delta {:.3e}, |x - x_k|_inf {:.3e})".format(
            args.model, name, delta, float(np.max(np.abs(x - x_k))))]
        lines.append("model values {}; gradient 2-norms {}".format(
            np.array2string(values, precision=6), np.array2string(np.linalg.norm(grads, axis=1), precision=4)))
        for label, dv in sensitivity.items():
            lines.append("  value change with {:45s} {}".format(label, np.array2string(dv, precision=3)))
        lines.append("  {:20s} {:7s} {:>7s}  ".format("direction", "basis", "step") + "  ".join(
            "{:>34s}".format(o + ": rel. err") for o in OUTPUTS))
        for c in checks:
            err = np.abs(c['fd'] - c['ad']) / np.maximum(np.abs(c['ad']), 1e-14)
            lines.append("  {:20s} {:7s} {:7.0e}  ".format(c['direction'], c['variant'], c['step']) + "  ".join(
                "{:>+13.5e} vs {:>+12.5e}: {:7.1e}".format(fd, ad, e) for fd, ad, e in zip(c['fd'], c['ad'], err)))
        PETSc.Sys.Print("\n".join(lines))

    if wt.mesh.mesh.comm.Get_rank() == 0:
        np.save("fd_check_{}.npy".format(args.model), np.array(results, dtype=object), allow_pickle=True)


if __name__ == '__main__':
    main()
