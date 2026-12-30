"""utils/trust_region_reduced_basis: the TR-RB method of Keil et al. on Rosenbrock's function, with and without an
active constraint, and a stand-in ROM that, as a reduced basis holding the full-order snapshots, is exact (value and
gradient) at the designs the full-order model solved and wrong in between; its 'residual' eta is the squared distance
to the nearest of them."""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI
from scipy.optimize import minimize

csdl = pytest.importorskip("csdl_alpha")
modopt = pytest.importorskip("modopt")

from dragonfly_sim.utils.trust_region_reduced_basis import AugmentedLagrangian, TrustRegionReducedBasis

C_UPPER = 1.5
# constraints='sqp' stops on the first-order residual of the full-order center (relative to max(1, |grad f|)):
# 1e-6 puts x within ~1e-6 of the optimum of this Rosenbrock problem (its smallest Hessian eigenvalue is ~0.4)
SQP_TAU_FOC = 1e-6


def exact(x):
    return (x[0] - 1.0)**2 + 10.0 * (x[1] - x[0]**2)**2


def exact_gradient(x):
    return np.array([2.0 * (x[0] - 1.0) - 40.0 * x[0] * (x[1] - x[0]**2), 20.0 * (x[1] - x[0]**2)])


class _EnrichedRosenbrock(csdl.CustomExplicitOperation):
    def __init__(self, windtunnel):
        super().__init__()
        self.windtunnel = windtunnel
        self.snapshots = []
        self.accepted = False
        self.log = []
        # the full-order solves (by count, from 0) that fail, as a stalled pseudo-transient solve does
        self.failing_solves = ()
        self.n_solves = 0
        # whether the derivatives at a failed solve raise, as the windtunnel's adjoint does at a stalled state
        self.failed_derivatives_raise = False
        self.failed = False

    def evaluate(self, x):
        self.declare_input('x', x)
        f = self.create_output('f', (1,))
        c = self.create_output('c', (1,))
        self.declare_derivative_parameters('f', 'x')
        self.declare_derivative_parameters('c', 'x')
        return f, c

    def _distance(self, x):
        """(squared distance to the nearest snapshot, x minus that snapshot)."""
        d = [x - s for s in self.snapshots]
        i = int(np.argmin([v @ v for v in d]))
        return float(d[i] @ d[i]), d[i]

    def _error(self, x):
        """The 'ROM' errors of f and c and their gradients: zero, with a zero gradient, at the snapshots."""
        d2, v = self._distance(x)
        a = 3.0 * x[0] + 2.0 * x[1]
        w, dw = 0.5 * (1.0 + 0.3 * np.sin(a)), 0.5 * 0.3 * np.cos(a) * np.array([3.0, 2.0])
        return w * d2, dw * d2 + w * 2.0 * v, 0.1 * d2, 0.1 * 2.0 * v

    def compute(self, inputs, outputs):
        wt, rom = self.windtunnel, self.windtunnel.reduced_order_model
        x = np.asarray(inputs['x'], dtype=float)
        repeat = wt._fom_design is not None and np.array_equal(x, wt._fom_design)
        self.accepted = rom.eta_threshold > 0.0 and rom.n_snapshots >= rom.min_snapshots and not repeat
        failed = False
        if not self.accepted and not repeat:
            failed = self.n_solves in self.failing_solves
            self.n_solves += 1
            if not failed:
                self.snapshots.append(x.copy())
                rom.n_snapshots += 1
        wt._fom_design = None if self.accepted else x.copy()
        wt.sim_model.last_solve_converged = not failed
        self.failed = failed
        ef, _, ec, _ = self._error(x) if self.accepted else (0.0, None, 0.0, None)
        # a failed solve's outputs are placeholders (the windtunnel's 'high drag')
        outputs['f'] = 1e3 if failed else exact(x) + ef
        outputs['c'] = x[0] + x[1] + ec
        wt.last_solve_rom_accepted = self.accepted
        wt.last_rom_result = SimpleNamespace(eta=self._distance(x)[0]) if self.accepted else None
        wt.last_rom_residual_gradient = None
        wt.previous_solution = x.copy()
        wt.eval_idx += 1
        self.log.append((x.copy(), self.accepted))

    def compute_derivatives(self, inputs, outputs, derivatives):
        if self.failed and self.failed_derivatives_raise:
            raise ValueError("apply_inverse_jacobian residual norm is too high")
        x = np.asarray(inputs['x'], dtype=float)
        _, gf, _, gc = self._error(x) if self.accepted else (0.0, 0.0, 0.0, 0.0)
        if self.accepted:
            eta, v = self._distance(x)
            self.windtunnel.last_rom_residual_gradient = (x.copy(), eta * 2.0 * v)
        derivatives['f', 'x'] = (exact_gradient(x) + gf)[None, :]
        derivatives['c', 'x'] = (np.array([1.0, 1.0]) + gc)[None, :]


def _problem(monkeypatch, constrained, equals=None):
    from modopt import CSDLAlphaProblem
    from csdl_alpha.src.operations.custom import custom
    # CSDL reuses an explicit custom operation's derivatives at unchanged inputs; this one's depend on whether
    # the 'ROM' was accepted, which its input x does not show
    init = custom.CustomJacOperation.__init__

    def no_jacobian_cache(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.cache_jac = False
    monkeypatch.setattr(custom.CustomJacOperation, "__init__", no_jacobian_cache)
    windtunnel = SimpleNamespace(reduced_order_model=SimpleNamespace(eta_threshold=1e-10, n_snapshots=0, min_snapshots=1),
                                 last_solve_rom_accepted=False, eval_idx=0, _fom_design=None, previous_solution=None,
                                 last_rom_result=None, sim_model=SimpleNamespace(last_solve_converged=True),
                                 mesh=SimpleNamespace(mesh=SimpleNamespace(comm=MPI.COMM_WORLD), is_valid=True),
                                 data_store=SimpleNamespace(trust_region_iterations=[]))
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    x = csdl.Variable(name='x', value=np.array([-1.2, 1.0]))
    x.set_as_design_variable(lower=-2.0, upper=2.0)
    op = _EnrichedRosenbrock(windtunnel)
    f, c = op.evaluate(x)
    f.set_as_objective()
    if equals is not None:
        c.set_as_constraint(equals=equals)
    elif constrained:
        c.set_as_constraint(upper=C_UPPER)
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    return CSDLAlphaProblem(problem_name='trrb_rosenbrock', simulator=sim), op, windtunnel


@pytest.mark.unit_test
@pytest.mark.parametrize("constraints", ["augmented_lagrangian", "sqp"])
def test_trust_region_reduced_basis_writes_the_data_store_after_every_iteration(monkeypatch, tmp_path, constraints):
    """data_store_file: the DataStore file is rewritten after every iteration, of either subproblem."""
    from test_trust_region_optimization import _record_writes, _check_writes
    data_store, counts = _record_writes(monkeypatch, tmp_path, "trrb.npy")
    prob, _, windtunnel = _problem(monkeypatch, True)
    windtunnel.data_store = data_store
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints=constraints, max_iterations=5,
                                   data_store_file="trrb.npy", printer=lambda *a: None)
    trrb.solve()
    _check_writes(counts, len(trrb.iterations))
    times = [it['walltime'] for it in data_store.trust_region_iterations]
    assert len(times) == len(trrb.iterations) and times[0] > 0.0 and np.all(np.diff(times) > 0.0)


@pytest.mark.unit_test
def test_augmented_lagrangian_gradient_and_multiplier_update():
    al = AugmentedLagrangian([1.0, -np.inf], [np.inf, 2.0], tau=10.0)
    al.theta = np.array([0.3, 0.0])
    J = np.array([[1.0, 2.0], [0.5, -1.0]])
    g_f = np.array([0.2, -0.1])
    for c in (np.array([0.9, 1.5]), np.array([1.2, 2.1]), np.array([1.01, 1.99])):
        grad = al.gradient(g_f, c, J)
        # l(f(x), c(x)) for f and c linear in x with these gradients
        h = 1e-7
        fd = [(al.value(g_f @ e * h, c + J @ e * h) - al.value(-g_f @ e * h, c - J @ e * h)) / (2 * h)
              for e in np.eye(2)]
        assert np.allclose(grad, fd, rtol=1e-6, atol=1e-9), (c, grad, fd)
    c = np.array([0.9, 2.1])
    assert al.violation(c) == pytest.approx(0.1)
    al.update_multipliers(c)
    assert np.allclose(al.theta, [0.3 + 10.0 * 0.1, 10.0 * 0.1])


@pytest.mark.unit_test
@pytest.mark.parametrize("constrained", [False, True])
def test_trust_region_reduced_basis_converges_to_the_full_order_optimum(monkeypatch, constrained):
    constraints = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])] if constrained else []
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=constraints, options=dict(ftol=1e-14, maxiter=500)).x
    prob, op, windtunnel = _problem(monkeypatch, constrained)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=1e-7,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50)
    x_final = trrb.solve()
    print(trrb.summary())
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
    # the subproblems evaluate the 'ROM' only: the full-order model solves the start and the trial points
    assert all(it['evaluations'] > 0 for it in trrb.iterations if it['kind'] != "no step")
    assert trrb.n_full_order == 1 + sum(1 for it in trrb.iterations if 'trial_merit' in it)
    assert sum(1 for _, accepted in op.log if not accepted) >= trrb.n_full_order
    if MPI.COMM_WORLD.rank == 0:
        assert len(windtunnel.data_store.trust_region_iterations) == len(trrb.iterations)
    # the calibrated estimate followed the observed model errors
    assert trrb.ratios and np.isfinite(trrb.effectivity)


@pytest.mark.unit_test
@pytest.mark.parametrize("constraints, acceptance, constrained", [
    ('augmented_lagrangian', 'ratio', True), ('sqp', None, False), ('sqp', None, True)])
def test_trust_region_reduced_basis_options_converge_to_the_full_order_optimum(monkeypatch, constraints, acceptance,
                                                                               constrained):
    """The ratio acceptance test, and SLSQP subproblems on the model's objective and constraints in place of
    the augmented Lagrangian."""
    cons = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])] if constrained else []
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x
    prob, op, windtunnel = _problem(monkeypatch, constrained)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC
                                   if constraints == 'sqp' else 1e-7,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints=constraints, acceptance=acceptance,
                                   ftol=1e-14)
    x_final = trrb.solve()
    print(trrb.summary())
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
    assert all(it['kind'] in ("ratio", "no step", "converged", "full-order solve failed") for it in trrb.iterations)
    assert trrb.n_full_order == 1 + sum(1 for it in trrb.iterations if 'trial_merit' in it)
    # a step is accepted exactly when rho reaches eta_accept
    assert all(it['accepted'] == (it['rho'] >= trrb.eta_accept) for it in trrb.iterations if 'rho' in it)
    if constraints == 'sqp':
        assert all(it['q'] <= it['delta'] * (1.0 + 1e-12) for it in trrb.iterations if 'q' in it)


@pytest.mark.unit_test
def test_trust_region_reduced_basis_option_validation(monkeypatch):
    prob, _, windtunnel = _problem(monkeypatch, True)
    with pytest.raises(ValueError, match="acceptance='ratio'"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp',
                                acceptance='sufficient_decrease')
    with pytest.raises(ValueError, match="constraints must be"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='penalty')
    assert TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp').acceptance == 'ratio'
    assert TrustRegionReducedBasis(prob, windtunnel, indicator='residual').acceptance == 'sufficient_decrease'


@pytest.mark.unit_test
@pytest.mark.parametrize("derivatives_raise", [False, True])
@pytest.mark.parametrize("constraints", ['augmented_lagrangian', 'sqp'])
def test_trust_region_reduced_basis_rejects_a_failed_full_order_solve(monkeypatch, constraints, derivatives_raise):
    """A full-order solve that fails at a trial point (its outputs placeholders; its derivatives may fail
    too) is a rejection that neither calibrates the estimate nor enriches the model; the iteration still
    converges."""
    cons = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])]
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x
    prob, op, windtunnel = _problem(monkeypatch, True)
    # the second full-order solve: the first trial point
    op.failing_solves = (1,)
    op.failed_derivatives_raise = derivatives_raise
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1,
                                   tau_foc=SQP_TAU_FOC if constraints == 'sqp' else 1e-7,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints=constraints, ftol=1e-14)
    x_final = trrb.solve()
    print(trrb.summary())
    assert trrb.iterations[0]['kind'] == "full-order solve failed" and not trrb.iterations[0]['accepted']
    assert trrb.iterations[1]['delta'] == pytest.approx(0.5 * trrb.iterations[0]['delta'])
    assert all(np.isfinite(r) and r < 1e3 for r in trrb.ratios)
    assert trrb.n_full_order == 1 + sum(1 for it in trrb.iterations if 'trial_merit' in it)
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)


@pytest.mark.unit_test
@pytest.mark.parametrize("max_box_shrinks", [0, 3])
def test_sqp_subproblem_recovers_from_an_slsqp_result_above_the_center(monkeypatch, max_box_shrinks):
    """SLSQP's result (at its iteration limit) can have a model merit above the center's: SLSQP then runs again in
    a smaller box, and after the last attempt the step is the lowest model merit SLSQP evaluated within the trust
    region."""
    import dragonfly_sim.utils.trust_region_reduced_basis as trrb_module
    prob, _, windtunnel = _problem(monkeypatch, True)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp')
    trrb.MAX_BOX_SHRINKS = max_box_shrinks
    x0 = np.array([-1.2, 1.0])
    center = trrb._full_order(x0, None, required=True)
    good = x0 + 0.01 * np.array([0.945, 0.326])
    bad = x0 + np.array([-0.25, 0.25])
    radii = []

    def fake_slsqp(fun, x, jac=None, bounds=None, **kwargs):
        lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
        radius = float(np.max(hi - lo)) / 2.0
        radii.append(radius)
        # the good design is among SLSQP's iterates in every box
        fun(good), jac(good)
        end = np.clip(bad, lo, hi) if len(radii) == 1 else good
        fun(end), jac(end)
        return SimpleNamespace(x=end, success=False, message="Iteration limit reached", nit=1)
    monkeypatch.setattr(trrb_module, "minimize", fake_slsqp)
    sub = trrb._sqp_subproblem(x0, center, 1e6, 0.25)
    assert exact(bad) > exact(x0) > exact(good)
    assert np.allclose(sub['x'], good) and sub['m']['l'] < trrb.merit(center['f'], center['c'])
    if max_box_shrinks == 0:
        assert radii == [0.25] and sub['radius'] == 0.25
        assert "lowest model merit evaluated" in sub['message']
    else:
        assert radii == pytest.approx([0.25, 0.125]) and sub['radius'] == pytest.approx(0.125)


@pytest.mark.unit_test
def test_full_order_queries_get_the_full_mesh_warp_and_rom_queries_the_reduced(monkeypatch):
    """The warp mode follows the query (_evaluate): every full-order query (eta threshold 0) is warped in
    full, every query the ROM solves with the reduced warp; a ROM query that the full-order model solved
    (here: before the ROM holds min_snapshots) on the reduced warp is repeated with the full warp."""
    import contextlib
    prob, op, windtunnel = _problem(monkeypatch, False)
    windtunnel.reduced_order_model.min_snapshots = 2
    windtunnel.reduced_warp = True
    windtunnel.mesh_warper = SimpleNamespace(last_warp_reduced=False)

    @contextlib.contextmanager
    def mesh_warp_mode(reduced):
        before, windtunnel.reduced_warp = windtunnel.reduced_warp, bool(reduced)
        try:
            yield
        finally:
            windtunnel.reduced_warp = before
    windtunnel.mesh_warp_mode = mesh_warp_mode
    modes = []
    compute = op.compute

    def logged(inputs, outputs):
        windtunnel.mesh_warper.last_warp_reduced = windtunnel.reduced_warp    # the warp runs first
        compute(inputs, outputs)
        modes.append((np.asarray(inputs['x'], dtype=float).copy(),
                      windtunnel.reduced_order_model.eta_threshold, windtunnel.reduced_warp, op.accepted))
    monkeypatch.setattr(op, "compute", logged)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=1e-7,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50)
    trrb.solve()
    assert trrb.reason == "converged", trrb.reason
    assert any(accepted for *_, accepted in modes) and any(eta == 0.0 for _, eta, *_ in modes)
    for x, eta, reduced, accepted in modes:
        if eta == 0.0:
            assert not reduced
        if accepted:
            assert reduced
    # the ROM queries the full-order model solved on the reduced warp, each repeated next with the full warp
    fallbacks = [i for i, (_, eta, reduced, accepted) in enumerate(modes) if reduced and not accepted]
    assert fallbacks
    for i in fallbacks:
        after = [m for m in modes[i + 1:] if np.array_equal(m[0], modes[i][0])]
        assert after and after[0][1] == 0.0 and not after[0][2]
    assert windtunnel.reduced_warp                    # restored after every evaluation


@pytest.mark.unit_test
@pytest.mark.parametrize("constrained", [False, True])
def test_gradient_scaled_box_converges_to_the_full_order_optimum(monkeypatch, constrained):
    """constraints='sqp' with the box scaled by the center's gradients, the box expanding at rho >= 0.5 and
    shrinking to 0.7 of the step, and merit weight 2 (wing_opt_rans_pod.py's defaults)."""
    cons = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])] if constrained else []
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x
    prob, op, windtunnel = _problem(monkeypatch, constrained)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14,
                                   radius_scaling='gradient', radius_expand_rho=0.5, radius_shrink=0.7,
                                   merit_weight=2.0)
    x_final = trrb.solve()
    print(trrb.summary())
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
    assert trrb.radius_weights is not None and np.all(trrb.radius_weights > 0.0)
    # the box radius follows the rules: x2 after an accepted step with rho >= 0.5 at the box, 0.7 x the step
    # after a rejection (the subproblem's own box shrinks show in 'radius' already)
    its = [it for it in trrb.iterations if it['kind'] == 'ratio']
    for it, nxt in zip(its, its[1:]):
        if nxt['iteration'] != it['iteration'] + 1 or 'box' in it['message']:
            continue
        if not it['accepted']:
            assert nxt['radius'] == pytest.approx(0.7 * it['step'])
        elif it['rho'] >= 0.5 and it['step'] >= 0.99 * it['radius']:
            assert nxt['radius'] == pytest.approx(min(2.0 * it['radius'], trrb.radius_max))


@pytest.mark.unit_test
def test_box_weights_follow_the_center_gradients(monkeypatch):
    """w_i = median(s) / s_i, clipped; pinned variables get weight 1 and stay out of the median; the subproblem's
    box has half-widths radius * w_i, and the step is measured as max |s_i| / w_i."""
    import dragonfly_sim.utils.trust_region_reduced_basis as trrb_module
    prob, _, windtunnel = _problem(monkeypatch, True)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp',
                                   radius_scaling='gradient', radius_weight_clip=4.0)
    trrb._set_radius_weights(dict(g=np.array([3.0, 0.0]), J=np.array([[4.0, 1.0]])))
    # s = (5, 1): median 3, weights 3/5 and 3 (within the clip of 4)
    assert np.allclose(trrb.radius_weights, [0.6, 3.0])
    trrb._set_radius_weights(dict(g=np.array([1000.0, 0.0]), J=np.array([[0.0, 1.0]])))
    # s = (1000, 1): median 500.5, weights 0.5005 and 500.5, the second clipped to 4
    assert np.allclose(trrb.radius_weights, [0.5005, 4.0])
    trrb.radius_weights = np.array([0.25, 4.0])
    assert trrb._box_step(np.array([0.1, 0.4])) == pytest.approx(max(0.1 / 0.25, 0.4 / 4.0))
    lower, upper = trrb._bounds()
    monkeypatch.setattr(trrb, "_bounds", lambda: (np.array([lower[0], 0.5]), np.array([upper[0], 0.5])))
    trrb._set_radius_weights(dict(g=np.array([2.0, 7.0]), J=np.zeros((1, 2))))
    # the second variable is pinned: weight 1, the first is its own median
    assert np.allclose(trrb.radius_weights, [1.0, 1.0])
    monkeypatch.setattr(trrb, "_bounds", lambda: (lower, upper))

    trrb.radius_weights = np.array([0.5, 2.0])
    x0 = np.array([-1.2, 1.0])
    center = trrb._full_order(x0, None, required=True)
    boxes = []

    def fake_slsqp(fun, x, jac=None, bounds=None, **kwargs):
        boxes.append([(b[0], b[1]) for b in bounds])
        end = x + np.array([0.0, 0.01])
        fun(end), jac(end)
        return SimpleNamespace(x=end, success=True, message="Optimization terminated successfully", nit=1)
    monkeypatch.setattr(trrb_module, "minimize", fake_slsqp)
    trrb._sqp_subproblem(x0, center, 1e6, 0.1)
    (lo0, hi0), (lo1, hi1) = boxes[0]
    assert hi0 - lo0 == pytest.approx(2 * 0.1 * 0.5) and hi1 - lo1 == pytest.approx(2 * 0.1 * 2.0)


@pytest.mark.unit_test
def test_radius_option_validation(monkeypatch):
    prob, _, windtunnel = _problem(monkeypatch, True)
    with pytest.raises(ValueError, match="radius_scaling"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', radius_scaling='hessian')
    with pytest.raises(ValueError, match="radius_shrink"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', radius_shrink=1.5)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp')
    # the defaults: delta's factors, one radius for every variable
    with pytest.raises(ValueError, match="radius_expand"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', radius_expand=1.0)
    assert trrb.radius_expand_rho == trrb.eta_rho and trrb.radius_shrink == trrb.beta1
    assert trrb.radius_expand == 2.0
    assert trrb.radius_scaling is None


@pytest.mark.unit_test
def test_box_grows_by_radius_expand(monkeypatch):
    """A small initial box grows by radius_expand (here 3, up to radius_max) after each accepted step with rho >=
    radius_expand_rho that reached it, and the run still converges."""
    prob, op, windtunnel = _problem(monkeypatch, True)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', radius0=0.01,
                                   radius_max=0.25, radius_expand=3.0, radius_expand_rho=0.5,
                                   tau_foc=SQP_TAU_FOC, feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, ftol=1e-14, estimate_mode='diagnostic')
    radii = []
    real = trrb._sqp_subproblem

    def recording(x_k, center, delta, radius):
        radii.append(radius)
        return real(x_k, center, delta, radius)
    monkeypatch.setattr(trrb, "_sqp_subproblem", recording)
    trrb.solve()
    print(trrb.summary())
    assert radii[0] == pytest.approx(0.01)
    steps = [it for it in trrb.iterations if 'rho' in it]
    grown = 0
    for it, r, r_next in zip(steps, radii, radii[1:]):
        if it['accepted'] and it['rho'] >= 0.5 and it['step'] >= 0.99 * r:
            assert r_next == pytest.approx(min(3.0 * r, 0.25))
            grown += 1
    assert grown >= 2 and max(radii) == pytest.approx(0.25)
    assert trrb.reason == "converged", trrb.reason


C_EQUALS = 1.0


def _equality_reference():
    cons = [dict(type='eq', fun=lambda x: x[0] + x[1] - C_EQUALS)]
    return minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                    constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x


@pytest.mark.unit_test
def test_sqp_equality_constraint_with_a_low_merit_weight_converges(monkeypatch):
    """An equality constraint goes to SLSQP as 'eq', and a merit weight far below its multiplier is raised from
    SLSQP's multipliers: the run converges (first-order test on the full-order center) to the constrained optimum."""
    reference = _equality_reference()
    prob, op, windtunnel = _problem(monkeypatch, True, equals=C_EQUALS)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14, merit_weight=0.01)
    x_final = trrb.solve()
    print(trrb.summary())
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
    assert [cn['type'] for cn in trrb._sqp_ctx['constraints']] == ['eq']
    # the weight was raised above the constraint's multiplier at the optimum
    lam = float(np.abs(trrb.kkt['multipliers']).max())
    assert trrb.merit_weight > lam > 0.1, (trrb.merit_weight, lam)
    assert trrb.kkt['residual'] <= SQP_TAU_FOC and trrb.kkt['violation'] <= 1e-9


@pytest.mark.unit_test
def test_sqp_fixed_low_merit_weight_does_not_converge(monkeypatch):
    """The failure the multiplier update fixes: with the weight fixed below the multiplier, the L1 merit's minimum
    is infeasible, and the run does not reach a feasible first-order point."""
    prob, op, windtunnel = _problem(monkeypatch, True, equals=C_EQUALS)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=30, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14, merit_weight=0.01,
                                   merit_weight_update=None)
    trrb.solve()
    print(trrb.summary())
    assert trrb.reason != "converged" and trrb.merit_weight == 0.01
    assert trrb.kkt['violation'] > 1e-3


@pytest.mark.unit_test
def test_first_order_residual_and_multipliers(monkeypatch):
    """_kkt: nonnegative least-squares multipliers of the active constraints, the gradient of the Lagrangian projected
    on the bounds, relative to max(1, |grad f|_inf)."""
    prob, _, windtunnel = _problem(monkeypatch, True)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp')
    # c = x0 + x1 <= 1.5, active; grad f = -2 grad c: the multiplier of g = 1.5 - c >= 0 (gradient -grad c) is 2
    J = np.array([[1.0, 1.0]])
    out = trrb._kkt(np.array([0.5, 1.0]), dict(g=np.array([-2.0, -2.0]), c=np.array([1.5]), J=J))
    assert out['residual'] == pytest.approx(0.0, abs=1e-12) and out['multipliers'] == pytest.approx([2.0])
    # pointing the other way, the multiplier would be negative: it is 0, and the residual the whole gradient (2 / 2)
    out = trrb._kkt(np.array([0.5, 1.0]), dict(g=np.array([2.0, 2.0]), c=np.array([1.5]), J=J))
    assert out['residual'] == pytest.approx(1.0) and out['multipliers'] == pytest.approx([0.0])
    # an inactive constraint has no multiplier: the residual is the gradient, relative to max(1, |g|)
    out = trrb._kkt(np.array([0.0, 0.0]), dict(g=np.array([0.5, 0.0]), c=np.array([0.0]), J=J))
    assert out['active'] == 0 and out['residual'] == pytest.approx(0.5)
    # at the lower bound (-2) a positive derivative is the bound's multiplier, not a residual
    out = trrb._kkt(np.array([-2.0, 0.0]), dict(g=np.array([0.5, 0.0]), c=np.array([0.0]), J=J))
    assert out['residual'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit_test
def test_restoration_at_an_infeasible_center_without_a_step(monkeypatch):
    """When the subproblem finds no step at an infeasible center, the shortest step to the model's constraints is
    evaluated, and accepted as the center when it lowers the full-order violation by a tenth."""
    prob, op, windtunnel = _problem(monkeypatch, True, equals=C_EQUALS)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14)
    real = trrb._sqp_subproblem
    calls = []

    def first_without_a_step(x_k, center, delta, radius):
        sub = real(x_k, center, delta, radius)
        calls.append(1)
        return dict(sub, x=x_k.copy(), m=None) if len(calls) == 1 else sub
    monkeypatch.setattr(trrb, "_sqp_subproblem", first_without_a_step)
    x_final = trrb.solve()
    print(trrb.summary())
    first = trrb.iterations[0]
    assert first['kind'] == "restoration" and first['accepted'], first
    assert first['trial_violation'] <= 0.9 * first['violation']
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, _equality_reference(), atol=1e-5)
    assert trrb.n_full_order == 1 + sum(1 for it in trrb.iterations if 'trial_merit' in it)


@pytest.mark.unit_test
def test_consecutive_iterations_without_a_step_stop_the_run(monkeypatch):
    """max_no_step iterations without a step (and no restoration) stop the run with the first-order test's values;
    the box does not shrink below radius_min on them."""
    prob, op, windtunnel = _problem(monkeypatch, True)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', restoration=False,
                                   max_no_step=2, radius_min=0.1, radius0=0.25)
    radii = []

    def no_step(x_k, center, delta, radius):
        radii.append(radius)
        # the subproblem's own box shrinks can end far below the floor
        return dict(x=x_k.copy(), m=None, iterations=0, radius=1e-6, stationary=False, uncut=False, message="none")
    monkeypatch.setattr(trrb, "_sqp_subproblem", no_step)
    trrb.solve()
    assert radii == [0.25, 0.1]
    assert [it['kind'] for it in trrb.iterations] == ["no step", "no step"]
    assert trrb.reason.startswith("no step in 2 iterations"), trrb.reason
    assert "first-order residual" in trrb.reason


@pytest.mark.unit_test
def test_merit_weight_option_validation(monkeypatch):
    prob, _, windtunnel = _problem(monkeypatch, True)
    with pytest.raises(ValueError, match="merit_weight_update"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', merit_weight_update='lsq')
    with pytest.raises(ValueError, match="merit_weight_factor"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', merit_weight_factor=0.5)


@pytest.mark.unit_test
@pytest.mark.parametrize("constrained", [False, True])
def test_diagnostic_error_estimate_does_not_cut_the_step(monkeypatch, constrained):
    """estimate_mode='diagnostic': with a trust region delta far below any estimate, the steps are not cut back
    (the estimate is still calibrated and recorded) and the run converges on rho and the box alone."""
    cons = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])] if constrained else []
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x
    prob, op, windtunnel = _problem(monkeypatch, constrained)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=1e-12, delta_max=1e-12,
                                   tau_foc=SQP_TAU_FOC, feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14,
                                   estimate_mode='diagnostic')
    x_final = trrb.solve()
    print(trrb.summary())
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
    assert not any("cut to" in it['message'] for it in trrb.iterations)
    # the estimate is still calibrated, and q exceeds delta at accepted steps
    assert trrb.ratios and any(it.get('q', 0.0) > it['delta'] for it in trrb.iterations if it['accepted'])


@pytest.mark.unit_test
@pytest.mark.parametrize("constrained", [False, True])
def test_residual_term_in_the_subproblem_converges_to_the_full_order_optimum(monkeypatch, constrained):
    """estimate_mode='penalty': the residual term keeps the first step's residual below the one without it, its
    gradient is the derivative of its value, the center stays first-order exact, and the run converges to the
    full-order optimum. The term is relative to the center's merit, which goes to 0 here without the constraint:
    delta has to grow with the good steps (delta_max), or the term slows the last iterations down."""
    cons = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])] if constrained else []
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x
    first_q = {}
    for mode in ('diagnostic', 'penalty'):
        prob, op, windtunnel = _problem(monkeypatch, constrained)
        trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=1e-2,
                                       tau_foc=SQP_TAU_FOC, feasibility_tol=1e-9, max_iterations=60,
                                       max_full_order=200, max_subproblem_iterations=50, constraints='sqp', ftol=1e-14,
                                       estimate_mode=mode)
        checked = []
        if mode == 'penalty':
            subproblem = trrb._sqp_subproblem

            def with_gradient_check(x_k, center, delta, radius):
                sub = subproblem(x_k, center, delta, radius)
                if not checked:
                    model = trrb._sqp_ctx['model']
                    at = model(x_k, True)
                    assert at['penalty'] == 0.0
                    assert np.allclose(at['g'], center['g'], atol=1e-10)
                    x, h = x_k + np.array([0.03, -0.02]), 1e-6
                    m = model(x, True)
                    assert m['penalty'] > 0.0
                    fd = [(model(x + h * e, False)['f'] - model(x - h * e, False)['f']) / (2.0 * h) for e in np.eye(2)]
                    assert np.allclose(m['g'], fd, rtol=1e-6), (m['g'], fd)
                    checked.append(True)
                return sub
            trrb._sqp_subproblem = with_gradient_check
        x_final = trrb.solve()
        print(trrb.summary())
        assert trrb.reason == "converged", trrb.reason
        assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
        assert not any("cut to" in it['message'] for it in trrb.iterations)
        first_q[mode] = trrb.iterations[0]['q']
        assert checked or mode == 'diagnostic'
    assert first_q['penalty'] < 0.8 * first_q['diagnostic'], first_q


@pytest.mark.unit_test
@pytest.mark.parametrize("constrained", [False, True])
def test_residual_limit_as_a_constraint_of_the_subproblem(monkeypatch, constrained):
    """estimate_mode='constraint': the steps reach the limit on the ROM's error and stay within it without a cut-back, the
    constraint's gradient is the derivative of its value, and the run converges to the full-order optimum."""
    cons = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])] if constrained else []
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x
    prob, op, windtunnel = _problem(monkeypatch, constrained)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=1e-2, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200, max_subproblem_iterations=50,
                                   constraints='sqp', ftol=1e-14, estimate_mode='constraint')
    subproblem, checked = trrb._sqp_subproblem, []

    def with_gradient_check(x_k, center, delta, radius):
        sub = subproblem(x_k, center, delta, radius)
        if not checked:
            model = trrb._sqp_ctx['model']
            assert model(x_k, True)['margin'] == 1.0
            x, h = x_k + np.array([0.03, -0.02]), 1e-6
            m = model(x, True)
            fd = [(model(x + h * e, False)['margin'] - model(x - h * e, False)['margin']) / (2.0 * h) for e in np.eye(2)]
            assert np.allclose(m['d_margin'], fd, rtol=1e-6), (m['d_margin'], fd)
            checked.append(True)
        return sub
    trrb._sqp_subproblem = with_gradient_check
    x_final = trrb.solve()
    print(trrb.summary())
    assert checked and trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
    ratios = [it['q'] / it['delta'] for it in trrb.iterations if 'q' in it]
    assert max(ratios) <= 1.0 + trrb.LIMIT_TOL and ratios[0] > 0.95, ratios


@pytest.mark.unit_test
def test_trial_solves_get_the_pseudo_step_limit_and_a_failure_shrinks_the_box(monkeypatch):
    """trial_max_steps applies to the trial points' full-order solves only (the start keeps the model's limit,
    which is restored after each trial); a failed trial solve sets the box to radius_shrink_failed x the step."""
    prob, op, windtunnel = _problem(monkeypatch, True)
    windtunnel.sim_model.max_newton_iterations = 400
    op.failing_solves = (1,)
    seen = []
    compute = op.compute

    def logged(inputs, outputs):
        compute(inputs, outputs)
        if not op.accepted:
            seen.append(windtunnel.sim_model.max_newton_iterations)
    monkeypatch.setattr(op, "compute", logged)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14,
                                   trial_max_steps=60, radius_shrink=0.7, radius_shrink_failed=0.25)
    trrb.solve()
    print(trrb.summary())
    assert seen[0] == 400 and set(seen[1:]) == {60}, seen
    assert windtunnel.sim_model.max_newton_iterations == 400
    first, second = trrb.iterations[0], trrb.iterations[1]
    assert first['kind'] == "full-order solve failed"
    assert second['radius'] <= 0.25 * first['step'] * (1 + 1e-12)
    assert trrb.reason == "converged", trrb.reason


@pytest.mark.unit_test
def test_estimate_and_trial_option_validation(monkeypatch):
    prob, _, windtunnel = _problem(monkeypatch, True)
    with pytest.raises(ValueError, match="estimate_mode"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', estimate_mode='off')
    with pytest.raises(ValueError, match="estimate_mode='penalty'"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', estimate_mode='penalty')
    windtunnel.derivative_mode = 'reverse'
    with pytest.raises(ValueError, match="record_rom_residual_gradient"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', estimate_mode='constraint')
    with pytest.raises(ValueError, match="radius_shrink_failed"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', radius_shrink_failed=2.0)
    with pytest.raises(ValueError, match="trial_max_steps"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', trial_max_steps=0)


def _spurious_slsqp_multipliers(monkeypatch, value=1e5):
    """SLSQP that reports a huge constraint multiplier, as near-dependent active constraints made it do on the STW."""
    import dragonfly_sim.utils.trust_region_reduced_basis as trrb_module
    real = trrb_module.minimize

    def fake(*args, **kwargs):
        result = real(*args, **kwargs)
        if np.size(getattr(result, 'multipliers', [])):
            result.multipliers = np.full_like(np.asarray(result.multipliers, dtype=float), value)
        return result
    monkeypatch.setattr(trrb_module, "minimize", fake)


def _weight_changes(lines):
    """(old, new) of every 'merit weight a -> b' line."""
    import re
    out = []
    for line in lines:
        m = re.search(r"merit weight ([\d.e+-]+) -> ([\d.e+-]+)", line)
        if m:
            out.append((float(m.group(1)), float(m.group(2))))
    return out


@pytest.mark.unit_test
def test_center_merit_weight_ignores_spurious_slsqp_multipliers(monkeypatch):
    """merit_weight_update='center' (the default) takes the weight from the least-squares multipliers of the
    full-order center, not from SLSQP's: a spurious 1e5 from SLSQP leaves it near the true multiplier, and the run
    converges to the constrained optimum."""
    _spurious_slsqp_multipliers(monkeypatch)
    prob, op, windtunnel = _problem(monkeypatch, True, equals=C_EQUALS)
    lines = []
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14, merit_weight=0.01,
                                   printer=lines.append)
    x_final = trrb.solve()
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, _equality_reference(), atol=1e-5)
    lam = float(np.abs(trrb.kkt['multipliers']).max())
    assert lam < trrb.merit_weight <= 2.0 * trrb.merit_weight_factor * lam
    assert all(b <= 10.0 * a * (1 + 1e-9) for a, b in _weight_changes(lines))


@pytest.mark.unit_test
def test_slsqp_multiplier_update_is_bounded(monkeypatch):
    """merit_weight_update='multipliers' still follows SLSQP's multipliers, but by at most merit_weight_growth per
    update and up to merit_weight_max: a spurious 1e5 takes it to the cap in steps, not in one jump to 1.5e5."""
    _spurious_slsqp_multipliers(monkeypatch)
    prob, op, windtunnel = _problem(monkeypatch, True, equals=C_EQUALS)
    lines = []
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=4, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14, merit_weight=0.5,
                                   merit_weight_update='multipliers', merit_weight_growth=4.0, merit_weight_max=20.0,
                                   printer=lines.append)
    trrb.solve()
    changes = _weight_changes(lines)
    assert changes and all(b <= 4.0 * a * (1 + 1e-9) for a, b in changes)
    assert max(b for _, b in changes) <= 20.0 and trrb.merit_weight == pytest.approx(20.0)
    assert any("capped" in line for line in lines)


@pytest.mark.unit_test
def test_center_merit_weight_comes_down_after_spurious_multipliers(monkeypatch):
    """A weight raised by spurious multipliers at the first centers comes back down (by at most merit_weight_growth
    per iteration) once it is more than merit_weight_growth times the target of the center's sound multipliers (the
    true one is 36 here: target 54), and the run converges."""
    prob, op, windtunnel = _problem(monkeypatch, True, equals=C_EQUALS)
    lines = []
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14, merit_weight=1.0,
                                   merit_weight_max=1e4, printer=lines.append)
    real, calls = trrb._kkt, []

    def spurious_first(x, center):
        out = real(x, center)
        calls.append(1)
        if len(calls) <= 3 and np.size(out['multipliers']):
            out = dict(out, multipliers=np.full_like(out['multipliers'], 1e3))
        return out
    monkeypatch.setattr(trrb, "_kkt", spurious_first)
    x_final = trrb.solve()
    changes = _weight_changes(lines)
    peak = max(b for _, b in changes)
    assert peak == pytest.approx(1000.0)                    # 1 -> 10 -> 100 -> 1000 (three spurious centers)
    assert any(b < a for a, b in changes)                   # then down: 1000 > 10 x 54
    assert all(a / b <= 10.0 * (1 + 1e-9) for a, b in changes if b < a)
    assert trrb.merit_weight == pytest.approx(100.0)        # 100 < 10 x 54: stays
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, _equality_reference(), atol=1e-5)


@pytest.mark.unit_test
@pytest.mark.parametrize("constrained", [False, True])
def test_subproblem_evaluation_budget(monkeypatch, constrained):
    """max_subproblem_evaluations bounds the ROM evaluations of every subproblem, its SLSQP runs in smaller boxes
    included; a subproblem that uses it up takes the best model merit evaluated so far, and the run still converges."""
    cons = [dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])] if constrained else []
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=cons, options=dict(ftol=1e-14, maxiter=500)).x
    prob, op, windtunnel = _problem(monkeypatch, constrained)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=100, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14,
                                   max_subproblem_evaluations=8)
    x_final = trrb.solve()
    print(trrb.summary())
    assert all(it['evaluations'] <= 8 for it in trrb.iterations)
    assert any("budget" in it['message'] for it in trrb.iterations)
    assert trrb.reason == "converged", trrb.reason
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)


@pytest.mark.unit_test
def test_merit_weight_and_budget_option_validation(monkeypatch):
    prob, _, windtunnel = _problem(monkeypatch, True)
    with pytest.raises(ValueError, match="merit_weight_growth"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', merit_weight_growth=1.0)
    with pytest.raises(ValueError, match="merit_weight_max"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', merit_weight=10.0,
                                merit_weight_max=5.0)
    with pytest.raises(ValueError, match="max_subproblem_evaluations"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp',
                                max_subproblem_evaluations=1)
    assert TrustRegionReducedBasis(prob, windtunnel, indicator='residual',
                                   constraints='sqp').merit_weight_update == 'center'


@pytest.mark.unit_test
def test_every_full_order_solve_enriches_the_rom_accepted_or_rejected(monkeypatch):
    """constraints='sqp': each converged full-order solve -- the start and every trial point, whether its step is
    then accepted or rejected -- becomes a ROM snapshot, and the run log says so with the snapshot counts; a
    failed trial solve adds none."""
    prob, op, windtunnel = _problem(monkeypatch, True)
    op.failing_solves = (2,)
    compute = op.compute

    def first_trial_worse(inputs, outputs):
        # the full-order objective at the first trial point (solve 1) is far above the model's: a rejection
        compute(inputs, outputs)
        if not op.accepted and op.n_solves == 2:
            outputs['f'] = outputs['f'] + 10.0
    monkeypatch.setattr(op, "compute", first_trial_worse)
    lines = []
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14,
                                   printer=lambda s: lines.append(s))
    trrb.solve()
    kinds = [it['kind'] for it in trrb.iterations]
    rejected = [it for it in trrb.iterations if it['kind'] == "ratio" and not it['accepted']]
    assert rejected and "full-order solve failed" in kinds, kinds
    full_order = [x for x, accepted in op.log if not accepted]
    stored = {np.asarray(s).tobytes() for s in op.snapshots}
    assert len(op.snapshots) == windtunnel.reduced_order_model.n_snapshots == op.n_solves - 1
    # every full-order design but the failed one is stored, the rejected trials included
    assert sum(x.tobytes() not in stored for x in full_order) == 1
    # the start's snapshot is stored by the problem's setup, which evaluates it
    enriched = [s for s in lines if "enriches the ROM whether the step is accepted or not" in s]
    assert len(enriched) == len(op.snapshots) - 1
    assert sum("snapshot is already stored" in s for s in lines) == 1
    assert sum("full-order solve failed: no snapshot" in s for s in lines) == 1


def _run_trial_adjoints(monkeypatch, trial_adjoints):
    """A constrained sqp run with a rejected first trial (its full-order objective raised): the full-order
    derivative evaluations by design, the trial designs (rejected and accepted) and the run."""
    prob, op, windtunnel = _problem(monkeypatch, True)
    compute, derivatives = op.compute, op.compute_derivatives
    full_order_derivatives = []

    def first_trial_worse(inputs, outputs):
        compute(inputs, outputs)
        if not op.accepted and op.n_solves == 2:
            outputs['f'] = outputs['f'] + 10.0

    def logged(inputs, outputs, d):
        derivatives(inputs, outputs, d)
        if not op.accepted:
            full_order_derivatives.append(np.asarray(inputs['x'], dtype=float).copy())
    monkeypatch.setattr(op, "compute", first_trial_worse)
    monkeypatch.setattr(op, "compute_derivatives", logged)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, max_iterations=60, max_full_order=200,
                                   max_subproblem_iterations=50, constraints='sqp', ftol=1e-14,
                                   trial_adjoints=trial_adjoints, printer=lambda s: None)
    trrb.solve()
    return trrb, op, full_order_derivatives


@pytest.mark.unit_test
def test_trial_adjoints_only_at_accepted_points(monkeypatch):
    """trial_adjoints='accepted': the full-order derivatives (adjoints) are evaluated at the start and at every
    accepted trial point, after its acceptance and without another solve, and never at a rejected one; the run
    reaches the same optimum, with the same full-order solves, as with trial_adjoints='always'."""
    lazy, op, derivs = _run_trial_adjoints(monkeypatch, 'accepted')
    rejected = [it for it in lazy.iterations if it['kind'] == "ratio" and not it['accepted']]
    assert rejected and lazy.reason == "converged", (lazy.reason, [it['kind'] for it in lazy.iterations])
    # the full-order designs in order of their first evaluation (CSDL evaluates a design more than once)
    full_order = []
    for x, accepted in op.log:
        if not accepted and not any(np.array_equal(x, y) for y in full_order):
            full_order.append(x)
    trials = full_order[1:]
    # every iteration here had a trial solve (no restorations, no 'no step')
    assert len(trials) == len(lazy.iterations), [it['kind'] for it in lazy.iterations]
    centers = [full_order[0]] + [x for x, it in zip(trials, lazy.iterations) if it['accepted']]
    derived = {x.tobytes() for x in derivs}
    assert all(x.tobytes() in derived for x in centers)
    assert not any(x.tobytes() in derived for x, it in zip(trials, lazy.iterations) if not it['accepted'])
    # each design is solved once: the re-evaluation of an accepted point for its derivatives is no new solve
    assert op.n_solves == len(full_order)

    eager, op_eager, derivs_eager = _run_trial_adjoints(monkeypatch, 'always')
    assert len(derivs_eager) > len(derivs)
    np.testing.assert_allclose(lazy.x, eager.x, atol=1e-8)
    assert lazy.n_full_order == eager.n_full_order


@pytest.mark.unit_test
def test_trial_adjoints_option_validation(monkeypatch):
    prob, _, windtunnel = _problem(monkeypatch, True)
    with pytest.raises(ValueError, match="trial_adjoints"):
        TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', trial_adjoints='never')
