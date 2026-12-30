"""Trust-region reduced-basis optimization (TR-RB) of Keil, Mechelli, Ohlberger, Schindler and Volkwein.

T. Keil, L. Mechelli, M. Ohlberger, F. Schindler, S. Volkwein, "A non-conforming dual approach for adaptive
trust-region reduced basis approximation of PDE-constrained parameter optimization", ESAIM: M2AN 55 (2021),
Algorithm 1 (arXiv:2006.09297), after Qian, Grepl, Veroy and Willcox (SISC 2017). The model function of
iteration k is the ROM itself, m_k(mu) = J_r^(k)(mu), whose basis is enriched with the full-order state and
adjoints at every iterate; the trust region is not a ball in the design space but the set where the ROM's
estimated relative error is small,

    q_k(mu) = Delta_J(mu) / |J_r^(k)(mu)| <= delta_k,

which the subproblem (a projected BFGS method on the ROM within the design bounds) enforces by backtracking:
each step mu(j) = P(mu + kappa^j d) is the first that satisfies the Armijo condition

    J_r(mu(j)) - J_r(mu) <= -(kappa_arm / kappa^j) |mu(j) - mu|^2

and q(mu(j)) <= delta. The subproblem stops when its projected gradient is below tau_sub or when it reaches
beta2 delta <= q <= delta (30a-b); its first step, along the negative gradient, is the approximate generalized
Cauchy point mu_AGC. The full-order model is evaluated at the result mu_{k+1} (the enrichment), and the step
is accepted on the sufficient decrease condition J(mu_{k+1}) <= J_r^(k)(mu_AGC) (lines 4-24 of Algorithm 1);
delta grows by 1/beta1 when rho = (J(mu_k) - J(mu_{k+1})) / (J_r(mu_k) - J_r(mu_{k+1})) >= eta_rho and
shrinks by beta1 on a rejection. The iteration stops when the full-order first-order criticality
|mu - P(mu - grad J(mu))| is below tau_FOC (the full-order gradient comes with the enrichment).

Adaptations, all printed in the run log:

- Output constraints. The paper treats bound constraints only (the projection P). The objective and
  inequality constraints c_lower <= c <= c_upper of a modopt problem enter as the Powell-Hestenes-Rockafellar
  augmented Lagrangian (AugmentedLagrangian), whose minimization over the bounds is the TR-RB problem; the
  multipliers and the penalty are updated as in Nocedal and Wright, Numerical Optimization, Algorithm 17.4,
  whenever the full-order criticality at a center is below the current tolerance omega. The augmented
  Lagrangian of the ROM's outputs is the model function; it is exact where the ROM is.
- The error estimate. For RANS there is no rigorous bound. indicator='ncd' uses the shape of the paper's
  bound for the NCD-corrected output (Prop. 2.5), ||r_pr|| ||r_du|| per output, from the dual-corrected ROM
  (DG_windtunnel_model.rom_output_estimates), combined over the outputs with the augmented Lagrangian's
  weights |dl/dy|; indicator='residual' uses the ROM's relative residual eta times |l|. Either is calibrated
  online: at every full-order trial point the observed error |l(mu) - l_r(mu)| of the model is divided by the
  raw estimate there, and the estimate is multiplied by the largest of the last `calibration_window` ratios
  (1 before the first). With an estimate that is not a bound, a "certified" step (line 4 of Algorithm 1) is
  still rejected if the full-order merit increased; the full-order value is computed there anyway.
- ROM warm start. Every ROM evaluation in a subproblem starts from the center's full-order solution, so that
  the model is a function of the design alone (not of the order of the evaluations).
- A ROM with freeze_basis=True builds its basis at the center, by the first evaluation of each subproblem,
  and keeps it through the subproblem.
- A ROM with test_space='frozen' (core/reduced_order_model.py) is frozen at the center by the first
  evaluation of each subproblem: the model is then exact in value and gradient at the center (the frozen
  dual), and its gradient is the exact derivative of its values throughout the subproblem.

Two departures from Algorithm 1, as options:

- acceptance='ratio' accepts a step on rho >= eta_accept (the classical trust-region test) instead of the
  sufficient decrease condition J(mu_{k+1}) <= J_r(mu_AGC), which rejects real decreases that fall short of
  the AGC point's model value; line 11 and the certified acceptance (line 4) are then not used.
- constraints='sqp' replaces the augmented Lagrangian: the subproblem is SLSQP on the ROM's objective and
  constraints, first-order corrected at the center (exact there with the enrichment; the correction keeps
  it so when the basis truncates), within the design bounds and the box |mu - mu_k|_inf <= r_k. Its
  result is then cut back along the step, mu_k + kappa^j s, to the first point where q <= delta: the step,
  if the model's L1 merit phi = f + merit_weight * (constraint violations) there is below the center's.
  SLSQP's result can be above it (at its iteration limit, trading feasibility for the objective
  differently): SLSQP then runs again in a box of beta1 times its step, and after the last such attempt the
  step is the lowest model merit among the subproblem's evaluations within the trust region (not before:
  the lowest of many model values favours the model's largest errors). The full-order model is evaluated (and the
  ROM enriched) at the step, and rho of the L1 merit decides (acceptance='ratio'). delta changes as in
  Algorithm 1 (not without a step: the model was not tested); the box radius r_k grows by radius_expand
  (default 2) when rho >= radius_expand_rho and the step reached it, and becomes radius_shrink times the step on a rejection (both
  default to delta's eta_rho and beta1). With radius_scaling='gradient' the box is |s_i| <= r_k w_i, with
  per-variable weights from the center's full-order gradients (the class docstring), set at every center.
  SLSQP gets the equality constraints as equalities. The merit weight follows the constraint multipliers
  (merit_weight_update='center': the least-squares multipliers at the full-order center), by a bounded factor per
  iteration: the L1 merit is exact only above the largest one, and below it a step that closes a violation raises
  the merit. max_subproblem_evaluations bounds the ROM evaluations of a subproblem. The iteration stops on a first-order test of
  the full-order center (its gradients are exact): the projected gradient of the Lagrangian, with
  least-squares multipliers of the active constraints, below tau_foc and the violation below feasibility_tol.
  At an infeasible center without a step a restoration step (the shortest step to the model's constraints)
  is tried; after max_no_step iterations without a step the run stops and reports that test's values.
  estimate_mode='diagnostic' drops the cut-back to q <= delta (the estimate is still calibrated and reported),
  leaving the step to rho and the box. A failed full-order solve at a trial point shrinks the box by
  radius_shrink_failed, and trial_max_steps limits the pseudo-transient steps of those solves.
"""
import contextlib

import numpy as np
from scipy.optimize import minimize

from dragonfly_sim.utils.trust_region_optimization import TrustRegionModelManagement


class _ModelFailed(Exception):
    """A ROM evaluation in an SLSQP subproblem failed (constraints='sqp')."""


class _BudgetExhausted(_ModelFailed):
    """The subproblem's ROM-evaluation budget (max_subproblem_evaluations) is used up (constraints='sqp')."""


class AugmentedLagrangian:
    """
    The Powell-Hestenes-Rockafellar augmented Lagrangian of a scaled objective f and inequality constraints
    c_lower <= c <= c_upper, each finite bound as g_i(c) >= 0 (g = c - c_lower, c_upper - c):

        l(f, c) = f + sum_i phi(g_i),    phi(g) = -theta g + tau g^2 / 2   if g <= theta / tau,
                                                  -theta^2 / (2 tau)      otherwise,

    continuously differentiable with dl/dg_i = -max(theta_i - tau g_i, 0); the multiplier update is
    theta_i <- max(theta_i - tau g_i, 0) (Nocedal and Wright, Numerical Optimization, 17.4). Without
    constraints l = f.
    """

    def __init__(self, c_lower, c_upper, tau):
        self.c_lower = np.ravel(np.asarray(c_lower, dtype=float))
        self.c_upper = np.ravel(np.asarray(c_upper, dtype=float))
        self._lo = np.flatnonzero(np.isfinite(self.c_lower))
        self._up = np.flatnonzero(np.isfinite(self.c_upper))
        self.tau = float(tau)
        self.theta = np.zeros(self._lo.size + self._up.size)

    @property
    def constrained(self):
        return self.theta.size > 0

    def g(self, c):
        c = np.ravel(c)
        return np.concatenate([c[self._lo] - self.c_lower[self._lo], self.c_upper[self._up] - c[self._up]])

    def _dg_dc(self, n_c):
        E = np.eye(n_c)
        return np.vstack([E[self._lo], -E[self._up]])

    def value(self, f, c):
        g = self.g(c)
        phi = np.where(g <= self.theta / self.tau, -self.theta * g + 0.5 * self.tau * g**2,
                       -self.theta**2 / (2.0 * self.tau))
        return float(f) + float(np.sum(phi))

    def output_weights(self, c):
        """dl/dc, one entry per constraint."""
        c = np.ravel(c)
        return -np.maximum(self.theta - self.tau * self.g(c), 0.0) @ self._dg_dc(c.size)

    def gradient(self, g_f, c, J):
        c, g_f = np.ravel(c), np.ravel(g_f)
        if c.size == 0:
            return g_f.copy()
        return g_f + self.output_weights(c) @ np.asarray(J, dtype=float).reshape(c.size, -1)

    def violation(self, c):
        """The largest constraint violation (scaled)."""
        return float(np.max(np.maximum(-self.g(c), 0.0), initial=0.0))

    def update_multipliers(self, c):
        self.theta = np.maximum(self.theta - self.tau * self.g(c), 0.0)


class TrustRegionReducedBasis(TrustRegionModelManagement):
    """
    TR-RB (module docstring) for a modopt CSDLAlphaProblem whose flow model is a DG_windtunnel_model with a
    ReducedOrderModel; the ROM should hold every snapshot (basis_mode='global' and a basis wider than the
    snapshots: the Lagrangian reduced basis of the paper) and accept a single one (min_snapshots=1).
    Collective: every rank runs the iteration on the same data.

    Parameters
    ----------
    indicator : 'ncd' or 'residual'
        The raw error estimate (module docstring).
    output_names, output_scales : sequences
        indicator='ncd': the windtunnel's names of the objective and the constraints, in the problem's order
        (e.g. ('D', 'L', 'M_pitch')), and the factors that scale them as the problem does.
    delta0, beta1, beta2, eta_rho, kappa, kappa_arm, tau_sub, tau_foc
        Algorithm 1's parameters (the paper's experiments: 0.1, 0.5, 0.95, 0.75, 0.5, 1e-4, 1e-8).
    feasibility_tol : float
        The largest scaled constraint violation at convergence.
    penalty0 : float
        The augmented Lagrangian's initial penalty tau (Nocedal and Wright's mu_0).
    max_subproblem_iterations, max_armijo : int
        BFGS iterations per subproblem and backtracking steps per BFGS iteration.
    max_iterations, max_full_order : int
        Trust-region iterations (subproblems) and full-order solves of new designs, at most.
    delta_min, delta_max : float
        The iteration stops when the trust region falls below delta_min; it does not grow beyond delta_max
        (the paper has no bound; an estimated relative error of 1 bounds nothing useful).
    constraints : 'augmented_lagrangian' or 'sqp'
        How the output constraints enter (module docstring).
    acceptance : 'sufficient_decrease', 'ratio' or None
        The acceptance test (module docstring); None: 'sufficient_decrease' (Algorithm 1) with the augmented
        Lagrangian, 'ratio' with constraints='sqp' (the only one there).
    eta_accept : float
        acceptance='ratio': the smallest rho that accepts a step.
    radius0, radius_max : float
        constraints='sqp': the initial and largest box radius r_k (inf-norm, scaled design variables; with
        radius_scaling='gradient' the inf-norm of the weighted step, |s_i| / w_i).
    radius_scaling : None or 'gradient'
        constraints='sqp': None, one box radius r_k for every design variable; 'gradient', per-variable box
        half-widths r_k w_i, set at every center from its full-order gradients: w_i = median(s) / s_i, with
        s_i the 2-norm of column i of [grad f; dc/dx] (scaled), clipped to [1 / radius_weight_clip,
        radius_weight_clip]. The box then admits about the same first-order output change along every
        variable: the insensitive variables (on the STW the planform) get the larger half-widths.
    radius_weight_clip : float
        radius_scaling='gradient': the largest ratio of a weight to the median weight (and of the median to
        a weight).
    radius_expand_rho, radius_shrink : float or None
        constraints='sqp': an accepted step with rho >= radius_expand_rho that reached the box multiplies r_k
        by radius_expand (at most radius_max); a rejected one (or no step) sets it to radius_shrink times the
        step (times r_k). None: eta_rho and beta1, the factors of delta.
    radius_expand : float
        constraints='sqp': the factor r_k grows by after a good step that reached the box (default 2; > 1).
    merit_weight, ftol : float
        constraints='sqp': the L1 merit's (initial) constraint weight, and SLSQP's ftol.
    merit_weight_update : 'center', 'multipliers' or None
        constraints='sqp': how the merit weight follows the constraint multipliers, so that the L1 merit is exact
        (below the largest multiplier its minimum is infeasible, and a step that closes a violation can raise it).
        'center' (default): at every center, toward merit_weight_factor times the largest least-squares
        multiplier of the first-order test (the full-order gradients at the center), up or down.
        'multipliers': up only, toward merit_weight_factor times the largest multiplier SLSQP returns for the
        model constraints; near-dependent active constraints can make those spurious (8.6e4 on the STW, which
        took the weight to its cap and stalled the run at a feasible, non-stationary design). Either way the
        weight changes by at most a factor merit_weight_growth per update, stays within [its initial value,
        merit_weight_max], and only comes down when it is more than merit_weight_growth times the target.
        None keeps merit_weight fixed.
    merit_weight_factor, merit_weight_growth, merit_weight_max : float
        The margin over the largest multiplier, the largest change per update, and the cap.
    max_subproblem_evaluations : int or None
        constraints='sqp': the ROM evaluations of one subproblem, at most, counted over its SLSQP runs in smaller
        boxes and the cut-back (a restoration step gets a budget of its own). When it is used up SLSQP stops, and
        the step is the lowest model merit evaluated within the trust region below the center's (or none).
        None: no limit.
    tau_foc, active_eps : float
        Also constraints='sqp': the stopping test is first order on the full-order center. Its multipliers
        come from a least-squares fit of the objective gradient by the gradients of the equality constraints
        and of the inequality constraints within active_eps of their bound (or violated), nonnegative for the
        inequalities, on the variables more than active_eps (scaled) from their bounds; the stationarity
        residual is the largest entry of the gradient of the Lagrangian, projected on the bounds, over
        max(1, |grad f|_inf). The run converges when it is at most tau_foc and the violation at most
        feasibility_tol.
    restoration : bool
        constraints='sqp': at an infeasible center where the subproblem finds no step, try a restoration step
        (the shortest step to the model's constraints in the box), accepted if it lowers the full-order
        violation by a tenth.
    max_no_step : int
        constraints='sqp': stop after this many consecutive iterations without a step (and without a successful
        restoration), with the first-order test's result as the reason.
    radius_min : float
        constraints='sqp': an iteration without a step does not shrink the box below this (rejections still
        do: they tested the model).
    radius_shrink_failed : float or None
        constraints='sqp': after a failed full-order solve at a trial point the box becomes this times the step
        (None: radius_shrink). A failure says the step went where the flow solver cannot follow, not only that
        the model erred.
    trial_max_steps : int or None
        constraints='sqp': the pseudo-transient step limit (the flow model's max_newton_iterations) of the
        full-order solves at trial and restoration points, so that a solve that will not converge fails early;
        the start keeps the model's own limit. None: no change.
    trial_adjoints : 'always' or 'accepted'
        constraints='sqp': whether the full-order solve at a trial (or restoration) point also computes the full-order
        adjoints and gradients ('always'), or only its values, the derivatives following when the point is accepted
        as the next center ('accepted'): a re-evaluation of the design the full-order model solved last restarts from
        its own converged solution (no Newton steps, no second snapshot), and its derivatives are the adjoint solves
        and the frozen duals of the new center. A rejected trial point needs only its values (rho, the calibration,
        the snapshot); on the STW its adjoints took ~35% of the run time.
    estimate_mode : 'bound', 'penalty', 'constraint' or 'diagnostic'
        constraints='sqp': 'bound' (Algorithm 1) cuts the step back to q <= delta and stops when delta falls
        below delta_min. 'penalty' (indicator='residual') adds |l_k| q^2 / (2 delta)
        to the subproblem's objective instead, q = effectivity x eta the calibrated relative error of the model and
        l_k the merit at the center: a soft trust region in the ROM's residual, which the subproblem's optimizer sees
        in values and gradients. It is zero with a zero gradient at the center, where the ROM is exact, so the model
        stays first-order consistent there; rho compares the full-order decrease with the model's without the term.
        delta is an error the term should start to oppose, near the merit decrease of a step (0.01), and delta_max
        keeps it there; a merit that goes to 0 needs a delta that may grow. 'constraint' (the same requirements)
        gives the subproblem's optimizer q <= delta as a nonlinear constraint, after Zahr and Farhat (IJNME 2015),
        and the step has to satisfy it (to LIMIT_TOL). 'diagnostic' keeps calibrating and
        reporting the estimate and delta but lets rho and the box alone set the step. On the STW the calibrated
        effectivity of the residual indicator swung between 2e3 and 9e3, so the cut-back was close to arbitrary.
    data_store_file : str or None
        Write the DataStore after every iteration, as TrustRegionModelManagement.
    """

    MAX_AL_UPDATES = 5
    # constraints='sqp': SLSQP solves per subproblem in successively smaller boxes, at most 1 + this
    MAX_BOX_SHRINKS = 3
    # estimate_mode='constraint': a step may exceed delta by this fraction (an SQP iterate approaches a curved
    # constraint from outside)
    LIMIT_TOL = 0.05

    def __init__(self, prob, windtunnel, indicator='ncd', output_names=None, output_scales=None, delta0=0.1,
                 beta1=0.5, beta2=0.95, eta_rho=0.75, kappa=0.5, kappa_arm=1e-4, tau_sub=1e-8, tau_foc=1e-4,
                 feasibility_tol=1e-5, penalty0=10.0, max_subproblem_iterations=20, max_armijo=20,
                 max_iterations=40, max_full_order=80, delta_min=1e-8, delta_max=1.0, calibration_window=3,
                 active_eps=1e-3, constraints='augmented_lagrangian', acceptance=None, eta_accept=0.1,
                 radius0=0.25, radius_max=2.0, radius_scaling=None, radius_weight_clip=10.0,
                 radius_expand_rho=None, radius_shrink=None, radius_expand=2.0, merit_weight=10.0, ftol=1e-6,
                 merit_weight_update='center', merit_weight_factor=1.5, merit_weight_growth=10.0,
                 merit_weight_max=100.0, max_subproblem_evaluations=None, restoration=True,
                 max_no_step=2, radius_min=1e-4, radius_shrink_failed=None, trial_max_steps=None,
                 estimate_mode='bound', trial_adjoints='always', data_store_file=None, printer=print):
        super().__init__(prob, windtunnel, model='rom', delta0=delta0, delta_max=delta_max, delta_min=delta_min,
                         eta_accept=eta_accept, merit_weight=merit_weight, subproblem_maxiter=max_subproblem_iterations,
                         ftol=ftol, max_iterations=max_iterations, max_full_order=max_full_order,
                         data_store_file=data_store_file, printer=printer)
        if indicator not in ('ncd', 'residual'):
            raise ValueError("indicator must be 'ncd' or 'residual', got {!r}".format(indicator))
        if indicator == 'ncd' and (output_names is None or output_scales is None):
            raise ValueError("indicator='ncd' needs output_names and output_scales")
        if constraints not in ('augmented_lagrangian', 'sqp'):
            raise ValueError("constraints must be 'augmented_lagrangian' or 'sqp', got {!r}".format(constraints))
        if acceptance is None:
            acceptance = 'ratio' if constraints == 'sqp' else 'sufficient_decrease'
        if acceptance not in ('sufficient_decrease', 'ratio'):
            raise ValueError("acceptance must be 'sufficient_decrease' or 'ratio', got {!r}".format(acceptance))
        if constraints == 'sqp' and acceptance != 'ratio':
            raise ValueError("constraints='sqp' has no AGC point: it needs acceptance='ratio'")
        self.constraints = constraints
        self.acceptance = acceptance
        self.radius0, self.radius_max = radius0, radius_max
        if radius_scaling not in (None, 'gradient'):
            raise ValueError("radius_scaling must be None or 'gradient', got {!r}".format(radius_scaling))
        if not radius_weight_clip >= 1.0:
            raise ValueError("radius_weight_clip must be at least 1, got {!r}".format(radius_weight_clip))
        self.radius_scaling = radius_scaling
        self.radius_weight_clip = float(radius_weight_clip)
        self.radius_expand_rho = eta_rho if radius_expand_rho is None else float(radius_expand_rho)
        self.radius_shrink = beta1 if radius_shrink is None else float(radius_shrink)
        if not 0.0 < self.radius_shrink < 1.0:
            raise ValueError("radius_shrink must be in (0, 1), got {!r}".format(self.radius_shrink))
        self.radius_expand = float(radius_expand)
        if not self.radius_expand > 1.0:
            raise ValueError("radius_expand must be > 1, got {!r}".format(radius_expand))
        # per-variable box weights w_i (radius_scaling='gradient'; ones otherwise), set at every center
        self.radius_weights = None
        if merit_weight_update not in (None, 'center', 'multipliers'):
            raise ValueError("merit_weight_update must be None, 'center' or 'multipliers', got {!r}".format(
                merit_weight_update))
        if not merit_weight_factor >= 1.0:
            raise ValueError("merit_weight_factor must be at least 1, got {!r}".format(merit_weight_factor))
        if not merit_weight_growth > 1.0:
            raise ValueError("merit_weight_growth must exceed 1, got {!r}".format(merit_weight_growth))
        if not merit_weight_max >= merit_weight:
            raise ValueError("merit_weight_max ({!r}) is below merit_weight ({!r})".format(merit_weight_max,
                                                                                        merit_weight))
        if max_subproblem_evaluations is not None and int(max_subproblem_evaluations) < 2:
            raise ValueError("max_subproblem_evaluations must be at least 2, got {!r}".format(
                max_subproblem_evaluations))
        self.merit_weight_update = merit_weight_update
        self.merit_weight_factor = float(merit_weight_factor)
        self.merit_weight_growth = float(merit_weight_growth)
        self.merit_weight_max = float(merit_weight_max)
        self.merit_weight_min = float(merit_weight)
        self.max_subproblem_evaluations = None if max_subproblem_evaluations is None else int(max_subproblem_evaluations)
        # the ROM evaluations allowed so far in this iteration (None: no limit), and whether it was reached
        self._eval_budget = None
        self._budget_hit = False
        self.restoration = bool(restoration)
        self.max_no_step = int(max_no_step)
        self.radius_min = float(radius_min)
        self.radius_shrink_failed = self.radius_shrink if radius_shrink_failed is None else float(radius_shrink_failed)
        if not 0.0 < self.radius_shrink_failed < 1.0:
            raise ValueError("radius_shrink_failed must be in (0, 1), got {!r}".format(self.radius_shrink_failed))
        if trial_max_steps is not None and int(trial_max_steps) < 1:
            raise ValueError("trial_max_steps must be positive, got {!r}".format(trial_max_steps))
        self.trial_max_steps = None if trial_max_steps is None else int(trial_max_steps)
        if estimate_mode not in ('bound', 'penalty', 'constraint', 'diagnostic'):
            raise ValueError("estimate_mode must be 'bound', 'penalty', 'constraint' or 'diagnostic', got {!r}".format(
                estimate_mode))
        if estimate_mode in ('penalty', 'constraint'):
            if constraints != 'sqp' or indicator != 'residual':
                raise ValueError("estimate_mode={!r} needs constraints='sqp' and indicator='residual'".format(estimate_mode))
            if getattr(windtunnel, 'derivative_mode', 'forward') != 'forward' and \
                    not getattr(windtunnel, 'record_rom_residual_gradient', False):
                raise ValueError("estimate_mode={!r} needs a windtunnel model with derivative_mode='forward', or with "
                                 "record_rom_residual_gradient set before its graph is built".format(estimate_mode))
            windtunnel.record_rom_residual_gradient = True
        self.estimate_mode = estimate_mode
        if trial_adjoints not in ('always', 'accepted'):
            raise ValueError("trial_adjoints must be 'always' or 'accepted', got {!r}".format(trial_adjoints))
        self.trial_adjoints = trial_adjoints
        # the first-order test at the last center (constraints='sqp'): dict(residual, violation, multipliers)
        self.kkt = None
        self.indicator = indicator
        self.output_names = None if output_names is None else list(output_names)
        self.output_scales = None if output_scales is None else np.asarray(output_scales, dtype=float)
        self.beta1, self.beta2, self.eta_rho = beta1, beta2, eta_rho
        self.kappa, self.kappa_arm = kappa, kappa_arm
        self.tau_sub, self.tau_foc = tau_sub, tau_foc
        self.feasibility_tol = feasibility_tol
        self.penalty0 = penalty0
        self.max_subproblem_iterations = max_subproblem_iterations
        self.max_armijo = max_armijo
        self.calibration_window = calibration_window
        self.active_eps = active_eps
        p = prob
        constrained = getattr(p, "constrained", False)
        self.al = AugmentedLagrangian(p.c_lower if constrained else [], p.c_upper if constrained else [], penalty0)
        if hasattr(self.rom, 'set_parameter_steps'):
            # the box is the same in every scaled variable
            self.rom.set_parameter_steps(1.0 / np.asarray(getattr(p, 'x_scaler', 1.0), dtype=float))
        # observed / raw estimate at the full-order trial points (calibration)
        self.ratios = []
        self.effectivity = 1.0
        self._cache = {}
        self._counts = dict(evals=0, full_order=0, failures=0)

    # -- evaluations ---------------------------------------------------------------------------
    def _bounds(self):
        p = self.prob
        n = np.size(p.x0)
        lower = np.where(np.isfinite(p.x_lower), p.x_lower, -np.inf) if p.x_lower is not None else np.full(n, -np.inf)
        upper = np.where(np.isfinite(p.x_upper), p.x_upper, np.inf) if p.x_upper is not None else np.full(n, np.inf)
        return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)

    def _merit(self, out):
        """(l, grad l) of an evaluation under the current augmented Lagrangian (grad None without
        derivatives)."""
        l = self.al.value(out['f'], out['c'])
        grad = self.al.gradient(out['g'], out['c'], out['J']) if 'g' in out else None
        return l, grad

    def _criticality(self, x, grad):
        lower, upper = self._bounds()
        return float(np.linalg.norm(x - np.clip(x - grad, lower, upper)))

    @contextlib.contextmanager
    def _rom_skipped(self):
        """A full-order evaluation does not try the ROM first (it would be rejected anyway)."""
        before = self.rom.min_snapshots
        self.rom.min_snapshots = np.iinfo(np.int64).max
        try:
            yield
        finally:
            self.rom.min_snapshots = before

    def _full_order(self, x, warm_start, required=False, derivatives=True):
        """The full-order values and gradients (derivatives=False: values only, _full_order_derivatives adds the
        gradients) at x, from the full-order solution warm_start (None: the windtunnel's): the enrichment of the
        ROM with the state snapshot there. Where the solve fails (_full_order_failed) and its adjoints fail with
        it (e.g. the linear solve at a stalled state), the values are nan and there are no gradients, unless
        required (the start: the error is raised)."""
        if warm_start is not None:
            self.windtunnel.previous_solution = warm_start
        before = self._snapshot_counts()
        with self._rom_skipped():
            try:
                out = self._evaluate(x, 0.0, derivatives=derivatives)
            except Exception as error:
                if required or not self._full_order_failed():
                    raise
                self.printer("TR-RB: the full-order derivatives at a failed solve failed too ({}: {})".format(
                    type(error).__name__, str(error).splitlines()[0][:160]))
                self._count(x)
                out = dict(f=np.nan, c=np.full(np.size(self.al.c_lower), np.nan), rom=False, solution=None)
        failed = self._full_order_failed()
        if failed:
            # a failed design solved again (the next subproblem can return it) is another full-order solve
            self._full_order_designs.discard(np.asarray(x, dtype=float).tobytes())
        self._report_snapshots(before, failed)
        return out

    def _trial_full_order(self, x, center):
        """The full-order solve at a trial or restoration point x (warm start: the center's solution, at most
        trial_max_steps pseudo steps), with its gradients unless trial_adjoints='accepted'."""
        with self._trial_limits():
            return self._full_order(x, center['solution'], derivatives=self.trial_adjoints == 'always')

    def _full_order_derivatives(self, x, out):
        """trial_adjoints='accepted': the gradients at an accepted trial point x whose full-order solve (out, values
        only) was the last one: the re-evaluation restarts from that converged solution, so only the adjoints (and
        the frozen duals they record) are computed. Returns out with them; out unchanged if it has them."""
        if 'g' in out:
            return out
        self.printer("TR-RB: the step is accepted: the full-order adjoints at the new center")
        with self._rom_skipped():
            full = self._evaluate(x, 0.0, derivatives=True)
        if self._full_order_failed():
            raise RuntimeError("TR-RB: the re-evaluation of the accepted trial point for its derivatives did not "
                               "converge, although its first solve did")
        moved = max(abs(full['f'] - out['f']), float(np.max(np.abs(np.asarray(full['c']) - np.asarray(out['c'])),
                                                             initial=0.0)))
        if moved > 1e-8 * max(1.0, abs(out['f'])):
            self.printer("TR-RB: the values at the re-evaluated center moved by {:.3e}".format(moved))
        return full

    def _snapshot_counts(self):
        """(the ROM's state snapshots, the MDEIM snapshots of its Jacobian hyper-reduction or None); None for
        a count the ROM does not keep."""
        n_state = getattr(self.rom, 'n_snapshots', None)
        hr = getattr(self.rom, 'jacobian_hyper_reduction', None) or getattr(self.windtunnel, 'hyper_reduction', None)
        mdeim = (getattr(hr, 'models', None) or {}).get('mdeim')
        return n_state, getattr(mdeim, 'n_snapshots', None)

    def _report_snapshots(self, before, failed):
        """Every converged full-order solve (the start, each trial point whether its step is then accepted or
        rejected, a restoration step) enriches the ROM: its state is a snapshot of the state basis and its Newton
        Jacobians are MDEIM snapshots (DG_windtunnel_model._solve); both bases are rebuilt from all of them at the
        next center. Prints the counts. A converged solve adds no snapshot only at a design whose snapshot is
        already stored (the start, which the problem's setup evaluated)."""
        (n0, m0), (n1, m1) = before, self._snapshot_counts()
        if n0 is None:
            return
        mdeim = "" if m1 is None else ", MDEIM snapshots {} -> {}".format(m0, m1)
        if failed:
            self.printer("TR-RB: the full-order solve failed: no snapshot (state snapshots {}{})".format(n1, mdeim))
        elif n1 > n0:
            self.printer("TR-RB: the full-order solution enriches the ROM whether the step is accepted or not: "
                         "state snapshots {} -> {}{}".format(n0, n1, mdeim))
        else:
            self.printer("TR-RB: the full-order solution's snapshot is already stored (state snapshots {}{})".format(
                n1, mdeim))

    def _raw_estimate(self, out, l):
        """The uncalibrated estimate of |l - l_r| at the last (ROM) evaluation, nan without one."""
        wt = self.windtunnel
        if self.indicator == 'residual':
            result = getattr(wt, 'last_rom_result', None)
            return np.nan if result is None else float(result.eta) * abs(l)
        estimates = getattr(wt, 'rom_output_estimates', None)
        if estimates is None:
            return np.nan
        if self.constraints == 'sqp':
            # the model's objective and constraints are all checked against the full-order model's
            weights = np.ones(1 + np.size(out['c']))
        else:
            weights = np.concatenate([[1.0], self.al.output_weights(out['c'])])
        return float(sum(abs(w) * s * estimates[name]
                         for w, s, name in zip(weights, self.output_scales, self.output_names)))

    def _rom_model(self, x, derivatives, center):
        """The model (the ROM's augmented Lagrangian) at x: dict with f, c, l, the raw estimate
        'estimate', and with derivatives g, J, grad; None when the evaluation failed. Every evaluation
        starts from the center's solution; cached per design within a subproblem."""
        key = np.asarray(x, dtype=float).tobytes()
        hit = self._cache.get(key)
        if hit is not None and (not derivatives or hit['grad'] is not None):
            return hit
        if self._eval_budget is not None and self._counts['evals'] >= self._eval_budget:
            self._budget_hit = True
            raise _BudgetExhausted()
        if center.get('solution') is not None:
            self.windtunnel.previous_solution = center['solution']
        try:
            out = self._evaluate(x, np.inf, derivatives, bypass_repeat=True)
            warper = getattr(self.windtunnel, 'mesh_warper', None)
            if not out['rom'] and warper is not None and warper.last_warp_reduced:
                # the full-order model solved on the reduced warp's mesh: a full-order query gets the full
                # warp, so solve again on it (a repeat of the design the full-order model solved last,
                # restarted from that solution; its snapshot is kept)
                self.printer("TR-RB: the full-order model solved a subproblem design on the reduced mesh "
                             "warp; repeating it with the full warp")
                with self._rom_skipped():
                    out = self._evaluate(x, 0.0, derivatives)
        except Exception as error:
            self.printer("TR-RB: model evaluation failed ({}: {})".format(
                type(error).__name__, str(error).splitlines()[0][:160]))
            self._counts['failures'] += 1
            return None
        self._counts['evals'] += 1
        if not out['rom']:
            self.printer("TR-RB: no ROM solution at a subproblem design; the full-order model solved it")
            self._counts['full_order'] += 1
        out['l'], out['grad'] = self._merit(out)
        if hit is not None:
            out['estimate'] = hit['estimate']
        else:
            out['estimate'] = self._raw_estimate(out, out['l'])
        if self.estimate_mode in ('penalty', 'constraint'):
            out['eta'] = float(self.windtunnel.last_rom_result.eta) if out['rom'] else np.nan
            if derivatives and out['rom']:
                out['residual_gradient'] = self._residual_gradient(x)
        out['x'] = np.array(x, dtype=float)
        self._cache[key] = out
        return out

    def _residual_gradient(self, x):
        """estimate_mode='penalty' or 'constraint': d(eta^2 / 2)/dx in the scaled design variables x, from the windtunnel's in its
        parameter vector, whose entries have to be the design variables, unscaled and in their order."""
        p = self.prob
        parameters, gradient = self.windtunnel.last_rom_residual_gradient
        scaler = np.asarray(getattr(p, 'x_scaler', 1.0), dtype=float)
        if parameters.size != np.size(x) or not np.allclose(
                (parameters + getattr(p, 'x_adder', 0.0)) * scaler, x, rtol=1e-8, atol=1e-8):
            raise ValueError("estimate_mode={!r}: the flow model's parameters are not the design variables".format(
                self.estimate_mode))
        return gradient / scaler

    def _penalty(self, out, delta, l_k, derivatives):
        """estimate_mode='penalty': (|l_k| q^2 / (2 delta), its gradient or None), q = effectivity x eta."""
        factor = abs(l_k) * self.effectivity**2 / delta
        return factor * 0.5 * out['eta']**2, factor * out['residual_gradient'] if derivatives else None

    def _q(self, m):
        """The calibrated relative error estimate of a model evaluation (inf where there is none)."""
        estimate = self.effectivity * m['estimate']
        if not np.isfinite(estimate) or m['l'] == 0.0:
            return np.inf
        return float(estimate / abs(m['l']))

    # -- the subproblem --------------------------------------------------------------------------
    def _subproblem(self, x_k, center, delta):
        """Projected BFGS on the model from x_k within q <= delta (module docstring). Returns a dict with
        x (the result), m (the model there), m0 (at x_k), agc (the model at the AGC point, None if there
        is no step), iterations and message."""
        self._cache = {}
        lower, upper = self._bounds()
        if getattr(self.rom, 'test_space', None) == 'frozen' or getattr(self.rom, 'freeze_basis', False):
            # the ROM (or its basis) is frozen at this center by its first evaluation
            # (ReducedOrderModel.request_freeze)
            self.rom.request_freeze(1.0 / np.asarray(getattr(self.prob, 'x_scaler', 1.0), dtype=float))
        m0 = self._rom_model(x_k, True, center)
        if m0 is None or m0['grad'] is None or not np.all(np.isfinite(m0['grad'])):
            return dict(x=x_k.copy(), m=m0, m0=m0, agc=None, iterations=0,
                        message="the model evaluation at the center failed")
        x, m = x_k.copy(), m0
        H = np.eye(x.size)
        agc = None
        message = "iteration limit"
        iterations = 0
        for it in range(self.max_subproblem_iterations):
            g = m['grad']
            pg = float(np.linalg.norm(x - np.clip(x - g, lower, upper)))
            if it > 0:
                if pg <= self.tau_sub:
                    message = "projected gradient {:.2e} below tau_sub".format(pg)
                    break
                q = self._q(m)
                if self.beta2 * delta <= q <= delta:
                    message = "at the trust-region boundary (q {:.3e} of delta {:.3e})".format(q, delta)
                    break
            # the eps-active bounds take a steepest-descent step, the others the BFGS step (Kelley,
            # Iterative Methods for Optimization, 5.5.3); the first step is the steepest descent (AGC)
            eps = min(self.active_eps, pg)
            active = ((x - lower <= eps) & (g > 0.0)) | ((upper - x <= eps) & (g < 0.0))
            d = -g.copy()
            if it > 0:
                free = ~active
                d[free] = -(H[np.ix_(free, free)] @ g[free])
                if float(g @ d) >= 0.0:
                    d = -g.copy()
            t, found = 1.0, None
            for _ in range(self.max_armijo + 1):
                x_j = np.clip(x + t * d, lower, upper)
                s = x_j - x
                if not np.any(s):
                    break
                m_j = self._rom_model(x_j, False, center)
                if m_j is not None and np.isfinite(m_j['l']) and \
                        m_j['l'] - m['l'] <= -(self.kappa_arm / t) * float(s @ s) and self._q(m_j) <= delta:
                    found = m_j
                    break
                t *= self.kappa
            if found is None:
                message = "no step satisfies the Armijo and trust-region conditions"
                break
            iterations = it + 1
            m_new = self._rom_model(found['x'], True, center)
            if it == 0:
                agc = found['l']
            if m_new is None or m_new['grad'] is None or not np.all(np.isfinite(m_new['grad'])):
                x, m = found['x'], found
                message = "the model gradient failed"
                break
            s, y = m_new['x'] - x, m_new['grad'] - g
            sy = float(s @ y)
            if sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
                r = 1.0 / sy
                E = np.eye(x.size) - r * np.outer(s, y)
                H = E @ H @ E.T + r * np.outer(s, s)
            x, m = m_new['x'], m_new
        return dict(x=x, m=m, m0=m0, agc=agc, iterations=iterations, message=message)

    def _sqp_model(self, x, derivatives, center, x_k, correction):
        """constraints='sqp': the ROM's values (and gradients) at x, first-order corrected at x_k, with its L1
        merit 'l' and raw estimate; raises _ModelFailed where the ROM fails. With estimate_mode='penalty' f and l include
        the residual term 'penalty'; with 'constraint' 'margin' = 1 - (q / delta)^2, with its gradient 'd_margin'."""
        out = self._rom_model(x, derivatives, center)
        if out is None or not (np.isfinite(out['f']) and np.all(np.isfinite(out['c']))) or (
                derivatives and not (np.all(np.isfinite(out['g'])) and np.all(np.isfinite(out['J'])))):
            raise _ModelFailed()
        s = np.asarray(x, dtype=float) - x_k
        penalty, d_penalty = 0.0, 0.0
        if self.estimate_mode in ('penalty', 'constraint') and not out['rom']:
            raise _ModelFailed()            # the full-order model solved it: not a value of this model
        if self.estimate_mode == 'penalty':
            penalty, d_penalty = self._penalty(out, self._subproblem_delta, self.merit(center['f'], center['c']), derivatives)
        m = dict(x=out['x'], penalty=penalty, f=penalty + out['f'] + correction['f0'] + correction['g'] @ s,
                 c=out['c'] + correction['c0'] + correction['J'] @ s, estimate=out['estimate'])
        if derivatives:
            m['g'], m['J'] = out['g'] + correction['g'] + d_penalty, out['J'] + correction['J']
        if self.estimate_mode == 'constraint':
            factor = (self.effectivity / self._subproblem_delta)**2
            m['margin'] = 1.0 - factor * out['eta']**2
            if derivatives:
                m['d_margin'] = -2.0 * factor * out['residual_gradient']
        m['l'] = self.merit(m['f'], m['c'])
        return m

    def _weights(self, n):
        return np.ones(n) if self.radius_weights is None else self.radius_weights

    def _box_step(self, s):
        """The step s in the box's norm: max_i |s_i| / w_i (the plain inf-norm without radius scaling)."""
        s = np.ravel(s)
        return float(np.max(np.abs(s) / self._weights(s.size), initial=0.0))

    def _set_radius_weights(self, center):
        """radius_scaling='gradient': the box weights w_i = median(s) / s_i from the center's full-order
        gradients (s_i: 2-norm of column i of [grad f; dc/dx]), clipped to radius_weight_clip; variables
        whose bounds pin them, or without a finite gradient, are left out of the median and get weight 1."""
        if self.radius_scaling != 'gradient':
            return
        g = np.ravel(center.get('g', np.zeros(0)))
        n = np.size(self.prob.x0)
        if g.size != n or not np.all(np.isfinite(g)):
            self.printer("TR-RB: no finite gradients at the center; the box weights stay as they were")
            return
        J = np.asarray(center.get('J', np.zeros((0, n))), dtype=float).reshape(-1, n)
        s = np.sqrt(g**2 + np.sum(J**2, axis=0))
        lower, upper = self._bounds()
        free = (upper > lower) & np.isfinite(s) & (s > 0.0)
        w = np.ones(n)
        if np.any(free):
            clip = self.radius_weight_clip
            ref = float(np.median(s[free]))
            w[free] = np.clip(ref / s[free], 1.0 / clip, clip)
        self.radius_weights = w
        q = np.percentile(w[free], [0, 50, 100]) if np.any(free) else np.ones(3)
        self.printer("TR-RB: box weights from the center's gradients: min {:.3g}, median {:.3g}, max {:.3g} "
                     "(clip {:.3g}); first entries {}".format(q[0], q[1], q[2], self.radius_weight_clip,
                                                              np.array2string(w[:min(n, 8)], precision=3)))

    def _in_trust_region(self, m, delta):
        """constraints='sqp': whether a model evaluation is inside the error-estimate trust region (always, with
        estimate_mode='diagnostic' or 'penalty')."""
        if self.estimate_mode == 'constraint':
            return self._q(m) <= (1.0 + self.LIMIT_TOL) * delta
        return self.estimate_mode != 'bound' or self._q(m) <= delta

    def _updated_region(self, delta, radius, step, rho, outcome):
        """constraints='sqp': (delta, box radius) after an iteration whose step was 'accepted' or 'rejected' on rho,
        whose full-order solve 'failed', or that found 'no step'."""
        if outcome == 'no step':
            # the model was not tested against the full-order model: delta stays, the box shrinks (not below radius_min)
            return delta, max(self.radius_shrink * radius, self.radius_min)
        if outcome == 'failed':
            return delta * self.beta1, self.radius_shrink_failed * step
        if outcome == 'rejected':
            return delta * self.beta1, self.radius_shrink * step
        # delta as in Algorithm 1; the box on its own threshold (radius_expand_rho)
        if rho >= self.eta_rho:
            delta = min(delta / self.beta1, self.delta_max)
        if rho >= self.radius_expand_rho and step >= 0.99 * radius:
            radius = min(self.radius_expand * radius, self.radius_max)
        return delta, radius

    @contextlib.contextmanager
    def _trial_limits(self):
        """trial_max_steps: the flow model's pseudo-transient step limit within the block."""
        sim = getattr(self.windtunnel, 'sim_model', None)
        if self.trial_max_steps is None or sim is None or not hasattr(sim, 'max_newton_iterations'):
            yield
            return
        before, sim.max_newton_iterations = sim.max_newton_iterations, self.trial_max_steps
        try:
            yield
        finally:
            sim.max_newton_iterations = before

    def _constraint_sets(self):
        """Boolean masks of the equality constraints (c_lower == c_upper) and of the other lower- and
        upper-bounded ones."""
        p = self.prob
        if not getattr(p, "constrained", False):
            return np.zeros(0, bool), np.zeros(0, bool), np.zeros(0, bool)
        lower, upper = np.ravel(p.c_lower).astype(float), np.ravel(p.c_upper).astype(float)
        eq = np.isfinite(lower) & np.isfinite(upper) & (lower == upper)
        return eq, np.isfinite(lower) & ~eq, np.isfinite(upper) & ~eq

    def _slsqp_constraints(self, model):
        """The model's constraints for SLSQP: the equalities as 'eq' (two opposite inequalities make the
        multipliers non-unique and SLSQP's line search fail), the rest as 'ineq' (g >= 0)."""
        p = self.prob
        eq, lo, hi = self._constraint_sets()
        out = []
        if np.any(eq):
            out.append(dict(type='eq', fun=lambda x: (model(x, False)['c'] - p.c_lower)[eq],
                            jac=lambda x: model(x, True)['J'][eq]))
        if np.any(lo) or np.any(hi):
            out.append(dict(type='ineq',
                            fun=lambda x: np.concatenate([(model(x, False)['c'] - p.c_lower)[lo],
                                                          (p.c_upper - model(x, False)['c'])[hi]]),
                            jac=lambda x: np.vstack([model(x, True)['J'][lo], -model(x, True)['J'][hi]])))
        if self.estimate_mode == 'constraint':
            out.append(dict(type='ineq', fun=lambda x: model(x, False)['margin'],
                            jac=lambda x: model(x, True)['d_margin']))
        return out

    def _kkt(self, x, center):
        """The first-order test at a full-order center (the class docstring, tau_foc): dict(residual,
        violation, multipliers, active)."""
        from scipy.optimize import lsq_linear
        p = self.prob
        g = np.ravel(center['g']).astype(float)
        x = np.ravel(x).astype(float)
        lower, upper = self._bounds()
        eps = self.active_eps
        rows, signs = [], []
        if getattr(p, "constrained", False):
            c = np.ravel(center['c']).astype(float)
            J = np.asarray(center['J'], dtype=float).reshape(c.size, -1)
            eq, lo, hi = self._constraint_sets()
            for i in np.flatnonzero(eq):
                rows.append(J[i])
                signs.append(False)
            for i in np.flatnonzero(lo):
                if c[i] - p.c_lower[i] <= eps:
                    rows.append(J[i])
                    signs.append(True)
            for i in np.flatnonzero(hi):
                if p.c_upper[i] - c[i] <= eps:
                    rows.append(-J[i])
                    signs.append(True)
        pinned = ~(upper > lower)
        at_lower = (x - lower <= eps) & ~pinned
        at_upper = (upper - x <= eps) & ~pinned & ~at_lower
        free = ~(pinned | at_lower | at_upper)
        lam = np.zeros(len(rows))
        if rows and np.any(free):
            A = np.array(rows)
            lb = np.where(signs, 0.0, -np.inf)
            sol = lsq_linear(A[:, free].T, g[free], bounds=(lb, np.full(len(rows), np.inf)))
            lam = sol.x
        r = g - (np.array(rows).T @ lam if rows else 0.0)
        # on a bound the gradient of the Lagrangian may point out of the box (its bound multiplier)
        r = np.where(at_lower, np.minimum(r, 0.0), np.where(at_upper, np.maximum(r, 0.0), r))
        r[pinned] = 0.0
        residual = float(np.max(np.abs(r), initial=0.0) / max(1.0, float(np.max(np.abs(g), initial=0.0))))
        violation = self.al.violation(center['c']) if getattr(p, "constrained", False) else 0.0
        return dict(residual=residual, violation=violation, multipliers=lam, active=len(rows))

    def _move_merit_weight(self, lam, source, lower_too):
        """Move the merit weight toward merit_weight_factor times max |lam| (class docstring): up by at most a
        factor merit_weight_growth, down (if lower_too) only when above merit_weight_growth times the target and by
        at most that factor, within [the initial weight, merit_weight_max]. Returns whether it changed."""
        lam = np.ravel(np.asarray(lam, dtype=float))
        if lam.size == 0 or not np.all(np.isfinite(lam)):
            return False
        lam_max = float(np.max(np.abs(lam)))
        target = self.merit_weight_factor * lam_max
        w, growth = self.merit_weight, self.merit_weight_growth
        if target > w:
            new = min(target, growth * w)
        elif lower_too and w > growth * target:
            new = max(target, w / growth)
        else:
            return False
        new = min(max(new, self.merit_weight_min), self.merit_weight_max)
        if abs(new - w) <= 1e-12 * w:
            return False
        self.printer("TR-RB: merit weight {:.4g} -> {:.4g} (largest {} multiplier {:.4g}{})".format(
            w, new, source, lam_max, "; capped" if new == self.merit_weight_max and target > new else ""))
        self.merit_weight = new
        return True

    def _update_merit_weight(self, result):
        """merit_weight_update='multipliers': from SLSQP's model-constraint multipliers, up only. Returns whether
        the weight changed."""
        if self.merit_weight_update != 'multipliers' or result is None:
            return False
        return self._move_merit_weight(getattr(result, 'multipliers', np.zeros(0)), "model-constraint", False)

    def _restoration_step(self, x_k, delta, radius):
        """The shortest (box-weighted) step to the model's constraints within the box of the given radius, cut back
        to q <= delta, if the model's violation there is below the center's: (x, model there) or None. Uses the
        model of the subproblem just solved (same center and freeze)."""
        ctx = getattr(self, '_sqp_ctx', None)
        if ctx is None or not ctx['constraints']:
            return None
        model, m0 = ctx['model'], ctx['m0']
        lower, upper = self._bounds()
        w = self._weights(x_k.size)
        box_lower, box_upper = np.maximum(lower, x_k - radius * w), np.minimum(upper, x_k + radius * w)
        try:
            result = minimize(lambda x: 0.5 * float(np.sum(((x - x_k) / w)**2)), x_k, jac=lambda x: (x - x_k) / w**2,
                              method='SLSQP', bounds=list(zip(box_lower, box_upper)), constraints=ctx['constraints'],
                              options=dict(maxiter=self.subproblem_maxiter, ftol=self.ftol))
        except _ModelFailed:
            return None
        s = np.clip(result.x, box_lower, box_upper) - x_k
        if not np.any(s):
            return None
        v0 = self.al.violation(m0['c'])
        t = 1.0
        for _ in range(self.max_armijo + 1):
            try:
                m = model(x_k + t * s, False)
            except _ModelFailed:
                m = None
            if m is not None and self._in_trust_region(m, delta):
                return (m['x'], m) if self.al.violation(m['c']) < v0 else None
            t *= self.kappa
        return None

    def _minimize_in_box(self, model, x_k, box_lower, box_upper, constraints):
        """constraints='sqp': one minimization of the model from x_k within the box and the constraints (SciPy form),
        by SLSQP. Returns SciPy's result (x, nit, success, message). A subclass can use another optimizer."""
        return minimize(lambda x: model(x, False)['f'], x_k, jac=lambda x: model(x, True)['g'], method='SLSQP',
                        bounds=list(zip(box_lower, box_upper)), constraints=constraints,
                        options=dict(maxiter=self.subproblem_maxiter, ftol=self.ftol))

    def _sqp_subproblem(self, x_k, center, delta, radius):
        """constraints='sqp' (module docstring): SLSQP on the corrected ROM within the box of the given radius,
        then cut back to q <= delta; the step is that point if its model merit is below the center's, else SLSQP
        runs again in a box of beta1 times its step, at most MAX_BOX_SHRINKS times, and after the last the step is
        the lowest model merit evaluated within the trust region below the center's.
        Returns a dict with x (x_k: no step), m (the model there), iterations (SLSQP's), radius (the last box's),
        uncut (the step is SLSQP's converged result within the box and the trust region), stationary (no step,
        and SLSQP converged within the box: the center is a stationary point of the model) and message."""
        self._cache = {}
        self._subproblem_delta = delta
        p = self.prob
        lower, upper = self._bounds()
        if getattr(self.rom, 'test_space', None) == 'frozen' or getattr(self.rom, 'freeze_basis', False):
            self.rom.request_freeze(1.0 / np.asarray(getattr(self.prob, 'x_scaler', 1.0), dtype=float))
        at = self._rom_model(x_k, True, center)
        if at is None or not np.all(np.isfinite(at['g'])):
            return dict(x=x_k.copy(), m=None, iterations=0, radius=radius, stationary=False, uncut=False,
                        message="the model evaluation at the center failed")
        if self.estimate_mode == 'constraint':
            # the ROM's residual at the center is the full-order solve's: a smaller limit has no feasible point
            self._subproblem_delta = delta = max(delta, 2.0 * self._q(at))
        correction = dict(f0=center['f'] - at['f'], c0=center['c'] - at['c'], g=center['g'] - at['g'],
                          J=center['J'] - at['J'])
        self.printer("TR-RB: first-order correction at the center: value {:.3e} (objective), {} (constraints); "
                     "gradient {:.3e} of {:.3e} (objective, 2-norm), constraint Jacobian {:.3e} of {:.3e} "
                     "(Frobenius)".format(correction['f0'], np.array2string(correction['c0'], precision=3),
                                          np.linalg.norm(correction['g']), np.linalg.norm(center['g']),
                                          np.linalg.norm(correction['J']), np.linalg.norm(center['J'])))

        def model(x, derivatives):
            return self._sqp_model(x, derivatives, center, x_k, correction)
        try:
            m0 = model(x_k, True)
        except _ModelFailed:
            return dict(x=x_k.copy(), m=None, iterations=0, radius=radius, stationary=False, uncut=False,
                        message="the model evaluation at the center failed")
        constraints = self._slsqp_constraints(model)
        self._sqp_ctx = dict(model=model, m0=m0, constraints=constraints)
        iterations, message, stationary = 0, "", False
        weights = self._weights(x_k.size)
        for attempt in range(self.MAX_BOX_SHRINKS + 1):
            box_lower, box_upper = np.maximum(lower, x_k - radius * weights), np.minimum(upper, x_k + radius * weights)
            success = False
            try:
                result = self._minimize_in_box(model, x_k, box_lower, box_upper, constraints)
                x_s, note = np.clip(result.x, box_lower, box_upper), str(result.message)
                iterations += int(result.nit)
                success = bool(result.success)
                if self._update_merit_weight(result):
                    # the comparisons below and the predicted decrease use the new weight
                    m0['l'] = self.merit(m0['f'], m0['c'])
            except _BudgetExhausted:
                # the evaluations so far are the candidates (the fallback below)
                x_s, note = x_k.copy(), "the ROM-evaluation budget ({}) is used up".format(self._eval_budget)
            except _ModelFailed:
                # every rank fails alike: the evaluations so far are the candidates
                x_s, note = x_k.copy(), "a model evaluation failed"
            s = x_s - x_k
            step_s = self._box_step(s)
            inside = step_s < radius * (1.0 - 1e-6)
            # the trust region: SLSQP's step cut back to the first point with q <= delta
            cut = None
            if np.any(s):
                t = 1.0
                for _ in range(self.max_armijo + 1):
                    try:
                        m = model(x_k + t * s, False)
                        if self._in_trust_region(m, delta):
                            cut = (t, m)
                            break
                    except _ModelFailed:
                        pass
                    t *= self.kappa
            if cut is not None and cut[1]['l'] < m0['l']:
                uncut = success and inside and cut[0] == 1.0
                if cut[0] < 1.0:
                    note += "; cut to {:.3g} of the step (q {:.3e} of delta {:.3e})".format(cut[0], self._q(cut[1]),
                                                                                         delta)
                return dict(x=cut[1]['x'], m=cut[1], iterations=iterations, radius=radius, stationary=False,
                            uncut=uncut, message=message + note)
            # the cut-back point does not decrease the model merit: a smaller box, unless SLSQP converged within it
            # (the center is then a stationary point of the model)
            stationary = success and inside
            if stationary or step_s == 0.0 or attempt == self.MAX_BOX_SHRINKS or self._budget_hit:
                message += note + ("; the ROM-evaluation budget ({}) is used up".format(self._eval_budget)
                                   if self._budget_hit and "budget" not in note else "")
                break
            radius = self.beta1 * step_s
            message += note + "; no decrease within the trust region, box radius -> {:.3e}; ".format(radius)
        if not stationary:
            # last: the lowest model merit of this subproblem's evaluations within the trust region (SLSQP's iterates,
            # the cut-back points), below the center's. Not before: the lowest of many model values favours the
            # model's largest errors
            best = None
            for out in list(self._cache.values()):
                try:
                    m = model(out['x'], False)
                except _ModelFailed:
                    continue
                if m['l'] < m0['l'] and self._in_trust_region(m, delta) and (best is None or m['l'] < best['l']):
                    best = m
            if best is not None:
                return dict(x=best['x'], m=best, iterations=iterations, radius=radius, stationary=False, uncut=False,
                            message=message + "; the lowest model merit evaluated within the trust region")
        return dict(x=x_k.copy(), m=m0, iterations=iterations, radius=radius, stationary=stationary, uncut=False,
                    message=message + "; no evaluation within the trust region decreases the model merit")

    def _solve_sqp(self):
        """solve() for constraints='sqp'."""
        x_k = np.array(self.prob.x0, dtype=float)
        center = self._full_order(x_k, None, required=True)
        delta, radius = self.delta0, self.radius0
        self.printer("TR-RB: start, SLSQP subproblems, {} indicator, delta {:.3e}, box radius {:.3e}{}, merit weight "
                     "{:.3g}{}; box grows x{:.3g} at rho >= {:.3g}, shrinks to {:.3g} of the step ({:.3g} after a failed "
                     "solve), at most {:.3g}; error estimate: {}; trial solves at most {} pseudo steps, full-order adjoints {}; "
                     "first-order tolerance {:.1e}, feasibility {:.1e}".format(
                         self.indicator, delta, radius,
                         " (gradient-scaled)" if self.radius_scaling == 'gradient' else "", self.merit_weight,
                         {None: " (fixed)",
                          'center': " (toward {:.3g} x the center's largest least-squares multiplier, at most x{:.3g} "
                                    "per iteration, within [{:.3g}, {:.3g}])",
                          'multipliers': " (raised toward {:.3g} x SLSQP's largest multiplier, at most x{:.3g} per "
                                         "update, within [{:.3g}, {:.3g}])"}[self.merit_weight_update].format(
                             self.merit_weight_factor, self.merit_weight_growth, self.merit_weight_min,
                             self.merit_weight_max)
                         + ("; at most {} ROM evaluations per subproblem".format(self.max_subproblem_evaluations)
                            if self.max_subproblem_evaluations is not None else ""),
                         self.radius_expand, self.radius_expand_rho, self.radius_shrink, self.radius_shrink_failed,
                         self.radius_max,
                         {'bound': "cuts the step to q <= delta", 'diagnostic': "diagnostic only",
                          'penalty': "a residual term in the subproblem's objective",
                          'constraint': "q <= delta as a constraint of the subproblem"}[self.estimate_mode],
                         self.trial_max_steps if self.trial_max_steps is not None else "the model's",
                         "at every trial point" if self.trial_adjoints == 'always' else "at accepted points only",
                         self.tau_foc, self.feasibility_tol))
        self._set_radius_weights(center)
        k, no_step = 0, 0
        self.reason = "iteration limit"
        while True:
            # the first-order test on the full-order center (exact gradients): the only convergence test
            self.kkt = self._kkt(x_k, center)
            violation = self.kkt['violation']
            if self.merit_weight_update == 'center':
                self._move_merit_weight(self.kkt['multipliers'], "least-squares center", True)
            if violation <= self.feasibility_tol and self.kkt['residual'] <= self.tau_foc:
                self.reason = "converged"
                self.printer("TR-RB: first-order residual {:.3e} <= {:.1e} and violation {:.3e} <= {:.1e} at the "
                             "center: converged".format(self.kkt['residual'], self.tau_foc, violation,
                                                        self.feasibility_tol))
                break
            if k >= self.max_iterations:
                break
            if self.n_full_order >= self.max_full_order:
                self.reason = "full-order budget"
                break
            k += 1
            self._counts = dict(evals=0, full_order=0, failures=0)
            radius_k = radius
            self._eval_budget, self._budget_hit = self.max_subproblem_evaluations, False
            try:
                sub = self._sqp_subproblem(x_k, center, delta, radius)
            finally:
                self._eval_budget = None
            x_t, m_t, radius = sub['x'], sub['m'], sub['radius']
            # after the subproblem: its multipliers may have raised the merit weight
            phi_k = self.merit(center['f'], center['c'])
            if m_t is not None:
                penalty = m_t.pop('penalty', 0.0)       # part of the subproblem, not of the model
                m_t['f'] -= penalty
                m_t['l'] = self.merit(m_t['f'], m_t['c'])
                if self.estimate_mode == 'penalty':
                    self.printer("TR-RB: the residual term at the subproblem's result: {:.3e} (estimated error {:.3e}, "
                                 "delta {:.3e})".format(penalty, self.effectivity * m_t['estimate'], delta))
            step = self._box_step(x_t - x_k) if x_t.size else 0.0
            base = dict(iteration=k, delta=delta, radius=radius, merit=phi_k, violation=violation,
                        subproblem_iterations=sub['iterations'], evaluations=self._counts['evals'],
                        failures=self._counts['failures'], message=sub['message'], step=step,
                        effectivity=self.effectivity, merit_weight=self.merit_weight,
                        first_order_residual=self.kkt['residual'])
            pred = phi_k - m_t['l'] if m_t is not None and step > 0.0 else np.nan
            if not (np.isfinite(pred) and pred > 0.0):
                restored = False
                if self.restoration and violation > self.feasibility_tol:
                    restored, x_k, center = self._restore(k, x_k, center, delta, radius_k, base)
                if restored:
                    no_step = 0
                    radius = radius_k
                    self._set_radius_weights(center)
                    continue
                no_step += 1
                delta, radius = self._updated_region(delta, radius, step, np.nan, 'no step')
                self._record_trrb(base, kind="no step", accepted=False)
                self.printer("TR-RB: iteration {}: no step ({}); box radius -> {:.3e}; first-order residual {:.3e}, "
                             "violation {:.3e}".format(k, sub['message'], radius, self.kkt['residual'], violation))
                if no_step >= self.max_no_step:
                    self.reason = ("no step in {} iterations at a center with first-order residual {:.3e} (tolerance "
                                   "{:.1e}) and violation {:.3e} (tolerance {:.1e})".format(
                                       no_step, self.kkt['residual'], self.tau_foc, violation, self.feasibility_tol))
                    break
                continue
            no_step = 0
            trial = self._trial_full_order(x_t, center)
            phi_t = self.merit(trial['f'], trial['c'])
            if self._full_order_failed():
                delta, radius = self._updated_region(delta, radius, step, np.nan, 'failed')
                self._record_trrb(base, kind="full-order solve failed", accepted=False, model_merit=m_t['l'],
                                  trial_merit=phi_t)
                self.printer("TR-RB: iteration {}: the full-order solve at the step ({:.3e}) failed; rejected, "
                             "delta -> {:.3e}, box radius -> {:.3e}".format(k, step, delta, radius))
            else:
                error = abs(phi_t - m_t['l'])
                # the estimate as the subproblem saw it, before this trial calibrates it
                q_t, estimate_t = self._q(m_t), self.effectivity * m_t['estimate']
                if np.isfinite(m_t['estimate']) and m_t['estimate'] > 0.0:
                    self.ratios.append(error / m_t['estimate'])
                    self.effectivity = max(self.ratios[-self.calibration_window:])
                rho = (phi_k - phi_t) / pred
                accepted = bool(np.isfinite(rho) and rho >= self.eta_accept)
                delta, radius = self._updated_region(delta, radius, step, rho, 'accepted' if accepted else 'rejected')
                self._record_trrb(base, kind="ratio", accepted=accepted, model_merit=m_t['l'], trial_merit=phi_t,
                                  rho=rho, model_error=error, estimate=estimate_t, q=q_t,
                                  trial_violation=self.al.violation(trial['c']))
                self.printer("TR-RB: iteration {}: {} SLSQP iterations, {} model evaluations ({}), step {:.3e}; "
                             "merit {:.8f} -> {:.8f} (model {:.8f}; model error {:.3e}, estimate {:.3e}; violation "
                             "{:.3e} -> {:.3e}): rho {:.3f}, {}; delta -> {:.3e}, box radius -> {:.3e}, effectivity "
                             "{:.3e}; merit weight {:.4g}, first-order residual at the center {:.3e}".format(
                                 k, sub['iterations'], self._counts['evals'], sub['message'], step,
                                 phi_k, phi_t, m_t['l'], error, estimate_t,
                                 violation, self.al.violation(trial['c']), rho,
                                 "accepted" if accepted else "rejected", delta, radius,
                                 self.effectivity, self.merit_weight, self.kkt['residual']))
                if accepted:
                    x_k, center = x_t, self._full_order_derivatives(x_t, trial)
                    self._set_radius_weights(center)
            if (self.estimate_mode == 'bound' and delta < self.delta_min) or radius < self.delta_min:
                self.reason = "small trust region"
                break
        self.x, self.fun, self.center, self.delta = x_k, center['f'], center, delta
        self.printer("TR-RB: {} after {} iterations and {} full-order solves; merit {:.8f}, objective {:.8f}, "
                     "violation {:.3e}, first-order residual {:.3e}, merit weight {:.4g}".format(
                         self.reason, k, self.n_full_order, self.merit(center['f'], center['c']), center['f'],
                         self.al.violation(center['c']), self.kkt['residual'], self.merit_weight))
        self.windtunnel.mesh.mesh.comm.Barrier()
        return x_k

    def _restore(self, k, x_k, center, delta, radius, base):
        """A restoration step at an infeasible center without a step (restoration=True): the full-order model
        at _restoration_step's point, accepted (as the new center) if it lowers the full-order violation by a
        tenth. Returns (accepted, x, center)."""
        # a budget of its own, after the subproblem's
        self._eval_budget = None if self.max_subproblem_evaluations is None else \
            self._counts['evals'] + self.max_subproblem_evaluations
        self._budget_hit = False
        try:
            found = self._restoration_step(x_k, delta, radius)
        finally:
            self._eval_budget = None
        if found is None:
            self.printer("TR-RB: iteration {}: no restoration step lowers the model's violation".format(k))
            return False, x_k, center
        x_r, m_r = found
        step = self._box_step(x_r - x_k)
        trial = self._trial_full_order(x_r, center)
        phi_t = self.merit(trial['f'], trial['c'])
        if self._full_order_failed():
            self._record_trrb(dict(base, step=step), kind="restoration failed", accepted=False,
                              model_merit=m_r['l'], trial_merit=phi_t)
            self.printer("TR-RB: iteration {}: the full-order solve at the restoration step ({:.3e}) failed".format(
                k, step))
            return False, x_k, center
        v_k, v_t = self.al.violation(center['c']), self.al.violation(trial['c'])
        accepted = bool(v_t <= 0.9 * v_k)
        self._record_trrb(dict(base, step=step), kind="restoration", accepted=accepted, model_merit=m_r['l'],
                          trial_merit=phi_t, trial_violation=v_t)
        self.printer("TR-RB: iteration {}: restoration step {:.3e}; violation {:.3e} -> {:.3e} (model {:.3e}), merit "
                     "{:.8f} -> {:.8f}: {}".format(k, step, v_k, v_t, self.al.violation(m_r['c']),
                                                   self.merit(center['f'], center['c']), phi_t,
                                                   "accepted" if accepted else "rejected"))
        return (True, x_r, self._full_order_derivatives(x_r, trial)) if accepted else (False, x_k, center)

    # -- the iteration -------------------------------------------------------------------------
    def solve(self):
        """Run the iteration; returns the final center (scaled design variables), also in self.x."""
        if self.constraints == 'sqp':
            return self._solve_sqp()
        x_k = np.array(self.prob.x0, dtype=float)
        center = self._full_order(x_k, None, required=True)
        delta = self.delta0
        tau = self.al.tau
        omega, eta_feasible = 1.0 / tau, 1.0 / tau**0.1
        self.printer("TR-RB: start, {} indicator, delta {:.3e}{}".format(
            self.indicator, delta, ", augmented Lagrangian penalty {:.3g}".format(tau) if self.al.constrained
            else ""))
        k = 0
        # augmented Lagrangian updates at the current center, at most MAX_AL_UPDATES before a trust-region
        # iteration
        updates = 0
        self.reason = "iteration limit"
        while True:
            l_k, grad_k = self._merit(center)
            foc = self._criticality(x_k, grad_k)
            violation = self.al.violation(center['c'])
            if foc <= self.tau_foc and violation <= self.feasibility_tol:
                self.reason = "converged"
                break
            if self.al.constrained and foc <= max(omega, self.tau_foc) and updates < self.MAX_AL_UPDATES:
                updates += 1
                # the augmented Lagrangian subproblem is solved to omega: update its multipliers, or its
                # penalty (Nocedal and Wright, Algorithm 17.4)
                if violation <= eta_feasible:
                    self.al.update_multipliers(center['c'])
                    eta_feasible /= self.al.tau**0.9
                    omega /= self.al.tau
                    what = "multipliers {}".format(np.array2string(self.al.theta, precision=4))
                else:
                    self.al.tau *= 10.0
                    eta_feasible, omega = 1.0 / self.al.tau**0.1, 1.0 / self.al.tau
                    what = "penalty {:.3g}".format(self.al.tau)
                self.printer("TR-RB: augmented Lagrangian criticality {:.3e}, violation {:.3e}: new {}; "
                             "tolerances omega {:.3e}, eta {:.3e}".format(foc, violation, what, omega, eta_feasible))
                continue
            if k >= self.max_iterations:
                break
            if self.n_full_order >= self.max_full_order:
                self.reason = "full-order budget"
                break
            k += 1
            updates = 0
            self._counts = dict(evals=0, full_order=0, failures=0)
            sub = self._subproblem(x_k, center, delta)
            x_t, m_t, m0, agc = sub['x'], sub['m'], sub['m0'], sub['agc']
            step = float(np.max(np.abs(x_t - x_k))) if x_t.size else 0.0
            base = dict(iteration=k, delta=delta, merit=l_k, criticality=foc, violation=violation,
                        bfgs_iterations=sub['iterations'], evaluations=self._counts['evals'],
                        failures=self._counts['failures'], message=sub['message'], step=step,
                        effectivity=self.effectivity, penalty=self.al.tau, multipliers=self.al.theta.copy())
            if agc is None:
                delta *= self.beta1
                self._record_trrb(base, kind="no step", accepted=False)
                self.printer("TR-RB: iteration {}: no step ({}); delta -> {:.3e}".format(k, sub['message'], delta))
                if delta < self.delta_min:
                    self.reason = "small trust region"
                    break
                continue
            estimate_t = self.effectivity * m_t['estimate']
            l_r_t, l_r_k = m_t['l'], m0['l']
            ratio_test = self.acceptance == 'ratio'
            if not ratio_test and l_r_t - estimate_t > agc:
                # line 11: the model cannot satisfy the sufficient decrease condition
                delta *= self.beta1
                self._record_trrb(base, kind="rejected without a full-order solve", accepted=False,
                                  model_merit=l_r_t, agc=agc)
                self.printer("TR-RB: iteration {}: rejected (model {:.8f} - estimate {:.3e} above the AGC value "
                             "{:.8f}); delta -> {:.3e}".format(k, l_r_t, estimate_t, agc, delta))
                continue
            certified = not ratio_test and l_r_t + estimate_t < agc
            trial = self._full_order(x_t, center['solution'])
            l_t, _ = self._merit(trial)
            error = abs(l_t - l_r_t)
            if self._full_order_failed():
                # no full-order value there: a rejection, which neither calibrates nor enriches
                delta *= self.beta1
                self._record_trrb(base, kind="full-order solve failed", accepted=False, model_merit=l_r_t, agc=agc,
                                  trial_merit=l_t)
                self.printer("TR-RB: iteration {}: the full-order solve at the step ({:.3e}) failed; rejected, "
                             "delta -> {:.3e}".format(k, step, delta))
                if delta < self.delta_min:
                    self.reason = "small trust region"
                    break
                continue
            if np.isfinite(m_t['estimate']) and m_t['estimate'] > 0.0:
                self.ratios.append(error / m_t['estimate'])
                self.effectivity = max(self.ratios[-self.calibration_window:])
            pred = l_r_k - l_r_t
            rho = (l_k - l_t) / pred if pred != 0.0 else np.nan
            if ratio_test:
                accepted = bool(np.isfinite(rho) and pred > 0.0 and rho >= self.eta_accept)
            elif certified:
                # line 4, with an estimate that is not a bound: not if the full-order merit increased
                accepted = bool(l_t < l_k)
            else:
                # lines 13-24: the sufficient decrease condition with the enriched model (exact at mu_{k+1})
                accepted = bool(l_t <= agc)
            if accepted:
                if np.isfinite(rho) and rho >= self.eta_rho:
                    delta = min(delta / self.beta1, self.delta_max)
            else:
                delta *= self.beta1
            kind = "ratio" if ratio_test else "certified" if certified else "checked"
            self._record_trrb(base, kind=kind, accepted=accepted,
                              model_merit=l_r_t, agc=agc, trial_merit=l_t, rho=rho, model_error=error,
                              estimate=estimate_t, q=self._q(m_t))
            self.printer("TR-RB: iteration {}: {} BFGS iterations, {} model evaluations ({}), step {:.3e}; merit "
                         "{:.8f} -> {:.8f} (model {:.8f}, AGC {:.8f}; model error {:.3e}, estimate {:.3e}): rho {:.3f}, "
                         "{} ({}); delta -> {:.3e}, effectivity {:.3e}".format(
                             k, sub['iterations'], self._counts['evals'], sub['message'], step, l_k, l_t, l_r_t, agc,
                             error, estimate_t, rho, "accepted" if accepted else "rejected", kind, delta,
                             self.effectivity))
            if accepted:
                x_k, center = x_t, trial
            if delta < self.delta_min:
                self.reason = "small trust region"
                break
        self.x, self.fun, self.center, self.delta = x_k, center['f'], center, delta
        l_k, grad_k = self._merit(center)
        self.printer("TR-RB: {} after {} iterations and {} full-order solves; merit {:.8f}, objective {:.8f}, "
                     "criticality {:.3e}, violation {:.3e}".format(
                         self.reason, k, self.n_full_order, l_k, center['f'], self._criticality(x_k, grad_k),
                         self.al.violation(center['c'])))
        self.windtunnel.mesh.mesh.comm.Barrier()
        return x_k

    def _record_trrb(self, base, kind, accepted, **values):
        it = dict(base, eval_idx=self.windtunnel.eval_idx - 1, kind=kind, accepted=accepted,
                  full_order_total=self.n_full_order)
        it.update(values)
        self._store_iteration(it)

    def summary(self):
        """One line per iteration."""
        lines = []
        for it in self.iterations:
            lines.append("{:3d}: delta {:.2e} step {:.2e}  merit {:.8f} -> {}  rho {}  {} ({}), {} {}, {} evals, "
                         "{} full-order total".format(
                             it['iteration'], it['delta'], it['step'], it['merit'],
                             "{:.8f}".format(it['trial_merit']) if 'trial_merit' in it else "-",
                             "{:7.3f}".format(it['rho']) if 'rho' in it else "      -",
                             "accepted" if it['accepted'] else "rejected", it['kind'],
                             *((it['bfgs_iterations'], "BFGS") if 'bfgs_iterations' in it else
                               (it['subproblem_iterations'], "SLSQP")),
                             it['evaluations'], it['full_order_total']))
        return "\n".join(lines)
