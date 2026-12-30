"""utils/staged_optimization.StagedROMOptimization on an analytic problem with a stand-in ROM:
Rosenbrock's function, whose 'ROM' solutions (accepted while eta_threshold >= 1e-3) carry an
oscillating error proportional to eta that their gradient does not see, as an inaccurate ROM's."""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

csdl = pytest.importorskip("csdl_alpha")
modopt = pytest.importorskip("modopt")

from dragonfly_sim.utils.staged_optimization import StagedROMOptimization


class _Rosenbrock(csdl.CustomExplicitOperation):
    def __init__(self, windtunnel):
        super().__init__()
        self.windtunnel = windtunnel
        # (x, ROM accepted, eta_threshold) per evaluation
        self.log = []
        # the error of the ROM's objective gradient
        self.gradient_error = np.zeros(2)
        # subtracted from the ROM's objective
        self.value_error = lambda f: 0.0

    def evaluate(self, x):
        self.declare_input('x', x)
        f = self.create_output('f', (1,))
        c = self.create_output('c', (1,))
        self.declare_derivative_parameters('f', 'x')
        self.declare_derivative_parameters('c', 'x')
        return f, c

    def rom_accepted(self, x):
        """As DG_windtunnel_model._solve: a re-evaluation of the design the full-order model solved last keeps the
        full-order solution."""
        fom_x = self.windtunnel._fom_design
        return self.windtunnel.reduced_order_model.eta_threshold >= 1e-3 and not (fom_x is not None and np.array_equal(x, fom_x))

    def compute(self, inputs, outputs):
        x = np.asarray(inputs['x'], dtype=float)
        eta = self.windtunnel.reduced_order_model.eta_threshold
        accepted = self.rom_accepted(x)
        self.windtunnel._fom_design = None if accepted else x.copy()
        f = (x[0] - 1.0)**2 + 10.0 * (x[1] - x[0]**2)**2
        outputs['f'] = f + (10.0 * min(eta, 1e-1) * np.sin(37.0 * x[0] + 11.0 * x[1]) - self.value_error(f) if accepted else 0.0)
        outputs['c'] = x[0] + x[1]
        self.windtunnel.last_solve_rom_accepted = accepted
        self.windtunnel.eval_idx += 1
        self.log.append((x.copy(), accepted, eta))

    def compute_jacvec_product(self, inputs, outputs, d_inputs, d_outputs, mode):
        # not compute_derivatives: csdl keeps its Jacobians while the inputs stay the same, whichever model solved
        x = np.asarray(inputs['x'], dtype=float)
        d_inputs['x'] = np.ravel(d_outputs['f'])[0] * (exact_gradient(x) + self.rom_accepted(x) * self.gradient_error) + \
            np.ravel(d_outputs['c'])[0] * np.ones(2)


def exact_gradient(x):
    return np.array([2.0 * (x[0] - 1.0) - 40.0 * x[0] * (x[1] - x[0]**2), 20.0 * (x[1] - x[0]**2)])


def rosenbrock_problem():
    """(problem, op, windtunnel, gradients): gradients collects (x, objective gradient, ROM accepted) per gradient
    the problem returns to the optimizer."""
    from modopt import CSDLAlphaProblem
    comm = MPI.COMM_WORLD
    rom = SimpleNamespace(eta_threshold=0.0, n_snapshots=1, min_snapshots=1, discard_adjoint=lambda: None)
    windtunnel = SimpleNamespace(reduced_order_model=rom, last_solve_rom_accepted=False, last_rom_result=None,
                                 previous_solution=None, _fom_design=None, eval_idx=0, mesh=SimpleNamespace(mesh=SimpleNamespace(comm=comm)),
                                 data_store=SimpleNamespace(optimization_runs=[]))
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    x = csdl.Variable(name='x', value=np.array([-1.2, 1.0]))
    x.set_as_design_variable(lower=-2.0, upper=2.0)
    op = _Rosenbrock(windtunnel)
    f, c = op.evaluate(x)
    f.set_as_objective()
    c.set_as_constraint(lower=-3.0)
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    prob = CSDLAlphaProblem(problem_name='staged_rosenbrock', simulator=sim)
    gradients, compute = [], prob._compute_objective_gradient

    def recorded(x, *args, **kwargs):
        g = compute(x, *args, **kwargs)
        gradients.append((np.array(x), np.array(g), windtunnel.last_solve_rom_accepted))
        return g
    prob._compute_objective_gradient = recorded
    return prob, op, windtunnel, gradients


@pytest.mark.unit_test
@pytest.mark.parametrize("restart_on_stall", [True, False])
def test_staged_optimization_restarts_full_order_and_tightens_eta(restart_on_stall):
    comm = MPI.COMM_WORLD
    prob, op, windtunnel, _ = rosenbrock_problem()
    schedule = [1e-1, 1e-2, 1e-4]
    staged = StagedROMOptimization(prob, windtunnel, schedule, ftol=1e-10, maxiter=200,
                                   turn_off_outputs=True, restart_on_stall=restart_on_stall)
    x_final = staged.solve()
    print(staged.summary())

    # the last stage never accepts the stand-in ROM: the exact optimum
    assert np.allclose(x_final, [1.0, 1.0], atol=1e-4), x_final
    reasons = [r['reason'] for r in staged.runs]
    assert ("stall" in reasons) == restart_on_stall
    if not restart_on_stall:
        assert len(reasons) == len(schedule)        # one run per stage, ended by SLSQP
    # the stages in order, all of them
    stages = [r['stage'] for r in staged.runs]
    assert stages == sorted(stages) and stages[-1] == len(schedule) - 1
    # every run starts from a full-order evaluation of its start point
    forced = [entry for entry in op.log if entry[2] == 0.0]
    for run in staged.runs:
        assert any(np.array_equal(xf, run['x0']) and not accepted for xf, accepted, _ in forced)
    # and the evaluations of a run all use its stage's eta (or the forced full-order 0)
    assert {entry[2] for entry in op.log} <= set(schedule) | {0.0}
    # a stall restarts from a point the run evaluated before (its last iterate, possibly its start), not
    # from the shrunk trial point, which is never evaluated
    for i, run in enumerate(staged.runs[:-1]):
        if run['reason'] == "stall":
            nxt = staged.runs[i + 1]['x0']
            assert np.array_equal(nxt, run['x0']) or \
                any(np.array_equal(nxt, xf) for xf, _, eta in op.log if eta == run['eta'])
    if comm.rank == 0:
        assert len(windtunnel.data_store.optimization_runs) == len(staged.runs)


@pytest.mark.unit_test
def test_restart_takes_the_full_order_gradient():
    """The first gradient of every run is the full-order one, also when the run restarts from a design whose gradient
    the problem holds from the ROM's solution there."""
    prob, op, windtunnel, gradients = rosenbrock_problem()
    op.gradient_error = np.array([3.0, -2.0])
    staged = StagedROMOptimization(prob, windtunnel, [1e-2, 1e-4], ftol=1e-10, maxiter=200, turn_off_outputs=True)
    assert np.allclose(staged.solve(), [1.0, 1.0], atol=1e-4)
    assert any(r['reason'] == "stall" for r in staged.runs)
    for x, g, rom_accepted in gradients:
        np.testing.assert_allclose(g - exact_gradient(x), op.gradient_error * rom_accepted, atol=1e-10)
    for run in staged.runs:
        if run['reason'] != "no progress":
            assert any(np.array_equal(x, run['x0']) and not rom_accepted for x, _, rom_accepted in gradients)


@pytest.mark.unit_test
def test_next_stage_starts_from_the_best_full_order_design():
    """A stage without progress hands over the best design the full-order model evaluated for a gradient, also an
    iterate between two restarts."""
    prob, op, windtunnel, gradients = rosenbrock_problem()
    # after three full-order iterates a ROM whose objective is the lower the worse the design is
    accepted = op.rom_accepted
    op.rom_accepted = lambda x: accepted(x) and len(gradients) >= 3
    op.value_error = lambda f: 100.0 + 2.0 * f
    staged = StagedROMOptimization(prob, windtunnel, [1e-3, 1e-4], ftol=1e-10, maxiter=200, turn_off_outputs=True)
    assert np.allclose(staged.solve(), [1.0, 1.0], atol=1e-4)
    print(staged.summary())
    assert [r['reason'] for r in staged.runs[:2]] == ["stall", "no progress"]
    iterates = [x for x, _, rom_accepted in gradients[:3] if not rom_accepted]
    merits = [(x[0] - 1.0)**2 + 10.0 * (x[1] - x[0]**2)**2 for x in iterates]
    assert len(iterates) == 3 and np.argmin(merits) > 0
    np.testing.assert_array_equal(staged.runs[2]['x0'], iterates[np.argmin(merits)])


@pytest.mark.unit_test
def test_gradient_correction():
    """gradient_correction: with a constant error of the ROM's gradient every gradient SLSQP gets is the exact one, the
    ROM's values stay as they are, and the evaluation of the ROM at the full-order design leaves no trace."""
    prob, op, windtunnel, gradients = rosenbrock_problem()
    op.gradient_error = np.array([3.0, -2.0])
    staged = StagedROMOptimization(prob, windtunnel, [2e-3], ftol=1e-10, maxiter=200, turn_off_outputs=True,
                                   restart_on_stall=False, gradient_correction=True)
    staged.solve()
    assert any(rom_accepted for _, _, rom_accepted in gradients) and not gradients[0][2]
    for x, g, _ in gradients:
        np.testing.assert_allclose(g, exact_gradient(x), atol=1e-10)
    np.testing.assert_allclose(staged._correction[1], -op.gradient_error, atol=1e-10)
    np.testing.assert_allclose(staged._correction[2], 0.0, atol=1e-14)
    # the ROM at the full-order design (eta_threshold inf) once per such design
    assert sum(eta == np.inf for _, _, eta in op.log) == 2 * sum(not r for _, _, r in gradients) or \
        sum(eta == np.inf for _, _, eta in op.log) == sum(not r for _, _, r in gradients)
    # and the problem is itself again after the run
    assert "wrapped" not in prob.check_if_warm_and_compute_derivatives.__name__


@pytest.mark.unit_test
def test_frozen_rom_is_frozen_at_the_full_order_iterates():
    """A ROM with test_space='frozen' is frozen at the last design with full-order gradients, from its solution, once per
    such design (and number of snapshots), before SLSQP's next new design."""
    prob, op, windtunnel, gradients = rosenbrock_problem()
    rom, freezes, compute = windtunnel.reduced_order_model, [], op.compute
    rom.test_space, rom.n_snapshots = 'frozen', 0

    def solve(inputs, outputs):
        compute(inputs, outputs)
        x, accepted, eta = op.log[-1]
        if accepted and freezes and freezes[-1]['design'] is None:
            assert eta == np.inf and np.array_equal(windtunnel.previous_solution, x)
            freezes[-1]['design'] = x
        elif accepted:
            # an evaluation by SLSQP: with the ROM of the last full-order gradients
            assert eta < np.inf and np.array_equal(freezes[-1]['design'], [g[0] for g in gradients if not g[2]][-1])
            assert freezes[-1]['snapshots'] == rom.n_snapshots
        else:
            rom.n_snapshots += 1
            windtunnel.previous_solution = x.copy()
    op.compute = solve
    rom.request_freeze = lambda steps: freezes.append(dict(design=None, snapshots=rom.n_snapshots))
    staged = StagedROMOptimization(prob, windtunnel, [1e-2, 1e-4], ftol=1e-10, maxiter=200, turn_off_outputs=True)
    assert np.allclose(staged.solve(), [1.0, 1.0], atol=1e-4)
    frozen_at = [(tuple(f['design']), f['snapshots']) for f in freezes]
    assert 1 < len(frozen_at) == len(set(frozen_at))
    assert any(accepted and eta == 1e-2 for _, accepted, eta in op.log)
