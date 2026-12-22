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
        # as DG_windtunnel_model._solve: a re-evaluation of the design the full-order model solved last
        # keeps the full-order solution
        self.fom_x = None

    def evaluate(self, x):
        self.declare_input('x', x)
        f = self.create_output('f', (1,))
        c = self.create_output('c', (1,))
        self.declare_derivative_parameters('f', 'x')
        self.declare_derivative_parameters('c', 'x')
        return f, c

    def compute(self, inputs, outputs):
        x = np.asarray(inputs['x'], dtype=float)
        eta = self.windtunnel.reduced_order_model.eta_threshold
        accepted = eta >= 1e-3 and not (self.fom_x is not None and np.array_equal(x, self.fom_x))
        self.fom_x = None if accepted else x.copy()
        f = (x[0] - 1.0)**2 + 10.0 * (x[1] - x[0]**2)**2
        outputs['f'] = f + (10.0 * eta * np.sin(37.0 * x[0] + 11.0 * x[1]) if accepted else 0.0)
        outputs['c'] = x[0] + x[1]
        self.windtunnel.last_solve_rom_accepted = accepted
        self.windtunnel.eval_idx += 1
        self.log.append((x.copy(), accepted, eta))

    def compute_derivatives(self, inputs, outputs, derivatives):
        x = np.asarray(inputs['x'], dtype=float)
        derivatives['f', 'x'] = np.array([[2.0 * (x[0] - 1.0) - 40.0 * x[0] * (x[1] - x[0]**2),
                                           20.0 * (x[1] - x[0]**2)]])
        derivatives['c', 'x'] = np.array([[1.0, 1.0]])


@pytest.mark.unit_test
def test_staged_optimization_restarts_full_order_and_tightens_eta():
    from modopt import CSDLAlphaProblem
    comm = MPI.COMM_WORLD
    windtunnel = SimpleNamespace(reduced_order_model=SimpleNamespace(eta_threshold=0.0), last_solve_rom_accepted=False,
                                 eval_idx=0, mesh=SimpleNamespace(mesh=SimpleNamespace(comm=comm)),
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
    schedule = [1e-1, 1e-2, 1e-4]
    staged = StagedROMOptimization(prob, windtunnel, schedule, ftol=1e-10, maxiter=200,
                                   turn_off_outputs=True)
    x_final = staged.solve()
    print(staged.summary())

    # the last stage never accepts the stand-in ROM: the exact optimum
    assert np.allclose(x_final, [1.0, 1.0], atol=1e-4), x_final
    reasons = [r['reason'] for r in staged.runs]
    assert "stall" in reasons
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
