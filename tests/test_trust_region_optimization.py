"""utils/trust_region_optimization.TrustRegionModelManagement on an analytic problem with a stand-in ROM:
Rosenbrock's function with an active constraint, whose 'ROM' (accepted at any eta_threshold > 0, once
there are two full-order snapshots) is a smooth but wrong model, with the gradient of its own value as
a consistent ROM's adjoint gives."""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI
from scipy.optimize import minimize

csdl = pytest.importorskip("csdl_alpha")
modopt = pytest.importorskip("modopt")

from dragonfly_sim.utils.trust_region_optimization import TrustRegionModelManagement

C_UPPER = 1.5


def exact(x):
    return (x[0] - 1.0)**2 + 10.0 * (x[1] - x[0]**2)**2


def exact_gradient(x):
    return np.array([2.0 * (x[0] - 1.0) - 40.0 * x[0] * (x[1] - x[0]**2), 20.0 * (x[1] - x[0]**2)])


def rom_error(x):
    return 0.3 * np.sin(3.0 * x[0] + 2.0 * x[1]) + 0.2 * x[0] * x[1]


def rom_error_gradient(x):
    c = 0.3 * np.cos(3.0 * x[0] + 2.0 * x[1])
    return np.array([3.0 * c + 0.2 * x[1], 2.0 * c + 0.2 * x[0]])


class _Rosenbrock(csdl.CustomExplicitOperation):
    def __init__(self, windtunnel):
        super().__init__()
        self.windtunnel = windtunnel
        # (x, ROM accepted, eta_threshold) per evaluation
        self.log = []
        self.accepted = False
        # x -> True where the 'ROM' gradient fails, as a singular reduced adjoint raises
        self.fails = lambda x: False

    def evaluate(self, x):
        self.declare_input('x', x)
        f = self.create_output('f', (1,))
        c = self.create_output('c', (1,))
        self.declare_derivative_parameters('f', 'x')
        self.declare_derivative_parameters('c', 'x')
        return f, c

    def compute(self, inputs, outputs):
        wt, rom = self.windtunnel, self.windtunnel.reduced_order_model
        x = np.asarray(inputs['x'], dtype=float)
        # as DG_windtunnel_model._solve: a re-evaluation of the design the full-order model solved last keeps
        # its solution
        repeat = wt._fom_design is not None and np.array_equal(x, wt._fom_design)
        self.accepted = rom.eta_threshold > 0.0 and rom.n_snapshots >= rom.min_snapshots and not repeat
        if not self.accepted and not repeat:
            rom.n_snapshots += 1
        wt._fom_design = None if self.accepted else x.copy()
        outputs['f'] = exact(x) + (rom_error(x) if self.accepted else 0.0)
        outputs['c'] = x[0] + x[1]
        wt.last_solve_rom_accepted = self.accepted
        wt.eval_idx += 1
        # the warm start this solve found: its 'solution' is x, flagged 1 if full order (0: a ROM's)
        self.log.append((x.copy(), self.accepted, rom.eta_threshold, wt.previous_solution))
        if not repeat:
            wt.previous_solution = np.append(x, 0.0 if self.accepted else 1.0)

    def compute_derivatives(self, inputs, outputs, derivatives):
        x = np.asarray(inputs['x'], dtype=float)
        if self.accepted and self.fails(x):
            raise ValueError("reduced adjoint: singular to working precision")
        derivatives['f', 'x'] = (exact_gradient(x) + (rom_error_gradient(x) if self.accepted else 0.0))[None, :]
        derivatives['c', 'x'] = np.array([[1.0, 1.0]])


def _problem(windtunnel, monkeypatch):
    from modopt import CSDLAlphaProblem
    from csdl_alpha.src.operations.custom import custom
    # CSDL reuses an explicit custom operation's derivatives at unchanged inputs; this one's depend on whether
    # the 'ROM' was accepted, which its input x does not show (the flow model's outputs, the state, do)
    init = custom.CustomJacOperation.__init__

    def no_jacobian_cache(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.cache_jac = False
    monkeypatch.setattr(custom.CustomJacOperation, "__init__", no_jacobian_cache)
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    x = csdl.Variable(name='x', value=np.array([-1.2, 1.0]))
    x.set_as_design_variable(lower=-2.0, upper=2.0)
    op = _Rosenbrock(windtunnel)
    f, c = op.evaluate(x)
    f.set_as_objective()
    c.set_as_constraint(upper=C_UPPER)
    recorder.stop()
    sim = csdl.experimental.JaxSimulator(recorder, gpu=False)
    return CSDLAlphaProblem(problem_name='trmm_rosenbrock', simulator=sim), op


def _windtunnel():
    return SimpleNamespace(reduced_order_model=SimpleNamespace(eta_threshold=1e-10, n_snapshots=0, min_snapshots=2),
                           last_solve_rom_accepted=False, eval_idx=0, _fom_design=None, previous_solution=None,
                           mesh=SimpleNamespace(mesh=SimpleNamespace(comm=MPI.COMM_WORLD)),
                           data_store=SimpleNamespace(trust_region_iterations=[]))


def _record_writes(monkeypatch, tmp_path, filename):
    """Run in tmp_path, and after every DataStore write read the file back: returns the list of the iteration
    counts the file held after each write (rank 0)."""
    from dragonfly_sim.utils.data_handler import DataStore
    comm = MPI.COMM_WORLD
    monkeypatch.chdir(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    counts = []
    write = DataStore.write_store_to_numpy_file

    def write_and_read_back(self, **kwargs):
        write(self, **kwargs)
        stored = DataStore()
        stored.open_dict_and_import_data(filename=filename)
        counts.append(len(stored.trust_region_iterations))
    monkeypatch.setattr(DataStore, "write_store_to_numpy_file", write_and_read_back)
    return DataStore(), counts


def _check_writes(counts, n_iterations):
    import os
    if MPI.COMM_WORLD.rank == 0:
        # one write per iteration, each holding the iterations so far, in place of the last; no partial file left
        assert counts == list(range(1, n_iterations + 1))
        assert not [f for f in os.listdir("Result_dicts") if f.endswith(".partial")]
    else:
        assert counts == []


@pytest.mark.unit_test
def test_trust_region_writes_the_data_store_after_every_iteration(monkeypatch, tmp_path):
    """data_store_file: the DataStore file is rewritten after every iteration."""
    data_store, counts = _record_writes(monkeypatch, tmp_path, "trmm.npy")
    windtunnel = _windtunnel()
    windtunnel.data_store = data_store
    prob, _ = _problem(windtunnel, monkeypatch)
    trmm = TrustRegionModelManagement(prob, windtunnel, model='rom', ftol=1e-12, max_iterations=5, delta_min=1e-10,
                                      data_store_file="trmm.npy")
    trmm.solve()
    _check_writes(counts, len(trmm.iterations))


@pytest.mark.unit_test
@pytest.mark.parametrize("model", ["rom", "fom"])
def test_trust_region_model_management_converges_to_the_full_order_optimum(model, monkeypatch):
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=[dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])],
                         options=dict(ftol=1e-14, maxiter=500)).x
    windtunnel = _windtunnel()
    prob, op = _problem(windtunnel, monkeypatch)
    trmm = TrustRegionModelManagement(prob, windtunnel, model=model, ftol=1e-12, max_iterations=100,
                                      delta_min=1e-10)
    x_final = trmm.solve()
    print(trmm.summary())
    # the ROM model is wrong by O(0.3), but corrected to first order at every center: the full-order optimum
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)
    assert trmm.reason in ("converged", "small trust region"), trmm.reason
    kinds = {it['model'] for it in trmm.iterations}
    if model == 'rom':
        # the first iteration has one snapshot: the linear model; then the corrected ROM
        assert trmm.iterations[0]['model'] == 'linear' and 'rom' in kinds
        # the subproblems never solve the full-order model, which runs at the centers and trial points only
        assert all(it['full_order_evaluations'] == 0 for it in trmm.iterations)
        assert any(accepted for _, accepted, *_ in op.log)
        # the full-order solves (centers, trial points) start from a full-order solution, never from a
        # subproblem's ROM solution
        starts = [warm for _, accepted, _, warm in op.log if not accepted and warm is not None]
        assert starts and all(warm[-1] == 1.0 for warm in starts), starts
    else:
        assert kinds == {'fom'} and not any(accepted for _, accepted, *_ in op.log)
    if MPI.COMM_WORLD.rank == 0:
        assert len(windtunnel.data_store.trust_region_iterations) == len(trmm.iterations)


@pytest.mark.unit_test
def test_trust_region_survives_failing_model_gradients(monkeypatch):
    """A 'ROM' gradient that raises in part of the design space (a singular reduced adjoint): the
    subproblems that reach it end early, at their best design or without a step, and the iteration still
    converges to the full-order optimum; a failure at the center falls back to the linear model."""
    reference = minimize(exact, [-1.2, 1.0], jac=exact_gradient, method='SLSQP', bounds=[(-2.0, 2.0)] * 2,
                         constraints=[dict(type='ineq', fun=lambda x: C_UPPER - x[0] - x[1])],
                         options=dict(ftol=1e-14, maxiter=500)).x
    windtunnel = _windtunnel()
    prob, op = _problem(windtunnel, monkeypatch)
    op.fails = lambda x: -0.9 < x[0] < 0.2
    trmm = TrustRegionModelManagement(prob, windtunnel, model='rom', ftol=1e-12, max_iterations=150,
                                      delta_min=1e-10)
    x_final = trmm.solve()
    print(trmm.summary())
    assert any("model evaluation failed" in it['message'] for it in trmm.iterations)
    assert np.allclose(x_final, reference, atol=1e-5), (x_final, reference)


@pytest.mark.unit_test
def test_trust_region_model_is_first_order_consistent_at_the_center(monkeypatch):
    """The corrected ROM model matches the full-order values and gradients at the center, though the ROM
    itself is off there."""
    windtunnel = _windtunnel()
    prob, _ = _problem(windtunnel, monkeypatch)
    trmm = TrustRegionModelManagement(prob, windtunnel, model='rom')
    x_k = np.array([0.3, -0.4])
    for x in (np.array([0.0, 0.0]), x_k):
        center = trmm._evaluate(x, 0.0, derivatives=True)
    kind, correction = trmm._model_kind(center, x_k)
    assert kind == 'rom'
    assert correction['f0'] == pytest.approx(-rom_error(x_k), rel=1e-10)
    assert np.allclose(correction['g'], -rom_error_gradient(x_k), rtol=1e-10)
    assert center['f'] == pytest.approx(exact(x_k), rel=1e-12)
