"""examples/trrb_model_diagnostic.py on the TR-RB tests' enriched-Rosenbrock problem: it repeats the run's full-order
solves (the start, then each trial point, the accepted ones becoming the center), so the ROM is enriched as in the
run, and reports the model of each diagnosed iteration against the full-order model at its trial point."""
import contextlib
import importlib.util
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from dragonfly_sim.utils.trust_region_reduced_basis import TrustRegionReducedBasis

from test_trust_region_reduced_basis import _problem, exact, SQP_TAU_FOC

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "examples")


def _module():
    spec = importlib.util.spec_from_file_location("trrb_model_diagnostic",
                                                  os.path.join(EXAMPLES, "trrb_model_diagnostic.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _design(k, status, x):
    return dict(tr_iter=k, status=status, shape=[float(x[0])], alpha_deg=float(np.degrees(x[1])))


@pytest.mark.unit_test
def test_diagnostic_repeats_the_runs_solves_and_compares_the_model(monkeypatch, tmp_path):
    diag = _module()
    prob, op, windtunnel = _problem(monkeypatch, True)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', delta0=0.1, tau_foc=SQP_TAU_FOC,
                                   feasibility_tol=1e-9, constraints='sqp', printer=lambda *a: None)
    x0, x1, x2, x3 = (np.array(v) for v in ([-1.2, 1.0], [-1.0, 0.9], [-1.1, 1.05], [-0.9, 1.0]))
    designs = [_design(0, "initial", x0), _design(1, "rejected", x1), _design(2, "accepted", x2),
               _design(3, "rejected", x3)]
    out = tmp_path / "diagnostic.json"
    rows = diag.diagnose(trrb, designs, [2, 3], str(out))
    # the run's full-order solves, in its order, all of them snapshots
    full_order = [x for x, accepted in op.log if not accepted]
    for x in (x0, x1, x2, x3):
        assert any(np.array_equal(x, y) for y in full_order)
        assert any(np.array_equal(x, y) for y in op.snapshots)
    assert [r['iteration'] for r in rows] == [2, 3]
    assert len(json.loads(out.read_text())['rows']) == 2
    for r, x in zip(rows, (x2, x3)):
        assert np.isclose(r['fom']['f'], exact(x)) and np.isclose(r['fom']['c'][0], x[0] + x[1])
        values = [(v['f'], v['c'][0], v['merit']) for v in r['variants'].values()]
        assert len(values) == 3 and all(np.allclose(v, values[0]) for v in values)   # no warp or MDEIM here
        assert all(v['rom'] for v in r['variants'].values())
    # iteration 3's center is iteration 2's accepted trial point
    assert np.isclose(rows[1]['merit_center'], rows[0]['fom']['merit'])
    assert np.isclose(rows[1]['step_inf'], np.max(np.abs(x3 - x2)))
    # the model is first-order exact at the center, not at a trial point away from the snapshots
    assert abs(rows[1]['variants']['A']['f'] - rows[1]['fom']['f']) > 1e-8


@pytest.mark.unit_test
def test_diagnostic_rejects_another_problems_start(monkeypatch, tmp_path):
    diag = _module()
    prob, _, windtunnel = _problem(monkeypatch, True)
    trrb = TrustRegionReducedBasis(prob, windtunnel, indicator='residual', constraints='sqp', printer=lambda *a: None)
    with pytest.raises(ValueError, match="start design"):
        diag.diagnose(trrb, [_design(0, "initial", [0.5, 0.5]), _design(1, "rejected", [0.6, 0.5])], [1],
                      str(tmp_path / "d.json"))


@pytest.mark.unit_test
def test_full_warp_and_exact_jacobian_switches():
    diag = _module()
    seen = []

    @contextlib.contextmanager
    def mode(reduced):
        seen.append(reduced)
        yield
    wt = SimpleNamespace(mesh_warp_mode=mode)
    with diag.full_warp(wt, True):
        with wt.mesh_warp_mode(True):
            pass
    with wt.mesh_warp_mode(True):
        pass
    assert seen == [False, True] and wt.mesh_warp_mode is mode
    hr = object()
    rom = SimpleNamespace(jacobian_hyper_reduction=hr)
    with diag.exact_jacobian(rom, True):
        assert rom.jacobian_hyper_reduction is None
    assert rom.jacobian_hyper_reduction is hr
