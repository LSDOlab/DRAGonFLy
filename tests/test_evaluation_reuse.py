"""
What an evaluation of DG_windtunnel_model + DG_postprocessor reuses, and that none of it goes stale:

- the postprocessor's forms are compiled once, and follow the state, mesh, alpha and the Constants;
- its derivatives are assembled once per forward pass, for the reverse passes of all outputs;
- a forward pass collects garbage only if something was solved since the last collection;
- the trust region with model='fom' evaluates its trial point from the subproblem's solution there.
"""
import gc
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import dolfinx
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl

from dragonfly_sim.core.postprocessor import DG_postprocessor
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from test_moments import in_tmp_dir, make_windtunnel, make_windtunnel_3d, BC  # noqa: F401 (fixture)


def windtunnel(kind, dim):
    kw = {}
    if kind == "rans":
        from dragonfly_sim.core.RANS_model import CompressibleRANSModel
        # 3D: first order, which converges on the coarse cube (MUSCL stalls there)
        kw = dict(model_class=CompressibleRANSModel,
                  model_kwargs={'Re': 1e3} if dim == 2 else {'Re': 1e3, 'muscl': False})
    wt = make_windtunnel(**kw) if dim == 2 else make_windtunnel_3d(n=3, **kw)
    if kind == "rans":
        wt.max_newton_iterations = 400
    return wt


def check(ok, message):
    """Fail on every rank if on any: a rank failing alone leaves the others waiting in a collective."""
    ok = MPI.COMM_WORLD.allreduce(bool(ok), op=MPI.LAND)
    assert ok, message


def assert_same(a, b, message):
    """Bitwise in serial. In parallel to 1e-13 of the largest entry: the sum of the ghost contributions
    (ADD, REVERSE) depends on the order they arrive in, so repeated assemblies differ in the last bits."""
    comm, a, b = MPI.COMM_WORLD, np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if comm.size == 1:
        assert np.array_equal(a, b), message
        return
    size = comm.allreduce(float(np.max(np.abs(b), initial=0.0)), op=MPI.MAX)
    check(np.max(np.abs(a - b), initial=0.0) <= 1e-13 * size, message)


def count_calls(monkeypatch, owner, name, caller=None):
    """The calls of owner.name, only those from the module `caller` if given."""
    calls, fn = [], getattr(owner, name)

    def counted(*args, **kwargs):
        if caller is None or sys._getframe(1).f_globals["__name__"] == caller:
            calls.append(1)
        return fn(*args, **kwargs)
    monkeypatch.setattr(owner, name, counted)
    return calls


# ---- postprocessor ---------------------------------------------------------------------------
def motions(wt, scale):
    n, gdim = wt.mesh.n_owned_nodes, wt.mesh.mesh.geometry.dim
    x = wt.mesh.baseline_nodes[:n, :gdim]
    return scale * np.sin(2.0 * x + 0.3)


def evaluate(pp, inputs):
    """The values, then the derivatives as the reverse passes of two outputs ask for them."""
    values = {}
    pp.compute(inputs, values)
    passes = [{}, {}]
    for derivatives in passes:
        pp.compute_derivatives(inputs, values, derivatives)
    return values, passes


@pytest.mark.verification
@pytest.mark.parametrize("kind, dim", [("euler", 2), ("rans", 2), ("euler", 3), ("rans", 3)])
def test_reused_forms_and_derivatives_are_not_stale(kind, dim, in_tmp_dir, monkeypatch):
    """After each change of what the outputs depend on, the reused forms and derivatives give bitwise what
    newly compiled and assembled ones give."""
    wt = windtunnel(kind, dim)
    u, converged, _ = wt.solve_forward()
    assert converged
    pp, spec = wt.postprocessor, wt.postprocessor.moment_specs[0]
    inputs = dict(u_vec=u.copy(), alpha=np.array([BC['alpha']]), mesh_deformation=motions(wt, 0.0))
    evaluate(pp, inputs)                        # compiles every form
    n_forms = len(pp._compiled_forms)

    def change_alpha():
        inputs['alpha'] = np.array([BC['alpha'] + 0.02])

    def change_mesh():
        inputs['mesh_deformation'] = motions(wt, 0.005)

    def change_state():
        inputs['u_vec'] = inputs['u_vec'] * (1.0 + 1e-3)

    def change_moment_point():
        spec.point.value[0] += 0.1

    def change_viscosity():
        # a model Constant, which is in no cache key
        if kind == "rans" and wt.sim_model.mu_inf_const is not None:
            wt.sim_model.mu_inf_const.value *= 2.0

    for change in (lambda: None, change_alpha, change_mesh, change_state, change_moment_point, change_viscosity):
        change()
        with monkeypatch.context() as m:
            compiled = count_calls(m, dolfinx.fem, "form", caller=DG_postprocessor.__module__)
            assembled = count_calls(m, DG_postprocessor, "_assemble_derivatives")
            values, (first, second) = evaluate(pp, inputs)
            gradients = pp.cached_state_gradients(inputs['u_vec'])
            check(not compiled and len(pp._compiled_forms) == n_forms, change.__name__)
            check(len(assembled) == 1, change.__name__)

        saved, pp._compiled_forms = pp._compiled_forms, {}
        with monkeypatch.context() as m:
            m.setattr(pp, "_cached_derivatives", lambda key: None)
            values_new, (new, _) = evaluate(pp, inputs)
        pp._compiled_forms = saved

        assert values.keys() == values_new.keys() and first.keys() == second.keys() == new.keys()
        for name in sorted(values):
            assert_same(values[name], values_new[name], (change.__name__, name))
        for k in sorted(new):
            check(np.array_equal(first[k], second[k]), (change.__name__, k))        # the second is the first's
            assert_same(first[k], new[k], (change.__name__, k))
        for name in sorted(gradients):
            assert_same(gradients[name], new[name, 'u_vec'][0], (change.__name__, name))


@pytest.mark.unit_test
def test_derivative_cache_lifetime(in_tmp_dir):
    """The kept derivatives are dropped at compute and at a flow solve, and not given out at another state."""
    wt = windtunnel("euler", 2)
    u, _, _ = wt.solve_forward()
    pp = wt.postprocessor
    inputs = dict(u_vec=u.copy(), alpha=np.array([BC['alpha']]))
    evaluate(pp, inputs)
    assert pp.cached_state_gradients(u) is not None
    # one rank's change is every rank's miss
    other = u.copy()
    if MPI.COMM_WORLD.rank == 0:
        other[0] *= 1.0 + 1e-12
    assert pp.cached_state_gradients(other) is None
    pp.compute(inputs, {})
    assert pp.cached_state_gradients(u) is None
    evaluate(pp, inputs)
    wt.solve_forward()
    assert pp.cached_state_gradients(u) is None


@pytest.mark.verification
@pytest.mark.parametrize("change", ["alpha", "mesh", "moment_point"])
def test_derivatives_follow_changes_within_a_pass(change, in_tmp_dir, monkeypatch):
    """compute_derivatives called again without a compute in between: kept derivatives only at the same inputs."""
    wt = windtunnel("euler", 2)
    u, _, _ = wt.solve_forward()
    pp = wt.postprocessor
    inputs = dict(u_vec=u.copy(), alpha=np.array([BC['alpha']]), mesh_deformation=motions(wt, 0.0))
    evaluate(pp, inputs)
    if change == "alpha":
        inputs['alpha'] = np.array([BC['alpha'] + 0.02])
    elif change == "mesh":
        inputs['mesh_deformation'] = motions(wt, 0.005)
    else:
        pp.moment_specs[0].point.value[0] += 0.1
    kept, new = {}, {}
    pp.compute_derivatives(inputs, {}, kept)
    monkeypatch.setattr(pp, "_cached_derivatives", lambda key: None)
    pp.compute_derivatives(inputs, {}, new)
    for k in sorted(new):
        assert_same(kept[k], new[k], (change, k))


# ---- through CSDL ----------------------------------------------------------------------------
def graph(wt):
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    alpha = csdl.Variable(name='alpha', value=np.array([BC['alpha']]))
    alpha.set_as_design_variable()
    u_vec = wt.evaluate(alpha=alpha)
    out = wt.postprocessor.evaluate(u_vec, alpha=alpha)
    outputs = [out.D, out.L] + [getattr(out, "M_" + s.name) for s in wt.postprocessor.moment_specs]
    outputs[0].set_as_objective()
    for output in outputs[1:]:
        output.set_as_constraint(lower=-1e6)
    recorder.stop()
    return csdl.experimental.JaxSimulator(recorder, gpu=False), alpha, outputs


@pytest.mark.verification
@pytest.mark.parametrize("kind, dim", [("rans", 2), ("rans", 3)])
def test_one_derivative_assembly_for_all_outputs(kind, dim, in_tmp_dir, monkeypatch):
    results = []
    for reuse in (False, True):
        with monkeypatch.context() as m:
            if not reuse:
                m.setattr(DG_postprocessor, "_cached_derivatives", lambda self, key: None)
            assembled = count_calls(m, DG_postprocessor, "_assemble_derivatives")
            sim, alpha, outputs = graph(windtunnel(kind, dim))
            totals = []
            for a in (BC['alpha'], BC['alpha'] + 0.002):
                sim[alpha] = np.array([a])
                sim.run()
                t = sim.compute_totals()
                totals += [float(np.asarray(t[o, alpha]).ravel()[0]) for o in outputs]
            check(len(assembled) == 2 * (1 if reuse else len(outputs)), (reuse, len(assembled)))
            results.append(totals)
    # the same to round-off in serial; in parallel to the iterative adjoint solves' tolerance
    rtol = 1e-12 if MPI.COMM_WORLD.size == 1 else 1e-7
    check(np.allclose(results[0], results[1], rtol=rtol, atol=0.0), results)


@pytest.mark.unit_test
@pytest.mark.parametrize("skip", [True, False])
@pytest.mark.parametrize("kind, dim, release", [("euler", 2, False), ("rans", 2, False), ("rans", 2, True),
                                                ("rans", 3, True)])
def test_garbage_collection_of_idle_forward_passes(kind, dim, release, skip, in_tmp_dir, monkeypatch):
    """No gc.collect in a forward pass with nothing solved since the last collection; one after solves and
    adjoints; PETSc's collective cleanup in every pass."""
    wt = windtunnel(kind, dim)
    wt.release_solver_memory = release
    wt.skip_idle_garbage_collection = skip
    sim, alpha, _ = graph(wt)

    collections = count_calls(monkeypatch, gc, "collect")
    cleanups = count_calls(monkeypatch, PETSc, "garbage_cleanup")
    passes, forward = [], DG_windtunnel_model.solve_residual_equations

    def counted(self, *args):
        before = len(collections), len(cleanups)
        forward(self, *args)
        passes.append((len(collections) - before[0], len(cleanups) - before[1]))
    monkeypatch.setattr(DG_windtunnel_model, "solve_residual_equations", counted)

    sim.run()                       # solves
    sim.run()                       # idle
    sim.compute_totals()            # idle forward pass, then adjoints
    sim.run()                       # no solve, but the adjoints' memory to collect
    sim.compute_totals()            # idle again
    sim[alpha] = np.array([BC['alpha'] + 0.002])
    sim.run()                       # solves
    sim.run()                       # idle
    sim[alpha] = np.array([BC['alpha'] + 0.004])
    sim.run()                       # solves, with nothing but idle passes since the last collection
    collected, cleaned = zip(*passes)
    expected = [True, False, False, True, False, True, False, True] if skip else [True] * 8
    check([n > 0 for n in collected] == expected, collected)
    check(all(n > 0 for n in cleaned), cleaned)


# ---- trust region ----------------------------------------------------------------------------
class _Solver(csdl.CustomExplicitOperation):
    """A stand-in flow solve: its solution is the design, and it fails where fails(x) says."""

    def __init__(self, windtunnel, fails):
        super().__init__()
        self.windtunnel, self.fails = windtunnel, fails
        self.log = []                           # (design, warm start) per evaluation

    def evaluate(self, x):
        self.declare_input('x', x)
        f = self.create_output('f', (1,))
        self.declare_derivative_parameters('f', 'x')
        return f

    def compute(self, inputs, outputs):
        x, wt = np.array(inputs['x'], dtype=float), self.windtunnel
        self.log.append((x, wt.previous_solution))
        wt.sim_model.last_solve_converged = not self.fails(x)
        if wt.sim_model.last_solve_converged:
            wt.previous_solution = x.copy()
        outputs['f'] = (x[0] - 1.0)**2 + 10.0 * (x[1] - x[0]**2)**2
        wt.eval_idx += 1

    def compute_derivatives(self, inputs, outputs, derivatives):
        x = inputs['x']
        derivatives['f', 'x'] = np.array([[2.0 * (x[0] - 1.0) - 40.0 * x[0] * (x[1] - x[0]**2),
                                           20.0 * (x[1] - x[0]**2)]])


@pytest.mark.unit_test
@pytest.mark.parametrize("failing", [False, True])
def test_full_order_trust_region_trial_resumes_from_its_solution(failing, monkeypatch):
    """The trial starts from the subproblem's solution at that design; where that solve failed, from the
    center's solution as before."""
    pytest.importorskip("modopt")
    x0 = np.array([-1.2, 1.0])
    trials, trmm = trust_region_run(x0, 1 if failing else 8, lambda v: False, monkeypatch)
    if failing:
        # the same run again, with the solve failing at exactly that trial point: the subproblem's last
        # converged solution is then neither the trial point's nor the center's
        failed = trials[0][0]
        trials, trmm = trust_region_run(x0, 1, lambda v: np.array_equal(v, failed), monkeypatch)
    assert trials
    for design, start in trials:
        assert np.array_equal(start, x0 if failing else design), (design, start)
    if not failing:
        assert all(abs(it['rho'] - 1.0) < 1e-12 for it in trmm.iterations if np.isfinite(it['rho']))


def trust_region_run(x0, max_iterations, fails, monkeypatch):
    """The (design, warm start) of every trial evaluation of a run with model='fom', and its TRMM."""
    import modopt
    from dragonfly_sim.utils.trust_region_optimization import TrustRegionModelManagement
    wt = SimpleNamespace(reduced_order_model=None, previous_solution=None, eval_idx=0, last_solve_rom_accepted=False,
                         sim_model=SimpleNamespace(last_solve_converged=True),
                         mesh=SimpleNamespace(is_valid=True, mesh=SimpleNamespace(comm=MPI.COMM_WORLD)),
                         data_store=SimpleNamespace(trust_region_iterations=[]))
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    x = csdl.Variable(name='x', value=x0.copy())
    x.set_as_design_variable(lower=-2.0, upper=2.0)
    op = _Solver(wt, fails)
    op.evaluate(x).set_as_objective()
    recorder.stop()
    prob = modopt.CSDLAlphaProblem(problem_name='trial_resume',
                                   simulator=csdl.experimental.JaxSimulator(recorder, gpu=False))
    trmm = TrustRegionModelManagement(prob, wt, model='fom', max_iterations=max_iterations)

    trials, evaluate_at = [], trmm._evaluate

    def recorded(x, eta, derivatives, bypass_repeat=False):
        if not derivatives:
            trials.append((np.array(x), np.array(wt.previous_solution)))
        return evaluate_at(x, eta, derivatives, bypass_repeat)
    monkeypatch.setattr(trmm, "_evaluate", recorded)
    trmm.solve()
    return trials, trmm
