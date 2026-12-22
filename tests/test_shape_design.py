"""Tests for shape_design: the design-variable layers on the wall FFD.

Serial, synthetic point clouds, no mesh: run with ``python -m pytest
test_shape_design.py``.
"""
import numpy as np
import pytest
from mpi4py import MPI
import csdl_alpha as csdl

from dragonfly_sim.core.shape_design import (FFDShapeParameterization, WingShape,
                                             ControlPointMotions, SectionalVariables)
from dragonfly_sim.core.shape_parameterization import WallFFD, SectionalShape
from dragonfly_sim.utils.ffd_dv_utils import ShapeDVSet, build_cp_motion_dv, build_sectional_dv
from test_shape_parameterization import half_wing, ellipse, WING_CORNERS

COMM = MPI.COMM_SELF
PLANFORM_BOUNDS = {'sweep': np.radians((10., 40.)), 'aspect_ratio': (6., 12.),
                   'root_chord': (4., 6.), 'taper_ratio': (0.2, 0.5)}


@pytest.fixture(autouse=True)
def recorder():
    rec = csdl.Recorder(inline=True)
    rec.start()
    yield rec
    rec.stop()


def swept_wing(n_span=15):
    """Swept, tapered half wing inside WING_CORNERS: LE 0.2 -> 7.5, TE 4.9 -> 8.9
    over a semi-span of 14, t/c 0.1."""
    return half_wing(span=14., le=(0.2, 7.5), te=(4.9, 8.9), t_over_c=0.1, n_span=n_span)


def wing_shape(X, tris, planform=PLANFORM_BOUNDS, sections=None, corners=WING_CORNERS,
               ffd_shape=(3, 5, 2), degree=(2, 2, 1), **kwargs):
    wing = WingShape(planform=planform, sections=sections, **kwargs)
    shape = FFDShapeParameterization(ffd_shape, list(degree), corners, layers=[wing])
    shape.setup(COMM, X, np.arange(len(X)), tris)
    shape.declare_design_variables()
    return shape, wing


def set_values(shape, values):
    for name, value in values.items():
        shape[name].value = np.atleast_1d(np.asarray(value, dtype=np.float64))


# ---- WingShape geometry ------------------------------------------------------

@pytest.mark.verification
def test_wing_baseline_fit_recovers_the_trapezoid():
    X, tris = swept_wing()
    _, wing = wing_shape(X, tris)
    b = wing.baseline
    c_r, c_t, s = 4.7, 1.4, 14.
    ref_slope = (7.5 - 0.2 + 0.25 * ((8.9 - 7.5) - (4.9 - 0.2))) / s
    np.testing.assert_allclose(b['sweep'], np.arctan(ref_slope), rtol=1e-12)
    np.testing.assert_allclose(b['root_chord'], c_r, rtol=1e-12)
    np.testing.assert_allclose(b['taper_ratio'], c_t / c_r, rtol=1e-12)
    np.testing.assert_allclose(b['aspect_ratio'], 4 * s / (c_r + c_t), rtol=1e-12)
    np.testing.assert_allclose(b['area'], (c_r + c_t) * s, rtol=1e-12)


@pytest.mark.verification
def test_wing_baseline_variables_are_the_identity():
    X, tris = swept_wing()
    shape, _ = wing_shape(X, tris, sections={'thickness': 0.1, 'camber': 0.01})
    np.testing.assert_allclose(shape.wall_displacement().value, 0., atol=1e-13)


def affine_planform_map(X, wing, sweep, aspect_ratio, root_chord, thickness=0.):
    """The exact image of the wall under a planform change at fixed taper."""
    b = wing.baseline
    taper = b['taper_ratio']
    s_new = aspect_ratio * root_chord * (1 + taper) / 4.
    r = root_chord / b['root_chord']
    y_new = X[:, 1] / b['semi_span'] * s_new
    x_ref0 = b['x_ref_root'] + X[:, 1] * np.tan(b['sweep'])
    z_c = np.polyval(b['z_chord_plane'], X[:, 1])
    return np.stack([b['x_ref_root'] + y_new * np.tan(sweep) + r * (X[:, 0] - x_ref0),
                     y_new,
                     z_c + r * (1. + thickness) * (X[:, 2] - z_c)], axis=1)


@pytest.mark.verification
def test_planform_map_is_exact_with_fixed_taper():
    X, tris = swept_wing()
    shape, wing = wing_shape(X, tris, sections={'thickness': 0.1})
    values = dict(sweep=np.radians(31.), aspect_ratio=10.1, root_chord=5.3, thickness=0.07)
    set_values(shape, values)
    deformed = shape.wall_displacement().value + X
    np.testing.assert_allclose(deformed, affine_planform_map(X, wing, **values), rtol=0, atol=1e-11)

    # the measured planform of the deformed wall is the one the variables describe
    out = shape.outputs()['wing']
    geo = shape.geometry
    stations = geo.add_planform_stations(np.linspace(0., 13.5, 6))
    measured = geo.planform(shape.coefficients(), stations)
    s_new = 10.1 * 5.3 * (1 + wing.baseline['taper_ratio']) / 4.
    np.testing.assert_allclose(out['semi_span'].value, s_new, rtol=1e-14)
    np.testing.assert_allclose(measured['span'].value, 13.5 / 14. * s_new, rtol=1e-12)
    chords = 5.3 * (1. - (1. - wing.baseline['taper_ratio']) * np.linspace(0., 13.5, 6) / 14.)
    np.testing.assert_allclose(measured['chord'].value, chords, rtol=1e-12)


@pytest.mark.parametrize("derived, size", [("root_chord", "aspect_ratio"),
                                           ("aspect_ratio", "root_chord")])
@pytest.mark.verification
def test_span_variable_is_exact_with_fixed_taper(derived, size):
    """span plus aspect ratio (or root chord) as variables: the third size
    follows, and the map is the same affine one."""
    X, tris = swept_wing()
    planform = {'sweep': PLANFORM_BOUNDS['sweep'], size: PLANFORM_BOUNDS[size],
                'span': (24., 32.)}
    shape, wing = wing_shape(X, tris, planform=planform)
    assert wing.derived == derived and wing.baseline['span'] == 28.
    taper = wing.baseline['taper_ratio']
    span, sweep = 30.5, np.radians(31.)
    if size == 'aspect_ratio':
        aspect_ratio = 10.1
        root_chord = 2. * span / (aspect_ratio * (1. + taper))
        set_values(shape, dict(sweep=sweep, aspect_ratio=aspect_ratio, span=span))
    else:
        root_chord = 5.3
        aspect_ratio = 2. * span / (root_chord * (1. + taper))
        set_values(shape, dict(sweep=sweep, root_chord=root_chord, span=span))
    deformed = shape.wall_displacement().value + X
    np.testing.assert_allclose(deformed, affine_planform_map(X, wing, sweep, aspect_ratio, root_chord),
                               rtol=0, atol=1e-11)
    out = shape.outputs()['wing']
    np.testing.assert_allclose(out['span'].value, span, rtol=1e-14)
    np.testing.assert_allclose(out['root_chord'].value, root_chord, rtol=1e-14)
    np.testing.assert_allclose(out['aspect_ratio'].value, aspect_ratio, rtol=1e-14)


@pytest.mark.verification
def test_taper_change_is_exact_at_the_root_and_close_elsewhere():
    X, tris = swept_wing()
    shape, wing = wing_shape(X, tris)
    set_values(shape, dict(taper_ratio=0.4))
    geo = shape.geometry
    y = np.linspace(0., 13.5, 10)
    stations = geo.add_planform_stations(y)
    measured = geo.planform(shape.coefficients(), stations)['chord'].value
    s_new = shape.outputs()['wing']['semi_span'].value
    target = 4.7 * (1. - 0.6 * (y / 14.))
    assert abs(measured[0] - target[0]) < 1e-10
    # B-spline blending of the section scalings between the FFD sections
    print("taper change 0.298 -> 0.4: max relative chord error {:.3e}".format(
        np.max(np.abs(measured - target) / target)))
    assert np.max(np.abs(measured - target) / target) < 0.03
    np.testing.assert_allclose(s_new, wing.baseline['aspect_ratio'] * 4.7 * 1.4 / 4., rtol=1e-14)


@pytest.mark.verification
def test_thickness_and_camber_on_a_rectangular_wing():
    """On a rectangular, unswept wing every section is the same, so the
    sectional modes are exact: the thickness scales by 1 + tau and the camber
    line moves by kappa * c * 4 xi (1 - xi)."""
    X, tris = half_wing(span=14., t_over_c=0.12)
    shape, wing = wing_shape(X, tris, planform={}, sections={'thickness': 0.2, 'camber': 0.05},
                             corners=None)
    geo = shape.geometry
    handle = geo.add_thickness_stations([0.2, 0.5, 0.8], span_stations=[1., 7., 13.])
    set_values(shape, dict(thickness=np.full(5, 0.15), camber=np.full(5, 0.02)))
    np.testing.assert_allclose(geo.thickness_ratio(shape.coefficients(), handle).value, 1.15,
                               rtol=1e-10)
    dz = shape.wall_displacement().value[:, 2]
    xi = X[:, 0] / 5.
    camber = 0.02 * 5. * 4. * xi * (1. - xi)
    # thickness scales about the chord plane z = 0: dz = 0.15 z + camber
    np.testing.assert_allclose(dz, 0.15 * X[:, 2] + camber, rtol=0, atol=1e-12)


@pytest.mark.verification
def test_chordwise_modes_on_a_rectangular_wing():
    """Several thickness and camber modes per station: on a rectangular wing
    with a quartic Bezier chordwise basis they are exact,
    dz = sum_m tau_m B_m(xi) z + c sum_m kappa_m 4 xi (1 - xi) B_m(xi)."""
    from scipy.special import comb
    X, tris = half_wing(span=14., t_over_c=0.12)
    sections = {'thickness': {'bounds': 0.2, 'modes': 4}, 'camber': {'bounds': 0.05, 'modes': 3}}
    shape, wing = wing_shape(X, tris, planform={}, sections=sections, corners=None,
                             ffd_shape=(5, 5, 2), degree=(4, 2, 1))
    assert shape['thickness'].shape == (20,) and shape['camber'].shape == (15,)
    assert wing.mode_fit_residual < 1e-12
    tau = np.array([0.1, -0.05, 0.15, 0.02])
    kappa = np.array([0.02, -0.01, 0.03])
    set_values(shape, dict(thickness=np.tile(tau, 5), camber=np.tile(kappa, 5)))
    xi = X[:, 0] / 5.

    def bernstein(n, m):
        return comb(n, m) * xi ** m * (1. - xi) ** (n - m)
    thickness = sum(tau[m] * bernstein(3, m) for m in range(4))
    camber = 5. * 4. * xi * (1. - xi) * sum(kappa[m] * bernstein(2, m) for m in range(3))
    dz = shape.wall_displacement().value[:, 2]
    np.testing.assert_allclose(dz, thickness * X[:, 2] + camber, rtol=0, atol=1e-12)


@pytest.mark.verification
def test_one_mode_matches_equal_mode_values():
    """Equal values in every mode are the one-mode (uniform thickness,
    parabolic camber) shape."""
    X, tris = swept_wing(n_span=8)
    kw = dict(ffd_shape=(5, 5, 2), degree=(4, 2, 1))
    one, _ = wing_shape(X, tris, sections={'thickness': 0.2, 'camber': 0.05}, **kw)
    set_values(one, dict(thickness=np.linspace(-0.1, 0.1, 5), camber=np.linspace(0.02, -0.01, 5)))
    many, _ = wing_shape(X, tris, sections={'thickness': {'bounds': 0.2, 'modes': 4},
                                            'camber': {'bounds': 0.05, 'modes': 3}}, **kw)
    set_values(many, dict(thickness=np.repeat(np.linspace(-0.1, 0.1, 5), 4),
                          camber=np.repeat(np.linspace(0.02, -0.01, 5), 3)))
    np.testing.assert_allclose(many.wall_displacement().value, one.wall_displacement().value,
                               rtol=0, atol=1e-12)


@pytest.mark.unit_test
def test_section_mode_bounds_broadcast():
    X, tris = swept_wing(n_span=6)
    root_pinned = (np.array([0., -0.1, -0.1]), np.array([0., 0.1, 0.1]))
    shape, _ = wing_shape(X, tris, planform={}, ffd_shape=(5, 3, 2), degree=(4, 2, 1),
                          sections={'thickness': {'bounds': root_pinned, 'modes': 4}})
    dv = shape.dvs.dv('thickness')
    np.testing.assert_array_equal(dv.lower, np.repeat(root_pinned[0], 4))
    np.testing.assert_array_equal(dv.upper, np.repeat(root_pinned[1], 4))


def rotate_about_quarter_chord(X, theta, x_pivot, z_pivot=0.):
    """Nose-up rotation by theta (about +y) through (x_pivot, ., z_pivot)."""
    dx, dz = X[:, 0] - x_pivot, X[:, 2] - z_pivot
    return np.stack([x_pivot + dx * np.cos(theta) + dz * np.sin(theta), X[:, 1],
                     z_pivot - dx * np.sin(theta) + dz * np.cos(theta)], axis=1)


@pytest.mark.verification
def test_equal_twist_is_a_rigid_nose_up_rotation_about_the_quarter_chord():
    """Equal twist at every section of a rectangular wing rotates the whole
    wall about the quarter-chord line (x = 1.25, z = 0), trailing edge down."""
    X, tris = half_wing(span=14., t_over_c=0.12)
    shape, wing = wing_shape(X, tris, planform={}, sections={'twist': 0.1}, corners=None)
    theta = np.radians(3.)
    set_values(shape, dict(twist=np.full(5, theta)))
    deformed = shape.wall_displacement().value + X
    np.testing.assert_allclose(deformed, rotate_about_quarter_chord(X, theta, 1.25), rtol=0, atol=1e-12)
    trailing_edge = np.isclose(X[:, 0], 5.) & (X[:, 1] < 14.)
    # nose-up: the trailing edge, 3.75 behind the pivot, drops by 3.75 sin(theta)
    np.testing.assert_allclose(deformed[trailing_edge, 2], -3.75 * np.sin(theta), rtol=1e-12)


@pytest.mark.verification
def test_twist_with_a_pinned_root():
    """Root pinned, twist at the tip: the root section stays, the tip section
    rotates by the tip value about its quarter chord."""
    X, tris = half_wing(span=14., t_over_c=0.12)
    root_pinned = (np.radians([0., -3., -3.]), np.radians([0., 3., 3.]))
    shape, wing = wing_shape(X, tris, planform={}, sections={'twist': {'bounds': root_pinned}},
                             corners=None, ffd_shape=(5, 3, 2), degree=(4, 2, 1))
    dv = shape.dvs.dv('twist')
    np.testing.assert_array_equal(dv.lower, root_pinned[0])
    np.testing.assert_array_equal(dv.upper, root_pinned[1])
    theta = np.radians(3.)
    set_values(shape, dict(twist=np.array([0., 0., theta])))
    deformed = shape.wall_displacement().value + X
    root = np.isclose(X[:, 1], 0.)
    tip = np.isclose(X[:, 1], 14.)
    # the bounding-box FFD has a margin, so the root and tip rows sit just inside
    # the end sections (the tip rows see ~0.9998 of the tip value)
    np.testing.assert_allclose(deformed[root], X[root], rtol=0, atol=1e-8)
    np.testing.assert_allclose(deformed[tip], rotate_about_quarter_chord(X[tip], theta, 1.25),
                               rtol=0, atol=1e-4)


@pytest.mark.unit_test
def test_twist_has_no_modes():
    with pytest.raises(ValueError, match="no modes"):
        WingShape(sections={'twist': {'bounds': 0.1, 'modes': 2}})


@pytest.mark.verification
def test_wing_derivatives_match_central_differences():
    X, tris = swept_wing(n_span=8)
    shape, wing = wing_shape(X, tris, sections={'thickness': 0.2, 'camber': 0.05, 'twist': 0.1})
    point = dict(sweep=np.radians(29.), aspect_ratio=9.6, root_chord=4.9, taper_ratio=0.33,
                 thickness=np.array([0.02, -0.03, 0.05, 0.01, -0.04]),
                 camber=np.array([0.01, 0.005, -0.01, 0.02, 0.0]),
                 twist=np.array([0.0, 0.01, -0.02, 0.03, 0.02]))
    set_values(shape, point)
    disp = shape.wall_displacement()
    out = shape.outputs()['wing']
    probe = disp[::7]
    ofs = [probe, out['area'], out['semi_span'], out['tip_chord']]
    wrts = [shape[name] for name in point]
    sim = csdl.experimental.PySimulator(csdl.get_current_recorder())
    an = sim.compute_totals(ofs, wrts)
    h = 1e-6
    for wrt in wrts:
        base = wrt.value.copy()
        for k in range(base.size):
            vals = []
            for sign in (1., -1.):
                pert = base.copy()
                pert[k] += sign * h
                sim[wrt] = pert
                sim.run()
                vals.append(np.concatenate([np.asarray(o.value).ravel() for o in ofs]))
            sim[wrt] = base
            fd = (vals[0] - vals[1]) / (2 * h)
            an_col = np.concatenate([np.asarray(an[o, wrt])[:, k] if np.asarray(an[o, wrt]).ndim > 1
                                     else np.atleast_1d(an[o, wrt])[k:k + 1] for o in ofs])
            np.testing.assert_allclose(an_col, fd, rtol=1e-6, atol=1e-8)


@pytest.mark.verification
def test_wing_span_and_mode_derivatives_match_central_differences():
    X, tris = swept_wing(n_span=8)
    planform = {'sweep': PLANFORM_BOUNDS['sweep'], 'aspect_ratio': PLANFORM_BOUNDS['aspect_ratio'],
                'span': (24., 32.), 'taper_ratio': PLANFORM_BOUNDS['taper_ratio']}
    sections = {'thickness': {'bounds': 0.2, 'modes': 2}, 'camber': {'bounds': 0.05, 'modes': 2}}
    shape, wing = wing_shape(X, tris, planform=planform, sections=sections, ffd_shape=(4, 3, 2),
                             degree=(3, 2, 1))
    rng = np.random.default_rng(7)
    point = dict(sweep=np.radians(29.), aspect_ratio=9.6, span=29.5, taper_ratio=0.33,
                 thickness=0.05 * rng.uniform(-1, 1, 6), camber=0.01 * rng.uniform(-1, 1, 6))
    set_values(shape, point)
    out = shape.outputs()['wing']
    ofs = [shape.wall_displacement()[::7], out['area'], out['root_chord']]
    wrts = [shape[name] for name in point]
    sim = csdl.experimental.PySimulator(csdl.get_current_recorder())
    an = sim.compute_totals(ofs, wrts)
    h = 1e-6
    for wrt in wrts:
        base = wrt.value.copy()
        for k in range(base.size):
            vals = []
            for sign in (1., -1.):
                pert = base.copy()
                pert[k] += sign * h
                sim[wrt] = pert
                sim.run()
                vals.append(np.concatenate([np.asarray(o.value).ravel() for o in ofs]))
            sim[wrt] = base
            fd = (vals[0] - vals[1]) / (2 * h)
            an_col = np.concatenate([np.asarray(an[o, wrt])[:, k] if np.asarray(an[o, wrt]).ndim > 1
                                     else np.atleast_1d(an[o, wrt])[k:k + 1] for o in ofs])
            np.testing.assert_allclose(an_col, fd, rtol=1e-6, atol=1e-8)


@pytest.mark.unit_test
def test_wing_under_a_non_inline_recorder():
    """The drivers record with inline=False and change the design variables
    later. lsdo_geo freezes values when the graph is built; nothing of the
    wing layer may depend on the variables' values at that time."""
    X, tris = swept_wing(n_span=8)
    build_at = dict(sweep=np.radians(28.), aspect_ratio=9.5, root_chord=4.8, taper_ratio=0.35,
                    thickness=np.full(5, 0.05), camber=np.full(5, 0.01))
    run_at = dict(sweep=np.radians(22.), aspect_ratio=8.0, root_chord=5.4, taper_ratio=0.25,
                  thickness=np.linspace(-0.1, 0.1, 5), camber=np.linspace(0.02, -0.01, 5))
    sections = {'thickness': 0.2, 'camber': 0.05}

    def inline_displacement(values):
        rec = csdl.Recorder(inline=True)
        rec.start()
        shape, _ = wing_shape(X, tris, sections=sections)
        set_values(shape, values)
        disp = shape.wall_displacement().value
        rec.stop()
        return disp

    rec = csdl.Recorder(inline=False)
    rec.start()
    shape, _ = wing_shape(X, tris, sections=sections)
    set_values(shape, build_at)
    disp = shape.wall_displacement()
    rec.stop()
    sim = csdl.experimental.JaxSimulator(rec, additional_inputs=[shape[n] for n in run_at],
                                         additional_outputs=[disp], gpu=False)
    for name, value in run_at.items():
        sim[shape[name]] = np.atleast_1d(value)
    sim.run()
    np.testing.assert_allclose(np.array(sim[disp]), inline_displacement(run_at), rtol=0, atol=1e-12)


# ---- seeds of the reduced-order mesh warp ---------------------------------------

TWIST_SECTIONS = {'thickness': {'bounds': 0.2, 'modes': 2}, 'camber': 0.05,
                  'twist': (np.radians([0, -3, -3, -3, -3]), np.radians([0, 3, 3, 3, 3]))}


def test_wall_displacements_at_designs_under_a_non_inline_recorder():
    """wall_displacements_at evaluates any design of the (nonlinear) wing layer in its own
    inline recorder, equal to a wing built at that design, and leaves the drivers' graph, its
    variables and the layer's outputs as they were."""
    X, tris = swept_wing(n_span=8)

    def reference(values):
        rec = csdl.Recorder(inline=True)
        rec.start()
        ref_shape, _ = wing_shape(X, tris, sections=TWIST_SECTIONS)
        set_values(ref_shape, values)
        disp = ref_shape.wall_displacement().value
        rec.stop()
        return disp

    rec = csdl.Recorder(inline=False)
    rec.start()
    try:
        shape, wing = wing_shape(X, tris, sections=TWIST_SECTIONS)
        shape.wall_displacement()
        before = [v.value.copy() for v in shape.dvs.variables]
        variables, outputs = dict(wing.variables), wing._outputs
        rng = np.random.default_rng(1)
        designs = [{n: np.broadcast_to(dv.lower, dv.shape) + rng.uniform(size=dv.shape)
                    * (np.broadcast_to(dv.upper, dv.shape) - np.broadcast_to(dv.lower, dv.shape))
                    for n, dv in zip(shape.dvs.names, shape.dvs.dvs)} for _ in range(2)]
        got = shape.wall_displacements_at([np.concatenate([np.ravel(d[n]) for n in shape.dvs.names])
                                           for d in designs])
        assert csdl.get_current_recorder() is rec
        assert all(np.array_equal(a, v.value) for a, v in zip(before, shape.dvs.variables))
        assert wing._outputs is outputs and all(wing.variables[k] is v for k, v in variables.items())
    finally:
        rec.stop()
    for design, disp in zip(designs, got):
        assert np.abs(disp).max() > 0.5
        np.testing.assert_allclose(disp, reference(design), rtol=0, atol=1e-12)


@pytest.mark.verification
def test_wall_displacement_jacobian_of_a_wing():
    """The numerical (W, dW/dp) of the forward-mode derivatives at a design of the (nonlinear) wing layer: W is
    the wall displacement there, dW/dp its central differences."""
    X, tris = swept_wing(n_span=8)
    rec = csdl.Recorder(inline=False)
    rec.start()
    try:
        shape, _ = wing_shape(X, tris, sections=TWIST_SECTIONS)
        jacobian = shape.wall_displacement_jacobian_function()
        assert shape.wall_displacement_jacobian_function() is jacobian
        lower, upper = (np.concatenate([np.broadcast_to(getattr(dv, side), dv.shape).ravel() for dv in shape.dvs.dvs])
                        for side in ("lower", "upper"))
        p = lower + np.random.default_rng(2).uniform(0.3, 0.7, size=lower.size) * (upper - lower)
        h = 1e-5 * np.maximum(np.abs(upper - lower), 1e-3)
        steps = np.concatenate([p + np.diag(h), p - np.diag(h)])
        at_p, *at_steps = shape.wall_displacements_at(np.vstack([p, steps]))
    finally:
        rec.stop()
    W, dW = jacobian(p)
    np.testing.assert_allclose(W, at_p, rtol=0, atol=1e-12)
    plus, minus = np.stack(at_steps[:p.size]), np.stack(at_steps[p.size:])
    fd = ((plus - minus).reshape(p.size, -1) / (2 * h[:, None])).T
    assert dW.shape == fd.shape == (X.size, p.size)
    np.testing.assert_allclose(dW, fd, rtol=0, atol=1e-7 * np.abs(fd).max())


def test_warp_rom_seeds_of_a_wing():
    """Every variable entry at its bounds (pinned ones skipped) plus Latin-hypercube designs,
    each displacement in the span of the control-point fields times the coordinate directions."""
    X, tris = swept_wing(n_span=8)
    shape, wing = wing_shape(X, tris, sections=TWIST_SECTIONS)
    seeds = shape.warp_rom_seeds(n_random=3)
    disps, params = seeds['designs']
    p0 = np.concatenate([np.ravel(v.value) for v in shape.dvs.variables])
    n_free = shape.dvs.size - 1                         # the root twist is pinned
    assert len(params) == 2 * n_free + 3 and len(disps) == len(params)
    np.testing.assert_array_equal(seeds['baseline'], p0)
    first = np.flatnonzero(params[0] != p0)
    assert first.size == 1 and params[0][first[0]] == pytest.approx(shape.dvs.dvs[0].upper.ravel()[0], abs=1e-14)
    fields = seeds['displacement_fields']
    assert fields.shape == (int(np.prod(shape.ffd.shape)), len(X))
    for disp in (disps[0], disps[2 * n_free - 1], disps[-1]):
        coeffs = np.linalg.lstsq(fields.T, disp, rcond=None)[0]
        assert np.abs(fields.T @ coeffs - disp).max() < 1e-12 * np.abs(disp).max()


def test_warp_rom_seeds_of_linear_layers_are_seed_wall_displacements():
    X, tris = swept_wing(n_span=6)
    shape = FFDShapeParameterization((3, 5, 2), [2, 2, 1], WING_CORNERS, layers=[ControlPointMotions({2: 0.1})])
    shape.setup(COMM, X, np.arange(len(X)), tris)
    shape.declare_design_variables()
    seeds = shape.warp_rom_seeds(n_random=2)
    disps, params = shape.seed_wall_displacements(n_random=2)
    assert seeds['displacement_fields'] is None
    np.testing.assert_array_equal(seeds['baseline'], np.zeros(shape.dvs.size))
    assert all(np.array_equal(a, b) for a, b in zip(seeds['designs'][0], disps))


# ---- the generic layers -------------------------------------------------------

@pytest.mark.verification
def test_layers_reproduce_the_manual_composition():
    X, segments = ellipse()
    rng = np.random.default_rng(4)
    camber = 0.003 * rng.uniform(-1, 1, 6)
    thickness = 0.003 * rng.uniform(-1, 1, 6)
    cp = 0.003 * rng.uniform(-1, 1, (6, 3, 1))

    shape = FFDShapeParameterization([6, 3], [2, 2], layers=[
        SectionalVariables(0, {'camber': 0.01, 'thickness': 0.01}),
        ControlPointMotions({1: 0.01})])
    shape.setup(COMM, X, np.arange(len(X)), segments)
    shape.declare_design_variables()
    set_values(shape, dict(camber=camber, thickness=thickness, cp_motions=cp))
    assert shape.dvs.names == ['camber', 'thickness', 'cp_motions']

    ffd = WallFFD(COMM, X, np.arange(len(X)), [6, 3], [2, 2])
    sec = SectionalShape(ffd, 0)
    sec.add('camber', csdl.Variable(value=camber))
    sec.add('thickness', csdl.Variable(value=thickness))
    C = ffd.apply_cp_motions(sec.apply(ffd.baseline_variable()), csdl.Variable(value=cp), [1])
    np.testing.assert_array_equal(shape.wall_displacement().value, ffd.wall_displacement(C).value)


@pytest.mark.unit_test
def test_specification_checks():
    X, tris = swept_wing(n_span=6)
    with pytest.raises(ValueError, match="unknown planform"):
        WingShape(planform={'dihedral': (0., 0.1)})
    with pytest.raises(ValueError, match="unknown section"):
        WingShape(sections={'dihedral': 0.1})
    with pytest.raises(ValueError, match="say which"):
        WingShape(planform={'span': (24., 32.)})
    assert WingShape(planform={'span': (24., 32.)}, derived='root_chord').derived == 'root_chord'
    with pytest.raises(ValueError, match="at most two"):
        WingShape(planform={k: (0., 1.) for k in ('aspect_ratio', 'root_chord', 'span')})
    with pytest.raises(ValueError, match="both a design variable and derived"):
        WingShape(planform={'span': (24., 32.)}, derived='span')
    with pytest.raises(ValueError, match="at least one mode"):
        WingShape(sections={'camber': {'bounds': 0.1, 'modes': 0}})
    with pytest.raises(ValueError, match="'modes'"):
        WingShape(sections={'camber': {'bounds': 0.1, 'num_modes': 2}})
    with pytest.raises(ValueError, match="bracket"):
        wing_shape(X, tris, planform={'aspect_ratio': (10., 12.)})
    with pytest.raises(ValueError, match="at least one layer"):
        FFDShapeParameterization([3, 5, 2])
    shape = FFDShapeParameterization([3, 5, 2], [2, 2, 1], WING_CORNERS, layers=[
        WingShape(planform={'sweep': PLANFORM_BOUNDS['sweep']}),
        SectionalVariables(0, {'thickness': 0.1})])
    shape.setup(COMM, X, np.arange(len(X)), tris)
    shape.declare_design_variables()
    with pytest.raises(ValueError, match="principal direction"):
        shape.coefficients()


@pytest.mark.unit_test
def test_straight_edges_are_required():
    X, tris = swept_wing()
    bent = X.copy()
    bent[:, 0] += 0.3 * np.sin(np.pi * X[:, 1] / 14.)
    with pytest.raises(ValueError, match="straight"):
        wing_shape(bent, tris)


@pytest.mark.unit_test
def test_build_planform_dv_scaler():
    from dragonfly_sim.utils.ffd_dv_utils import build_planform_dv
    dv = build_planform_dv(8.6, (7.5, 10.))
    np.testing.assert_array_equal(dv.value, [8.6])
    np.testing.assert_allclose(dv.scaler, [1. / 1.4])


# ---- WallGeometry spar-box volume ------------------------------------------------

@pytest.mark.verification
def test_spar_box_volume_of_a_rectangular_wing():
    """Elliptic sections of chord 5 and t/c 0.12: the thickness at chord
    fraction xi is 2 t c sqrt(xi (1 - xi)), so the volume between the spars is
    span c^2 t * int 2 sqrt(xi (1 - xi)) dxi (to the facet and quadrature error)."""
    X, tris = half_wing(n_chord=240, n_span=8, t_over_c=0.12)
    corners = [[(-0.1, -1e-8, 0.4), (5.1, -1e-8, -0.4)], [(-0.1, 14.1, 0.4), (5.1, 14.1, -0.4)]]
    shape, _ = wing_shape(X, tris, planform={'sweep': (-0.2, 0.2)}, corners=corners)
    geo = shape.geometry
    handle = geo.add_spar_box_stations(0.15, 0.65, np.linspace(0., 13.5, 4), n_chord=41)
    volume = geo.spar_box_volume(shape.coefficients(), handle).value
    xi = np.linspace(0.15, 0.65, 200001)
    exact = 13.5 * 25. * 0.12 * np.trapezoid(2. * np.sqrt(xi * (1. - xi)), xi)
    np.testing.assert_allclose(volume, exact, rtol=2e-3)
    np.testing.assert_allclose(handle['baseline_volume'], volume, rtol=1e-12)


@pytest.mark.verification
def test_spar_box_volume_follows_the_affine_planform_map():
    """Under the exact planform map (fixed taper) x and z scale by the chord
    ratio r and y by the span ratio, so the volume scales by r^2 s'/s."""
    X, tris = swept_wing()
    shape, wing = wing_shape(X, tris, sections={'thickness': 0.1})
    geo = shape.geometry
    handle = geo.add_spar_box_stations(0.15, 0.65, np.linspace(0., 13.5, 8), n_chord=9)
    values = dict(sweep=np.radians(31.), aspect_ratio=10.1, root_chord=5.3, thickness=0.07)
    set_values(shape, values)
    volume = geo.spar_box_volume(shape.coefficients(), handle).value
    b = wing.baseline
    r = 5.3 / b['root_chord']
    s_ratio = 10.1 * 5.3 * (1 + b['taper_ratio']) / 4. / b['semi_span']
    np.testing.assert_allclose(volume, handle['baseline_volume'] * r ** 2 * 1.07 * s_ratio, rtol=1e-10)


@pytest.mark.verification
def test_spar_box_volume_derivatives_match_central_differences():
    X, tris = swept_wing(n_span=8)
    shape, wing = wing_shape(X, tris, sections={'thickness': 0.2, 'camber': 0.05})
    geo = shape.geometry
    handle = geo.add_spar_box_stations(0.15, 0.65, np.linspace(0.5, 13.5, 5), n_chord=6)
    point = dict(sweep=np.radians(29.), aspect_ratio=9.6, root_chord=4.9, taper_ratio=0.33,
                 thickness=np.array([0.02, -0.03, 0.05, 0.01, -0.04]),
                 camber=np.array([0.01, 0.005, -0.01, 0.02, 0.0]))
    set_values(shape, point)
    volume = geo.spar_box_volume(shape.coefficients(), handle)
    wrts = [shape[name] for name in point]
    sim = csdl.experimental.PySimulator(csdl.get_current_recorder())
    an = sim.compute_totals([volume], wrts)
    h = 1e-6
    for wrt in wrts:
        base = wrt.value.copy()
        for k in range(base.size):
            vals = []
            for sign in (1., -1.):
                pert = base.copy()
                pert[k] += sign * h
                sim[wrt] = pert
                sim.run()
                vals.append(float(volume.value[0]))
            sim[wrt] = base
            np.testing.assert_allclose(np.asarray(an[volume, wrt]).ravel()[k],
                                       (vals[0] - vals[1]) / (2 * h), rtol=1e-6, atol=1e-8)


@pytest.mark.verification
def test_spar_box_volume_is_unchanged_by_a_rigid_twist():
    """Equal twist at every section is a rigid rotation: the polygon section
    areas, and so the volume, do not change."""
    X, tris = half_wing(n_chord=120, n_span=8, t_over_c=0.12)
    shape, _ = wing_shape(X, tris, planform={}, sections={'twist': 0.1}, corners=None)
    geo = shape.geometry
    handle = geo.add_spar_box_stations(0.15, 0.65, np.linspace(0., 13.5, 4), n_chord=11)
    set_values(shape, dict(twist=np.full(5, np.radians(3.))))
    volume = geo.spar_box_volume(shape.coefficients(), handle).value
    np.testing.assert_allclose(volume, handle['baseline_volume'], rtol=1e-10)
