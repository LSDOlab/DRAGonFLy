"""
The IDWarp integration on idwarp_jax's main branch: the warper built through make_deformer (build_volume_warp), with
the IDW weight's aExp, bExp and alpha, and the reduced warp's seeding by sparse-dense products (core/idwarp_spmm.py),
against the package's own warps. On test_moments' jittered cube, whose z = 0 wall reaches the y = 0 symmetry plane,
so the routes have mirrored sources.
"""
import numpy as np
import pytest

import jax

from idwarp_jax import build_volume_pts_func

from dragonfly_sim.core.meshwarping import IDWarp_jax, build_volume_warp, _NO_PITCH

from test_moments import make_windtunnel_3d, in_tmp_dir  # noqa: F401

N_PAR = 6
WEIGHTS = {"default": {}, "custom": {"aExp": 2.5, "bExp": 6.0, "alpha": 0.4}}


def make_warper(wt, **kwargs):
    if kwargs.get("rom"):
        kwargs.setdefault("rom_tol", 1e9)
        kwargs.setdefault("rom_min_jacobian_ratio", -np.inf)
        kwargs.setdefault("rom_min_scaled_jacobian_ratio", -np.inf)
    return IDWarp_jax(wt.mesh, wall_meshtag_val=wt.WALL_TAG, anchor_meshtag_vals=(wt.FARFIELD_TAG,), **kwargs)


def wall_fields(mw, n=4):
    """Smooth scalar fields on the cube's z = 0 wall."""
    x, y = mw.wall.coords[:, 0], mw.wall.coords[:, 1]
    return np.array([np.sin((k + 1) * np.pi * x) * (1.0 + (k + 1) * y) for k in range(n)])


def random_wall_motion(mw, rng, amplitude=0.02):
    """A smooth (M_wall, 3) wall motion that also tilts the wall (nonzero M - I), replicated."""
    a = rng.uniform(-1.0, 1.0, (4, 3))
    return amplitude * np.einsum("km,kd->md", wall_fields(mw), a)


def surfaces(mw, rng, n):
    return [mw._surface_rows(mw._project(random_wall_motion(mw, rng))) for _ in range(n)]


def run(mw, bdry, p):
    out = {}
    mw.compute({"bdry_motions": bdry, "shape_parameters": np.asarray(p, dtype=float)}, out)
    return out["mesh_node_motions"]


@pytest.mark.unit_test
def test_build_volume_warp_is_the_package_warp(in_tmp_dir):  # noqa: F811
    """build_volume_warp (make_deformer) at the default weight settings gives build_volume_pts_func's warp and
    reverse warp, bitwise, and its kd-tree data."""
    mw = make_warper(make_windtunnel_3d())
    kw = dict(mw._idwarp_kwargs, LdefFact=mw._pkg_ldef_fact, err_tol=mw.err_tol)
    dev = jax.devices("cpu")[0]
    ref_warp, ref_vjp, ref_aux = build_volume_pts_func(mw._mesh_dict, mw._Xv0, dev, return_aux=True, **kw)
    warp, warp_vjp, aux = build_volume_warp(mw._mesh_dict, mw._Xv0, dev, **kw)
    Xs = surfaces(mw, np.random.default_rng(0), 1)[0]
    np.testing.assert_array_equal(warp(Xs, _NO_PITCH), ref_warp(Xs, _NO_PITCH))
    seed = np.random.default_rng(1).normal(size=mw._Xv0.shape)
    np.testing.assert_array_equal(warp_vjp(Xs, _NO_PITCH, seed)[0], ref_vjp(Xs, _NO_PITCH, seed)[0])
    assert aux["kdtree"]["ldef"] == ref_aux["kdtree"]["ldef"]
    with pytest.raises(TypeError, match="no_such_option"):
        build_volume_warp(mw._mesh_dict, mw._Xv0, dev, no_such_option=1, **kw)


@pytest.mark.unit_test
def test_weight_settings_reach_the_warp(in_tmp_dir):  # noqa: F811
    """aExp, bExp and alpha passed to IDWarp_jax change the package's warp."""
    wt = make_windtunnel_3d()
    Xs = surfaces(make_warper(wt), np.random.default_rng(2), 1)[0]
    warps = [make_warper(wt, **WEIGHTS[k])._warp(Xs, _NO_PITCH) for k in ("default", "custom")]
    assert np.abs(warps[1] - warps[0]).max() > 1e-6


@pytest.mark.unit_test
@pytest.mark.parametrize("weights", sorted(WEIGHTS))
@pytest.mark.parametrize("rotations", [True, False])
def test_spmm_warps_are_the_package_warps(in_tmp_dir, rotations, weights):  # noqa: F811
    """SpMMWarp's displacements of several surfaces at once equal the package's warp of each, with and
    without rotations (and the rotation-free warper's, whose weights it shares), for the default and other
    weight settings, including the mirrored sources of the y = 0 plane."""
    mw = make_warper(make_windtunnel_3d(), rom=True, useRotations=rotations, **WEIGHTS[weights])
    assert mw._on_symmetry.any()
    assert any(len(r) for r in [mw._kdtree_aux["routes"].mirror_node_ids])
    Xss = surfaces(mw, np.random.default_rng(3), 5)
    many = mw._spmm_displacements(Xss, rotations)
    for Xs, d in zip(Xss, many):
        np.testing.assert_allclose(d, mw._warp(Xs, _NO_PITCH) - mw._Xv0, rtol=0, atol=1e-13)
    if rotations:
        many_u = mw._spmm_displacements(Xss, False)
        for Xs, d in zip(Xss, many_u):
            np.testing.assert_allclose(d, mw._warp_u(Xs, _NO_PITCH) - mw._Xv0, rtol=0, atol=1e-13)
    # column blocks of one surface
    mw._spmm.column_block_bytes = 1
    np.testing.assert_allclose(mw._spmm_displacements(Xss, rotations), many, rtol=0, atol=1e-15)


@pytest.mark.unit_test
def test_spmm_seeding_reproduces_the_one_by_one_seeding(in_tmp_dir):  # noqa: F811
    """Seeding the reduced warp through SpMMWarp gives the reduced and the full warps of seeding one surface
    at a time with the package's warp, to rounding, and goes through it for every seed surface."""
    wt = make_windtunnel_3d()
    probe = make_warper(wt)
    fields = wall_fields(probe)
    rng = np.random.default_rng(4)
    designs = [random_wall_motion(probe, rng) for _ in range(5)]
    params = [rng.uniform(size=N_PAR) for _ in designs]
    seeds = {'displacement_fields': fields, 'baseline': np.zeros(N_PAR), 'designs': (designs, params)}
    one_by_one = make_warper(wt, rom=True, rom_seed_fn=lambda: seeds)
    one_by_one._warp_many_fn = one_by_one._warp_u_many_fn = None
    batched = make_warper(wt, rom=True, rom_seed_fn=lambda: seeds)
    calls = []
    for attr in ("_warp_many_fn", "_warp_u_many_fn"):
        fn = getattr(batched, attr)

        def counted(chunk, _fn=fn, _attr=attr):
            calls.append((_attr, len(chunk)))
            return _fn(chunk)
        setattr(batched, attr, counted)
    bdry = random_wall_motion(probe, rng)
    p = rng.uniform(size=N_PAR)
    reduced = [run(mw, bdry, p) for mw in (one_by_one, batched)]
    assert sorted(calls) == sorted([("_warp_u_many_fn", len(fields) + 1), ("_warp_many_fn", len(designs))])
    assert one_by_one.rom.rank == batched.rom.rank and one_by_one.rom.u_rank == batched.rom.u_rank
    np.testing.assert_allclose(reduced[1], reduced[0], rtol=0, atol=1e-12)


@pytest.mark.verification
@pytest.mark.parametrize("rotations", [True, False])
def test_forward_derivative_of_the_full_and_reduced_warp(in_tmp_dir, rotations):  # noqa: F811
    """jacvec_forward: for the full warp the tangents are the package's (deform_jvp), several wall changes at
    once; for the full and the reduced warp they are the transpose of the reverse derivative."""
    wt = make_windtunnel_3d()
    rng = np.random.default_rng(5)
    probe = make_warper(wt, useRotations=rotations)
    designs = [random_wall_motion(probe, rng) for _ in range(4)]
    seeds = (designs, [rng.uniform(size=N_PAR) for _ in designs])
    reduced = make_warper(wt, rom=True, rom_seed_fn=lambda: seeds, useRotations=rotations)
    bdry, p = random_wall_motion(probe, rng), rng.uniform(size=N_PAR)
    d_walls = rng.normal(size=(3,) + bdry.shape)
    seed = rng.normal(size=(probe.N_local, 3))
    for mw in (probe, reduced):
        tangents = mw.jacvec_forward(bdry, d_walls, p)
        d_in = {}
        mw.compute_jacvec_product({"bdry_motions": bdry, "shape_parameters": p}, {}, d_in,
                                  {"mesh_node_motions": seed}, "rev")
        forward = np.einsum("knd,nd->k", tangents, seed)
        np.testing.assert_allclose(forward, np.einsum("knd,nd->k", d_walls, d_in["bdry_motions"]),
                                   rtol=1e-10, atol=1e-12)
        if mw is probe:
            Xs = mw._surface_rows(mw._project(bdry))
            for d_wall, tangent in zip(d_walls, tangents):
                d_wall = mw._project(d_wall)
                package = mw._kdtree_aux["deform_jvp"](Xs, mw._Xv0, _NO_PITCH["pitch"], mw._expand(d_wall))
                np.testing.assert_allclose(tangent, mw._assemble_motions(d_wall, np.asarray(package)),
                                           rtol=0, atol=1e-10 * np.abs(tangent).max())
    assert reduced.rom.n_snapshots > 0
