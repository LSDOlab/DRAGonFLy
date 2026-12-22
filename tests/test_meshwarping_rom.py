"""
The reduced-order IDW mesh warp (core/meshwarping_rom.py, IDWarp_jax(rom=True)).

On the jittered unit square with the bottom side as the moving wall and the
other three as anchored far field (test_meshwarping_cache's set-up):

* the surface features reproduce the package's (M, b): the package's dense
  warp fed with them equals the kd-tree warp at err_tol = 0;
* the kd-tree warp at err_tol > 0 is linear in the wall motion without
  rotations (the structural property the ROM relies on);
* the reduced warp reproduces the full warp at its snapshots, is within its
  indicator's bound elsewhere, enriches itself when the indicator is too large,
  and keeps wall and anchor rows exact whatever the projection residual;
* its VJP is the transpose of its forward map, and matches the full VJP where
  the snapshots span the tangent;
* rom=False, and rom=True before any snapshot, are the full warp bitwise, and
  DG_windtunnel_model(mesh_warp_rom=True) seeds itself on the first warp.

Everything runs on any number of ranks (tests/test_parallel.py).
"""
import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl
import jax.numpy as jnp

from dragonfly_sim.core.meshwarping import IDWarp_jax, _NO_PITCH
from dragonfly_sim.core.shape_design import FFDShapeParameterization, ControlPointMotions
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model

from cases import jittered_square
from test_windtunnel_forward import BC, bottom_wall, in_tmp_dir  # noqa: F401


pytestmark = [pytest.mark.unit_test]


@pytest.fixture
def model(in_tmp_dir):  # noqa: F811
    """A set-up windtunnel model on the jittered square (its mesh carries the tags)."""
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    shape = FFDShapeParameterization([5, 3], [2, 2], layers=[ControlPointMotions({1: 0.01})])
    wt = DG_windtunnel_model(jittered_square(8), BC, shape, mesh_inner_bdry_function=bottom_wall,
                             poly_order=0, filename_suffix="test_warp_rom")
    wt.write_mesh_deformation = False
    wt.set_up_sim()
    yield wt
    recorder.stop()
    from dragonfly_sim.utils.filewriter import FileWriter
    for w in vars(getattr(wt.sim_model, 'flow', wt.sim_model)).values():
        if isinstance(w, FileWriter) and w.writer is not None:
            w.writer.close()


def make_warper(wt, **kwargs):
    if kwargs.get("rom"):
        # the tests written for the indicator: the mesh-quality acceptance off unless asked for
        kwargs.setdefault("rom_min_jacobian_ratio", -np.inf)
        kwargs.setdefault("rom_min_scaled_jacobian_ratio", -np.inf)
    return IDWarp_jax(wt.mesh, wall_meshtag_val=wt.WALL_TAG, anchor_meshtag_vals=(wt.FARFIELD_TAG,), **kwargs)


def wall_motion(mw, coeffs, amplitude=0.02):
    """A smooth (M_wall, 2) wall motion: sum_j c_j sin((j+1) pi x) vertically, plus a
    small horizontal part, so the wall rotates (nonzero M - I). Replicated."""
    x = mw.wall.coords[:, 0]
    out = np.zeros((mw.M_global, mw.dimensions))
    for j, c in enumerate(coeffs):
        out[:, 1] += amplitude * c * np.sin((j + 1) * np.pi * x)
        out[:, 0] += 0.2 * amplitude * c * np.sin((j + 1) * np.pi * x) * x
    return out


N_PAR = 6


def pad(c):
    """The test designs' parameter vectors: their mode coefficients, padded to N_PAR."""
    out = np.zeros(N_PAR)
    out[:len(c)] = c
    return out


def run(mw, bdry, p):
    out = {}
    p = np.asarray(p, dtype=float)
    mw.compute({"bdry_motions": bdry, "shape_parameters": pad(p) if p.size <= N_PAR else p}, out)
    return out["mesh_node_motions"]


def vjp(mw, bdry, p, seed):
    d_in = {}
    p = np.asarray(p, dtype=float)
    mw.compute_jacvec_product({"bdry_motions": bdry, "shape_parameters": pad(p) if p.size <= N_PAR else p},
                              {}, d_in, {"mesh_node_motions": seed}, "rev")
    return d_in["bdry_motions"]


def full_motions(mw, bdry):
    """The full kd-tree warp's node motions, bypassing the ROM and the cache."""
    wall = mw._project(bdry)
    return mw._assemble_motions(wall, mw._warp(mw._Xs0 + mw._expand(wall), _NO_PITCH) - mw._Xv0)


def gmax(a):
    return MPI.COMM_WORLD.allreduce(float(np.abs(a).max()) if a.size else 0.0, op=MPI.MAX)


SEED_COEFFS = [np.eye(4)[k] * s for k in range(4) for s in (1.0, -1.0)]


def seeded(wt, **kwargs):
    kwargs.setdefault("rom_tol", 1e9)       # no enrichment unless a test asks for it
    mw = make_warper(wt, rom=True, **kwargs)
    mw.seed_rom([wall_motion(mw, c) for c in SEED_COEFFS], [pad(c) for c in SEED_COEFFS])
    return mw


# ---- the structure the ROM relies on -------------------------------------------------------

def test_features_reproduce_the_package_warp(model):
    """The package's dense warp with our (M, b) equals the kd-tree warp at err_tol = 0."""
    from idwarp_jax.warp import deformed_volume_points
    mw = make_warper(model, err_tol=0.0, rom=True)
    bdry = wall_motion(mw, [1.0, -0.5, 0.3, 0.2], amplitude=0.05)
    Xs = mw._surface_rows(mw._project(bdry))
    feats = mw._features
    u, M = feats.unscale(feats(Xs))
    assert np.abs(M - np.eye(3)).max() > 1e-3        # the rotations are exercised
    Xs0 = feats.Xs0
    b = Xs0 + u - np.einsum("sij,sj->si", M, Xs0)
    dense = np.asarray(deformed_volume_points(
        jnp.asarray(mw._Xv0), jnp.asarray(Xs0), jnp.asarray(feats.area), jnp.asarray(M), jnp.asarray(b),
        LdefFact=1.0, Ldef0=mw.Ldef, eps=1e-30, symmetry_mode="exactsym",
        symmetry_plane_point=jnp.zeros(3), symmetry_plane_normal=jnp.array([0.0, 1.0, 0.0])))
    kd = mw._warp(Xs, _NO_PITCH)
    assert gmax(dense - kd) < 1e-12 * max(1.0, gmax(kd))


def test_kd_warp_is_linear_without_rotations(model):
    mw = make_warper(model, err_tol=1e-5, useRotations=False)
    a = wall_motion(mw, [1.0, 0.3])
    b = wall_motion(mw, [0.0, -0.7, 0.4])
    ma, mb, mab = full_motions(mw, a), full_motions(mw, b), full_motions(mw, a + b)
    assert gmax(mab - ma - mb) < 1e-13


# ---- forward --------------------------------------------------------------------------------

@pytest.mark.parametrize("basis_mode", ["global", "local_weighted"])
def test_reduced_warp_is_exact_at_its_snapshots(model, basis_mode):
    mw = seeded(model, rom_options=dict(basis_mode=basis_mode, rb_size=8))
    for c in (SEED_COEFFS[2], SEED_COEFFS[5]):
        bdry = wall_motion(mw, c)
        assert gmax(run(mw, bdry, c) - full_motions(mw, bdry)) < 1e-10 * gmax(full_motions(mw, bdry))
    assert mw.rom_stats["rom_forward"] == 2 and mw.rom_stats["enrichments"] == 0


def interior_err_over_h(mw, got, bdry):
    """Largest interior motion error of `got` against the full warp, over the node spacing."""
    err = np.linalg.norm((got - full_motions(mw, bdry))[mw._interior_local_idx], axis=1)
    return MPI.COMM_WORLD.allreduce(float((err / mw.rom.h).max()) if err.size else 0.0, op=MPI.MAX)


def test_reduced_warp_error_tracks_the_indicator(model):
    """The indicator estimates the largest interior error over the node spacing."""
    mw = seeded(model)
    rng = np.random.default_rng(5)
    for _ in range(3):
        c = rng.uniform(-1.0, 1.0, 4)
        bdry = wall_motion(mw, c)
        got = run(mw, bdry, c)
        eta = mw.rom_stats["max_eta"]
        mw.rom_stats["max_eta"] = 0.0
        ratio = interior_err_over_h(mw, got, bdry)
        assert ratio <= 3.0 * eta + 1e-12
        assert gmax(got - full_motions(mw, bdry)) < 0.05 * gmax(full_motions(mw, bdry))   # and small


def test_displacement_part_is_exact_on_its_span(model):
    """A_u u from the displacement snapshots equals the rotation-free warp for any u in their span."""
    mw = seeded(model)
    assert mw.rom.u_rank == 4               # the +- seeds of 4 modes: 4 directions, 4 rotation-free warps
    assert mw.rom_stats["u_warps"] == 4
    c = np.array([0.3, -0.8, 0.5, 0.25])
    Xs = mw._surface_rows(mw._project(wall_motion(mw, c)))
    v_u, du = mw.rom.displacement_part(mw._features(Xs), pad(c))
    ref = mw._interior_rows(mw._warp_u(Xs, _NO_PITCH) - mw._Xv0)
    assert du < 1e-14 and gmax(v_u - ref) < 1e-12 * gmax(ref)


def test_without_rotations_the_reduced_warp_is_exact(model):
    mw = make_warper(model, rom=True, rom_tol=1e9, useRotations=False)
    mw.seed_rom([wall_motion(mw, c) for c in SEED_COEFFS], [pad(c) for c in SEED_COEFFS])
    assert mw.rom.m is None and mw.rom.rank == 4
    c = np.array([0.3, -0.8, 0.5, 0.25])
    bdry = wall_motion(mw, c)
    assert gmax(run(mw, bdry, c) - full_motions(mw, bdry)) < 1e-12 * gmax(bdry)


@pytest.mark.parametrize("basis_mode", ["global", "local_weighted"])
def test_enrichment_adds_an_out_of_span_design(model, basis_mode):
    mw = seeded(model, rom_tol=1e-8, rom_options=dict(basis_mode=basis_mode))
    n0 = mw.rom.n_snapshots
    c = np.array([0.3, -0.2, 0.5, 0.1, 0.4])            # a fifth mode: outside the seeds
    bdry = wall_motion(mw, c)
    got = run(mw, bdry, c)
    assert mw.rom_stats["enrichments"] == 1 and mw.rom.n_snapshots == n0 + 1
    np.testing.assert_array_equal(got, full_motions(mw, bdry))
    # and the reduced warp now reproduces it
    _, eta = mw.rom.forward(mw._features(mw._surface_rows(mw._project(bdry))), pad(c))
    assert eta < 1e-8


def test_wall_and_anchor_rows_are_exact_outside_the_span(model):
    mw = seeded(model)              # rom_tol huge: no enrichment, a large projection residual
    c = np.array([0.0, 0.0, 0.0, 0.0, 1.0, -1.0])
    bdry = wall_motion(mw, c)
    got = run(mw, bdry, c)
    assert mw.rom_stats["rom_forward"] == 1 and mw.rom_stats["max_eta"] > 1.0
    np.testing.assert_array_equal(got[mw.wall.local_idx], bdry[mw.wall.global_idx])
    np.testing.assert_array_equal(got[mw.anchors.local_idx], 0.0)


def test_corner_quality_of_translation_scaling_and_collapse(model):
    """CornerQuality: 1 under a translation, det J scales with the volume and the
    scaled Jacobian not at all under a uniform scaling (ghost nodes included, so
    under MPI too), and a node pushed through its neighbour inverts a cell."""
    from dragonfly_sim.core.meshwarping_rom import CornerQuality
    mw = make_warper(model)
    q = CornerQuality(model.mesh)
    X = model.mesh.baseline_nodes[:mw.N_local, :mw.dimensions]
    assert q.evaluate(np.zeros_like(X)) == (1.0, 1.0)
    jac, sj = q.evaluate(np.tile([0.3, -0.2], (mw.N_local, 1)))
    assert jac == pytest.approx(1.0, abs=1e-12) and sj == pytest.approx(1.0, abs=1e-12)
    jac, sj = q.evaluate(X.copy())                   # x -> 2x
    assert jac == pytest.approx(4.0, rel=1e-12) and sj == pytest.approx(1.0, rel=1e-12)
    # move the interior node nearest (0.5, 0.5) by two cells
    comm = MPI.COMM_WORLD
    interior = mw._interior_local_idx
    d = np.linalg.norm(X[interior] - 0.5, axis=1) if interior.size else np.array([np.inf])
    best = comm.allreduce((float(d.min()), comm.rank), op=MPI.MIN)
    motions = np.zeros_like(X)
    if comm.rank == best[1]:
        motions[interior[np.argmin(d)], 0] = 0.25
    jac, _ = q.evaluate(motions)
    assert jac < 0.0


def test_a_valid_reduced_mesh_is_accepted_however_far_from_the_full_warp(model):
    """The acceptance test is the mesh, not the distance to the full warp: an out-of-span
    design with a large indicator is accepted when its cells pass and the boundary rows
    hold; with an unreachable quality threshold it is warped in full and added."""
    c = np.array([0.0, 0.0, 0.0, 0.0, 1.0, -1.0])
    mw = seeded(model, rom_tol=None, rom_min_jacobian_ratio=0.1, rom_min_scaled_jacobian_ratio=0.5)
    bdry = wall_motion(mw, c)
    got = run(mw, bdry, c)
    st = mw.rom_stats
    assert st["rom_forward"] == 1 and st["enrichments"] == 0 and st["max_eta"] > 1.0
    assert 0.1 <= st["min_jacobian_ratio"] and 0.5 <= st["min_scaled_jacobian_ratio"]
    np.testing.assert_array_equal(got[mw.wall.local_idx], bdry[mw.wall.global_idx])
    strict = seeded(model, rom_tol=None, rom_min_jacobian_ratio=10.0)
    n0 = strict.rom.n_snapshots
    got = run(strict, bdry, c)
    assert strict.rom_stats["rejected_quality"] == 1 and strict.rom.n_snapshots == n0 + 1
    np.testing.assert_array_equal(got, full_motions(strict, bdry))


def test_boundary_check_tolerates_offsets_up_to_boundary_tol(model):
    """The boundary check measures each wall node's offset from its prescribed motion
    (and each anchor's from zero) against rom_boundary_tol (1e-14), not bitwise; a
    design that fails it is warped in full."""
    mw = seeded(model, rom_tol=None)
    assert mw.rom_boundary_tol == 1e-14
    c = np.array([0.5, -0.3, 0.2, 0.1])
    bdry = wall_motion(mw, c)
    wall = mw._project(bdry)
    motions = run(mw, bdry, c)
    assert mw._boundary_error(motions, wall) == 0.0
    comm = MPI.COMM_WORLD
    owner = comm.allreduce((0 if mw.wall.local_idx.size else 1, comm.rank), op=MPI.MIN)[1]
    for offset, ok in ((5e-15, True), (2e-14, False)):
        m = motions.copy()
        if comm.rank == owner:
            m[mw.wall.local_idx[0], 0] += offset
        assert (mw._boundary_error(m, wall) <= mw.rom_boundary_tol) == ok
    m = motions.copy()
    if mw.anchors.local_idx.size:
        m[mw.anchors.local_idx[0], -1] = 2e-14
    if comm.allreduce(mw.anchors.local_idx.size, op=MPI.SUM):
        assert mw._boundary_error(m, wall) > mw.rom_boundary_tol
    strict = seeded(model, rom_tol=None, rom_boundary_tol=-1.0)
    got = run(strict, bdry, c)
    assert strict.rom_stats["rejected_boundary"] == 1 and strict.rom_stats["rom_forward"] == 0
    np.testing.assert_array_equal(got, full_motions(strict, bdry))


def test_off_and_unseeded_are_the_full_warp(model):
    off = make_warper(model)
    on = make_warper(model, rom=True)
    assert off.rom is None and on.rom.n_snapshots == 0
    bdry = wall_motion(off, [0.7, 0.2, -0.4])
    p = np.zeros(3)
    np.testing.assert_array_equal(run(off, bdry, p), run(on, bdry, p))
    seed = np.random.default_rng(3).standard_normal((off.N_local, off.dimensions))
    np.testing.assert_array_equal(vjp(off, bdry, p, seed), vjp(on, bdry, p, seed))
    assert on.rom_stats["full_forward"] == 1 and on.rom_stats["full_reverse"] == 1


def test_full_mode_never_reuses_a_reduced_warp(model):
    """rom_enabled = False (a full-order query) at the design just warped reduced: the full warp and
    its VJP, not the reduced motions from the reuse cache; back in reduced mode, the reduced warp."""
    mw = seeded(model)
    off = make_warper(model)
    bdry = wall_motion(mw, [0.5, -0.3, 0.2, 0.1])
    p = [0.5, -0.3, 0.2, 0.1]
    reduced = run(mw, bdry, p)
    assert mw.last_warp_reduced and mw.rom_stats["rom_forward"] == 1
    mw.rom_enabled = False
    full = run(mw, bdry, p)
    assert not mw.last_warp_reduced and mw.rom_stats["reused"] == 0
    np.testing.assert_array_equal(full, run(off, bdry, p))
    assert gmax(full - reduced) > 0.0
    seed = np.random.default_rng(5).standard_normal((mw.N_local, mw.dimensions))
    np.testing.assert_array_equal(vjp(mw, bdry, p, seed), vjp(off, bdry, p, seed))
    assert mw.rom_stats["full_reverse"] == 1 and mw.rom_stats["rom_reverse"] == 0
    run(mw, bdry, p)                          # the same mode: reused
    assert mw.rom_stats["reused"] == 1
    mw.rom_enabled = True
    np.testing.assert_array_equal(run(mw, bdry, p), reduced)
    assert mw.last_warp_reduced and mw.rom_stats["rom_forward"] == 2 and mw.rom_stats["reused"] == 1


# ---- reverse --------------------------------------------------------------------------------

def test_reduced_vjp_is_the_transpose_of_the_reduced_warp(model):
    mw = seeded(model)
    rng = np.random.default_rng(11)
    c = rng.uniform(-1.0, 1.0, 4)
    bdry = wall_motion(mw, c)
    # replicated draws first: the seed's size differs per rank, and so would what follows it
    direction = wall_motion(mw, rng.standard_normal(6), amplitude=1.0)
    seed = rng.standard_normal((mw.N_local, mw.dimensions))
    g = vjp(mw, bdry, c, seed)
    assert mw.rom_stats["rom_reverse"] == 1
    h = 1e-6
    fp, fm = run(mw, bdry + h * direction, c), run(mw, bdry - h * direction, c)
    lhs = MPI.COMM_WORLD.allreduce(float(np.sum(seed * (fp - fm))) / (2 * h), op=MPI.SUM)
    rhs = float(np.sum(g * direction))
    assert lhs == pytest.approx(rhs, rel=1e-6, abs=1e-10)


def test_reduced_vjp_matches_the_full_vjp_where_the_tangent_is_spanned(model):
    """Seeds at +-delta along each mode span the tangent at the baseline to O(delta^2)."""
    mw = make_warper(model, rom=True, rom_tol=1e9)
    delta = 1e-3
    coeffs = [np.eye(4)[k] * s * delta for k in range(4) for s in (1.0, -1.0)]
    mw.seed_rom([wall_motion(mw, c) for c in coeffs], [pad(c) for c in coeffs])
    full = make_warper(model)
    rng = np.random.default_rng(17)
    seed = rng.standard_normal((mw.N_local, mw.dimensions))
    # a design inside the seeded subspace, at the baseline
    bdry = wall_motion(mw, np.zeros(4))
    g_rom, g_full = vjp(mw, bdry, np.zeros(4), seed), vjp(full, bdry, np.zeros(4), seed)
    # compare along the seeded modes (the reduced VJP only knows the span)
    dirs = [wall_motion(mw, np.eye(4)[k], amplitude=1.0) for k in range(4)]
    a = np.array([np.sum(g_rom * d) for d in dirs])
    b = np.array([np.sum(g_full * d) for d in dirs])
    assert np.abs(a - b).max() < 1e-5 * np.abs(b).max()


# ---- seeding from wall fields (3D) ----------------------------------------------------------

@pytest.fixture
def cube_dir(in_tmp_dir):  # noqa: F811
    """in_tmp_dir for test_moments' cube windtunnels: their ADIOS2 writers are closed (and the
    garbage collected) while the temporary directory is still the working directory; a
    writer destroyed after the chdir aborts the process."""
    import gc
    import test_moments
    yield
    while test_moments._WINDTUNNELS:
        test_moments._close_writers(test_moments._WINDTUNNELS.pop())
    gc.collect()
    PETSc.garbage_cleanup(MPI.COMM_WORLD)
    MPI.COMM_WORLD.Barrier()


def cube_fields(mw, n=4):
    """Smooth scalar fields on the cube's z = 0 wall (it reaches the y = 0 plane)."""
    x, y = mw.wall.coords[:, 0], mw.wall.coords[:, 1]
    return np.array([np.sin((k + 1) * np.pi * x) * (1.0 + (k + 1) * y) for k in range(n)])


def in_field_span(mw, fields, rng, amplitude=0.02):
    """A random wall motion sum_k a_kd phi_k e_d, its coefficients replicated."""
    a = rng.uniform(-1.0, 1.0, (len(fields), mw.dimensions))
    return amplitude * np.einsum("km,kd->md", fields, a)


@pytest.mark.parametrize("rotations", [False, True])
def test_wall_fields_make_the_displacement_part_exact_in_3d(cube_dir, rotations):
    """One rotation-free warp per field, (phi, phi, 0), gives the exact displacement part for
    phi in all three directions: x and z share the warp's scalar operator, y (mirrored about
    y = 0, and projected on the symmetry plane) has its own."""
    from test_moments import make_windtunnel_3d
    mw = make_warper(make_windtunnel_3d(), rom=True, rom_tol=1e9, useRotations=rotations)
    assert mw.dimensions == 3 and mw._on_symmetry.any()
    fields = cube_fields(mw)
    mw.seed_rom_displacement_fields(fields, np.zeros(N_PAR))
    assert mw.rom_stats["u_warps"] == len(fields) + 1
    # 3 directions per field, plus the symmetry snap's offset unless it is zero
    assert mw.rom.u_rank in (3 * len(fields), 3 * len(fields) + 1)
    rng = np.random.default_rng(23)
    for _ in range(2):
        bdry = in_field_span(mw, fields, rng)
        Xs = mw._surface_rows(mw._project(bdry))
        v_u, du = mw.rom.displacement_part(mw._features(Xs), np.zeros(N_PAR))
        warp_u = mw._warp_u if rotations else mw._warp
        ref = mw._interior_rows(warp_u(Xs, _NO_PITCH) - mw._Xv0)
        assert du < 1e-14 and gmax(v_u - ref) < 1e-12 * gmax(ref)
    if not rotations:
        # the reduced warp is then the whole warp
        bdry = in_field_span(mw, fields, rng)
        assert gmax(run(mw, bdry, np.zeros(N_PAR)) - full_motions(mw, bdry)) < 1e-12 * gmax(bdry)


def test_corner_quality_of_hexahedra(cube_dir):
    """CornerQuality on hexahedra: 1 under a translation, det J x 8 and scaled Jacobian x 1
    under x -> 2x, and an inverted cell when a node crosses its neighbour."""
    from test_moments import make_windtunnel_3d
    from dragonfly_sim.core.meshwarping_rom import CornerQuality
    wt = make_windtunnel_3d()
    q = CornerQuality(wt.mesh)
    n = wt.mesh.n_owned_nodes
    X = wt.mesh.baseline_nodes[:n, :3]
    jac, sj = q.evaluate(np.tile([0.1, 0.2, -0.3], (n, 1)))
    assert jac == pytest.approx(1.0, abs=1e-12) and sj == pytest.approx(1.0, abs=1e-12)
    jac, sj = q.evaluate(X.copy())
    assert jac == pytest.approx(8.0, rel=1e-12) and sj == pytest.approx(1.0, rel=1e-12)
    motions = np.zeros_like(X)
    inner = np.flatnonzero(np.all((X > 0.3) & (X < 0.7), axis=1))
    if inner.size:
        motions[inner[0], 2] = 0.6
    assert MPI.COMM_WORLD.allreduce(inner.size, op=MPI.SUM) > 0
    assert q.evaluate(motions)[0] < 0.0


def test_dict_seeds_seed_fields_then_designs(cube_dir):
    """rom_seed_fn may return FFDShapeParameterization.warp_rom_seeds' dict: the fields first,
    so the design seeds need no rotation-free warps of their own; a design in the fields' span
    is then reduced with only its rotation part approximated, within the indicator."""
    from test_moments import make_windtunnel_3d
    wt = make_windtunnel_3d()
    probe = make_warper(wt)
    fields = cube_fields(probe)
    rng = np.random.default_rng(29)
    designs = [in_field_span(probe, fields, rng) for _ in range(6)]
    params = [rng.uniform(size=N_PAR) for _ in designs]
    seeds = {'displacement_fields': fields, 'baseline': np.zeros(N_PAR), 'designs': (designs, params)}
    mw = make_warper(wt, rom=True, rom_tol=1e9, rom_seed_fn=lambda: seeds)
    bdry = in_field_span(mw, fields, rng)
    got = run(mw, bdry, rng.uniform(size=N_PAR))
    assert mw.rom_stats["u_warps"] == len(fields) + 1 and mw.rom_stats["seed_warps"] == len(designs)
    assert mw.rom_stats["rom_forward"] == 1
    eta = mw.rom_stats["max_eta"]
    assert 0.0 < eta and interior_err_over_h(mw, got, bdry) <= 3.0 * eta + 1e-12
    np.testing.assert_array_equal(got[mw.wall.local_idx], mw._project(bdry)[mw.wall.global_idx])


# ---- the windtunnel switch ------------------------------------------------------------------

def test_windtunnel_switch_seeds_lazily(in_tmp_dir):  # noqa: F811
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    wt = None
    try:
        shape = FFDShapeParameterization([5, 3], [2, 2], layers=[ControlPointMotions({1: 0.01})])
        wt = DG_windtunnel_model(jittered_square(8), BC, shape, mesh_inner_bdry_function=bottom_wall,
                                 poly_order=0, filename_suffix="test_warp_rom_switch",
                                 mesh_warp_rom=True, mesh_warp_rom_options={'tol': 0.1, 'seed_one_sided': True,
                                                                         'seed_random': 0})
        wt.write_mesh_deformation = False
        wt.set_up_sim()
        shape.declare_design_variables()
        mw = wt.mesh_warper
        assert mw.rom_enabled and mw.rom_tol == 0.1 and mw.rom.n_snapshots == 0
        assert mw.err_tol == 1e-5                     # DG_windtunnel_model's mesh_warp_err_tol default
        with wt.mesh_warp_mode(False):
            assert not mw.rom_enabled
        assert mw.rom_enabled
        n_dv = shape.dvs.size
        p = np.zeros(n_dv)
        p[3] = 0.004
        bdry = np.tensordot(p, shape.layers[0].unit_wall_displacements(), axes=1)
        got = run(mw, bdry, p)
        assert mw.rom_stats["seed_warps"] == n_dv      # one-sided: one per entry
        assert mw.rom_stats["rom_forward"] == 1
        # the CP-motion seeds span every wall motion; what is left is the rotations'
        # nonlinearity, within the indicator's bound
        eta = mw.rom_stats["max_eta"]
        assert 0.0 < eta <= 0.1
        assert interior_err_over_h(mw, got, bdry) <= 3.0 * eta
    finally:
        recorder.stop()
        if wt is not None:
            from dragonfly_sim.utils.filewriter import FileWriter
            for w in vars(getattr(wt.sim_model, 'flow', wt.sim_model)).values():
                if isinstance(w, FileWriter) and w.writer is not None:
                    w.writer.close()


def test_seed_displacements_are_the_shape_parameterization_s():
    """seed_wall_displacements' numpy FFD map equals the csdl wall_displacement (rank-local)."""
    x = np.linspace(0.0, 1.0, 17)
    wall = np.column_stack([x, 0.06 * np.sin(np.pi * x)])

    def fresh_shape():
        shape = FFDShapeParameterization([5, 3], [2, 2], layers=[ControlPointMotions({1: 0.01})])
        shape.setup(MPI.COMM_SELF, wall, np.arange(len(wall)))
        shape.declare_design_variables()
        return shape

    recorder = csdl.Recorder(inline=True)
    recorder.start()
    try:
        disps, params = fresh_shape().seed_wall_displacements(n_random=3)
        assert len(disps) == 2 * 15 + 3
        for k in (0, 7, len(disps) - 1):
            shape = fresh_shape()
            shape['cp_motions'].value = params[k].reshape(shape['cp_motions'].shape)
            np.testing.assert_allclose(disps[k], shape.wall_displacement().value, rtol=0, atol=1e-14)
    finally:
        recorder.stop()


def test_batched_seeding_and_weight_cache_reproduce_the_one_by_one_warps(cube_dir):
    """Seeding through the batched warps (core/idwarp_spmm.py: each kd-tree batch's weights once for all seed
    surfaces), with the package's interaction weights cached (weight_cache='host', where it has one), gives the
    reduced and the full warps of seeding one surface at a time, to rounding."""
    from test_moments import make_windtunnel_3d
    wt = make_windtunnel_3d()
    probe = make_warper(wt)
    fields = cube_fields(probe)
    rng = np.random.default_rng(31)
    designs = [in_field_span(probe, fields, rng) for _ in range(5)]
    params = [rng.uniform(size=N_PAR) for _ in designs]
    seeds = {'displacement_fields': fields, 'baseline': np.zeros(N_PAR), 'designs': (designs, params)}

    one_by_one = make_warper(wt, rom=True, rom_tol=1e9, rom_seed_fn=lambda: seeds)
    one_by_one._warp_many_fn = one_by_one._warp_u_many_fn = None
    batched = make_warper(wt, rom=True, rom_tol=1e9, rom_seed_fn=lambda: seeds, weight_cache="host")
    calls = []
    for attr in ("_warp_many_fn", "_warp_u_many_fn"):
        fn = getattr(batched, attr)

        def counted(surfaces, _fn=fn, _attr=attr):
            calls.append((_attr, len(surfaces)))
            return _fn(surfaces)
        setattr(batched, attr, counted)

    bdry = in_field_span(probe, fields, rng)
    p = rng.uniform(size=N_PAR)
    reduced = [run(mw, bdry, p) for mw in (one_by_one, batched)]
    # every seed surface went through deform_many: the fields (plus the undeformed surface) and the designs
    assert sorted(calls) == sorted([("_warp_u_many_fn", len(fields) + 1), ("_warp_many_fn", len(designs))])
    assert one_by_one.rom.rank == batched.rom.rank and one_by_one.rom.u_rank == batched.rom.u_rank
    np.testing.assert_allclose(reduced[1], reduced[0], rtol=0, atol=1e-12)
    full = []
    for mw in (one_by_one, batched):
        mw.rom_enabled = False
        mw._last_bdry_motions = None
        full.append(run(mw, bdry, p))
    np.testing.assert_allclose(full[1], full[0], rtol=0, atol=1e-12)
    seed = rng.normal(size=full[0].shape)
    np.testing.assert_allclose(vjp(batched, bdry, p, seed), vjp(one_by_one, bdry, p, seed), rtol=1e-11, atol=1e-12)


def test_set_rotation_basis_rebuilds_from_the_same_snapshots(model):
    """WarpROM.set_rotation_basis: one rotation snapshot set gives the global and the local_weighted reduced warps
    of warpers seeded with those options, and switching back restores the first."""
    mw = seeded(model, rom_options=dict(basis_mode="global"))
    local = seeded(model, rom_options=dict(basis_mode="local_weighted", rb_size=3))
    c = 0.5 * SEED_COEFFS[0] + 0.3 * SEED_COEFFS[3]
    bdry = wall_motion(mw, c)
    first = run(mw, bdry, c)
    mw.rom.set_rotation_basis("local_weighted", 3)
    mw._last_bdry_motions = None
    switched = run(mw, bdry, c)
    assert gmax(switched - run(local, bdry, c)) < 1e-12 * gmax(switched)
    assert gmax(switched - first) > 1e-8 * gmax(first)
    mw.rom.set_rotation_basis("global", None)
    mw._last_bdry_motions = None
    assert gmax(run(mw, bdry, c) - first) < 1e-12 * gmax(first)
    with pytest.raises(ValueError, match="basis_mode"):
        mw.rom.set_rotation_basis("weighted")
