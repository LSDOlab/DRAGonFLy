"""Reduced-order IDW mesh warp: a POD of the warp's surface features.

Why this is exact up to a projection
------------------------------------
idwarp_jax's kd-tree warper (meshwarping.IDWarp_jax) moves each interior node
x by

    sum_k w_k(x) [(M_k - I) x + b_k] / sum_k w_k      (+ the y = 0 mirror term)

over surface nodes and kd-tree clusters k. The weights w_k depend only on the
undeformed surface and volume (distances, undeformed area weights, Ldef); the
pruning routes are fixed when the warper is built (err_tol never sees the
displacement); a cluster carries the area-weighted mean of its nodes'
(M_i, b_i); and the mirror term is a fixed reflection. So for fixed build data
the interior displacement is exactly linear in the per-surface-node features

    z(Xs) = {u_i = Xs_i - Xs0_i,  M_i - I}

and the only nonlinearity is the surface-only map Xs -> z (nodal normals,
Rodrigues rotations, corner and symmetry masks), which costs O(N_surface):

    u_v = A z(Xs),   A fixed, dense, never formed.

Every full warp therefore gives a snapshot pair (z_j, v_j = A z_j), and any
combination sum c_j z_j maps exactly to sum c_j v_j. No DEIM/MDEIM is
involved: the operator A does not depend on the design, and the nonlinearity
is already cheap to evaluate everywhere.

The two parts of the features are reduced separately (``WarpROM``):

    A z = A_u u + A_M (M - I)

* the displacement part A_u u is the warp without rotations, and u is linear
  in linear shape variables (FFD control-point motions): a *global* POD basis
  of u snapshots whose companions are rotation-free warps (a second kd-tree
  warper with useRotations=False) reproduces it exactly once the snapshots
  span the shape variables -- the near-wall motion, where the cells are
  thinnest, is then exact;
* only the rotation part A_M (M - I), the full warp minus A_u u, is
  approximated: a POD basis (global, or local_weighted around the design) of
  the rotation features with those differences as companions.

Both are core/pod.py PODBasis objects with companion snapshots (the companion
of the basis is A_u resp. A_M times it). A new design costs z(Xs) (exact), two
projections and an (N_interior x r) product, forward and reverse.

Boundary displacements are not affected at all: IDWarp_jax writes the wall
rows straight from the prescribed wall motion and keeps the anchors at zero;
the warp (full or reduced) only provides the interior rows.

The indicator
-------------
The interior error is sum_i wbar_i(x) [dM_i (x - Xs0_i) + du_i] with
nonnegative normalized weights wbar. Its displacement part is at most
max_i |du_i| (zero up to round-off when u is in the span). The rotation part is
dominated, where it matters, by the wall nodes nearest x, so it is estimated
per interior node as max over its k nearest wall nodes i of
||dM_i||_F |x - Xs0_i|, and relative to the node spacing h(x):

    eta = max_x [ max_i |du_i| + max_{i near x} ||dM_i|| |x - Xs0_i| ] / h(x)

the estimated largest interior motion error as a fraction of the local cell
size (examples/ONERA-OAT15A/warp_rom_study.py compares it with the true error).
"""
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp

from idwarp_jax import normal as _normal
from idwarp_jax import rotation as _rotation

from dragonfly_sim.core.pod import PODBasis

N_FEATURES_PER_ROW = 12     # u (3) and M - I (9)


class SurfaceFeatures:
    """The warp's surface features z(Xs), scaled, as a jitted JAX function.

    Reproduces idwarp_jax's ``surface_to_MB`` (kdT_vol_warper/_kdtree_warper.py),
    which is a closure there, from the package's public functions with the same
    settings: the y = 0 snap of the symmetry nodes, the nodal normals of the
    deformed and undeformed surface (``normal_eps``), the Rodrigues rotations
    (``rotation_eps``) and the corner mask (``cornerAngle``,
    ``zeroCornerRotations``). tests/test_meshwarping_rom.py checks the
    reproduction against the package's dense warp.

    Parameters
    ----------
    mesh_dict : the package's surface mesh dict (``points``, ``faces``) as
        IDWarp_jax builds it; its rows must all be referenced by faces (which
        IDWarp_jax checks), so the package's ``wall_ids`` is every row in order.
    u_scale, m_scale : the feature scales (1/h_u and 1/kappa above).
    """

    def __init__(self, mesh_dict, u_scale=1.0, m_scale=1.0, useRotations=True, zeroCornerRotations=True,
                 cornerAngle=30.0, normal_eps=1.0e-6, rotation_eps=1.0e-6, symmetry_tolerance=1.0e-6,
                 surface_face_type=1):
        points = np.asarray(mesh_dict["points"], dtype=np.float64)
        faces = [np.asarray(f) for f, t in zip(mesh_dict["faces"]["points"], mesh_dict["faces"]["type"])
                 if t == surface_face_type]
        face_sizes = np.asarray([len(f) for f in faces], dtype=np.int32)
        global_conn = np.concatenate(faces)
        wall_ids = np.unique(global_conn)
        if not np.array_equal(wall_ids, np.arange(points.shape[0])):
            raise ValueError("SurfaceFeatures: every surface row must be referenced by a face")
        conn = np.searchsorted(wall_ids, global_conn).astype(np.int32)

        self.n_rows = points.shape[0]
        self.n_features = self.n_rows * N_FEATURES_PER_ROW
        self.u_scale = float(u_scale)
        self.m_scale = float(m_scale)

        Xs0 = jnp.asarray(points)
        topology = _normal.prepare_normal_topology(conn, face_sizes)
        normals0, area = _normal.compute_node_normals_from_topology(Xs0, topology, eps=normal_eps)
        self.Xs0 = points
        self.area = np.asarray(area)        # the package's undeformed area weights Ai
        corner_mask = _normal.detect_corner_nodes_from_topology(
            Xs0, topology, corner_angle=cornerAngle, zero_corner_rotations=zeroCornerRotations)
        on_symmetry = jnp.abs(Xs0[:, 1]) < symmetry_tolerance
        identity = jnp.eye(3, dtype=Xs0.dtype)
        u_scale, m_scale = self.u_scale, self.m_scale

        def features(surface_points):
            Xs = surface_points.at[on_symmetry, 1].set(0.0)
            if useRotations:
                normals, _ = _normal.compute_node_normals_from_topology(Xs, topology, eps=normal_eps)
                M, _ = _rotation.get_MB_rotation(Xs0, Xs, normals0, normals, eps=rotation_eps,
                                                 corner_mask=corner_mask)
            else:
                M = jnp.broadcast_to(identity, (Xs.shape[0], 3, 3))
            # b_i = Xs_i - M_i Xs0_i, so (M_i - I) x + b_i = (M_i - I)(x - Xs0_i) + u_i
            u = Xs - Xs0
            dM = (M - identity[None]).reshape(Xs.shape[0], 9)
            return jnp.concatenate([u_scale * u, m_scale * dM], axis=1).reshape(-1)

        self._features = jax.jit(features)

        def features_vjp(surface_points, cotangent):
            _, pullback = jax.vjp(features, surface_points)
            return pullback(cotangent)[0]

        self._features_vjp = jax.jit(features_vjp)

    def __call__(self, surface_points):
        """(n_rows * 12,) scaled features of the (n_rows, 3) surface rows."""
        return np.asarray(self._features(jnp.asarray(surface_points, dtype=jnp.float64)))

    def vjp(self, surface_points, cotangent):
        """(n_rows, 3): the cotangent of the surface rows for a feature cotangent."""
        return np.asarray(self._features_vjp(jnp.asarray(surface_points, dtype=jnp.float64),
                                             jnp.asarray(cotangent, dtype=jnp.float64)))

    def unscale(self, z):
        """(u, M) per row, (n_rows, 3) and (n_rows, 3, 3), from scaled features."""
        z = np.asarray(z).reshape(self.n_rows, N_FEATURES_PER_ROW)
        u = z[:, :3] / self.u_scale
        M = np.eye(3)[None] + z[:, 3:].reshape(-1, 3, 3) / self.m_scale
        return u, M


def node_spacing(msh):
    """h per local geometry node: the smallest distance to another node of a cell
    containing it (the shortest incident edge, or a shorter diagonal). Local."""
    dim = msh.geometry.dim
    x = msh.geometry.x[:, :dim]
    dofmap = np.asarray(msh.geometry.dofmaps[0] if hasattr(msh.geometry, "dofmaps") else msh.geometry.dofmap)
    n_nodes_cell = dofmap.shape[1]
    cell_min = np.full(dofmap.shape[0], np.inf)
    for a in range(n_nodes_cell):
        for b in range(a + 1, n_nodes_cell):
            cell_min = np.minimum(cell_min, np.linalg.norm(x[dofmap[:, a]] - x[dofmap[:, b]], axis=1))
    h = np.full(x.shape[0], np.inf)
    np.minimum.at(h, dofmap.ravel(), np.repeat(cell_min, n_nodes_cell))
    return h


def warp_rom_node_data(mesh_obj, interior_local_idx, wall_coords, k=8):
    """Indicator data of this rank's interior nodes: (nbr, weight, h_min).

    nbr (n_interior, k) are the k nearest wall nodes (wall global ids = the
    warper's layer-0 surface rows), weight their distances over the node's
    spacing h(x), and h_min the smallest interior node spacing over all ranks.
    Collective.
    """
    msh = mesh_obj.mesh
    dim = msh.geometry.dim
    h = node_spacing(msh)
    idx = np.asarray(interior_local_idx, dtype=np.int64)
    wall_coords = np.asarray(wall_coords)[:, :dim]
    k = min(k, wall_coords.shape[0])
    if idx.size:
        dist, nbr = cKDTree(wall_coords).query(msh.geometry.x[idx, :dim], k=k)
        dist, nbr = dist.reshape(idx.size, k), nbr.reshape(idx.size, k)
        h_int = h[idx]
        weight = dist / h_int[:, None]
        local_h = float(h_int.min())
    else:
        nbr = np.zeros((0, k), dtype=np.int64)
        weight = np.zeros((0, k))
        local_h = np.inf
    return nbr, weight, msh.comm.allreduce(local_h, op=MPI.MIN), h[idx] if idx.size else np.zeros(0)


class _FeatureBlock:
    """One part of the features (u: 3 per row, or M - I: 9 per row) in a
    PODBasis with companions: its distributed Vec (whole rows per rank), the
    companion Vec (this rank's interior motions) and the slicing between the
    replicated (n_rows, 12) features and this rank's part."""

    def __init__(self, comm, n_rows, cols, n_companion_local, **pod_kwargs):
        self.comm = comm
        self.cols = cols
        self.width = cols.stop - cols.start
        size, rank = comm.Get_size(), comm.Get_rank()
        counts = [n_rows // size + (1 if r < n_rows % size else 0) for r in range(size)]
        self.rows = slice(sum(counts[:rank]), sum(counts[:rank + 1]))
        self.pod = PODBasis(comm, n_rows * self.width, **pod_kwargs)
        self.vec = PETSc.Vec().createMPI((counts[rank] * self.width, n_rows * self.width), comm=comm)
        self.companion = PETSc.Vec().createMPI((n_companion_local, PETSc.DECIDE), comm=comm)
        self.n_added = 0
        self.basis_key = None

    def set(self, z_rows):
        self.vec.getArray()[:] = z_rows[self.rows, self.cols].ravel()
        return self.vec

    @property
    def n_snapshots(self):
        return self.pod.snapshot_matrix.n_snapshots

    def add(self, z_rows, v_local, p):
        self.set(z_rows)
        self.companion.getArray()[:] = np.asarray(v_local, dtype=np.float64).ravel()
        added = self.pod.snapshot_matrix.process_and_append_to_snapshot_lists(
            self.vec, np.asarray(p, dtype=np.float64).ravel().copy(), companion=self.companion)
        self.n_added += 1
        self.basis_key = None
        return added

    def ensure_basis(self, p, rb_size, basis_kwargs):
        p = np.asarray(p, dtype=np.float64).ravel()
        mode = self.pod.basis_mode
        key = (self.n_added,) if mode == 'global' else (self.n_added, p.tobytes())
        if key == self.basis_key:
            return
        rank = self.pod.snapshot_matrix.rank
        self.pod.construct_basis(rb_size=rb_size if rb_size is not None else max(rank, 1),
                                 local_parametervector=p, layout_vec=self.vec, **basis_kwargs)
        self.basis_key = key

    def project(self, z_rows, n_companion_local):
        """(companion image of the projection, this rank's per-row residual norms)."""
        if self.n_snapshots == 0 or self.pod.companion_basis is None:
            res = z_rows[self.rows, self.cols]
            return np.zeros(n_companion_local), np.linalg.norm(res, axis=1)
        a, e_local = self.pod.coordinates(self.set(z_rows))
        return self.pod.lift_companion(a), np.linalg.norm(e_local.reshape(-1, self.width), axis=1)

    def reverse(self, seed_local, out_rows):
        """Add this block's feature cotangent (this rank's rows) to out_rows (n_rows, 12)."""
        if self.n_snapshots == 0 or self.pod.companion_basis is None:
            return
        a_bar = self.pod.lift_companion_transpose(seed_local)
        out_rows[self.rows, self.cols] += self.pod.coordinates_transpose(a_bar, self.vec).reshape(-1, self.width)

    def destroy(self):
        self.pod.destroy()
        self.vec.destroy()
        self.companion.destroy()


class WarpROM:
    """The reduced warp: a displacement block and a rotation block (module docstring).

    The displacement block is always a global basis (its job is to be exact on
    the span of the shape variables). The rotation block takes PODBasis's
    options: ``basis_mode`` 'global' (every direction, rebuilt when a snapshot
    is added) or 'local_weighted' (distance-weighted around the current design
    ``p``, rebuilt per design), ``rb_size``, ``weightfunction``,
    ``n_nonzero_weights``, ``cubic_cutoff``, ``centering``, ``max_rank``,
    ``qr_rank_tol``. ``rotations=False`` (a warp without rotations) drops the
    rotation block: the reduced warp is then exact on the snapshot span.

    ``node_data`` is warp_rom_node_data's (nbr, weight, h_min, h) for the indicator.
    """

    def __init__(self, comm, n_feature_rows, n_interior_local, dim, node_data, rotations=True,
                 basis_mode='global', rb_size=None, weightfunction='Cubic', n_nonzero_weights=None,
                 cubic_cutoff=None, centering=None, max_rank=None, qr_rank_tol=1e-10):
        if centering not in (None, 'mean'):
            raise ValueError("WarpROM supports centering None or 'mean', got {!r}".format(centering))
        self.comm = comm
        self.dim = int(dim)
        self.n_rows = int(n_feature_rows)
        self.n_interior_local = int(n_interior_local)
        self.n_comp = self.n_interior_local * self.dim
        self.nbr, self.weight, self.h_min, self.h = node_data
        self.rb_size = rb_size
        self.basis_kwargs = dict(weightfunction=weightfunction, n_nonzero_weights=n_nonzero_weights,
                                 cubic_cutoff=cubic_cutoff)
        self.u = _FeatureBlock(comm, self.n_rows, slice(0, 3), self.n_comp, basis_mode='global',
                               max_rank=max_rank, qr_rank_tol=qr_rank_tol)
        self.m = _FeatureBlock(comm, self.n_rows, slice(3, 12), self.n_comp, basis_mode=basis_mode,
                               centering=centering, max_rank=max_rank, qr_rank_tol=qr_rank_tol) \
            if rotations else None
        self.basis_mode = basis_mode

    @property
    def n_snapshots(self):
        """Rotation snapshots (full warps); the displacement snapshots without rotations."""
        return self.m.n_snapshots if self.m is not None else self.u.n_snapshots

    @property
    def rank(self):
        blk = self.m if self.m is not None else self.u
        return blk.pod.snapshot_matrix.rank

    @property
    def u_rank(self):
        return self.u.pod.snapshot_matrix.rank

    def _rows(self, z):
        return np.asarray(z).reshape(self.n_rows, 12)

    def _gather_rows(self, local):
        return np.concatenate(self.comm.allgather(np.asarray(local, dtype=np.float64)))

    def displacement_part(self, z, p):
        """(A_u u projected (n_interior, dim), max residual |du_i|) -- exact when u is
        in the span of the displacement snapshots. Collective."""
        self.u.ensure_basis(p, None, {})
        v, res = self.u.project(self._rows(z), self.n_comp)
        res_max = self.comm.allreduce(float(res.max()) if res.size else 0.0, op=MPI.MAX)
        return v.reshape(self.n_interior_local, self.dim), res_max

    def add_displacement_snapshot(self, z, v_u, p):
        """A rotation-free warp v_u = A_u u of the features' u. Collective."""
        return self.u.add(self._rows(z), v_u, p)

    def add_rotation_snapshot(self, z, v_m, p):
        """v_m = full warp - A_u u, the rotation part of the warp of z. Collective."""
        return self.m.add(self._rows(z), v_m, p)

    def forward(self, z, p):
        """(v_local (n_interior, dim), eta): the reduced interior motions of the
        features z at design p, and the indicator. Collective."""
        rows = self._rows(z)
        v_u, du_max = self.displacement_part(z, p)
        v = v_u.reshape(-1)
        est = np.full(self.n_interior_local, du_max)
        if self.m is not None:
            self.m.ensure_basis(p, self.rb_size, self.basis_kwargs)
            v_m, res_local = self.m.project(rows, self.n_comp)
            v = v + v_m
            res = self._gather_rows(res_local)           # (n_rows,) per-row ||dM_i||_F
            if self.nbr.size:
                est = est + (res[self.nbr] * self.weight * self.h[:, None]).max(axis=1)
        local_eta = float((est / self.h).max()) if self.n_interior_local else 0.0
        eta = self.comm.allreduce(local_eta, op=MPI.MAX)
        return v.reshape(self.n_interior_local, self.dim), eta

    def reverse(self, seed_local, p):
        """The cotangent of the (replicated) features for a cotangent ``seed_local``
        (n_interior, dim) of this rank's interior motions, at design p -- nonzero
        only on this rank's feature rows, so the per-rank results sum to the full
        cotangent (linear). Collective."""
        seed = np.asarray(seed_local, dtype=np.float64).reshape(-1)
        out = np.zeros((self.n_rows, 12))
        self.u.ensure_basis(p, None, {})
        self.u.reverse(seed, out)
        if self.m is not None:
            self.m.ensure_basis(p, self.rb_size, self.basis_kwargs)
            self.m.reverse(seed, out)
        return out.reshape(-1)

    def destroy(self):
        self.u.destroy()
        if self.m is not None:
            self.m.destroy()
