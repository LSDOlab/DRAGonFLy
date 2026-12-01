"""Many IDW warps at once by sparse-dense products, on idwarp_jax's kd-tree data.

idwarp_jax's kd-tree warper moves a volume point x by

    sum_{k real} wbar_k(x) [(M_k - I) x + b_k]  +  R sum_{k mirrored} wbar_k(x) [(M_k - I) R x + b_k]

over the sources k its routes keep for x (surface nodes, and kd-tree clusters with the area-weighted means of their
nodes' (M, b)), R = diag(1, -1, 1) the y = 0 reflection and wbar_k(x) the normalized weights, which depend only on
the undeformed geometry and the routes. For K surfaces at once, only (M_k, b_k) change: SpMMWarp stacks every
surface's source features [b_k, M_k - I] into one (n_sources, 12 K) matrix G, turns each batch of volume points'
weights into two sparse (batch x n_sources) matrices, for the real and the mirrored sources, and multiplies them
with G. Every interaction then adds one contiguous row of G instead of K gathers of (M_k, b_k): on the STW L3 mesh
(3 ranks) the reduced warp's seeding takes 50 s instead of 479 s one surface at a time (err_tol 5e-4).

Only the package's preprocessing is used -- the tree, the routes and their expansion (expand_route_rows) and its
cluster-aggregation topology -- so this works with idwarp_jax's main branch. The weights, the aggregation and the
products are recomputed here exactly as the package's kernels do them (to rounding: the order of summation differs);
tests/test_idwarp_spmm.py checks the result against the package's own warp.
"""
import numpy as np
import scipy.sparse as sp

from idwarp_jax.kdT_vol_warper._kdtree_preprocessing import expand_route_rows
from idwarp_jax.kdT_vol_warper._kdtree_warper import _prepare_aggregation_topology

_SIGN = np.array([1.0, -1.0, 1.0])


class SpMMWarp:
    """Batched warps of the kd-tree warper whose aux["kdtree"] is `kdtree`, over its reference volume points.

    kdtree : the package's implementation data (tree, routes, route_buckets, surface_area, ldef, wall_points,
        area_weighted_nodes).
    volume_points : (n_volume, 3), the warper's reference volume points.
    aExp, bExp, alpha, warp_eps : the warper's weight settings.
    target_batch_interactions : volume points per batch times their padded route width (memory of one batch's
        weights: ~60 bytes per interaction).
    column_block_bytes : G is multiplied in column blocks of at most this size, so the rows it reads stay in cache.
    """

    def __init__(self, kdtree, volume_points, aExp, bExp, alpha, warp_eps,
                 target_batch_interactions=1_000_000, max_batch_points=4096, column_block_bytes=32 * 2**20):
        self.tree = kdtree["tree"]
        self.routes = kdtree["routes"]
        self.ldef = float(kdtree["ldef"])
        self.n_surface = len(kdtree["wall_points"])
        self.n_tree = len(self.tree.start)
        self.n_source = self.n_surface + self.n_tree
        area = np.asarray(kdtree["surface_area"], dtype=np.float64)
        self.source_X0 = np.concatenate((np.asarray(kdtree["wall_points"], dtype=np.float64),
                                         np.asarray(self.tree.center, dtype=np.float64)), axis=0)
        self.source_area = np.concatenate((area, np.asarray(self.tree.area, dtype=np.float64)))
        self.topology = _prepare_aggregation_topology(self.tree, area, bool(kdtree["area_weighted_nodes"]))
        self.X = np.asarray(volume_points, dtype=np.float64)
        self.aExp, self.bExp, self.alpha_b = float(aExp), float(bExp), float(alpha) ** float(bExp)
        self.warp_eps = float(warp_eps)
        self.column_block_bytes = int(column_block_bytes)
        self.batches = []
        for width, rows in kdtree["route_buckets"].items():
            size = max(1, min(int(max_batch_points), int(target_batch_interactions) // int(width)))
            for start in range(0, len(rows), size):
                self.batches.append((int(width), np.asarray(rows[start:start + size])))

    # -- per surface ------------------------------------------------------------------------------------------
    def source_features(self, M, b):
        """(M, b) of every source, (n_source, 3, 3) and (n_source, 3), from the surface nodes' (n_surface, 3, 3)
        and (n_surface, 3): the package's aggregate_nodes (leaf means, then up the tree level by level)."""
        leaf_nodes, leaf_ids, leaf_w, leaf_den, levels = self.topology
        node_M = np.zeros((self.n_tree, 3, 3))
        node_b = np.zeros((self.n_tree, 3))
        node_M[leaf_nodes] = np.einsum("lw,lwij->lij", leaf_w, M[leaf_ids]) / leaf_den[:, None, None]
        node_b[leaf_nodes] = np.einsum("lw,lwi->li", leaf_w, b[leaf_ids]) / leaf_den[:, None]
        for node_ids, left, right, ls, rs, ps in levels:
            node_M[node_ids] = (node_M[left] * ls[:, None, None] + node_M[right] * rs[:, None, None]) \
                / ps[:, None, None]
            node_b[node_ids] = (node_b[left] * ls[:, None] + node_b[right] * rs[:, None]) / ps[:, None]
        return np.concatenate((M, node_M), axis=0), np.concatenate((b, node_b), axis=0)

    # -- per batch --------------------------------------------------------------------------------------------
    def batch_weights(self, width, rows):
        """The batch's normalized weights as sparse (len(rows) x n_source) matrices of its real and mirrored
        sources (the package's weights: A_k [(Ldef/d)^a + alpha^b (Ldef/d)^b] / (sum + warp_eps))."""
        enc = expand_route_rows(self.routes, self.tree, rows, self.n_surface, padded_width=width)
        valid, mirrored = enc != 0, enc < 0
        ids = np.maximum(np.abs(enc) - 1, 0)
        x = self.X[rows][:, None, :]
        e = np.where(mirrored[..., None], x * _SIGN, x)
        diff = e - self.source_X0[ids]
        ratio = self.ldef / np.sqrt(np.einsum("bwi,bwi->bw", diff, diff) + self.warp_eps)
        w = self.source_area[ids] * (ratio ** self.aExp + self.alpha_b * ratio ** self.bExp)
        w[~valid] = 0.0
        w /= w.sum(axis=1, keepdims=True) + self.warp_eps
        n = len(rows)
        mats = []
        for mask in (valid & ~mirrored, mirrored):
            indptr = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(mask.sum(axis=1), out=indptr[1:])
            mats.append(sp.csr_matrix((w[mask], ids[mask], indptr), shape=(n, self.n_source)))
        return mats

    # -- all surfaces -----------------------------------------------------------------------------------------
    def displacements(self, M, b):
        """Volume displacements (K, n_volume, 3) of K surfaces given by their nodes' rotations M (K, n_surface,
        3, 3), or None for a warp without rotations (M = I), and translations b (K, n_surface, 3),
        b_i = Xs_i - M_i Xs0_i. No pitch."""
        b = np.asarray(b, dtype=np.float64)
        K = b.shape[0]
        rotations = M is not None
        width_f = 12 if rotations else 3
        G = np.empty((self.n_source, K, width_f))
        eye = np.eye(3)
        for j in range(K):
            Mj = np.asarray(M[j], dtype=np.float64) if rotations else np.broadcast_to(eye, (self.n_surface, 3, 3))
            sM, sb = self.source_features(Mj, b[j])
            G[:, j, :3] = sb
            if rotations:
                G[:, j, 3:] = (sM - eye).reshape(self.n_source, 9)
        per_block = int(max(1, min(K, self.column_block_bytes // (self.n_source * width_f * 8))))
        blocks = [(a, min(a + per_block, K)) for a in range(0, K, per_block)]
        G = G.reshape(self.n_source, K * width_f)
        G_blocks = [np.ascontiguousarray(G[:, a * width_f:c * width_f]) for a, c in blocks]
        del G
        out = np.empty((K,) + self.X.shape)
        for width, rows in self.batches:
            W_real, W_mirror = self.batch_weights(width, rows)
            x = self.X[rows]
            xm = x * _SIGN
            n = len(rows)
            for (a, c), Gb in zip(blocks, G_blocks):
                k = c - a
                parts = []
                for W, xe in ((W_real, x), (W_mirror, xm)):
                    S = np.asarray(W @ Gb).reshape(n, k, width_f)
                    v = S[..., :3].copy()
                    if rotations:
                        v += np.einsum("nkij,nj->nki", S[..., 3:].reshape(n, k, 3, 3), xe)
                    parts.append(v)
                out[a:c, rows] = np.swapaxes(parts[0] + parts[1] * _SIGN, 0, 1)
        return out
