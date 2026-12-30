"""
Proper orthogonal decomposition (POD) of solution snapshots, distributed over
MPI with PETSc.

SnapshotMatrix keeps the snapshot matrix S = [x_1, ..., x_n] only as its
incrementally updated, optionally truncated SVD, in a weighted inner product
(x, y)_W = x^T W y. PODBasis turns that SVD into a reduced basis for the
current design point::

  global          the leading rb_size left-singular vectors of S;
  local_weighted  the leading left-singular vectors of S diag(w), with
                  partition-of-unity weights w that decay with the distance
                  between each snapshot's parameter vector and the current
                  one (compact-support cubic by default).

Both bases are W-orthonormal (V^T W V = I). core/reduced_order_model.py
builds W and drives the reduced solves.

The local_weighted basis can be centred on an offset c in the span of the
snapshots, u = V a + c (PODBasis centering): their weighted mean, or the
warm-start solution of the current solve. Since the snapshots exist only as
their SVD S = U Sigma VT, c is taken in the span of U, c = U g, and
subtracting it from every weighted column is the rank-one update
Sigma VT diag(w) - g (1^T diag(w)) of the small factor: only that changes.

The local_weighted basis also has a derivative (construct_basis
snapshot_changes, PODBasis.basis_derivatives): how its modes and its offset
change when each snapshot x_i moves by a given dx_i, e.g. along its
sensitivities towards the current design, dx_i = du/dmu (mu - mu_i).
"""
import warnings
from copy import deepcopy
from time import perf_counter

import numpy as np
import scipy.linalg as sp_la
from scipy.spatial.distance import cdist
from mpi4py import MPI
from petsc4py import PETSc

from dragonfly_sim.utils.pod_utils import (petsc_dense_from_local_block,
                                           petsc_small_mat_from_numpy, petsc_small_vec_from_numpy,
                                           petsc_small_mat_to_numpy, cubic_dist_hat,
                                           cubic_dist_hat_fixed, basis_size_floor, cubic_weights,
                                           cubic_weight_slopes, svd_mode_derivatives)


class SnapshotMatrix:
    """
    Incremental weighted QR and SVD of the snapshot matrix.

    Each snapshot x_k (a PETSc Vec in the state layout) updates a weighted QR
    decomposition S = Q R with Q^T W Q = I, then the SVD of the small R; Q is
    rotated into R's left-singular basis every update (Q <- Q U_R), so Q IS
    the SVD's U and only one dense n_dofs x rank matrix is stored. The
    rotation is also what makes truncation to max_rank the standard truncated
    incremental SVD.

    Storage: Q distributed (MATDENSE, rows in the state layout); R, Sigma,
    VT small and replicated on PETSc.COMM_SELF. W is any object with
    W.mult(x, y) (a PETSc Mat or utils/pod_utils.DiagonalWeight), or None
    for the Euclidean inner product.

    A snapshot is rejected (no new column) when its parameter vector
    duplicates an earlier one; its location and the weights reconstructing it
    from the existing snapshots are kept, and the local_weighted basis
    redistributes its weight onto those. A rank-deficient snapshot -- one in
    the span of Q up to a weighted residual ||x - Q Q^T W x||_W below
    qr_rank_tol ||x||_W, a test independent of the snapshot's scale -- adds a
    column to R/VT but not to Q, so row i of the parameter array matches
    column i of R/VT, never of Q.

    Companions: a snapshot may carry a companion v_k = L x_k, the image of
    x_k under some linear map L (any row layout, e.g. another field or
    another mesh). P (distributed MATDENSE in the companion layout) then
    undergoes exactly the column operations Q does -- the new direction is
    (v_k - P r) / rho with the r and rho of x_k's projection, and every
    rotation/truncation of Q is applied to P too -- so P = L Q holds
    throughout, without L ever being known. A rank-deficient snapshot's
    companion residual is dropped along with x_k's. Either every snapshot
    carries a companion or none does.
    """

    def __init__(self, comm, n_dofs=None, W=None, qr_rank_tol=1e-10, reorthogonalize=True,
                 max_rank=None):
        self.comm = comm
        self.n_dofs = n_dofs              # expected global size, checked on the first snapshot
        self.W = W
        self.qr_rank_tol = qr_rank_tol    # relative weighted residual needed for a new basis direction
        self.reorthogonalize = reorthogonalize
        self.max_rank = max_rank          # None: Q gains a column per accepted snapshot, unbounded

        self.Q = None      # n_dofs x r, distributed, W-orthonormal columns (== U)
        self.P = None      # companion: n_companion x r, distributed, P = L Q (see class docstring)
        self._has_companion = None   # fixed by the first snapshot
        self.R = None      # r x n
        self.Sigma = None  # r
        self.VT = None     # r x n

        self.rank = 0
        self.n_snapshots = 0

        self.snapshot_parameter_array = np.array([])
        self.snapshot_list_parameters = []
        # the kind of each snapshot (column of R/VT): None for a state, any other tag (e.g.
        # ('adjoint', row) in core/reduced_order_model.py) for data at the same design that is
        # not a state. Duplicates are detected among snapshots of one tag; centring
        # (PODBasis) applies to state columns only.
        self.snapshot_list_tags = []
        self.rejected_snapshot_parameters = []
        # rejected_snapshot_reconstruction_weights[j] has the length n_snapshots
        # had when rejection j happened; consumers zero-pad it. Valid because
        # columns of R are only ever appended, never reordered or dropped
        # (truncation trims rows).
        self.rejected_snapshot_reconstruction_weights = []

    # ------------------------------------------------------------------
    # Parameter bookkeeping
    # ------------------------------------------------------------------
    def construct_snapshot_parameter_array(self):
        self.snapshot_parameter_array = np.vstack(self.snapshot_list_parameters)

    def _is_duplicate_parameter(self, par_vec, tag=None):
        same = [p for p, t in zip(self.snapshot_list_parameters, self.snapshot_list_tags) if t == tag]
        if len(same) == 0:
            return False
        return cdist(par_vec[None, :], np.vstack(same)).min() <= 1e-10

    @property
    def state_mask(self):
        """Per snapshot (column of R/VT): 1.0 for a state, 0.0 for another kind."""
        return np.array([t is None for t in self.snapshot_list_tags], dtype=float)

    # ------------------------------------------------------------------
    # Snapshot update
    # ------------------------------------------------------------------
    def _apply_W(self, x):
        """(W x, owned): W x as a fresh Vec, or x itself when unweighted --
        `owned` says whether the caller must destroy it."""
        if self.W is None:
            return x, False
        Wx = x.duplicate()
        self.W.mult(x, Wx)
        return Wx, True

    def process_and_append_to_snapshot_lists(self, x_k, par_vec, tag=None, companion=None):
        """
        Incorporate snapshot `x_k` (not modified) with parameter vector
        `par_vec` and kind `tag` (None: a state). Returns True if it added a
        new basis direction, False if it was a duplicate parameter (among
        snapshots of its tag) or rank-deficient within qr_rank_tol.

        `companion` (a PETSc Vec in its own layout, not modified) is L x_k for
        a linear map L common to all snapshots; see the class docstring.
        """
        has_companion = companion is not None
        if self._has_companion is None:
            self._has_companion = has_companion
        elif self._has_companion != has_companion:
            raise ValueError("either every snapshot carries a companion or none does")

        if self._is_duplicate_parameter(par_vec, tag):
            PETSc.Sys.Print("Snapshot parameter vector already present; keeping its location and "
                            "reconstruction weights, adding no column.")
            Wx, owns_Wx = self._apply_W(x_k)
            r_vec_np, _, rho = self._project_onto_Q(x_k, Wx)
            x_norm = self._weighted_norm(x_k, Wx)
            if owns_Wx:
                Wx.destroy()
            d = np.linalg.lstsq(petsc_small_mat_to_numpy(self.R), r_vec_np, rcond=None)[0]
            if rho > self.qr_rank_tol * x_norm:
                PETSc.Sys.Print("WARNING: the snapshot at a duplicate parameter location is not well "
                                "reconstructed by the existing basis (relative weighted residual "
                                "{:.6e} > qr_rank_tol {:.6e})".format(rho / x_norm, self.qr_rank_tol))
            self.rejected_snapshot_parameters += [deepcopy(par_vec)]
            self.rejected_snapshot_reconstruction_weights += [d]
            return False

        if self.n_dofs is not None and self.Q is None:
            assert x_k.getSize() == self.n_dofs, (
                "snapshot size {} does not match n_dofs {}".format(x_k.getSize(), self.n_dofs))

        t0 = perf_counter()
        new_direction_found = self._update_weighted_QR_and_SVD(x_k, companion)
        self.snapshot_list_parameters += [deepcopy(par_vec)]
        self.snapshot_list_tags += [tag]
        PETSc.Sys.Print("Snapshot append time: {}".format(perf_counter() - t0))

        assert len(self.snapshot_list_parameters) == self.n_snapshots
        if not new_direction_found:
            PETSc.Sys.Print("Snapshot added no new basis direction (relative weighted residual below "
                            "{}); rank remains {}.".format(self.qr_rank_tol, self.rank))
        return new_direction_found

    def process_and_append_batch(self, X_local, par_vecs, layout_vec, tags=None, companions_local=None,
                                 overwrite=False):
        """
        Incorporate several snapshots at once: the columns of X_local (this rank's rows, in the layout of
        `layout_vec`), with parameter vectors `par_vecs` and kinds `tags` (default None: states), and
        optionally the companions' columns `companions_local` (this rank's rows of L x_j). Returns one bool
        per snapshot, as process_and_append_to_snapshot_lists would, in order.

        The result is that of appending them one at a time -- the same directions are accepted (each
        snapshot's relative weighted residual against the earlier ones, qr_rank_tol) and the same
        bookkeeping -- up to round-off, except that with max_rank the basis is truncated once at the end
        instead of after every snapshot (keeping the leading directions of all of them). But Q and the
        companion P are rotated into the new singular basis once, instead of once per snapshot: one
        O(n (r + b)^2) update instead of b of them (the one-at-a-time cost grows with the square of the
        rank), and the projection reads Q twice for the whole batch instead of twice per snapshot.

        Memory: the residuals and then the new directions live in one (n_local, b) array -- X_local itself
        with `overwrite` (a float64 array; its contents are then undefined), else a copy -- besides one
        column at a time; with companions, likewise one (n_companion_local, b) array. Duplicate parameters
        (among the earlier snapshots of a tag or within the batch) take the one-at-a-time path after the
        batch. Collective.
        """
        comm = self.comm
        if not (overwrite and isinstance(X_local, np.ndarray) and X_local.dtype == np.float64):
            X_local = np.array(X_local, dtype=np.float64)
            overwrite = True
        n = X_local.shape[1]
        tags = [None] * n if tags is None else list(tags)
        has_companion = companions_local is not None
        if self._has_companion is None:
            self._has_companion = has_companion
        elif self._has_companion != has_companion:
            raise ValueError("either every snapshot carries a companion or none does")
        if self.n_dofs is not None and self.Q is None:
            assert layout_vec.getSize() == self.n_dofs, (
                "snapshot size {} does not match n_dofs {}".format(layout_vec.getSize(), self.n_dofs))
        pars = [np.asarray(p, dtype=np.float64).ravel() for p in par_vecs]
        batch, later = [], []
        for j in range(n):
            dup = self._is_duplicate_parameter(pars[j], tags[j]) or any(
                tags[i] == tags[j] and np.linalg.norm(pars[j] - pars[i]) <= 1e-10 for i in batch)
            (later if dup else batch).append(j)
        added = [False] * n
        t0 = perf_counter()
        # the duplicates' columns, before the batch overwrites them
        later_cols = {j: X_local[:, j].copy() for j in later}

        if batch:
            work, Wwork = layout_vec.duplicate(), layout_vec.duplicate()

            def W_cols(M):
                if self.W is None:
                    return M
                out = np.empty_like(M)
                for c in range(M.shape[1]):
                    work.setArray(M[:, c])
                    self.W.mult(work, Wwork)
                    out[:, c] = Wwork.getArray(readonly=True)
                return out

            def gdot(A, B):
                return comm.allreduce(A.T @ B, op=MPI.SUM)

            b = len(batch)
            # the batch's columns first, in place (a no-op without duplicates)
            for i, j in enumerate(batch):
                if i != j:
                    X_local[:, i] = X_local[:, j]
            E = X_local[:, :b]
            x_norms = np.sqrt(np.maximum(comm.allreduce(np.einsum('ij,ij->j', E, W_cols(E)), op=MPI.SUM), 0.0))
            # against the current basis: block CGS2 (Q read twice for all columns), updated a column at a time
            r_old = 0 if self.Q is None else self.Q.getSize()[1]
            C_old = np.zeros((r_old, b))
            if r_old:
                Q_local = self.Q.getDenseArray()
                for _ in range(2 if self.reorthogonalize else 1):
                    C = gdot(Q_local, W_cols(E))
                    for j in range(b):
                        E[:, j] -= Q_local @ C[:, j]
                    C_old += C
            # among themselves, in order, with the one-at-a-time rank test. New direction m is stored in
            # column m <= j of E, whose residual has been used by then
            C_new = np.zeros((b, b))        # row i: coefficients on new direction i
            creator = []                    # the batch column that made each new direction
            for j in range(b):
                e = E[:, j].copy()
                m = len(creator)
                if m:
                    D = E[:, :m]
                    for _ in range(2 if self.reorthogonalize else 1):
                        c = gdot(D, W_cols(e[:, None])[:, 0])
                        e -= D @ c
                        C_new[:m, j] += c
                rho = float(np.sqrt(max(comm.allreduce(float(e @ W_cols(e[:, None])[:, 0]), op=MPI.SUM), 0.0)))
                if rho > self.qr_rank_tol * x_norms[j]:
                    E[:, m] = e / rho
                    C_new[m, j] = rho
                    creator.append(j)
                    added[batch[j]] = True
                del e
            work.destroy()
            Wwork.destroy()
            m = len(creator)
            D = E[:, :m]                    # the new directions, W-orthonormal
            # the companions of the new directions: the same column operations
            G = None
            if has_companion:
                F = np.array(np.asarray(companions_local, dtype=np.float64)[:, batch], copy=True)
                if self.P is not None and r_old:
                    F -= self.P.getDenseArray() @ C_old
                G = np.empty((F.shape[0], m))
                for i, j in enumerate(creator):
                    G[:, i] = (F[:, j] - G[:, :i] @ C_new[:i, j]) / C_new[i, j]
                del F

            R_old = petsc_small_mat_to_numpy(self.R)
            n_old = R_old.shape[1]
            R_new = np.zeros((r_old + m, n_old + b))
            R_new[:r_old, :n_old] = R_old
            R_new[:r_old, n_old:] = C_old
            R_new[r_old:, n_old:] = C_new[:m]
            if R_new.shape[0] > 0:
                U_R, Sigma, VT = sp_la.svd(R_new, full_matrices=False)
            else:
                PETSc.Sys.Print("WARNING: the snapshots have weighted norms below tolerance {}; basis remains "
                                "empty.".format(self.qr_rank_tol))
                U_R, Sigma, VT = np.zeros((0, 0)), np.zeros((0,)), np.zeros((0, R_new.shape[1]))
            if self.Q is not None or m:
                k = Sigma.shape[0] if self.max_rank is None else min(Sigma.shape[0], self.max_rank)
                Q_new = self._rotated_Q(D if m else None, U_R, k)
                if has_companion:
                    P_new = self._rotated(self.P, G if m else None, U_R, k)
                    if self.P is not None and self.P is not P_new:
                        self.P.destroy()
                    self.P = P_new
                Sigma, VT = Sigma[:k], VT[:k, :]
                R_new = Sigma[:, None] * VT
            else:
                Q_new = None
            if self.Q is not None and self.Q is not Q_new:
                self.Q.destroy()
            for obj in (self.R, self.Sigma, self.VT):
                if obj is not None:
                    obj.destroy()
            self.Q = Q_new
            self.R = petsc_small_mat_from_numpy(R_new)
            self.Sigma = petsc_small_vec_from_numpy(Sigma)
            self.VT = petsc_small_mat_from_numpy(VT)
            self.rank = 0 if self.Q is None else self.Q.getSize()[1]
            self.n_snapshots = self.R.getSize()[1]
            self.snapshot_list_parameters += [deepcopy(par_vecs[j]) for j in batch]
            self.snapshot_list_tags += [tags[j] for j in batch]
            assert len(self.snapshot_list_parameters) == self.n_snapshots
            PETSc.Sys.Print("Snapshot batch append: {} snapshots, {} new directions, rank {}, {:.3f} s".format(
                b, m, self.rank, perf_counter() - t0))

        if later:
            vec = layout_vec.duplicate()
            comp = None
            for j in later:
                vec.setArray(later_cols[j])
                if has_companion:
                    comp = PETSc.Vec().createMPI((companions_local.shape[0], PETSc.DECIDE), comm=comm)
                    comp.setArray(np.asarray(companions_local)[:, j])
                added[j] = self.process_and_append_to_snapshot_lists(vec, par_vecs[j], tag=tags[j],
                                                                     companion=comp)
                if comp is not None:
                    comp.destroy()
            vec.destroy()
        return added

    def _project_onto_Q(self, x_k, Wx):
        """
        W-orthogonal projection of x_k onto Q: (r, e_local, rho) with r =
        Q^T W x_k (replicated), e_local this rank's slice of x_k - Q r, and
        rho = sqrt(e^T W e). `Wx` is W x_k (or x_k when unweighted).

        With reorthogonalize, a second projection pass (CGS2) removes the
        round-off a single pass leaves when x_k is nearly in span(Q), as
        snapshots from nearby design points are; without it orthogonality
        degrades catastrophically over many updates.
        """
        comm = self.comm
        x_local = x_k.getArray(readonly=True)
        Wx_local = Wx.getArray(readonly=True)

        if self.Q is None:
            r_vec_np = np.zeros((0,))
            e_local = np.array(x_local, copy=True)
        else:
            Q_local = self.Q.getDenseArray()
            r_vec_np = comm.allreduce(Q_local.T @ Wx_local, op=MPI.SUM)
            e_local = x_local - Q_local @ r_vec_np
            if self.reorthogonalize:
                e_tmp = x_k.duplicate()
                e_tmp.setArray(e_local)
                We_tmp, owns = self._apply_W(e_tmp)
                r_vec2_np = comm.allreduce(Q_local.T @ We_tmp.getArray(readonly=True), op=MPI.SUM)
                if owns:
                    We_tmp.destroy()
                e_tmp.destroy()
                e_local = e_local - Q_local @ r_vec2_np
                r_vec_np = r_vec_np + r_vec2_np

        e_vec = x_k.duplicate()
        e_vec.setArray(e_local)
        We_vec, owns = self._apply_W(e_vec)
        rho = float(np.sqrt(max(np.real(e_vec.dot(We_vec)), 0.0)))
        if owns:
            We_vec.destroy()
        e_vec.destroy()
        return r_vec_np, e_local, rho

    def _weighted_norm(self, x, Wx):
        """||x||_W = sqrt(x^T W x), given W x. Collective."""
        return float(np.sqrt(max(np.real(x.dot(Wx)), 0.0)))

    # rows of Q rotated per block in _rotated_Q: a block of ~ROTATION_BLOCK_ENTRIES
    # entries is the only temporary
    ROTATION_BLOCK_ENTRIES = 2**22

    def _rotated_Q(self, e_local, U_R, k):
        """Q' = [Q e] U_R[:, :k]; see _rotated. Collective."""
        return self._rotated(self.Q, e_local, U_R, k)

    def _rotated(self, mat, e_local, U_R, k):
        """
        mat' = [mat e] U_R[:, :k] = mat U_R[:r, :k] (+ e U_R[r:, :k] with new directions e,
        this rank's slice: one column, or several as an (n_local, m) array), without forming
        [mat e]: a block of rows at a time, written straight into mat', or over mat itself
        when its width does not change (k = r, e.g. at max_rank). The peak is then mat and
        mat' (one copy of mat in place) instead of mat, [mat e], the product and mat'. Used
        for Q and for the companion P, which see the same column operations. Collective.
        """
        comm = self.comm
        r = 0 if mat is None else mat.getSize()[1]
        mat_local = None if mat is None else mat.getDenseArray()
        if e_local is not None and e_local.ndim == 1:
            e_local = e_local[:, None]
        n_local = mat_local.shape[0] if mat_local is not None else e_local.shape[0]
        top = U_R[:r, :k]
        e_row = None if e_local is None else U_R[r:r + e_local.shape[1], :k]
        if mat is not None and k == r:
            mat_new, out = mat, mat_local
        else:
            M_global = comm.allreduce(n_local, op=MPI.SUM)
            mat_new = PETSc.Mat().createDense(size=((n_local, M_global), (PETSc.DECIDE, k)), comm=comm)
            mat_new.setUp()
            out = mat_new.getDenseArray()
        block = max(1, self.ROTATION_BLOCK_ENTRIES // max(k, 1))
        for start in range(0, n_local, block):
            rows = slice(start, min(start + block, n_local))
            part = mat_local[rows] @ top if r > 0 else np.zeros((rows.stop - rows.start, k))
            if e_row is not None:
                part += e_local[rows] @ e_row
            out[rows] = part
        mat_new.assemble()
        return mat_new

    def _update_weighted_QR_and_SVD(self, x_k, companion=None):
        comm = self.comm
        Wx, owns_Wx = self._apply_W(x_k)
        r_vec_np, e_local, rho = self._project_onto_Q(x_k, Wx)
        # the companion's residual, with x_k's projection coefficients: L e = v - P r
        f_local = None
        if companion is not None:
            v_local = np.array(companion.getArray(readonly=True), copy=True)
            f_local = v_local if self.P is None else v_local - self.P.getDenseArray() @ r_vec_np
        x_norm = self._weighted_norm(x_k, Wx)
        if owns_Wx:
            Wx.destroy()
        # relative test: the snapshot's part outside span(Q) must exceed
        # qr_rank_tol times its own size (a zero snapshot never qualifies)
        new_direction_found = rho > self.qr_rank_tol * x_norm

        # R (small, replicated)
        R_old_np = petsc_small_mat_to_numpy(self.R)
        if new_direction_found:
            if R_old_np.shape[0] > 0:
                R_new_np = np.block([[R_old_np, r_vec_np[:, None]],
                                     [np.zeros((1, R_old_np.shape[1])), rho]])
            else:
                R_new_np = np.array([[rho]])
        elif R_old_np.shape[0] > 0:
            R_new_np = np.column_stack([R_old_np, r_vec_np])
        else:
            PETSc.Sys.Print("WARNING: first snapshot has weighted norm below tolerance {}; basis "
                            "remains empty.".format(self.qr_rank_tol))
            R_new_np = np.zeros((0, R_old_np.shape[1] + 1))

        # SVD of the small R, computed redundantly (and identically) on every rank
        if R_new_np.shape[0] > 0 and R_new_np.shape[1] > 0:
            U_R_np, Sigma_np, VT_np = sp_la.svd(R_new_np, full_matrices=False)
        else:
            U_R_np, Sigma_np, VT_np = np.zeros((0, 0)), np.zeros((0,)), np.zeros((0, R_new_np.shape[1]))

        # Rotate [Q e] (e the new direction, if any) into R's left-singular basis,
        # truncated to max_rank: Q' = [Q e] U_R[:, :k], R' = diag(Sigma[:k]) VT[:k].
        # Q' stays W-orthonormal, Q' R' is the rank-k truncation of the snapshot
        # matrix, and the SVD of R' has U = I, so U = Q'.
        if self.Q is not None or new_direction_found:
            k = Sigma_np.shape[0] if self.max_rank is None else min(Sigma_np.shape[0], self.max_rank)
            Q_new = self._rotated_Q(e_local / rho if new_direction_found else None, U_R_np, k)
            if f_local is not None:
                P_new = self._rotated(self.P, f_local / rho if new_direction_found else None, U_R_np, k)
                if self.P is not None and self.P is not P_new:
                    self.P.destroy()
                self.P = P_new
            Sigma_np = Sigma_np[:k]
            VT_np = VT_np[:k, :]
            R_new_np = Sigma_np[:, None] * VT_np
        else:
            Q_new = None
        if self.Q is not None and self.Q is not Q_new:
            self.Q.destroy()
        for obj in (self.R, self.Sigma, self.VT):
            if obj is not None:
                obj.destroy()

        self.Q = Q_new
        self.R = petsc_small_mat_from_numpy(R_new_np)
        self.Sigma = petsc_small_vec_from_numpy(Sigma_np)
        self.VT = petsc_small_mat_from_numpy(VT_np)
        self.rank = 0 if self.Q is None else self.Q.getSize()[1]
        self.n_snapshots = self.R.getSize()[1]
        return new_direction_found

    # ------------------------------------------------------------------
    # Read-only surface
    # ------------------------------------------------------------------
    @property
    def U(self):
        """The left-singular vectors: the same object as self.Q."""
        return self.Q

    @property
    def full_SVD_triplet(self):
        return (self.U, self.Sigma, self.VT)

    @property
    def companion(self):
        """The companion of U (P = L U), or None."""
        return self.P

    def print_info(self):
        if self.Q is not None:
            PETSc.Sys.Print("Snapshot SVD: basis {} x {}, R {}, {} snapshots{}".format(
                self.Q.getSize()[0], self.Q.getSize()[1], self.R.getSize(), self.n_snapshots,
                "" if self.P is None else ", companion {} x {}".format(*self.P.getSize())))
        else:
            PETSc.Sys.Print("No snapshots processed yet.")

    def gather_dense_to_rank0_numpy(self, mat, root=0):
        """A distributed dense Mat as one numpy array on `root` (diagnostics)."""
        if mat is None:
            return None
        gathered = self.comm.gather(mat.getDenseArray().copy(), root=root)
        return np.vstack(gathered) if self.comm.Get_rank() == root else None

    def destroy(self):
        for obj in (self.Q, self.P, self.R, self.Sigma, self.VT):
            if obj is not None:
                obj.destroy()
        self.Q = self.P = self.R = self.Sigma = self.VT = None
        self.rank = 0


CENTERINGS = (None, 'mean', 'warm_start')


def resolve_centering(centering, subtract_mean, basis_mode):
    """
    The centring of a POD basis: None, 'mean' or 'warm_start'. centering='auto'
    is 'warm_start' for the local_weighted basis and None for the global one;
    subtract_mean (deprecated; None: not given) is centering='mean' (True) or
    None (False). Centring needs basis_mode='local_weighted': the snapshots
    exist only as their SVD, so it composes into the small weighted factor that
    only local_weighted forms.
    """
    if subtract_mean is not None:
        warnings.warn("subtract_mean is deprecated; use centering='mean' (or None)",
                      DeprecationWarning, stacklevel=3)
        if centering not in ('auto', None, 'mean'):
            raise ValueError("subtract_mean conflicts with centering={!r}".format(centering))
        centering = 'mean' if subtract_mean else None
    if centering == 'auto':
        centering = 'warm_start' if basis_mode == 'local_weighted' else None
    if centering not in CENTERINGS:
        raise ValueError("centering must be one of {} or 'auto', got {!r}".format(CENTERINGS, centering))
    if centering is not None and basis_mode != 'local_weighted':
        raise ValueError("centering={!r} needs basis_mode='local_weighted'".format(centering))
    return centering


class PODBasis:
    """
    A reduced basis from the snapshots in a SnapshotMatrix (see the module
    docstring for the basis modes). `basis` is the current basis, a
    distributed MATDENSE in the state layout, rebuilt (destroyed and
    reallocated) by every construct_basis call.

    centering (local_weighted only; see resolve_centering): None, 'mean' (the
    weighted mean of the snapshots, weighted as mean_weighting says) or
    'warm_start' (the warm-start solution passed to construct_basis, projected
    onto the snapshot span). `mean` is the offset c of the current basis, u =
    V a + c, or None. subtract_mean is the deprecated form of centering='mean'.

    With companion snapshots (SnapshotMatrix, P = L U), every basis also has
    its companion: companion_basis = L basis and companion_mean = L mean,
    built from the same small factors at no extra full-order cost. For a
    vector x, coordinates(x) gives the basis coordinates a and the residual
    of x; lift_companion(a) is then L (basis a + mean), the companion image of
    x's projection -- exact whenever x is in the span, whatever L is.
    """
    SUPPORTED_BASIS_MODES = ('global', 'local_weighted')
    WEIGHT_FUNCTIONS = ('Cubic', 'Linear', 'Quadratic', 'InverseDistance')
    # a warm start further than this (relative, in the W norm) from the snapshot
    # span loses that part from the offset, which is reported
    WARM_START_SPAN_TOL = 1e-6
    # singular values of the centred, weighted snapshots below this fraction of
    # the largest carry no direction and give no basis vector
    BASIS_RANK_RTOL = 1e-12
    # a centred column below this times its uncentred size (and the offset's share of it) is one the offset
    # cancels: the warm start's own snapshot, zero up to roundoff
    CENTRED_COLUMN_RTOL = 1e-10

    def __init__(self, comm, n_dofs, basis_mode='global', subtract_mean=None,
                 mean_weighting='snapshot_weights', IP_matrix=None, max_rank=None, qr_rank_tol=1e-10,
                 centering=None):
        if basis_mode not in self.SUPPORTED_BASIS_MODES:
            raise ValueError("basis_mode must be one of {}, got {!r}".format(
                self.SUPPORTED_BASIS_MODES, basis_mode))
        centering = resolve_centering(centering, subtract_mean, basis_mode)
        if mean_weighting not in ('uniform', 'snapshot_weights'):
            raise ValueError("mean_weighting must be 'uniform' or 'snapshot_weights', got {!r}".format(
                mean_weighting))
        self.comm = comm
        self.n_dofs = n_dofs
        self.basis_mode = basis_mode
        self.centering = centering
        self.mean_weighting = mean_weighting
        self.IP_matrix = IP_matrix
        self.snapshot_matrix = SnapshotMatrix(comm, n_dofs, W=IP_matrix, qr_rank_tol=qr_rank_tol,
                                              reorthogonalize=True, max_rank=max_rank)
        self.basis = None
        self.mean = None
        self.companion_basis = None   # L basis (companion snapshots only)
        self.companion_mean = None    # L mean (companion snapshots and centering only)
        # construct_basis(snapshot_changes=...): this rank's rows of the derivatives of the offset
        # (first column, with centering) and of the leading modes; else None
        self.basis_derivatives = None
        # ||u0 - U U^T W u0||_W / ||u0||_W of the last warm-start centring
        self.warm_start_span_residual = None
        # the local_weighted weights of the last basis, one per accepted snapshot
        # (column of VT), summing to 1, and the distances they come from (None with given weights);
        # None after a global (or one-snapshot) basis
        self.snapshot_weights = self.snapshot_distances = None
        # with snapshot_changes: the weights' derivative term (_local_weighted_snapshot_weights)
        self.snapshot_weight_slopes = None

    @property
    def subtract_mean(self):
        return self.centering is not None

    def _warm_start_projection(self, warm_start, U, Sig_np, VT_np):
        """
        (g, x), g = U^T W u0: the coordinates in U of the W-orthogonal projection
        of `warm_start` (a Vec in the state layout) onto the snapshot span, the
        offset U g. One projection onto U is the only full-order work.

        x is the snapshot least-squares fit of the warm start, the minimum-norm
        x with (Sigma VT) x = g (so S x = U g), for the log and for the offset's
        derivative (basis_derivatives) only: x grows like g / sigma_min when the
        warm start is not a well-scaled combination of the snapshots, and
        centring through it loses ~eps cond(Sigma) in relative accuracy; through
        g it does not depend on Sigma. Collective.
        """
        sm = self.snapshot_matrix
        U_local = U.getDenseArray()
        Wu, owns = sm._apply_W(warm_start)
        g = self.comm.allreduce(U_local.T @ Wu.getArray(readonly=True), op=MPI.SUM)
        u_norm = sm._weighted_norm(warm_start, Wu)
        if owns:
            Wu.destroy()
        x = np.linalg.lstsq(Sig_np[:, None] * VT_np, g, rcond=None)[0]
        # the part of u0 outside the span, formed explicitly: ||u0||_W^2 - ||g||^2
        # would cancel to sqrt(machine epsilon)
        e = warm_start.duplicate()
        e.getArray()[:] = warm_start.getArray(readonly=True) - U_local @ g
        We, owns = sm._apply_W(e)
        resid = sm._weighted_norm(e, We) / u_norm if u_norm > 0.0 else 0.0
        if owns:
            We.destroy()
        e.destroy()
        self.warm_start_span_residual = resid
        PETSc.Sys.Print("warm-start centring: snapshot coefficients {} (sum {:.6f}, norm {:.3e}); relative "
                        "distance of the warm start from the snapshot span {:.3e}".format(
                            x, x.sum(), np.linalg.norm(x), resid))
        if resid > self.WARM_START_SPAN_TOL:
            PETSc.Sys.Print("WARNING: the warm start lies outside the snapshot span (relative W-norm "
                            "residual {:.3e} > {:.1e}); the offset is its projection onto the span".format(
                                resid, self.WARM_START_SPAN_TOL))
        return g, x

    def _set_basis_from_product(self, U_local, M):
        """
        Rebuild self.basis as U M, U_local this rank's rows of the snapshot basis and M
        small and replicated, a block of rows at a time straight into the new Mat (no
        full-size temporary: for MDEIM a column is a whole Jacobian). (MatCreateSubMatrix
        is not used to slice columns of U: for MATDENSE it fails on a width change, and
        under MPI returns replicated columns or corrupts the heap, depending on how the
        column IS is split.) With companion snapshots, companion_basis = P M is rebuilt
        alongside, so it stays L basis.
        """
        if self.basis is not None:
            self.basis.destroy()
        self.basis = self._dense_product(U_local, M)
        if self.companion_basis is not None:
            self.companion_basis.destroy()
            self.companion_basis = None
        P = self.snapshot_matrix.companion
        if P is not None:
            self.companion_basis = self._dense_product(P.getDenseArray(), M)
        return self.basis

    def _dense_product(self, U_local, M):
        """A new distributed MATDENSE holding U M (U_local this rank's rows)."""
        n_local, k = U_local.shape[0], M.shape[1]
        mat = PETSc.Mat().createDense(
            size=((n_local, self.comm.allreduce(n_local, op=MPI.SUM)), (PETSc.DECIDE, k)), comm=self.comm)
        mat.setUp()
        out = mat.getDenseArray()
        block = max(1, SnapshotMatrix.ROTATION_BLOCK_ENTRIES // max(k, 1))
        for start in range(0, n_local, block):
            rows = slice(start, min(start + block, n_local))
            out[rows] = U_local[rows] @ M
        mat.assemble()
        return mat

    def _destroy_companion_mean(self):
        if self.companion_mean is not None:
            self.companion_mean.destroy()
            self.companion_mean = None

    def _local_weighted_snapshot_weights(self, local_parametervector, weightfunction,
                                         parameter_weights, n_nonzero_weights, rb_size,
                                         cubic_cutoff=None, with_slopes=False):
        """
        Partition-of-unity weights over the accepted snapshots (one per column
        of VT), from the distances between their parameter vectors and
        `local_parametervector`. Duplicate-parameter (rejected) snapshots take
        part in the distance weighting like accepted ones, and their weight is
        then redistributed onto the accepted snapshots that reconstruct them.

        with_slopes: also set snapshot_weight_slopes, (sum - w) / sum^2 dw/dd with the raw
        weights w and their slopes in the distance d (the distance range and support fixed):
        the weights' derivative as project-sandbox's POD.construct_POD_basis takes it. The
        duplicate-parameter snapshots then take no part.

        Returns (weights, distances of the accepted snapshots).
        """
        sm = self.snapshot_matrix
        sm.construct_snapshot_parameter_array()
        n_snapshots = sm.n_snapshots
        rejected = sm.rejected_snapshot_parameters
        n_rej = 0 if with_slopes else len(rejected)
        params = sm.snapshot_parameter_array
        if n_rej > 0:
            params = np.vstack([params, np.vstack(rejected)])

        parameter_distance = params - local_parametervector[None, :]
        if parameter_weights is not None:
            parameter_distance = parameter_distance * np.asarray(parameter_weights)[None, :]
        parameter_distnorm = np.linalg.norm(parameter_distance, ord=2, axis=1)
        min_dist = parameter_distnorm.min()
        max_dist = parameter_distnorm.max()

        # Every weighting divides by the spread of the distances; with none
        # (all snapshots equidistant, e.g. two symmetric perturbations) they
        # all reduce to uniform weights.
        if (max_dist - min_dist) <= 1e-12 * max(max_dist, 1.0):
            PETSc.Sys.Print("All snapshots are equidistant from the query point (distance {:.6e}); "
                            "using uniform snapshot weights.".format(min_dist))
            snapshot_weights = np.ones_like(parameter_distnorm)
            slopes = np.zeros_like(parameter_distnorm)
        elif weightfunction == "Cubic":
            if cubic_cutoff is not None:
                # c sets the support radius, but never below the radius that
                # gives the rb_size nearest accepted snapshots a nonzero weight:
                # the basis then always has rb_size columns (when the snapshots
                # span that many directions), and c can only widen the set of
                # snapshots that contribute
                dist_hat_c = cubic_dist_hat_fixed(min_dist, max_dist, cubic_cutoff)
                dist_floor = basis_size_floor(parameter_distnorm[:n_snapshots], rb_size,
                                              max_dist - min_dist)
                dist_hat = max(dist_hat_c, dist_floor)
                PETSc.Sys.Print("cubic support radius: c = {} gives {:.6e}, rb_size = {} needs {:.6e}; "
                                "using {:.6e}".format(cubic_cutoff, dist_hat_c, rb_size, dist_floor, dist_hat))
            else:
                k_target = rb_size if n_nonzero_weights is None else n_nonzero_weights
                dist_hat = cubic_dist_hat(parameter_distnorm, min_dist, max_dist, k_target)
            snapshot_weights = cubic_weights(parameter_distnorm, min_dist, dist_hat)
            slopes = cubic_weight_slopes(parameter_distnorm, min_dist, dist_hat)
        elif weightfunction == "Linear":
            avg_dist = (3 * min_dist + max_dist) / 4
            snapshot_weights = avg_dist / (avg_dist - min_dist) - parameter_distnorm / (avg_dist - min_dist)
            snapshot_weights[snapshot_weights < 0.] = 0.
            slopes = np.where(snapshot_weights > 0., -1.0 / (avg_dist - min_dist), 0.)
        elif weightfunction == "Quadratic":
            denominator = max_dist**2 - min_dist**2
            snapshot_weights = max_dist**2 / denominator - parameter_distnorm**2 / denominator
            slopes = -2.0 * parameter_distnorm / denominator
        elif weightfunction == "InverseDistance":
            inv = 1.0 / parameter_distnorm**2
            snapshot_weights = inv / inv.max()
            slopes = -2.0 * snapshot_weights / parameter_distnorm
        else:
            raise ValueError("weightfunction must be one of {}, got {!r}".format(
                self.WEIGHT_FUNCTIONS, weightfunction))

        w_acc = snapshot_weights[:n_snapshots]
        if n_rej > 0:
            D = np.zeros((n_snapshots, n_rej))
            for j, d in enumerate(sm.rejected_snapshot_reconstruction_weights):
                D[:d.shape[0], j] = d
            w_acc = w_acc + D @ snapshot_weights[n_snapshots:]
            # clip after redistribution: negative reconstruction weights can
            # push an accepted snapshot's total below zero
            w_acc[w_acc < 0.] = 0.

        if with_slopes:
            self.snapshot_weight_slopes = (w_acc.sum() - w_acc) / w_acc.sum()**2 * slopes
        return w_acc / np.sum(w_acc), parameter_distnorm[:n_snapshots]

    def construct_basis(self, rb_size=10, local_parametervector=None, parameter_weights=None,
                        weightfunction='Cubic', n_nonzero_weights=None, cubic_cutoff=None,
                        return_distance_norms=False, layout_vec=None, warm_start=None,
                        snapshot_weights=None, snapshot_changes=None, n_mode_derivatives=0):
        """
        (Re)build self.basis from the current snapshot SVD; with no snapshots
        self.basis becomes None.

        local_weighted only::

          local_parametervector  the current design point
          parameter_weights      per-parameter factors on the distance (None: 1)
          weightfunction         'Cubic' (compact support), 'Linear',
                                 'Quadratic' or 'InverseDistance'
          n_nonzero_weights      Cubic: number of nearest snapshots with a
                                 nonzero weight (default rb_size)
          cubic_cutoff           Cubic: instead of n_nonzero_weights, a
                                 c in [0, 1) with support radius
                                 max(c min_dist + (1 - c) max_dist, r_rb),
                                 r_rb the smallest radius that leaves the
                                 rb_size nearest accepted snapshots a nonzero
                                 weight (utils/pod_utils.basis_size_floor)

          warm_start             centering='warm_start': the warm-start solution
                                 of the solve the basis is for (a Vec in the
                                 state layout); the offset is its projection
                                 onto the snapshot span
          snapshot_weights       instead of the distance weighting above, the
                                 weights of the accepted snapshots themselves
                                 (one per column of VT, nonnegative): e.g. those
                                 of another basis over the same designs
                                 (core/hyper_reduction.py)
          snapshot_changes       {snapshot index (column of VT): this rank's rows
                                 of its change dx_i}: also compute the basis
                                 derivatives, up to n_mode_derivatives columns
                                 (_set_basis_derivatives). Changes along several
                                 directions (rows x directions each) give the
                                 derivatives along every one of them

        `layout_vec` (the state vector) guards the one invariant the reduced
        solve depends on: the basis rows are distributed exactly like it.
        Returns the accepted snapshots' distances with return_distance_norms
        (local_weighted), else None.
        """
        U, Sig_vec, VT = self.snapshot_matrix.full_SVD_triplet
        n_snapshots = self.snapshot_matrix.n_snapshots
        basis_rank = self.snapshot_matrix.rank

        if layout_vec is not None and U is not None and U.getLocalSize()[0] != layout_vec.getLocalSize():
            raise ValueError("POD basis row layout ({} local rows) does not match the state vector "
                             "layout ({} local rows)".format(U.getLocalSize()[0], layout_vec.getLocalSize()))

        if n_snapshots == 0 or U is None:
            for obj in (self.basis, self.companion_basis):
                if obj is not None:
                    obj.destroy()
            self.basis = self.companion_basis = None
            self.mean = None
            self.basis_derivatives = None
            self._destroy_companion_mean()
            return None

        # the offset belongs to one basis: rebuilt below, or none (global, or a
        # single snapshot)
        if self.mean is not None:
            self.mean.destroy()
            self.mean = None
        self._destroy_companion_mean()
        self.basis_derivatives = None
        parameter_distnorm = None
        self.snapshot_weights = self.snapshot_weight_slopes = self.snapshot_distances = None
        if self.basis_mode == 'global' or n_snapshots < 2:
            # bounded by the rank, not n_snapshots: a rank-deficient snapshot
            # adds a column to R/VT but none to U
            self._set_basis_from_product(U.getDenseArray(), np.eye(basis_rank)[:, :min(basis_rank, rb_size)])
            if snapshot_changes is not None:
                # a single snapshot: no offset and no weights, its change is the only derivative
                self.basis_derivatives = np.column_stack(list(snapshot_changes.values()))
        else:
            if snapshot_weights is not None:
                weights = np.asarray(snapshot_weights, dtype=float).ravel()
                if weights.shape != (VT.getSize()[1],) or np.any(weights < 0.) or not np.any(weights > 0.):
                    raise ValueError("snapshot_weights needs one nonnegative weight per accepted snapshot "
                                     "({}), not all zero; got {}".format(VT.getSize()[1], weights))
                weights = weights / weights.sum()
            else:
                if local_parametervector is None:
                    raise ValueError("the local_weighted basis needs local_parametervector")
                weights, parameter_distnorm = self._local_weighted_snapshot_weights(
                    local_parametervector, weightfunction, parameter_weights, n_nonzero_weights, rb_size,
                    cubic_cutoff=cubic_cutoff,
                    with_slopes=snapshot_changes is not None
                    and np.ndim(next(iter(snapshot_changes.values()))) == 1)
            self.snapshot_weights, self.snapshot_distances = weights.copy(), parameter_distnorm
            PETSc.Sys.Print("snapshot weights: {}".format(weights))

            # diagonal weight matrix restricted to the columns above 1e-10
            valid_idxs = np.where(weights >= 1e-10)[0]
            num_rows, num_cols = len(weights), len(valid_idxs)
            weight_mat = np.zeros((num_rows, num_cols))
            weight_mat[valid_idxs, np.arange(num_cols)] = weights[valid_idxs]

            Sig_np = np.asarray(Sig_vec.getArray()).ravel()
            VT_np = VT.getDenseArray()
            # the weighted snapshots in U coordinates: S diag(w) = U K
            K = Sig_np[:, None] * (VT_np @ weight_mat)
            offset_coefficients = None      # x of the offset c = S x
            if self.centering is not None:
                # the offset c = U g_c lies in the snapshot span, and subtracting it
                # from every weighted column is the rank-1 update K - g_c (1^T diag(w))
                # of the small factor. The mean is S x for weights x over the columns
                # (g_c = Sig VT x, x bounded); the warm start enters through its
                # projection g_c = U^T W u0 directly (see _warm_start_projection)
                # only state columns are centred (and make up the mean): an adjoint
                # snapshot (core/reduced_order_model.py) is not a state
                state = self.snapshot_matrix.state_mask
                if self.centering == 'warm_start':
                    if warm_start is None:
                        raise ValueError("centering='warm_start' needs the warm_start solution")
                    g_c, x = self._warm_start_projection(warm_start, U, Sig_np, VT_np)
                else:
                    x = weights * state if self.mean_weighting == 'snapshot_weights' else state.copy()
                    x = x / max(x.sum(), 1e-300)
                    g_c = Sig_np * (VT_np @ x)
                offset_coefficients = x
                self.mean = U.createVecLeft()
                self.mean.getArray()[:] = U.getDenseArray() @ g_c
                self.mean.assemble()
                P = self.snapshot_matrix.companion
                if P is not None:
                    self.companion_mean = P.createVecLeft()
                    self.companion_mean.getArray()[:] = P.getDenseArray() @ g_c
                    self.companion_mean.assemble()
                centred_weights = (weight_mat * state[:, None]).sum(axis=0)
                scale = np.linalg.norm(K, axis=0) + np.linalg.norm(g_c) * centred_weights
                K = K - np.outer(g_c, centred_weights)
                # the column the offset cancels (a warm start that is a snapshot) keeps a roundoff residue,
                # which the rank cut below, relative to the largest singular value, takes for a direction
                # when the other columns' weights are small (cubic weights far from the query point): it is
                # dropped relative to its own size
                vanished = np.linalg.norm(K, axis=0) <= self.CENTRED_COLUMN_RTOL * scale
                K[:, vanished] = 0.0

            # SVD of K: small (rank x num_cols), replicated, so dense scipy
            t0 = perf_counter()
            U_tilde_np, sig_tilde, VT_tilde_np = sp_la.svd(K, full_matrices=False)
            t1 = perf_counter()

            # Centring removes a direction whenever the offset is an affine
            # combination of the weighted snapshots (the weighted mean, or a warm
            # start that is one of them): its singular value is zero and its left
            # singular vector arbitrary, so the basis stops at the numerical rank
            n_rank = int(np.count_nonzero(sig_tilde > self.BASIS_RANK_RTOL * sig_tilde.max())) \
                if sig_tilde.size and sig_tilde.max() > 0.0 else 0
            # the basis is U U_tilde truncated to rb_size; truncate U_tilde first
            # so the intermediate never exceeds rb_size columns
            k = min(rb_size, n_rank)
            self._set_basis_from_product(U.getDenseArray(), U_tilde_np[:, :k])
            if snapshot_changes is not None:
                # the centred, weighted snapshots are S M, M = diag(w) - x (1^T diag(w)), and M changes
                # with the weights: dM, and dx for the weighted mean
                M, dM, x, dx = weight_mat, np.zeros_like(weight_mat), offset_coefficients, None
                if self.snapshot_weight_slopes is not None:
                    dM[valid_idxs, np.arange(num_cols)] = self.snapshot_weight_slopes[valid_idxs]
                if x is not None:
                    dx = np.zeros_like(x)
                    if self.centering == 'mean' and self.mean_weighting == 'snapshot_weights':
                        dw = dM.sum(axis=1) * state
                        dx = (dw - x * dw.sum()) / (weights @ state)
                    M = M - np.outer(x, centred_weights)
                    dM = dM - np.outer(x, state @ dM) - np.outer(dx, centred_weights)
                self._set_basis_derivatives(
                    U, (U_tilde_np[:, :n_rank], sig_tilde[:n_rank], VT_tilde_np[:n_rank]), M, x,
                    Sig_np[:, None] * (VT_np @ dM), None if dx is None else Sig_np * (VT_np @ dx),
                    snapshot_changes, n_mode_derivatives)
            PETSc.Sys.Print("local_weighted basis{}: {} of {} snapshots carry nonzero weight -> {} basis "
                            "vectors (rb_size = {}, numerical rank {}); small SVD time {}".format(
                                "" if self.centering is None else ", centred ({})".format(self.centering),
                                num_cols, n_snapshots, k, rb_size, n_rank, t1 - t0))

        PETSc.Sys.Print("Computed POD basis: {} rows (global) x {} columns".format(*self.basis.getSize()))
        return parameter_distnorm if return_distance_norms else None

    def _set_basis_derivatives(self, U, small_svd, M, x, SdM, Sdx, snapshot_changes, n_columns):
        """
        Set self.basis_derivatives (this rank's rows): the derivative of the local
        reduced space c + span(V) when every snapshot x_i moves by dx_i
        (`snapshot_changes`), at most n_columns columns::

          dc = dS x + S dx                the offset c = S x (with centering), then
          du_k, k = 1, 2, ...             the modes of the weighted snapshots S M, whose
                                          change is dS M + S dM (svd_mode_derivatives)

        dS = [dx_i], zero for the snapshots without a change; SdM and Sdx are the
        coordinates in U of the parts due to the weights (snapshot_weight_slopes).
        Those lie in the span of the snapshots: they matter only to a truncated
        state basis, as one of full rank holds them already. The offset's
        derivative cannot be left out: with a warm start that is a snapshot, that
        snapshot is no column of the centred snapshots any more, so neither is its
        change.

        With changes along several directions, dx_i of shape (rows, directions), the
        columns of all directions side by side, at most n_columns each, with every
        du_k times its singular value: the size of what mode k adds to the snapshots,
        so that the derivatives can be compared (ReducedOrderModel keeps the leading
        modes of them). The weights' change is then left out. Collective.
        """
        if np.ndim(next(iter(snapshot_changes.values()))) == 2:
            blocks, first_mode = [], 0 if x is None else 1
            for j in range(next(iter(snapshot_changes.values())).shape[1]):
                self._set_basis_derivatives(U, small_svd, M, x, SdM, Sdx,
                                            {i: dx_i[:, j] for i, dx_i in snapshot_changes.items()}, n_columns)
                modes = self.basis_derivatives[:, first_mode:]
                modes *= small_svd[1][:modes.shape[1]]
                blocks.append(self.basis_derivatives)
            self.basis_derivatives = np.column_stack(blocks)
            return
        rows = sorted(snapshot_changes)
        dS = np.column_stack([snapshot_changes[i] for i in rows])
        M = M[rows]
        U_local = U.getDenseArray()
        # U^T W dS
        dx, G = U.createVecLeft(), np.zeros((U_local.shape[1], len(rows)))
        for i in range(len(rows)):
            dx.getArray()[:] = dS[:, i]
            Wdx, owns = self.snapshot_matrix._apply_W(dx)
            G[:, i] = U_local.T @ Wdx.getArray(readonly=True)
            if owns:
                Wdx.destroy()
        dx.destroy()
        G = self.comm.allreduce(G, op=MPI.SUM)
        columns = [] if x is None else [(dS @ x[rows] + U_local @ Sdx)[:, None]]
        k = min(n_columns - len(columns), small_svd[1].shape[0])
        if k > 0:
            A, C = svd_mode_derivatives(small_svd, G @ M + SdM, k)
            columns.append(dS @ (M @ A) + U_local @ (SdM @ A + C))
        self.basis_derivatives = np.column_stack(columns)

    # ------------------------------------------------------------------
    # Projection onto the current basis, and its companion image
    # ------------------------------------------------------------------
    def coordinates(self, x):
        """
        (a, e_local) for a Vec `x` in the snapshot layout: a = basis^T W (x - mean),
        the W-orthogonal projection coordinates (replicated), and e_local this
        rank's slice of the residual x - mean - basis a. With no basis, a is empty
        and e is x - mean. Collective (one Allreduce).
        """
        x_local = np.array(x.getArray(readonly=True), copy=True)
        if self.mean is not None:
            x_local -= self.mean.getArray(readonly=True)
        if self.basis is None:
            return np.zeros((0,)), x_local
        V_local = self.basis.getDenseArray()
        xc = x.duplicate()
        xc.getArray()[:] = x_local
        Wx, owns = self.snapshot_matrix._apply_W(xc)
        a = self.comm.allreduce(V_local.T @ Wx.getArray(readonly=True), op=MPI.SUM)
        if owns:
            Wx.destroy()
        xc.destroy()
        return a, x_local - V_local @ a

    def coordinates_tangent(self, dx):
        """basis^T W dx (replicated): the change of coordinates()' a for a change `dx` (a Vec
        in the snapshot layout) of x. Needs a basis. Collective (one Allreduce)."""
        Wx, owns = self.snapshot_matrix._apply_W(dx)
        da = self.comm.allreduce(self.basis.getDenseArray().T @ Wx.getArray(readonly=True), op=MPI.SUM)
        if owns:
            Wx.destroy()
        return da

    def coordinates_transpose(self, a_bar, layout_vec):
        """
        This rank's slice of x_bar = W basis a_bar, the transpose of coordinates()'
        a = basis^T W x (the offset does not depend on x). `layout_vec` is any Vec
        in the snapshot layout (used as a template only).
        """
        y = layout_vec.duplicate()
        if self.basis is None:
            y.set(0.0)
        else:
            y.getArray()[:] = self.basis.getDenseArray() @ np.asarray(a_bar, dtype=np.float64)
        Wy, owns = self.snapshot_matrix._apply_W(y)
        out = np.array(Wy.getArray(readonly=True), copy=True)
        if owns:
            Wy.destroy()
        y.destroy()
        return out

    def lift_companion(self, a):
        """
        This rank's slice of L (basis a + mean) = companion_basis a + companion_mean
        (numpy, the companion layout). Needs companion snapshots. Local.
        """
        if self.companion_basis is None:
            raise RuntimeError("lift_companion needs companion snapshots and a basis")
        out = self.companion_basis.getDenseArray() @ np.asarray(a, dtype=np.float64)
        if self.companion_mean is not None:
            out = out + self.companion_mean.getArray(readonly=True)
        return out

    def lift_companion_transpose(self, y_local):
        """companion_basis^T y (replicated), the transpose of lift_companion's linear part,
        for this rank's slice `y_local` of a companion-layout vector. Collective."""
        if self.companion_basis is None:
            raise RuntimeError("lift_companion_transpose needs companion snapshots and a basis")
        return self.comm.allreduce(self.companion_basis.getDenseArray().T @ np.asarray(y_local),
                                   op=MPI.SUM)

    def destroy(self):
        for obj in (self.basis, self.companion_basis):
            if obj is not None:
                obj.destroy()
        self.basis = self.companion_basis = self.basis_derivatives = None
        if self.mean is not None:
            self.mean.destroy()
            self.mean = None
        self._destroy_companion_mean()
        self.snapshot_matrix.destroy()
