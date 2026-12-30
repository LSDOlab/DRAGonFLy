"""
core/pod.py: the incremental weighted QR/SVD of SnapshotMatrix, the cubic
weight function of the local_weighted basis, and PODBasis.

The SnapshotMatrix tests plant a known SVD -- random orthonormal singular
vectors and positive singular values spanning 5 decades -- feed its columns
one at a time and compare the incrementally maintained triplet with it, for
the Euclidean inner product and for a sparse SPD weight W (with U^T W U = I
and Sigma the W-weighted singular values; see _build_reference).

Everything asserts on replicated quantities and builds its reference data
from a fixed seed on every rank, so the module runs on any number of ranks
(tests/test_parallel.py reruns it on three). Every collective is called by
every rank.
"""
import contextlib

import numpy as np
import pytest
import scipy.linalg as sp_la
import scipy.sparse as sp_sparse
from mpi4py import MPI
from petsc4py import PETSc

from dragonfly_sim.core.pod import SnapshotMatrix, PODBasis, resolve_centering
from dragonfly_sim.utils.pod_utils import (cubic_dist_hat, cubic_dist_hat_fixed, cubic_weights,
                                           basis_size_floor, svd_mode_derivatives, DiagonalWeight)
from dragonfly_sim.utils.petsc_utils import set_petsc_vec_array


def dense_vec(comm, n):
    """A distributed Vec of global size n, PETSc's default layout."""
    v = PETSc.Vec().createMPI((PETSc.DECIDE, n), comm=comm)
    v.set(0.0)
    return v


class _Case:
    """A fed SnapshotMatrix and the replicated reference it is checked against."""

    def __init__(self, snapshot_matrix, comm, X, U_true, sigma_true, VT_true, W_sparse, W_petsc,
                 template_vec, row_range):
        self.snapshot_matrix = snapshot_matrix
        self.comm = comm
        self.X = X
        self.U_true = U_true
        self.sigma_true = sigma_true
        self.VT_true = VT_true
        self.W_sparse = W_sparse
        self.W_petsc = W_petsc
        self.template_vec = template_vec
        self.row_range = row_range

    @property
    def sigma(self):
        return self.snapshot_matrix.Sigma.getArray().copy()

    @property
    def VT(self):
        return self.snapshot_matrix.VT.getDenseArray().copy()

    @property
    def U(self):
        """U gathered to a replicated array. Collective."""
        return np.vstack(self.comm.allgather(self.snapshot_matrix.U.getDenseArray().copy()))

    def apply_W(self, mat):
        return mat if self.W_sparse is None else self.W_sparse @ mat


class TestSnapshotMatrix:
    TOL = 1e-10               # measured worst case ~1e-13 at 1, 3 and 5 ranks
    N_DOFS = 10_000
    N_SNAPSHOTS = 10
    SEED = 20260818
    SIGMA_RANGE = (1e-4, 10.0)
    MIN_SIGMA_RATIO = 1.01    # degeneracy guard: singular vectors of a tied pair are not unique
    W_CONDITION = 100.0
    TRUNCATED_RANK = 4

    @staticmethod
    def _random_orthonormal(rng, n, k):
        Q, R = np.linalg.qr(rng.standard_normal((n, k)))
        return Q * np.sign(np.diag(R))

    def _random_singular_values(self, rng):
        lo, hi = self.SIGMA_RANGE
        for _ in range(100):
            interior = 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), self.N_SNAPSHOTS - 2)
            sigma = np.sort(np.concatenate(([lo, hi], interior)))[::-1]
            if np.min(sigma[:-1] / sigma[1:]) >= self.MIN_SIGMA_RATIO:
                return sigma
        raise RuntimeError("could not draw well-separated singular values")

    def _W_offdiagonal(self):
        """Off-diagonal of a unit-diagonal tridiagonal Toeplitz W with
        condition number W_CONDITION (eigenvalues fill (1 - 2e, 1 + 2e))."""
        c = self.W_CONDITION
        return (c - 1.0) / (2.0 * (c + 1.0))

    def _build_reference(self, weighted, rank_deficient_to=None):
        """(X, U_true, sigma_true, VT_true, W_sparse), replicated. Weighted:
        W = R^T R with R upper bidiagonal, and U_true = R^-1 U_tilde is
        W-orthonormal, so X = U_true diag(sigma) VT has W-singular values
        sigma."""
        rng = np.random.default_rng(self.SEED)
        U_tilde = self._random_orthonormal(rng, self.N_DOFS, self.N_SNAPSHOTS)
        VT_true = self._random_orthonormal(rng, self.N_SNAPSHOTS, self.N_SNAPSHOTS)
        sigma_true = self._random_singular_values(rng)
        if weighted:
            e = self._W_offdiagonal()
            W_sparse = sp_sparse.diags([e, 1.0, e], [-1, 0, 1], shape=(self.N_DOFS, self.N_DOFS),
                                       format="csr")
            ab = np.zeros((2, self.N_DOFS))
            ab[0, 1:] = e
            ab[1, :] = 1.0
            R = sp_la.cholesky_banded(ab, lower=False)
            U_true = sp_la.solve_banded((0, 1), R, U_tilde)
        else:
            W_sparse = None
            U_true = U_tilde
        if rank_deficient_to is not None:
            U_true = U_true[:, :rank_deficient_to]
            sigma_true = sigma_true[:rank_deficient_to]
            VT_true = VT_true[:rank_deficient_to, :]
        X = U_true @ np.diag(sigma_true) @ VT_true
        return X, U_true, sigma_true, VT_true, W_sparse

    def _build_W_petsc(self, comm, rstart, rend):
        """Distributed AIJ copy of W, row and column layout pinned to the
        snapshot vectors'."""
        e = self._W_offdiagonal()
        n_local = rend - rstart
        W = PETSc.Mat().createAIJ(size=((n_local, self.N_DOFS), (n_local, self.N_DOFS)), nnz=3,
                                  comm=comm)
        W.setUp()
        for i in range(rstart, rend):
            cols = [c for c in (i - 1, i, i + 1) if 0 <= c < self.N_DOFS]
            W.setValues([i], cols, [1.0 if c == i else e for c in cols])
        W.assemble()
        return W

    def _feed_snapshot(self, snapshot_matrix, comm, column, par_vec, row_range):
        rstart, rend = row_range
        x_k = dense_vec(comm, self.N_DOFS)
        set_petsc_vec_array(x_k, column[rstart:rend])
        try:
            return snapshot_matrix.process_and_append_to_snapshot_lists(x_k, par_vec)
        finally:
            x_k.destroy()

    @staticmethod
    def _parameter_vector(index):
        return np.array([float(index), 0.5 * float(index)])

    @contextlib.contextmanager
    def _case(self, weighted, max_rank=None, rank_deficient_to=None, columns=None):
        comm = MPI.COMM_WORLD
        X, U_true, sigma_true, VT_true, W_sparse = self._build_reference(
            weighted, rank_deficient_to=rank_deficient_to)
        fed = X if columns is None else columns
        template_vec = dense_vec(comm, self.N_DOFS)
        row_range = template_vec.getOwnershipRange()
        W_petsc = self._build_W_petsc(comm, *row_range) if weighted else None
        snapshot_matrix = SnapshotMatrix(comm, n_dofs=self.N_DOFS, W=W_petsc, qr_rank_tol=1e-10,
                                         reorthogonalize=True, max_rank=max_rank)
        for j in range(fed.shape[1]):
            self._feed_snapshot(snapshot_matrix, comm, fed[:, j], self._parameter_vector(j), row_range)
        case = _Case(snapshot_matrix, comm, X, U_true, sigma_true, VT_true, W_sparse, W_petsc,
                     template_vec, row_range)
        try:
            yield case
        finally:
            snapshot_matrix.destroy()
            if W_petsc is not None:
                W_petsc.destroy()
            template_vec.destroy()

    def assert_close(self, actual, expected):
        # assert_allclose rather than pytest.approx: the latter is slow on
        # these 10,000-row arrays
        np.testing.assert_allclose(actual, expected, rtol=self.TOL, atol=self.TOL)

    weighted_or_not = pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted_SPD"])

    # -- accuracy of the incremental SVD ---------------------------------
    @weighted_or_not
    @pytest.mark.verification
    def test_singular_values_match_known_svd(self, weighted):
        with self._case(weighted) as case:
            self.assert_close(case.sigma, case.sigma_true)

    @weighted_or_not
    @pytest.mark.unit_test
    def test_reconstructs_snapshot_matrix(self, weighted):
        with self._case(weighted) as case:
            self.assert_close(case.U @ np.diag(case.sigma) @ case.VT, case.X)

    @weighted_or_not
    @pytest.mark.unit_test
    def test_left_singular_vectors_are_W_orthonormal(self, weighted):
        with self._case(weighted) as case:
            U = case.U
            self.assert_close(U.T @ case.apply_W(U), np.eye(case.snapshot_matrix.rank))

    @weighted_or_not
    @pytest.mark.verification
    def test_left_singular_vectors_match_known_svd(self, weighted):
        with self._case(weighted) as case:
            alignment = np.abs(case.U.T @ case.apply_W(case.U_true))
            self.assert_close(alignment, np.eye(self.N_SNAPSHOTS))

    @weighted_or_not
    @pytest.mark.unit_test
    def test_right_singular_vectors_are_orthonormal(self, weighted):
        with self._case(weighted) as case:
            VT = case.VT
            self.assert_close(VT @ VT.T, np.eye(case.snapshot_matrix.rank))

    # -- bookkeeping, rank deficiency, truncation -------------------------
    @weighted_or_not
    @pytest.mark.unit_test
    def test_rank_and_snapshot_bookkeeping(self, weighted):
        with self._case(weighted) as case:
            sm = case.snapshot_matrix
            assert sm.rank == sm.n_snapshots == len(sm.snapshot_list_parameters) == self.N_SNAPSHOTS
            assert sm.U.getSize() == (self.N_DOFS, self.N_SNAPSHOTS)
            assert sm.VT.getSize() == (self.N_SNAPSHOTS, self.N_SNAPSHOTS)
            assert sm.R.getSize() == (self.N_SNAPSHOTS, self.N_SNAPSHOTS)
            assert sm.Sigma.getSize() == self.N_SNAPSHOTS

    @pytest.mark.unit_test
    def test_full_svd_triplet_is_all_none_before_any_snapshot(self):
        with self._case(weighted=False, columns=np.zeros((self.N_DOFS, 0))) as case:
            assert case.snapshot_matrix.full_SVD_triplet == (None, None, None)
            assert case.snapshot_matrix.n_snapshots == 0

    @weighted_or_not
    @pytest.mark.unit_test
    def test_rank_deficient_snapshot_is_rejected(self, weighted):
        with self._case(weighted) as case:
            sm = case.snapshot_matrix
            rank_before, n_before = sm.rank, sm.n_snapshots
            accepted = self._feed_snapshot(sm, case.comm, case.X[:, 0] + 2.0 * case.X[:, 1],
                                           self._parameter_vector(self.N_SNAPSHOTS + 1), case.row_range)
            assert accepted is False
            assert sm.rank == rank_before
            assert sm.n_snapshots == n_before + 1
            U = case.U
            self.assert_close(U.T @ case.apply_W(U), np.eye(sm.rank))

    @weighted_or_not
    @pytest.mark.parametrize("scale", [1e-13, 1.0, 1e8])
    @pytest.mark.unit_test
    def test_rank_test_is_relative_to_the_snapshot_norm(self, weighted, scale):
        """The same decision at every scale: a snapshot in the span adds no
        direction, a genuinely new one does -- also at 1e-13, where its
        absolute residual (~1e-11) is below qr_rank_tol."""
        new = np.random.default_rng(99).standard_normal(self.N_DOFS)
        with self._case(weighted) as case:
            sm = case.snapshot_matrix
            rank = sm.rank
            in_span = scale * (case.X[:, 0] + 2.0 * case.X[:, 1])
            assert self._feed_snapshot(sm, case.comm, in_span, self._parameter_vector(50),
                                       case.row_range) is False
            assert sm.rank == rank
            assert self._feed_snapshot(sm, case.comm, scale * new, self._parameter_vector(51),
                                       case.row_range) is True
            assert sm.rank == rank + 1
            U = case.U
            self.assert_close(U.T @ case.apply_W(U), np.eye(sm.rank))

    @weighted_or_not
    @pytest.mark.unit_test
    def test_large_near_span_snapshot_adds_no_round_off_direction(self, weighted):
        """In the span up to a relative 1e-13 at scale 1e6: rejected. An
        absolute test would accept it (residual ~1e-6) and add a direction of
        round-off."""
        rng = np.random.default_rng(7)
        with self._case(weighted) as case:
            sm = case.snapshot_matrix
            x = 1e6 * (case.X[:, 0] + 2.0 * case.X[:, 1])
            x = x + 1e-13 * np.linalg.norm(x) / np.sqrt(self.N_DOFS) * rng.standard_normal(self.N_DOFS)
            assert self._feed_snapshot(sm, case.comm, x, self._parameter_vector(60),
                                       case.row_range) is False
            assert sm.rank == self.N_SNAPSHOTS

    @weighted_or_not
    @pytest.mark.unit_test
    def test_duplicate_parameter_vector_is_skipped(self, weighted):
        with self._case(weighted) as case:
            sm = case.snapshot_matrix
            rank_before, n_before = sm.rank, sm.n_snapshots
            accepted = self._feed_snapshot(sm, case.comm, case.X[:, 0], self._parameter_vector(0),
                                           case.row_range)
            assert accepted is False
            assert (sm.rank, sm.n_snapshots) == (rank_before, n_before)

    @weighted_or_not
    @pytest.mark.unit_test
    def test_duplicate_parameter_vector_retains_reconstruction_weights(self, weighted):
        """Feeding back snapshot 0 itself reconstructs as d = e_0."""
        with self._case(weighted) as case:
            sm = case.snapshot_matrix
            n_before = sm.n_snapshots
            self._feed_snapshot(sm, case.comm, case.X[:, 0], self._parameter_vector(0), case.row_range)
            assert len(sm.rejected_snapshot_parameters) == 1
            assert np.array_equal(sm.rejected_snapshot_parameters[0], self._parameter_vector(0))
            expected = np.zeros(n_before)
            expected[0] = 1.0
            self.assert_close(sm.rejected_snapshot_reconstruction_weights[0], expected)

    @weighted_or_not
    @pytest.mark.unit_test
    def test_duplicate_parameter_vector_weights_satisfy_R_old_d_eq_r(self, weighted):
        """With a wide (truncated) R, the stored d solves R_old d = Q^T W x."""
        k = self.TRUNCATED_RANK
        with self._case(weighted, max_rank=k, rank_deficient_to=k) as case:
            sm = case.snapshot_matrix
            n_before = sm.n_snapshots
            R_old_np = sm.R.getDenseArray().copy()
            combo = 0.3 * case.X[:, 0] + 0.7 * case.X[:, 2]
            rstart, rend = case.row_range
            x_k = dense_vec(case.comm, self.N_DOFS)
            set_petsc_vec_array(x_k, combo[rstart:rend])
            Wx, owns_Wx = sm._apply_W(x_k)
            r_vec_np, _, _ = sm._project_onto_Q(x_k, Wx)
            if owns_Wx:
                Wx.destroy()
            x_k.destroy()
            assert self._feed_snapshot(sm, case.comm, combo, self._parameter_vector(0),
                                       case.row_range) is False
            d = sm.rejected_snapshot_reconstruction_weights[-1]
            assert d.shape == (n_before,)
            assert R_old_np.shape == (k, n_before)
            self.assert_close(R_old_np @ d, r_vec_np)

    @weighted_or_not
    @pytest.mark.unit_test
    def test_rejected_reconstruction_weight_length_is_frozen_at_rejection_time(self, weighted):
        comm = MPI.COMM_WORLD
        X = self._build_reference(weighted)[0]
        template_vec = dense_vec(comm, self.N_DOFS)
        row_range = template_vec.getOwnershipRange()
        W_petsc = self._build_W_petsc(comm, *row_range) if weighted else None
        sm = SnapshotMatrix(comm, n_dofs=self.N_DOFS, W=W_petsc)
        try:
            for j in range(3):
                self._feed_snapshot(sm, comm, X[:, j], self._parameter_vector(j), row_range)
            self._feed_snapshot(sm, comm, X[:, 0], self._parameter_vector(0), row_range)
            assert sm.rejected_snapshot_reconstruction_weights[0].shape == (3,)
            for j in range(3, self.N_SNAPSHOTS):
                self._feed_snapshot(sm, comm, X[:, j], self._parameter_vector(j), row_range)
            assert sm.n_snapshots == self.N_SNAPSHOTS
            assert sm.rejected_snapshot_reconstruction_weights[0].shape == (3,)
        finally:
            sm.destroy()
            if W_petsc is not None:
                W_petsc.destroy()
            template_vec.destroy()

    @weighted_or_not
    @pytest.mark.unit_test
    def test_max_rank_truncation_is_lossless_for_rank_deficient_data(self, weighted):
        k = self.TRUNCATED_RANK
        with self._case(weighted, max_rank=k, rank_deficient_to=k) as case:
            sm = case.snapshot_matrix
            assert sm.rank == k
            assert sm.n_snapshots == self.N_SNAPSHOTS
            self.assert_close(case.sigma, case.sigma_true)
            self.assert_close(case.U @ np.diag(case.sigma) @ case.VT, case.X)

    # -- parallel behaviour ------------------------------------------------
    @weighted_or_not
    @pytest.mark.unit_test
    def test_U_row_layout_matches_snapshot_vector_layout(self, weighted):
        with self._case(weighted) as case:
            assert case.snapshot_matrix.U.getLocalSize()[0] == case.template_vec.getLocalSize()

    @weighted_or_not
    @pytest.mark.unit_test
    def test_svd_triplet_is_identical_on_all_ranks(self, weighted):
        with self._case(weighted) as case:
            all_sigma = case.comm.allgather(case.sigma)
            all_VT = case.comm.allgather(case.VT)
            assert all(np.array_equal(all_sigma[0], s) for s in all_sigma)
            assert all(np.array_equal(all_VT[0], v) for v in all_VT)


class TestDiagonalWeight:
    @pytest.mark.unit_test
    def test_matches_a_diagonal_matrix(self):
        """DiagonalWeight (pointwise multiply) gives the same SVD as the same
        diagonal W as an AIJ Mat."""
        comm = MPI.COMM_WORLD
        n, m = 200, 5
        rng = np.random.default_rng(7)
        X = rng.standard_normal((n, m))
        w_np = 10.0 ** rng.uniform(-3, 3, n)
        template = dense_vec(comm, n)
        rstart, rend = template.getOwnershipRange()
        w_vec = template.duplicate()
        set_petsc_vec_array(w_vec, w_np[rstart:rend])
        W_mat = PETSc.Mat().createAIJ(size=((rend - rstart, n), (rend - rstart, n)), nnz=1, comm=comm)
        W_mat.setUp()
        for i in range(rstart, rend):
            W_mat.setValue(i, i, w_np[i])
        W_mat.assemble()
        results = []
        for W in (DiagonalWeight(w_vec), W_mat):
            sm = SnapshotMatrix(comm, n_dofs=n, W=W)
            for j in range(m):
                set_petsc_vec_array(template, X[rstart:rend, j])
                sm.process_and_append_to_snapshot_lists(template, np.array([float(j)]))
            U = np.vstack(comm.allgather(sm.U.getDenseArray().copy()))
            results.append((sm.Sigma.getArray().copy(), U))
            assert U.T @ (w_np[:, None] * U) == pytest.approx(np.eye(m), abs=1e-12)
            sm.destroy()
        assert results[0][0] == pytest.approx(results[1][0], rel=1e-12)
        assert results[0][1] == pytest.approx(results[1][1], abs=1e-12)
        W_mat.destroy()
        w_vec.destroy()
        template.destroy()


class TestCubicDistHat:
    @pytest.mark.unit_test
    def test_normal_case_dist_hat_is_the_kplus1th_smallest(self):
        dist = np.arange(8.0)
        k = 3
        dist_hat = cubic_dist_hat(dist, dist.min(), dist.max(), k)
        assert dist_hat == pytest.approx(3.0)
        w = cubic_weights(dist, dist.min(), dist_hat)
        assert np.count_nonzero(w) == k
        assert (w[:k] > 0.0).all()
        assert w[k] == pytest.approx(0.0, abs=1e-12)
        assert (w[k + 1:] == 0.0).all()
        assert w[0] == pytest.approx(1.0)
        assert np.all(np.diff(w[:k + 1]) <= 1e-12)

    @pytest.mark.unit_test
    def test_edge_case_all_snapshots_requested(self):
        dist = np.array([0.0, 1.0, 2.0, 5.0])
        dist_hat = cubic_dist_hat(dist, dist.min(), dist.max(), n_nonzero_weights=4)
        assert dist_hat > dist.max()
        w = cubic_weights(dist, dist.min(), dist_hat)
        assert np.all(w > 0.0) and np.all(np.isfinite(w))

    @pytest.mark.unit_test
    def test_edge_case_oversubscribed_request_clamps(self):
        dist = np.array([0.0, 1.0, 2.0])
        w = cubic_weights(dist, dist.min(), cubic_dist_hat(dist, dist.min(), dist.max(), 1000))
        assert np.all(w > 0.0)

    @pytest.mark.unit_test
    def test_tied_nearest_neighbours_are_all_included(self):
        dist = np.array([1.0, 1.0, 1.0, 3.0, 4.0, 5.0])
        dist_hat = cubic_dist_hat(dist, dist.min(), dist.max(), n_nonzero_weights=1)
        assert dist_hat == pytest.approx(3.0)
        w = cubic_weights(dist, dist.min(), dist_hat)
        assert np.count_nonzero(w) == 3
        assert w[0] == w[1] == w[2] == pytest.approx(1.0)
        assert (w[3:] == 0.0).all()

    @pytest.mark.unit_test
    def test_near_tie_is_finite_not_singular(self):
        dist = np.array([1.0, 1.0 + 1e-13, 1.0 + 1e-13, 3.0, 4.0])
        w = cubic_weights(dist, dist.min(), cubic_dist_hat(dist, dist.min(), dist.max(), 1))
        assert np.all(np.isfinite(w))
        assert np.count_nonzero(w) >= 1

    @pytest.mark.unit_test
    def test_weights_are_well_defined_at_large_absolute_distances(self):
        dist = np.array([1000.0, 1000.5, 1001.0, 1005.0])
        w = cubic_weights(dist, dist.min(), cubic_dist_hat(dist, dist.min(), dist.max(), 2))
        assert np.all(np.isfinite(w))
        assert np.count_nonzero(w) == 2
        assert w[0] == pytest.approx(1.0)


class TestCubicDistHatFixed:
    """The user-set cutoff dist_hat = c min + (1 - c) max."""

    @pytest.mark.unit_test
    def test_formula(self):
        assert cubic_dist_hat_fixed(1.0, 5.0, 0.0) == pytest.approx(5.0)
        assert cubic_dist_hat_fixed(1.0, 5.0, 0.8) == pytest.approx(1.8)
        assert cubic_dist_hat_fixed(1.0, 5.0, 0.5) == pytest.approx(3.0)

    @pytest.mark.unit_test
    def test_c_zero_drops_only_the_farthest(self):
        dist = np.array([0.0, 1.0, 2.0, 5.0])
        w = cubic_weights(dist, dist.min(), cubic_dist_hat_fixed(dist.min(), dist.max(), 0.0))
        assert np.all(w[:3] > 0.0)
        assert w[3] == pytest.approx(0.0, abs=1e-14)

    @pytest.mark.unit_test
    def test_support_narrows_with_c(self):
        dist = np.arange(11.0)
        counts = [np.count_nonzero(cubic_weights(dist, 0.0, cubic_dist_hat_fixed(0.0, 10.0, c)) > 0)
                  for c in (0.0, 0.5, 0.8)]
        assert counts == [10, 5, 2]

    @pytest.mark.parametrize("c", [-0.1, 1.0, 1.5])
    @pytest.mark.unit_test
    def test_out_of_range_c_raises(self, c):
        with pytest.raises(ValueError):
            cubic_dist_hat_fixed(0.0, 1.0, c)


class TestBasisSizeFloor:
    """The smallest cubic support radius leaving the rb_size nearest
    snapshots a nonzero weight."""

    @pytest.mark.unit_test
    def test_next_larger_distance(self):
        d = np.array([3.0, 0.0, 2.0, 1.0, 5.0])
        floor = basis_size_floor(d, rb_size=3, spread=5.0)
        assert floor == pytest.approx(3.0)            # 3rd smallest is 2 -> next is 3
        assert np.count_nonzero(cubic_weights(d, 0.0, floor) > 1e-10) == 3

    @pytest.mark.unit_test
    def test_ties_at_the_boundary_stay_inside(self):
        d = np.array([0.0, 1.0, 1.0, 1.0, 2.0])
        floor = basis_size_floor(d, rb_size=2, spread=2.0)
        assert floor == pytest.approx(2.0)
        assert np.count_nonzero(cubic_weights(d, 0.0, floor) > 1e-10) == 4

    @pytest.mark.unit_test
    def test_margin_when_the_next_distance_is_barely_larger(self):
        d = np.array([0.0, 1.0, 1.0 + 1e-9, 3.0])
        floor = basis_size_floor(d, rb_size=2, spread=3.0)
        assert floor == pytest.approx(1.0 + 3e-3)
        w = cubic_weights(d, 0.0, floor)
        assert w[1] > 1e-6                            # the 2nd snapshot is not pruned

    @pytest.mark.unit_test
    def test_fewer_snapshots_than_rb_size(self):
        d = np.array([0.0, 1.0, 2.0])
        floor = basis_size_floor(d, rb_size=5, spread=2.0)
        assert floor == pytest.approx(2.0 + 2e-3)
        assert np.all(cubic_weights(d, 0.0, floor) > 0.0)


class TestPODLocalWeightedBasis:
    """
    PODBasis.construct_basis(basis_mode='local_weighted'). _qr_case feeds
    orthonormal columns at parameters [0], [1], ..., so querying at [0] gives
    distances [0, 1, ...]; _axis_aligned_pod feeds c_i e_i, so Q = I and
    R = diag(c) and the redistribution arithmetic can be derived by hand.
    """
    N_DOFS = 32
    N_SNAPSHOTS = 8

    @contextlib.contextmanager
    def _qr_case(self, n_snapshots, seed=20260918):
        comm = MPI.COMM_WORLD
        columns, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((self.N_DOFS, n_snapshots)))
        pod = PODBasis(comm, self.N_DOFS, basis_mode='local_weighted')
        template = dense_vec(comm, self.N_DOFS)
        rstart, rend = template.getOwnershipRange()
        try:
            for j in range(n_snapshots):
                set_petsc_vec_array(template, columns[rstart:rend, j])
                pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, np.array([float(j)]))
            yield pod, template
        finally:
            pod.destroy()
            template.destroy()

    @pytest.mark.unit_test
    def test_normal_case_basis_width_matches_n_nonzero_weights(self):
        with self._qr_case(self.N_SNAPSHOTS) as (pod, template):
            pod.construct_basis(rb_size=self.N_SNAPSHOTS, n_nonzero_weights=3,
                                local_parametervector=np.array([0.0]), layout_vec=template)
            assert pod.basis.getSize()[1] == 3

    @pytest.mark.unit_test
    def test_default_n_nonzero_weights_is_rb_size(self):
        widths = []
        for n_nonzero in (None, 4):
            with self._qr_case(self.N_SNAPSHOTS) as (pod, template):
                pod.construct_basis(rb_size=4, n_nonzero_weights=n_nonzero,
                                    local_parametervector=np.array([0.0]), layout_vec=template)
                widths.append(pod.basis.getSize()[1])
        assert widths == [4, 4]

    @pytest.mark.unit_test
    def test_n_nonzero_weights_ge_n_snapshots_uses_every_snapshot(self):
        with self._qr_case(self.N_SNAPSHOTS) as (pod, template):
            pod.construct_basis(rb_size=self.N_SNAPSHOTS, n_nonzero_weights=self.N_SNAPSHOTS + 100,
                                local_parametervector=np.array([0.0]), layout_vec=template)
            assert pod.basis.getSize()[1] == self.N_SNAPSHOTS

    def _nonzero_weights(self, pod, rb_size, c):
        w, _ = pod._local_weighted_snapshot_weights(np.array([0.0]), 'Cubic', None, None, rb_size,
                                                    cubic_cutoff=c)
        return int(np.count_nonzero(w >= 1e-10))

    @pytest.mark.parametrize("rb_size, c, n_weights", [
        (2, 0.5, 4),     # c radius 3.5 > floor 2: c widens the support beyond rb_size snapshots
        (6, 0.8, 6),     # c radius 1.4 < floor 6: the floor keeps rb_size snapshots
        (10, 0.9, 8),    # rb_size above the snapshot count: every snapshot
    ])
    @pytest.mark.unit_test
    def test_cubic_cutoff_never_narrows_the_basis_below_rb_size(self, rb_size, c, n_weights):
        """Distances 0..7. The support radius is max(c radius, rb_size floor):
        the basis always has min(rb_size, n_snapshots) columns, and c can only
        add contributing snapshots. c overrides n_nonzero_weights."""
        with self._qr_case(self.N_SNAPSHOTS) as (pod, template):
            assert self._nonzero_weights(pod, rb_size, c) == n_weights
            pod.construct_basis(rb_size=rb_size, cubic_cutoff=c, n_nonzero_weights=1,
                                local_parametervector=np.array([0.0]), layout_vec=template)
            assert pod.basis.getSize()[1] == min(rb_size, self.N_SNAPSHOTS)

    @pytest.mark.unit_test
    def test_cubic_cutoff_floor_counts_accepted_snapshots_only(self):
        """A duplicate of snapshot 0 (its parameter and state) adds no column,
        so it must not take one of the rb_size places: rb_size 4 still gives 4
        columns. (Counting it, the floor would sit at distance 3 and leave 3.)
        Its reconstruction weights are e_0, so the redistribution only adds to
        snapshot 0 and cannot widen the support by itself."""
        with self._qr_case(self.N_SNAPSHOTS) as (pod, template):
            columns, _ = np.linalg.qr(np.random.default_rng(20260918).standard_normal(
                (self.N_DOFS, self.N_SNAPSHOTS)))
            x = columns[:, 0]
            rstart, rend = template.getOwnershipRange()
            set_petsc_vec_array(template, x[rstart:rend])
            assert not pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, np.array([0.0]))
            pod.construct_basis(rb_size=4, cubic_cutoff=0.95, local_parametervector=np.array([0.0]),
                                layout_vec=template)
            assert pod.basis.getSize()[1] == 4

    @pytest.mark.unit_test
    def test_basis_is_W_orthonormal(self):
        with self._qr_case(self.N_SNAPSHOTS) as (pod, template):
            pod.construct_basis(rb_size=5, local_parametervector=np.array([2.5]), layout_vec=template)
            V = np.vstack(MPI.COMM_WORLD.allgather(pod.basis.getDenseArray().copy()))
            assert V.T @ V == pytest.approx(np.eye(V.shape[1]), abs=1e-12)

    @pytest.mark.verification
    def test_global_basis_is_the_leading_singular_vectors(self):
        comm = MPI.COMM_WORLD
        pod = PODBasis(comm, self.N_DOFS, basis_mode='global')
        assert pod.construct_basis(rb_size=3) is None and pod.basis is None
        template = dense_vec(comm, self.N_DOFS)
        rstart, rend = template.getOwnershipRange()
        X = np.random.default_rng(3).standard_normal((self.N_DOFS, 6))
        for j in range(6):
            set_petsc_vec_array(template, X[rstart:rend, j])
            pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, np.array([float(j)]))
        pod.construct_basis(rb_size=3, layout_vec=template)
        V = np.vstack(comm.allgather(pod.basis.getDenseArray().copy()))
        U_ref = np.linalg.svd(X, full_matrices=False)[0][:, :3]
        assert np.abs(V.T @ U_ref) == pytest.approx(np.eye(3), abs=1e-10)
        pod.destroy()
        template.destroy()

    # -- duplicate-parameter retention and redistribution -----------------
    N_AXIS_DOFS = 3
    AXIS_COEFFS = (2.0, 1.0, 0.5)
    AXIS_PARAMS = (0.0, 10.0, 20.0)

    @contextlib.contextmanager
    def _axis_aligned_pod(self):
        comm = MPI.COMM_WORLD
        pod = PODBasis(comm, self.N_AXIS_DOFS, basis_mode='local_weighted')
        template = dense_vec(comm, self.N_AXIS_DOFS)
        try:
            for i, (ci, pi) in enumerate(zip(self.AXIS_COEFFS, self.AXIS_PARAMS)):
                vals = np.zeros(self.N_AXIS_DOFS)
                vals[i] = ci
                assert self._feed_axis(pod, template, vals, pi) is True
            yield pod, template
        finally:
            pod.destroy()
            template.destroy()

    def _feed_axis(self, pod, template, values, par_scalar):
        rstart, rend = template.getOwnershipRange()
        set_petsc_vec_array(template, np.asarray(values)[rstart:rend])
        return pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, np.array([par_scalar]))

    @pytest.mark.unit_test
    def test_duplicate_weight_is_redistributed_onto_reconstructing_snapshots(self):
        """Duplicate of snapshot 0's parameter with state 0.5 snap0 + 0.5 snap1
        -> d = [0.5, 0.5, 0]. Linear weights at [0]: distances [0, 10, 20, 0]
        -> [1, 0, 0, 1] -> redistributed [1.5, 0.5, 0] -> [0.75, 0.25, 0]."""
        with self._axis_aligned_pod() as (pod, template):
            assert self._feed_axis(pod, template, [1.0, 0.5, 0.0], 0.0) is False
            assert pod.snapshot_matrix.n_snapshots == 3
            d = pod.snapshot_matrix.rejected_snapshot_reconstruction_weights[0]
            assert d == pytest.approx([0.5, 0.5, 0.0], abs=1e-10)
            w, distnorm = pod._local_weighted_snapshot_weights(np.array([0.0]), 'Linear', None, None, 3)
            assert w == pytest.approx([0.75, 0.25, 0.0], abs=1e-10)
            assert distnorm.shape == (3,)

    @pytest.mark.unit_test
    def test_n_rej_zero_is_unchanged(self):
        with self._axis_aligned_pod() as (pod, template):
            w, distnorm = pod._local_weighted_snapshot_weights(np.array([0.0]), 'Linear', None, None, 3)
            assert w == pytest.approx([1.0, 0.0, 0.0], abs=1e-10)
            assert distnorm.shape == (3,)

    @pytest.mark.unit_test
    def test_cubic_n_nonzero_weights_counts_rejected_points_too(self):
        """Distances [0, 10, 20, 0], k = 1: the tie at 0 widens k to 2,
        dist_hat = 10 -> [1, 0, 0, 1] -> [0.75, 0.25, 0]; 2 basis columns."""
        with self._axis_aligned_pod() as (pod, template):
            assert self._feed_axis(pod, template, [1.0, 0.5, 0.0], 0.0) is False
            w, _ = pod._local_weighted_snapshot_weights(np.array([0.0]), 'Cubic', None, 1, 3)
            assert w == pytest.approx([0.75, 0.25, 0.0], abs=1e-10)
            pod.construct_basis(rb_size=3, n_nonzero_weights=1, local_parametervector=np.array([0.0]),
                                layout_vec=template)
            assert pod.basis.getSize()[1] == 2

    @pytest.mark.unit_test
    def test_parameter_weights_scale_the_distance(self):
        """Weighting the second parameter by 0 makes it irrelevant."""
        comm = MPI.COMM_WORLD
        pod = PODBasis(comm, 4, basis_mode='local_weighted')
        template = dense_vec(comm, 4)
        rstart, rend = template.getOwnershipRange()
        for j, par in enumerate(([0.0, 100.0], [1.0, 0.0], [2.0, 0.0])):
            vals = np.zeros(4)
            vals[j] = 1.0
            set_petsc_vec_array(template, vals[rstart:rend])
            pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, np.array(par))
        w, dist = pod._local_weighted_snapshot_weights(np.array([0.0, 0.0]), 'Linear',
                                                       np.array([1.0, 0.0]), None, 3)
        assert dist == pytest.approx([0.0, 1.0, 2.0])
        assert w[0] == pytest.approx(1.0)
        pod.destroy()
        template.destroy()


class TestPODCentering:
    """
    Centred local_weighted bases, u = V a + c, against dense references, in a
    diagonal weight W = diag(w): the basis spans the leading W-singular
    vectors of (X - c 1^T) diag(weights), and for centering='warm_start' the
    offset c is the W-projection of the warm start onto the snapshot span.
    The query point lies between the snapshot parameters and the
    InverseDistance weights are all nonzero.
    """
    N_DOFS = 40
    N_SNAPSHOTS = 6
    QUERY = np.array([2.5])
    SEED = 20261021

    @contextlib.contextmanager
    def _case(self, centering, mean_weighting='snapshot_weights'):
        comm = MPI.COMM_WORLD
        rng = np.random.default_rng(self.SEED)
        X = rng.standard_normal((self.N_DOFS, self.N_SNAPSHOTS))
        w_dofs = 10.0 ** rng.uniform(-1.0, 1.0, self.N_DOFS)
        template = dense_vec(comm, self.N_DOFS)
        rstart, rend = template.getOwnershipRange()
        w_vec = template.duplicate()
        set_petsc_vec_array(w_vec, w_dofs[rstart:rend])
        pod = PODBasis(comm, self.N_DOFS, basis_mode='local_weighted', IP_matrix=DiagonalWeight(w_vec),
                       centering=centering, mean_weighting=mean_weighting)
        try:
            for j in range(self.N_SNAPSHOTS):
                set_petsc_vec_array(template, X[rstart:rend, j])
                pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, np.array([float(j)]))
            yield pod, template, X, w_dofs
        finally:
            pod.destroy()
            w_vec.destroy()
            template.destroy()

    def _build(self, pod, template, rb_size, warm_start=None):
        """(V, offset or None, snapshot weights), replicated. Collective."""
        u0 = None
        if warm_start is not None:
            rstart, rend = template.getOwnershipRange()
            u0 = template.duplicate()
            set_petsc_vec_array(u0, warm_start[rstart:rend])
        try:
            pod.construct_basis(rb_size=rb_size, local_parametervector=self.QUERY,
                                weightfunction='InverseDistance', layout_vec=template, warm_start=u0)
        finally:
            if u0 is not None:
                u0.destroy()
        comm = MPI.COMM_WORLD
        V = np.vstack(comm.allgather(pod.basis.getDenseArray().copy()))
        offset = None if pod.mean is None else np.concatenate(comm.allgather(pod.mean.getArray().copy()))
        weights, _ = pod._local_weighted_snapshot_weights(self.QUERY, 'InverseDistance', None, None, rb_size)
        return V, offset, weights

    @staticmethod
    def _projector(V, w_dofs):
        """The W-orthogonal projector V V^T W onto span(V)."""
        return V @ (V.T * w_dofs[None, :])

    def _reference_basis(self, X, c, weights, w_dofs, k):
        """The leading k W-singular vectors of (X - c 1^T) diag(weights)."""
        Y = np.sqrt(w_dofs)[:, None] * ((X - c[:, None]) * weights[None, :])
        U = np.linalg.svd(Y, full_matrices=False)[0][:, :k]
        return U / np.sqrt(w_dofs)[:, None]

    @pytest.mark.unit_test
    def test_warm_start_in_the_span_is_the_offset(self):
        with self._case('warm_start') as (pod, template, X, w_dofs):
            u0 = X @ np.array([0.3, -0.2, 0.5, 0.1, 0.4, 0.7])
            V, offset, _ = self._build(pod, template, rb_size=3, warm_start=u0)
            assert offset == pytest.approx(u0, rel=1e-10, abs=1e-10)
            assert pod.warm_start_span_residual < 1e-10
            assert V.T @ (w_dofs[:, None] * V) == pytest.approx(np.eye(3), abs=1e-12)

    @pytest.mark.verification
    @pytest.mark.parametrize("rb_size", [3, 6])
    def test_basis_spans_the_centred_weighted_snapshots(self, rb_size):
        """Truncated and full: the same subspace as the dense SVD of the
        explicitly centred, weighted snapshot matrix (the offset is not an
        affine combination, so all 6 directions remain)."""
        with self._case('warm_start') as (pod, template, X, w_dofs):
            u0 = X @ np.array([0.3, -0.2, 0.5, 0.1, 0.4, 0.7])
            V, _, weights = self._build(pod, template, rb_size=rb_size, warm_start=u0)
            assert V.shape[1] == rb_size
            V_ref = self._reference_basis(X, u0, weights, w_dofs, rb_size)
            assert np.abs(self._projector(V, w_dofs) - self._projector(V_ref, w_dofs)).max() < 1e-8

    @pytest.mark.unit_test
    def test_snapshot_warm_start_drops_the_vanishing_direction(self):
        """A warm start equal to a snapshot zeroes its centred column: one
        direction fewer, and no arbitrary vector in its place."""
        with self._case('warm_start') as (pod, template, X, w_dofs):
            u0 = X[:, 2].copy()
            V, offset, weights = self._build(pod, template, rb_size=self.N_SNAPSHOTS, warm_start=u0)
            assert V.shape[1] == self.N_SNAPSHOTS - 1
            assert offset == pytest.approx(u0, rel=1e-10, abs=1e-10)
            Xc = (X - u0[:, None]) * weights[None, :]
            assert np.abs(Xc - self._projector(V, w_dofs) @ Xc).max() < 1e-10 * np.abs(Xc).max()

    @pytest.mark.unit_test
    def test_snapshot_warm_start_drops_the_vanishing_direction_under_small_weights(self):
        """As above with the other snapshots' weights 1e-6 of the warm start's (cubic weights near the
        query point): the roundoff left of the vanishing column is not a direction."""
        with self._case('warm_start') as (pod, template, X, w_dofs):
            u0 = X[:, 2].copy()
            weights = np.full(self.N_SNAPSHOTS, 1e-6)
            weights[2] = 1.0
            rstart, rend = template.getOwnershipRange()
            u0_vec = template.duplicate()
            set_petsc_vec_array(u0_vec, u0[rstart:rend])
            try:
                pod.construct_basis(rb_size=self.N_SNAPSHOTS, layout_vec=template, warm_start=u0_vec,
                                    snapshot_weights=weights)
            finally:
                u0_vec.destroy()
            V = np.vstack(MPI.COMM_WORLD.allgather(pod.basis.getDenseArray().copy()))
            assert V.shape[1] == self.N_SNAPSHOTS - 1
            Xc = X - u0[:, None]
            assert np.abs(Xc - self._projector(V, w_dofs) @ Xc).max() < 1e-8 * np.abs(Xc).max()

    @pytest.mark.verification
    def test_untruncated_affine_hull_does_not_depend_on_the_offset(self):
        """Untruncated, mean-centred and warm-start-centred (on a snapshot)
        bases describe the same affine hull of the snapshots: a held-out
        affine combination is reconstructed exactly by both."""
        b = np.random.default_rng(1).uniform(0.1, 1.0, self.N_SNAPSHOTS)
        b /= b.sum()
        recon = {}
        for centering in ('mean', 'warm_start'):
            with self._case(centering) as (pod, template, X, w_dofs):
                p = X @ b
                V, c, _ = self._build(pod, template, rb_size=self.N_SNAPSHOTS,
                                      warm_start=X[:, 0].copy() if centering == 'warm_start' else None)
                assert V.shape[1] == self.N_SNAPSHOTS - 1
                recon[centering] = c + self._projector(V, w_dofs) @ (p - c)
        assert recon['mean'] == pytest.approx(p, rel=1e-10, abs=1e-10)
        assert recon['warm_start'] == pytest.approx(p, rel=1e-10, abs=1e-10)

    @pytest.mark.unit_test
    def test_warm_start_outside_the_span_is_projected(self):
        with self._case('warm_start') as (pod, template, X, w_dofs):
            a = np.array([0.3, -0.2, 0.5, 0.1, 0.4, 0.7])
            n = np.random.default_rng(2).standard_normal(self.N_DOFS)
            G = X.T @ (w_dofs[:, None] * X)
            n_perp = n - X @ np.linalg.solve(G, X.T @ (w_dofs * n))
            u0 = X @ a + 0.1 * n_perp
            _, offset, _ = self._build(pod, template, rb_size=3, warm_start=u0)
            assert offset == pytest.approx(X @ a, rel=1e-9, abs=1e-9)
            w_norm = lambda v: np.sqrt(v @ (w_dofs * v))
            assert pod.warm_start_span_residual == pytest.approx(w_norm(0.1 * n_perp) / w_norm(u0), rel=1e-6)

    @pytest.mark.unit_test
    def test_warm_start_centering_needs_a_warm_start(self):
        with self._case('warm_start') as (pod, template, X, w_dofs):
            with pytest.raises(ValueError, match="warm_start"):
                pod.construct_basis(rb_size=3, local_parametervector=self.QUERY, layout_vec=template)

    @pytest.mark.unit_test
    def test_centering_options(self):
        assert resolve_centering('auto', None, 'local_weighted') == 'warm_start'
        assert resolve_centering('auto', None, 'global') is None
        assert resolve_centering(None, None, 'local_weighted') is None
        with pytest.raises(ValueError, match="local_weighted"):
            resolve_centering('warm_start', None, 'global')
        with pytest.raises(ValueError, match="centering"):
            resolve_centering('median', None, 'local_weighted')
        with pytest.warns(DeprecationWarning):
            assert resolve_centering('auto', True, 'local_weighted') == 'mean'
        with pytest.warns(DeprecationWarning):
            assert resolve_centering('auto', False, 'local_weighted') is None
        with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="conflicts"):
            resolve_centering('warm_start', True, 'local_weighted')

    @pytest.mark.verification
    def test_warm_start_centring_does_not_depend_on_the_snapshot_conditioning(self):
        """Stored singular values over ~9 decades and a warm start with an O(1)
        part along the smallest one, plus a part outside the span: its snapshot
        least-squares coefficients are ~1e9, yet the offset is the W-projection
        U U^T W u0 and the basis the dense centred one, to round-off of the
        data, not eps cond(Sigma)."""
        comm = MPI.COMM_WORLD
        rng = np.random.default_rng(self.SEED + 1)
        n_dofs, n_snap = self.N_DOFS, self.N_SNAPSHOTS
        Q_true = np.linalg.qr(rng.standard_normal((n_dofs, n_snap + 1)))[0]
        VT_true = np.linalg.qr(rng.standard_normal((n_snap, n_snap)))[0]
        X = Q_true[:, :n_snap] @ (np.logspace(0, -9, n_snap)[:, None] * VT_true)
        template = dense_vec(comm, n_dofs)
        rstart, rend = template.getOwnershipRange()
        pod = PODBasis(comm, n_dofs, basis_mode='local_weighted', centering='warm_start', qr_rank_tol=1e-14)
        try:
            for j in range(n_snap):
                set_petsc_vec_array(template, X[rstart:rend, j])
                pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, np.array([float(j)]))
            sigma = pod.snapshot_matrix.Sigma.getArray().copy()
            assert pod.snapshot_matrix.rank == n_snap and sigma.max() / sigma.min() > 1e8
            # the stored triplet is the reference: what the basis is built from
            U = np.vstack(comm.allgather(pod.snapshot_matrix.U.getDenseArray().copy()))
            S_stored = U @ (sigma[:, None] * pod.snapshot_matrix.VT.getDenseArray())
            u0 = X @ rng.uniform(0.1, 1.0, n_snap) + U[:, -1] + 1e-3 * Q_true[:, n_snap]
            w_dofs = np.ones(n_dofs)
            V, offset, weights = self._build(pod, template, rb_size=3, warm_start=u0)
            c_ref = U @ (U.T @ u0)
            assert np.linalg.norm(offset - c_ref) < 1e-13 * np.linalg.norm(c_ref)
            assert pod.warm_start_span_residual == pytest.approx(1e-3 / np.linalg.norm(u0), rel=1e-6)
            V_ref = self._reference_basis(S_stored, c_ref, weights, w_dofs, 3)
            assert np.abs(self._projector(V, w_dofs) - self._projector(V_ref, w_dofs)).max() < 1e-10
        finally:
            pod.destroy()
            template.destroy()


def _hay_reference(X, Xdot, k_max):
    """dU of the leading left singular vectors of X = U S V^T as project-sandbox computes them
    (test_compute_SVD_derivatives_petsc, tall X; Hay et al. 2009, method of snapshots)."""
    U, s, VT = np.linalg.svd(X, full_matrices=False)
    B, dB = X.T @ X, Xdot.T @ X
    dB = dB + dB.T
    dU = np.zeros((X.shape[0], k_max))
    for k in range(k_max):
        v, lam = VT[k], s[k]**2
        dlam = v @ dB @ v
        s_k = np.linalg.solve(B - lam * np.eye(B.shape[0]), -(dB - dlam * np.eye(B.shape[0])) @ v)
        dv = s_k - (s_k @ v) * v
        dU[:, k] = (Xdot @ v + X @ dv) / s[k] - 0.5 * U[:, k] * dlam / lam
    return dU


class TestBasisDerivatives:
    """
    svd_mode_derivatives and PODBasis.basis_derivatives, the derivatives of the
    offset and of the modes of the local_weighted basis when the snapshots change
    and their weights change along snapshot_weight_slopes.
    """
    N_DOFS = 40
    QUERY = np.array([0.4, -0.3])
    SEED = 20261222

    @pytest.mark.verification
    def test_mode_derivatives_match_the_method_of_snapshots(self):
        """The small factors against the reference implementation on the full matrices."""
        rng = np.random.default_rng(self.SEED)
        Q = np.linalg.qr(rng.standard_normal((self.N_DOFS, 6)))[0]
        K, dX = rng.standard_normal((6, 5)), rng.standard_normal((self.N_DOFS, 5))
        base = np.linalg.svd(K, full_matrices=False)
        A, C = svd_mode_derivatives(base, Q.T @ dX, 4)
        dU, ref = dX @ A + Q @ C, _hay_reference(Q @ K, dX, 4)
        # the two SVDs may differ in the signs of the vectors
        signs = np.sign(np.sum((Q @ base[0][:, :4]) * np.linalg.svd(Q @ K, full_matrices=False)[0][:, :4], axis=0))
        assert dU * signs == pytest.approx(ref, rel=1e-9, abs=1e-9)

    def _build(self, s, centering, weightfunction, X, dX, parameters, w_dofs, moving, warm, weights=None):
        """(V, offset, basis_derivatives, weights, weight slopes) at the query point, replicated, with the
        snapshots `moving` changed to x_i + s dx_i; `weights` instead of the distance weighting."""
        comm = MPI.COMM_WORLD
        template = dense_vec(comm, self.N_DOFS)
        rstart, rend = template.getOwnershipRange()
        w_vec = template.duplicate()
        set_petsc_vec_array(w_vec, w_dofs[rstart:rend])
        pod = PODBasis(comm, self.N_DOFS, basis_mode='local_weighted', IP_matrix=DiagonalWeight(w_vec),
                       centering=centering)
        try:
            for j in range(X.shape[1]):
                step = s if j in moving else 0.0
                set_petsc_vec_array(template, (X[:, j] + step * dX[:, j])[rstart:rend])
                pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, parameters[j])
            set_petsc_vec_array(template, (X[:, warm] + s * dX[:, warm])[rstart:rend])
            pod.construct_basis(rb_size=4, local_parametervector=self.QUERY, weightfunction=weightfunction,
                                layout_vec=template, warm_start=template, snapshot_weights=weights,
                                snapshot_changes={j: dX[rstart:rend, j] for j in moving}, n_mode_derivatives=4)
            gather = lambda a: np.concatenate(comm.allgather(a.copy()))
            return (gather(pod.basis.getDenseArray()), None if pod.mean is None else gather(pod.mean.getArray()),
                    gather(pod.basis_derivatives), pod.snapshot_weights, pod.snapshot_weight_slopes)
        finally:
            pod.destroy()
            w_vec.destroy()
            template.destroy()

    @pytest.mark.verification
    @pytest.mark.parametrize("weightfunction", ["Cubic", "InverseDistance"])
    @pytest.mark.parametrize("centering", [None, "mean", "warm_start"])
    def test_basis_derivatives_match_finite_differences(self, centering, weightfunction):
        """Against central differences of the basis itself, built from the changed snapshots and weights.
        One snapshot, the nearest to the query point, has no change of its own, only its weight's."""
        rng = np.random.default_rng(self.SEED)
        n = 6
        X, dX = rng.standard_normal((self.N_DOFS, n)), rng.standard_normal((self.N_DOFS, n))
        w_dofs = 10.0 ** rng.uniform(-1.0, 1.0, self.N_DOFS)
        parameters = rng.standard_normal((n, 2))
        still = int(np.argmin(np.linalg.norm(parameters - self.QUERY, axis=1)))
        moving = [j for j in range(n) if j != still]
        warm = moving[int(np.argmin(np.linalg.norm(parameters[moving] - self.QUERY, axis=1)))]
        args = (centering, weightfunction, X, dX, parameters, w_dofs, moving, warm)
        V, offset, derivatives, weights, slopes = self._build(0.0, *args)
        assert np.argmax(weights) == still and np.count_nonzero(weights) >= 4
        assert np.abs(slopes).max() > 0.1 * weights.max()

        h = 1e-5
        Vp, cp = self._build(h, *args, weights=weights + h * slopes)[:2]
        Vm, cm = self._build(-h, *args, weights=weights - h * slopes)[:2]
        gram = lambda A, B: np.sum(A * (w_dofs[:, None] * B), axis=0)
        fd = (Vp * np.sign(gram(V, Vp)) - Vm * np.sign(gram(V, Vm))) / (2.0 * h)
        if centering is not None:
            assert derivatives[:, 0] == pytest.approx((cp - cm) / (2.0 * h), rel=1e-7, abs=1e-7)
            derivatives = derivatives[:, 1:]
        k = derivatives.shape[1]
        # the slots: 4 in all, one for the offset; a snapshot as warm start leaves 3 modes for
        # the cubic weights' 4 snapshots
        assert k == (4 if centering is None else 3)
        for i in range(k):
            assert np.linalg.norm(derivatives[:, i] - fd[:, i]) < 1e-6 * np.linalg.norm(fd[:, i])

    @pytest.mark.verification
    @pytest.mark.parametrize("centering", [None, 'mean', 'warm_start'])
    def test_basis_derivatives_along_several_directions(self, centering):
        """Changes along two directions give the offset's and the modes' derivatives along each, with the weights fixed
        and every mode's times its singular value."""
        rng = np.random.default_rng(self.SEED)
        n, comm = 5, MPI.COMM_WORLD
        X, dX = rng.standard_normal((self.N_DOFS, n)), rng.standard_normal((2, self.N_DOFS, n))
        parameters, weights = rng.standard_normal((n, 2)), rng.uniform(0.2, 1.0, n)
        template = dense_vec(comm, self.N_DOFS)
        rstart, rend = template.getOwnershipRange()

        def derivatives(changes):
            pod = PODBasis(comm, self.N_DOFS, basis_mode='local_weighted', centering=centering)
            try:
                for j in range(n):
                    set_petsc_vec_array(template, X[rstart:rend, j])
                    pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, parameters[j])
                set_petsc_vec_array(template, X[rstart:rend, 0])
                pod.construct_basis(rb_size=4, layout_vec=template, snapshot_weights=weights, warm_start=template,
                                    snapshot_changes=changes, n_mode_derivatives=3)
                return pod.basis_derivatives
            finally:
                pod.destroy()
        each = [derivatives({j: dX[d, rstart:rend, j] for j in range(n)}) for d in range(2)]
        both = derivatives({j: dX[:, rstart:rend, j].T.copy() for j in range(n)})
        template.destroy()
        w = weights / weights.sum()
        c = 0.0 if centering is None else X[:, 0] if centering == 'warm_start' else X @ w
        s = np.linalg.svd((X - np.reshape(c, (-1, 1)) * (centering is not None)) * w, compute_uv=False)
        scale = s[:3] if centering is None else np.r_[1.0, s[:2]]
        assert both.shape[1] == 6 and both == pytest.approx(np.column_stack(each) * np.r_[scale, scale], abs=1e-10)


    @pytest.mark.verification
    @pytest.mark.parametrize("weightfunction", PODBasis.WEIGHT_FUNCTIONS)
    def test_weight_slopes(self, weightfunction):
        """snapshot_weight_slopes is (sum - w) / sum^2 dw/dd: the slopes dw/dd of the raw weights, whose
        largest value is 1, against project-sandbox's 4 x 4 polynomial system for the cubic and against their
        closed forms otherwise."""
        rng = np.random.default_rng(self.SEED)
        d = np.sort(rng.uniform(0.5, 3.0, 6))
        parameters = np.column_stack([self.QUERY[0] + d, np.full(6, self.QUERY[1])])
        template = dense_vec(MPI.COMM_WORLD, self.N_DOFS)
        pod = PODBasis(MPI.COMM_WORLD, self.N_DOFS, basis_mode='local_weighted')
        try:
            rstart, rend = template.getOwnershipRange()
            for p in parameters:
                set_petsc_vec_array(template, rng.standard_normal(self.N_DOFS)[rstart:rend])
                pod.snapshot_matrix.process_and_append_to_snapshot_lists(template, p)
            weights, _ = pod._local_weighted_snapshot_weights(self.QUERY, weightfunction, None, None, 6,
                                                              cubic_cutoff=0.0, with_slopes=True)
            slopes = pod.snapshot_weight_slopes
        finally:
            pod.destroy()
            template.destroy()
        lo, hi = d.min(), d.max()
        if weightfunction == 'Cubic':
            hat = basis_size_floor(d, 6, hi - lo)
            A = [[x**3, x**2, x, 1.0] for x in (lo, hat)] + [[3 * x**2, 2 * x, 1.0, 0.0] for x in (lo, hat)]
            c = np.linalg.solve(A, [1.0, 0.0, 0.0, 0.0])
            w, dw = np.polyval(c, d), 3 * c[0] * d**2 + 2 * c[1] * d + c[2]
        elif weightfunction == 'Linear':
            avg = (3 * lo + hi) / 4
            w, dw = np.maximum((avg - d) / (avg - lo), 0.0), np.where(d < avg, -1.0 / (avg - lo), 0.0)
        elif weightfunction == 'Quadratic':
            w, dw = (hi**2 - d**2) / (hi**2 - lo**2), -2 * d / (hi**2 - lo**2)
        else:
            w, dw = lo**2 / d**2, -2 * lo**2 / d**3
        assert weights == pytest.approx(w / w.sum(), abs=1e-10)
        assert slopes == pytest.approx((w.sum() - w) / w.sum()**2 * dw, abs=1e-9)


class TestCompanion:
    """
    Companion snapshots (SnapshotMatrix / PODBasis): each snapshot x_k carries
    v_k = L x_k for a fixed linear map L into another layout, and the companion
    P must stay L Q through appends, rank-deficient appends, max_rank
    truncation and weighting -- and every basis the companion of L basis --
    without L ever being given to the classes. L is a random dense map into a
    layout of a different size, so the companion rows are distributed
    differently from the snapshot rows.
    """
    N_DOFS = 37
    N_COMP = 23
    N_SNAPSHOTS = 7
    SEED = 20261121
    TOL = 1e-11

    def _data(self):
        rng = np.random.default_rng(self.SEED)
        X = rng.standard_normal((self.N_DOFS, self.N_SNAPSHOTS))
        X[:, 4] = 0.3 * X[:, 0] - 1.2 * X[:, 2]      # rank-deficient snapshot
        L = rng.standard_normal((self.N_COMP, self.N_DOFS))
        w = 10.0 ** rng.uniform(-1.0, 1.0, self.N_DOFS)
        return X, L, w

    @contextlib.contextmanager
    def _pod(self, basis_mode='global', weighted=False, max_rank=None, centering=None):
        comm = MPI.COMM_WORLD
        X, L, w = self._data()
        template = dense_vec(comm, self.N_DOFS)
        comp = dense_vec(comm, self.N_COMP)
        rs, re = template.getOwnershipRange()
        cs, ce = comp.getOwnershipRange()
        w_vec = template.duplicate()
        set_petsc_vec_array(w_vec, w[rs:re])
        pod = PODBasis(comm, self.N_DOFS, basis_mode=basis_mode, max_rank=max_rank, centering=centering,
                       IP_matrix=DiagonalWeight(w_vec) if weighted else None)
        try:
            for j in range(self.N_SNAPSHOTS):
                set_petsc_vec_array(template, X[rs:re, j])
                set_petsc_vec_array(comp, (L @ X[:, j])[cs:ce])
                pod.snapshot_matrix.process_and_append_to_snapshot_lists(
                    template, np.array([float(j)]), companion=comp)
            yield pod, template, X, L, (w if weighted else np.ones(self.N_DOFS))
        finally:
            pod.destroy()
            w_vec.destroy()
            comp.destroy()
            template.destroy()

    @staticmethod
    def _gather(mat):
        return np.vstack(MPI.COMM_WORLD.allgather(mat.getDenseArray().copy()))

    @pytest.mark.unit_test
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("max_rank", [None, 4])
    def test_companion_is_L_times_U(self, weighted, max_rank):
        with self._pod(weighted=weighted, max_rank=max_rank) as (pod, _, X, L, w):
            sm = pod.snapshot_matrix
            # the rank-deficient snapshot adds no direction
            assert sm.rank == (self.N_SNAPSHOTS - 1 if max_rank is None else max_rank)
            U, P = self._gather(sm.U), self._gather(sm.companion)
            assert P.shape == (self.N_COMP, sm.rank)
            assert np.abs(P - L @ U).max() < self.TOL * max(1.0, np.abs(P).max())

    @pytest.mark.unit_test
    @pytest.mark.parametrize("basis_mode, centering", [("global", None), ("local_weighted", None),
                                                       ("local_weighted", "mean")])
    def test_companion_basis_and_mean(self, basis_mode, centering):
        with self._pod(basis_mode=basis_mode, weighted=True, centering=centering) as (pod, template, X, L, w):
            pod.construct_basis(rb_size=4, local_parametervector=np.array([2.2]), weightfunction='InverseDistance',
                                layout_vec=template)
            B, PB = self._gather(pod.basis), self._gather(pod.companion_basis)
            assert np.abs(PB - L @ B).max() < self.TOL * max(1.0, np.abs(PB).max())
            if centering is None:
                assert pod.companion_mean is None
            else:
                mean = np.concatenate(MPI.COMM_WORLD.allgather(pod.mean.getArray().copy()))
                cmean = np.concatenate(MPI.COMM_WORLD.allgather(pod.companion_mean.getArray().copy()))
                assert np.abs(cmean - L @ mean).max() < self.TOL * max(1.0, np.abs(cmean).max())

    @pytest.mark.unit_test
    @pytest.mark.parametrize("basis_mode, centering", [("global", None), ("local_weighted", "mean")])
    def test_coordinates_and_lift(self, basis_mode, centering):
        """lift_companion(coordinates(x)) = L (projection of x); exact for x in the span; and the
        transposes pass the dot-product test."""
        comm = MPI.COMM_WORLD
        rng = np.random.default_rng(self.SEED + 1)
        with self._pod(basis_mode=basis_mode, weighted=True, centering=centering) as (pod, template, X, L, w):
            pod.construct_basis(rb_size=self.N_SNAPSHOTS, local_parametervector=np.array([2.2]),
                                weightfunction='InverseDistance', layout_vec=template)
            rs, re = template.getOwnershipRange()
            B = self._gather(pod.basis)
            mean = (np.zeros(self.N_DOFS) if pod.mean is None
                    else np.concatenate(comm.allgather(pod.mean.getArray().copy())))
            x = X @ rng.uniform(-1, 1, self.N_SNAPSHOTS) + 0.1 * rng.standard_normal(self.N_DOFS)
            xv = template.duplicate()
            set_petsc_vec_array(xv, x[rs:re])
            a, e_local = pod.coordinates(xv)
            # W-orthogonal projection of x - mean onto span(B)
            a_ref = B.T @ (w * (x - mean))
            assert np.abs(a - a_ref).max() < self.TOL * max(1.0, np.abs(a_ref).max())
            e = np.concatenate(comm.allgather(e_local))
            assert np.abs(e - (x - mean - B @ a_ref)).max() < self.TOL * np.abs(x).max()
            lifted = np.concatenate(comm.allgather(pod.lift_companion(a)))
            ref = L @ (B @ a_ref + mean)
            assert np.abs(lifted - ref).max() < self.TOL * max(1.0, np.abs(ref).max())
            # in-span vector: lift reproduces L x exactly (the global basis spans all snapshots)
            if basis_mode == "global":
                x_in = X @ rng.uniform(-1, 1, self.N_SNAPSHOTS)
                set_petsc_vec_array(xv, x_in[rs:re])
                a_in, _ = pod.coordinates(xv)
                lifted = np.concatenate(comm.allgather(pod.lift_companion(a_in)))
                assert np.abs(lifted - L @ x_in).max() < 1e-10 * np.abs(L @ x_in).max()
            # transposes: <a(x), a_bar> = <x, coordinates_transpose(a_bar)>, and
            # <lift(a) - lift(0), y> = <a, lift_companion_transpose(y)>
            a_bar = rng.standard_normal(a.size)
            xt = np.concatenate(comm.allgather(pod.coordinates_transpose(a_bar, template)))
            a_lin = B.T @ (w * x)
            assert abs(a_lin @ a_bar - x @ xt) < self.TOL * max(1.0, abs(a_lin @ a_bar))
            y = rng.standard_normal(self.N_COMP)
            cs, ce = pod.companion_basis.getOwnershipRange()
            g = pod.lift_companion_transpose(y[cs:ce])
            PB = self._gather(pod.companion_basis)
            assert np.abs(g - PB.T @ y).max() < self.TOL * max(1.0, np.abs(g).max())
            xv.destroy()

    @pytest.mark.unit_test
    def test_companion_all_or_none(self):
        comm = MPI.COMM_WORLD
        sm = SnapshotMatrix(comm)
        template = dense_vec(comm, self.N_DOFS)
        comp = dense_vec(comm, self.N_COMP)
        try:
            template.set(1.0)
            comp.set(1.0)
            sm.process_and_append_to_snapshot_lists(template, np.array([0.0]), companion=comp)
            template.setValue(0, 2.0)
            template.assemble()
            with pytest.raises(ValueError, match="companion"):
                sm.process_and_append_to_snapshot_lists(template, np.array([1.0]))
        finally:
            sm.destroy()
            comp.destroy()
            template.destroy()


class TestBatchAppend:
    """SnapshotMatrix.process_and_append_batch against the same snapshots appended one at a time: the same
    accepted directions, singular values, reconstruction and companion (P = L Q), with rank-deficient
    snapshots, a duplicate parameter within the batch, a second tag, a weighted inner product and an
    existing basis before the batch."""

    N_DOFS = 41
    N_COMP = 29
    N_SNAPSHOTS = 9
    TOL = 1e-10

    @staticmethod
    def _gather(mat):
        return np.vstack(MPI.COMM_WORLD.allgather(mat.getDenseArray().copy()))

    def _data(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((self.N_DOFS, self.N_SNAPSHOTS))
        X[:, 4] = X[:, 0] - 2.0 * X[:, 2]                                   # in the span: no new direction
        X[:, 7] = X[:, 1] + 1e-13 * rng.standard_normal(self.N_DOFS)        # below qr_rank_tol
        pars = [np.array([float(j)]) for j in range(self.N_SNAPSHOTS)]
        pars[6] = pars[3].copy()                                            # a duplicate parameter
        tags = [None] * self.N_SNAPSHOTS
        tags[8], pars[8] = ('adjoint', 0), pars[0].copy()                   # same parameter, other tag
        L = rng.standard_normal((self.N_COMP, self.N_DOFS))
        w = rng.uniform(0.5, 2.0, self.N_DOFS)
        return X, pars, tags, L, w

    def _run(self, weighted, n_before, max_rank=None):
        comm = MPI.COMM_WORLD
        X, pars, tags, L, w = self._data()
        template, comp = dense_vec(comm, self.N_DOFS), dense_vec(comm, self.N_COMP)
        rs, re = template.getOwnershipRange()
        cs, ce = comp.getOwnershipRange()
        weights = []

        def make():
            W = None
            if weighted:
                wv = dense_vec(comm, self.N_DOFS)
                set_petsc_vec_array(wv, w[rs:re])
                weights.append(wv)
                W = DiagonalWeight(wv)
            return SnapshotMatrix(comm, W=W, max_rank=max_rank)

        def append_one(sm, j):
            set_petsc_vec_array(template, X[rs:re, j])
            set_petsc_vec_array(comp, (L @ X[:, j])[cs:ce])
            return sm.process_and_append_to_snapshot_lists(template, pars[j], tag=tags[j], companion=comp)

        seq, bat = make(), make()
        flags_seq = [append_one(seq, j) for j in range(self.N_SNAPSHOTS)]
        flags_bat = [append_one(bat, j) for j in range(n_before)]
        idx = list(range(n_before, self.N_SNAPSHOTS))
        flags_bat += bat.process_and_append_batch(X[rs:re][:, idx], [pars[j] for j in idx], template,
                                                  tags=[tags[j] for j in idx],
                                                  companions_local=(L @ X[:, idx])[cs:ce])
        return seq, bat, flags_seq, flags_bat, (X, L, w), [template, comp] + weights

    @pytest.mark.unit_test
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("n_before", [0, 3])
    def test_matches_sequential(self, weighted, n_before):
        seq, bat, flags_seq, flags_bat, (X, L, w), vecs = self._run(weighted, n_before)
        try:
            assert flags_bat == flags_seq
            assert flags_seq.count(True) == 6
            assert (bat.rank, bat.n_snapshots) == (seq.rank, seq.n_snapshots) == (6, 8)
            assert len(bat.rejected_snapshot_parameters) == len(seq.rejected_snapshot_parameters) == 1
            assert bat.snapshot_list_tags == seq.snapshot_list_tags
            assert np.allclose(np.vstack(bat.snapshot_list_parameters), np.vstack(seq.snapshot_list_parameters))
            s_seq, s_bat = seq.Sigma.getArray().copy(), bat.Sigma.getArray().copy()
            assert np.abs(s_bat - s_seq).max() < self.TOL * s_seq.max()
            # both reconstruct the stored snapshots (every column but the duplicate's), and P = L Q
            cols = [j for j in range(self.N_SNAPSHOTS) if j != 6]
            for sm in (seq, bat):
                Q, P, R = self._gather(sm.Q), self._gather(sm.P), sm.R.getDenseArray()
                assert np.abs(Q @ R - X[:, cols]).max() < 1e-9 * np.abs(X).max()
                assert np.abs(P - L @ Q).max() < 1e-9 * np.abs(L @ Q).max()
                Wq = (w[:, None] if weighted else 1.0) * Q
                assert np.abs(Q.T @ Wq - np.eye(sm.rank)).max() < 1e-10
        finally:
            seq.destroy()
            bat.destroy()
            for v in vecs:
                v.destroy()

    @pytest.mark.unit_test
    def test_max_rank_truncates_once(self):
        """With max_rank, the batch keeps the leading singular triplets of all its snapshots (one truncation
        at the end), so its singular values are those of the snapshot matrix."""
        seq, bat, _, _, (X, L, w), vecs = self._run(False, 0, max_rank=3)
        try:
            cols = [j for j in range(self.N_SNAPSHOTS) if j != 6]
            ref = sp_la.svdvals(X[:, cols])[:3]
            assert bat.rank == 3
            assert np.abs(bat.Sigma.getArray() - ref).max() < self.TOL * ref.max()
            Q, P = self._gather(bat.Q), self._gather(bat.P)
            assert np.abs(P - L @ Q).max() < 1e-9 * np.abs(L @ Q).max()
        finally:
            seq.destroy()
            bat.destroy()
            for v in vecs:
                v.destroy()
