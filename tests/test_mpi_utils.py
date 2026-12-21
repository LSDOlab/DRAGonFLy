"""
mpi_utils.allgather_numpy on any number of ranks: it gathers the rank-local slices in rank
order, also when a rank has none, and refuses a global size that the slices do not add up to
(the serial path used to return uninitialised entries past the data).
"""
import numpy as np
import pytest
from mpi4py import MPI

from dragonfly_sim.utils.mpi_utils import allgather_numpy, assign_global_dof_offset

pytestmark = [pytest.mark.unit_test]


def rank_slice(comm, n_local):
    """This rank's n_local consecutive entries of 0, 1, 2, ..., and their global count."""
    offset, total = assign_global_dof_offset(comm, n_local)
    return np.arange(offset, offset + n_local, dtype=np.float64), total


@pytest.mark.parametrize("n_local", [lambda rank: rank + 1, lambda rank: rank],
                         ids=["every rank", "rank 0 empty"])
def test_allgather_numpy_gathers_in_rank_order(n_local):
    comm = MPI.COMM_WORLD
    local, total = rank_slice(comm, n_local(comm.rank))
    gathered = allgather_numpy(comm, local, total)
    np.testing.assert_array_equal(gathered, np.arange(total, dtype=np.float64))
    gathered[:] = -1.0                     # a new array, not a view of the local one
    assert (local >= 0).all()


@pytest.mark.parametrize("extra", [1, -1])
def test_allgather_numpy_rejects_a_wrong_global_size(extra):
    comm = MPI.COMM_WORLD
    local, total = rank_slice(comm, comm.rank + 1)
    with pytest.raises(ValueError, match="global_size"):
        allgather_numpy(comm, local, total + extra)
