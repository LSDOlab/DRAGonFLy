import numpy as np


def allgather_numpy(comm, local_arr, global_size):
    """Allgatherv a rank-local float64 array into a global array on every rank.

    Each rank contributes a (possibly different-length) slice of the global
    array.  The slices are ordered by rank: rank 0 occupies [0, len_0),
    rank 1 occupies [len_0, len_0+len_1), etc.  This ordering matches the
    contiguous DOF blocks produced by ``assign_global_dof_offset``.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm
    local_arr : array-like, float64, 1-D
        The local contribution on this rank.  Cast to C-contiguous float64
        before sending.
    global_size : int
        Total number of float64 elements summed across all ranks.  Must be
        the same value on every rank.

    Returns
    -------
    np.ndarray, float64, shape (global_size,)
        The gathered array, identical on every rank.

    Raises
    ------
    ValueError
        On every rank, if the local lengths do not add up to ``global_size``.
    """
    from mpi4py import MPI
    send = np.ascontiguousarray(local_arr, dtype=np.float64)
    sendcounts = (np.array([len(send)]) if comm.Get_size() == 1
                  else np.array(comm.allgather(len(send)), dtype=np.int32))
    if int(sendcounts.sum()) != global_size:
        raise ValueError("allgather_numpy: the local arrays have {} entries in all, but global_size "
                         "is {}".format(int(sendcounts.sum()), global_size))

    # Serial fast-path: skip MPI overhead entirely
    if comm.Get_size() == 1:
        return send.copy()

    recv       = np.zeros(global_size, dtype=np.float64)
    displs     = np.concatenate([[0], np.cumsum(sendcounts[:-1])]).astype(np.int32)
    comm.Allgatherv(
        sendbuf=send,
        recvbuf=[recv, sendcounts, displs, MPI.DOUBLE],
    )
    return recv


def assign_global_dof_offset(comm, local_count):
    """Compute the global DOF offset for this rank via exclusive prefix-sum.

    Assigns a contiguous block of global indices to each rank:
        rank 0 → [0,                    local_count_0)
        rank 1 → [local_count_0,        local_count_0 + local_count_1)
        ...

    The offset is an exclusive scan with SUM (``comm.exscan``) and the
    total an ``allreduce``, both of Python ints (mpi4py's pickle-based
    collectives).

    Parameters
    ----------
    comm : mpi4py.MPI.Comm
    local_count : int
        Number of local DOFs on this rank.

    Returns
    -------
    offset : int
        Index of the first global DOF owned by this rank.
    global_total : int
        Total DOF count across all ranks.
    """
    from mpi4py import MPI

    # offset[r] = sum of local_count over ranks 0 .. r-1; exscan gives None on rank 0
    offset = comm.exscan(local_count, op=MPI.SUM)
    if offset is None:
        offset = 0
    global_total = comm.allreduce(local_count, op=MPI.SUM)
    return offset, global_total
