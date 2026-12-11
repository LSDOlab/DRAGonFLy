"""
Layer-by-layer check of an HPDDM-enabled DRAGonFLy environment on 2+ ranks, for when install_hpddm_env.sh's final
check fails only in parallel (block GMRES "breakdown" at iteration 0, relative residual 1.0). Every test prints PASS
or FAIL and the run continues, so one run shows which layer is wrong:

  mpi-*       MPI_Allreduce of double arrays (sizes 1..4096), out of place and MPI_IN_PLACE, via mpi4py
  petsc-gmres PETSc's own GMRES + ASM/ILU, one right-hand side (KSPSolve)
  hpddm-gmres KSPHPDDM gmres, one right-hand side
  hpddm-bgmres-{asm,lu,hpddm}  KSPHPDDM block GMRES on 3 right-hand sides (KSPMatSolve), as the installer's check
  *-pchpddm   PCHPDDM with one right-hand side, under PETSc's GMRES and under KSPHPDDM gmres

    mpirun -n 2 python diagnose_hpddm_env.py

Run it under the MPI settings to compare (see diagnose_hpddm_env.sh).
"""
import os
import sys

import numpy as np
import petsc4py
petsc4py.init(sys.argv[:1])
from mpi4py import MPI  # noqa: E402
from petsc4py import PETSc  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.rank, comm.size
results = []


def report(name, ok, detail=""):
    results.append(ok)
    if rank == 0:
        print("{:<22s} {}  {}".format(name, "PASS" if ok else "FAIL", detail), flush=True)


if rank == 0:
    print("ranks {}; MPI: {}".format(size, MPI.Get_library_version().splitlines()[0]))
    for k in ("UCX_TLS", "UCX_MEMTYPE_CACHE", "MPIR_CVAR_ENABLE_GPU", "MPIR_CVAR_CH4_NETMOD", "FI_PROVIDER"):
        print("  {}={}".format(k, os.environ.get(k, "")))

# --- 1. raw MPI reductions -----------------------------------------------------------------------------------------
for n in (1, 9, 100, 4096):
    x = np.arange(n, dtype=float) + rank + 1.0
    expect = size * np.arange(n, dtype=float) + size * (size + 1) / 2.0
    y = np.empty_like(x)
    comm.Allreduce(x, y, op=MPI.SUM)
    ok = comm.allreduce(bool(np.allclose(y, expect)), op=MPI.LAND)
    report("mpi-allreduce n={}".format(n), ok)
    z = x.copy()
    comm.Allreduce(MPI.IN_PLACE, z, op=MPI.SUM)
    ok = comm.allreduce(bool(np.allclose(z, expect)), op=MPI.LAND)
    report("mpi-inplace n={}".format(n), ok)

# --- the installer's test matrix -----------------------------------------------------------------------------------
comm_p = PETSc.COMM_WORLD
# a 2D convection-diffusion operator (5-point, nonsymmetric), 3 right-hand sides. Not a 1D tridiagonal matrix: with
# exact subdomain solves (ILU(0) of a tridiagonal matrix is exact) the preconditioned operator is identity + rank 2 per
# interface, so block GMRES on 3 columns breaks down in its first Arnoldi step ("reason -5, block its 0"), depending on
# rounding: a property of that test problem, not of the build
m, k = 30, 3
n = m * m
A = PETSc.Mat().createAIJ([n, n], nnz=5, comm=comm_p)
lo, hi = A.getOwnershipRange()
for r in range(lo, hi):
    i, j = divmod(r, m)
    A[r, r] = 4.0
    if i > 0:
        A[r, r - m] = -1.2
    if i < m - 1:
        A[r, r + m] = -0.8
    if j > 0:
        A[r, r - 1] = -1.1
    if j < m - 1:
        A[r, r + 1] = -0.9
A.assemble()
rng = np.random.default_rng(rank)


def single_rhs(name, ksp_type, extra):
    ksp = PETSc.KSP().create(PETSc.COMM_WORLD)
    ksp.setOptionsPrefix(name.replace("-", "") + "_")
    ksp.setOperators(A)
    ksp.setType(ksp_type)
    opts = PETSc.Options()
    for key, value in extra.items():
        opts[ksp.getOptionsPrefix() + key] = value
    ksp.getPC().setType("asm")
    ksp.setFromOptions()
    ksp.setTolerances(rtol=1e-10, max_it=1000)
    b = A.createVecLeft()
    b.getArray()[:] = rng.random(hi - lo)
    x = b.duplicate()
    try:
        ksp.solve(b, x)
        r = b.duplicate()
        A.mult(x, r)
        r.axpy(-1.0, b)
        res = r.norm() / b.norm()
        report(name, ksp.getConvergedReason() > 0 and res < 1e-8,
               "reason {}, its {}, rel res {:.1e}".format(ksp.getConvergedReason(), ksp.getIterationNumber(), res))
    except PETSc.Error as e:
        report(name, False, "PETSc error {}".format(e))


single_rhs("petsc-gmres", "gmres", {})
single_rhs("hpddm-gmres", "hpddm", {"ksp_hpddm_type": "gmres"})

HPDDM_OPTIONS = {"pc_hpddm_harmonic_overlap": 2, "pc_hpddm_levels_1_eps_nev": 4,  # the installer check's options
                 "pc_hpddm_levels_1_sub_pc_type": "lu", "pc_hpddm_levels_1_sub_pc_factor_mat_solver_type": "mumps",
                 "pc_hpddm_coarse_pc_type": "lu", "pc_hpddm_coarse_pc_factor_mat_solver_type": "mumps"}
for pc in ("asm", "lu", "hpddm"):
    name = "hpddm-bgmres-" + pc
    prefix = "b{}_".format(pc)
    ksp = PETSc.KSP().create(PETSc.COMM_WORLD)
    ksp.setOptionsPrefix(prefix)
    ksp.setOperators(A)
    ksp.setType("hpddm")
    opts = PETSc.Options()
    opts[prefix + "ksp_hpddm_type"] = "bgmres"
    opts[prefix + "ksp_hpddm_variant"] = "flexible"
    opts[prefix + "pc_type"] = pc
    if pc == "lu":
        opts[prefix + "pc_factor_mat_solver_type"] = "mumps"
    if pc == "hpddm":
        for key, value in HPDDM_OPTIONS.items():
            opts[prefix + key] = value
    try:
        ksp.setFromOptions()
        ksp.setTolerances(rtol=1e-10, max_it=1000)
        ksp.setUp()
        B = PETSc.Mat().createDense([[hi - lo, n], [None, k]], comm=PETSc.COMM_WORLD)
        B.setUp()
        B.getDenseArray()[:] = rng.random((hi - lo, k))
        B.assemble()
        X = B.duplicate()
        ksp.matSolve(B, X)
        R = A.matMult(X)
        R.axpy(-1.0, B)
        res = R.norm() / B.norm()
        report(name, ksp.getConvergedReason() > 0 and res < 1e-8,
               "reason {}, block its {}, rel res {:.1e}".format(ksp.getConvergedReason(), ksp.getIterationNumber(),
                                                                 res))
    except PETSc.Error as e:
        report(name, False, "PETSc error {}".format(e))

# --- 4. PCHPDDM by itself, and the block solves again now that libhpddm_petsc is loaded --------------------------
def pchpddm_single(name, ksp_type, extra):
    prefix = name.replace("-", "") + "_"
    ksp = PETSc.KSP().create(PETSc.COMM_WORLD)
    ksp.setOptionsPrefix(prefix)
    ksp.setOperators(A)
    ksp.setType(ksp_type)
    opts = PETSc.Options()
    opts[prefix + "pc_type"] = "hpddm"
    for key, value in list(HPDDM_OPTIONS.items()) + list(extra.items()):
        opts[prefix + key] = value
    try:
        ksp.setFromOptions()
        ksp.setTolerances(rtol=1e-10, max_it=1000)
        b = A.createVecLeft()
        b.getArray()[:] = rng.random(hi - lo)
        x = b.duplicate()
        ksp.solve(b, x)
        r = b.duplicate()
        A.mult(x, r)
        r.axpy(-1.0, b)
        res = r.norm() / b.norm()
        report(name, ksp.getConvergedReason() > 0 and res < 1e-8,
               "reason {}, its {}, rel res {:.1e}".format(ksp.getConvergedReason(), ksp.getIterationNumber(), res))
    except PETSc.Error as e:
        report(name, False, "PETSc error {}".format(e))


pchpddm_single("petsc-gmres-pchpddm", "gmres", {})
pchpddm_single("hpddm-gmres-pchpddm", "hpddm", {"ksp_hpddm_type": "gmres"})
if rank == 0:
    print("SUMMARY: {} of {} tests passed".format(sum(results), len(results)), flush=True)
