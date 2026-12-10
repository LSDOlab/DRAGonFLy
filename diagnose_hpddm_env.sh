#!/bin/bash
# Run diagnose_hpddm_env.py on 2 ranks under several MPI settings, to find the one under which the HPDDM env works
# in parallel. Run inside a compute-node allocation (srun/salloc or an sbatch job), with the env activated:
#   conda activate dragonfly-hpddm && bash diagnose_hpddm_env.sh 2>&1 | tee diagnose_hpddm_env.out
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
MPIRUN="$CONDA_PREFIX/bin/mpirun"
run() {
  echo; echo "===== $1"
  env $2 "$MPIRUN" -n 2 python diagnose_hpddm_env.py 2>&1 | grep -vE "cuda_ctx.c|libuuid.so.1|^WARNING!|^There are|^Option left"
}
run "default"                                ""
run "no CUDA transports in UCX"              "UCX_TLS=^cuda"
run "MPICH GPU support off"                  "MPIR_CVAR_ENABLE_GPU=0"
run "GPU off + no CUDA in UCX"               "MPIR_CVAR_ENABLE_GPU=0 UCX_TLS=^cuda"
run "UCX shared memory + self only"          "UCX_TLS=self,sm"
run "UCX memtype cache off"                  "UCX_MEMTYPE_CACHE=n"
run "libfabric netmod (tcp)"                 "MPIR_CVAR_CH4_NETMOD=ofi FI_PROVIDER=tcp"
run "libfabric netmod (shm)"                 "MPIR_CVAR_CH4_NETMOD=ofi FI_PROVIDER=shm"
