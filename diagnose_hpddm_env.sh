#!/bin/bash
# Run diagnose_hpddm_env.py on 1, 2 and 4 ranks. Run inside a compute-node allocation, with the env activated:
#   conda activate dragonfly-hpddm && bash diagnose_hpddm_env.sh 2>&1 | tee diagnose_hpddm_env.out
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 UCX_TLS=${UCX_TLS:-self,sm}
for np in 1 2 4; do
  echo; echo "===== $np ranks"
  "$CONDA_PREFIX/bin/mpirun" -n $np python diagnose_hpddm_env.py 2>&1 | grep -vE "cuda_ctx.c|libuuid.so.1|^WARNING!|^There are|^Option left"
done
