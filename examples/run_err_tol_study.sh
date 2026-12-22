#!/bin/bash
# The reduced vs the full IDW warp on the STW L3 mesh at err_tol 1e-4 and 5e-4 (and the 1e-5 baseline, full only):
# wall time and memory. One run at a time, 3 ranks, under memory_guard.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate dragonfly
export PYTHONPATH=/home/sebastiaan/Repositories/DRAGonFLy-hyperreduction_test OMP_NUM_THREADS=1
cd /home/sebastiaan/Repositories/DRAGonFLy-hyperreduction_test/examples
mkdir -p err_tol_study
COMMON="--mesh $HOME/Downloads/wing_vol_L3.cgns --seed-one-sided --seed-random 0 --n-test 3 --n-gradient 2"
for spec in "1e-4 full" "1e-4 rom" "5e-4 full" "5e-4 rom" "1e-5 full"; do
    set -- $spec; tol=$1; mode=$2; name=err_tol_study/${mode}_tol${tol}
    if [ -f $name.json ]; then echo "$name done"; continue; fi
    extra=""; [ $mode = full ] && extra="--full-only --warp-cache none"
    echo "=== $name $(date)"
    python ../../DRAGonFLy/examples/memory_guard.py --max-gib 10 --min-available-gib 1.0 --max-swap-growth-gib 2.0 \
        --log $name.mem.csv --print-every 120 -- \
        mpirun -n 3 python -u wing_warp_rom_check.py $COMMON --err-tol $tol $extra --out $name.json > $name.log 2>&1
    echo "=== $name exit $? $(date)"
done
