#!/bin/bash
# Grid-size scaling benchmark of the Taylor-Green vortex: c, numpy, numpy-naive.
# C is also run for every thread count in C_THREADS (OpenMP); the Python codes stay serial.
#
# Submit from the repo root (project id from `projinfo`):
#   sbatch -A <project-id> bench/tgv_scaling.sh
#
# Results: results/tgv_scaling_<jobid>/results.txt, one RESULT line per run
# (with threads=<t> rep=<r> appended).
#
#SBATCH -J lbm-tgv-scaling
#SBATCH -t 01:00:00
#SBATCH -n 1
#SBATCH -c 64                 # full Icelake node (2x32 cores): max OpenMP threads for C
#SBATCH -C ICELAKE           # pin node type for comparable timings (check names with sinfo)
#SBATCH -o results/slurm-%j.out

# ---- configuration --------------------------------------------------------
# Check the module name with `module spider Python`. Its GCCcore also provides gcc for the C build.
PY_MODULE=${PY_MODULE:-Python/3.11.3-GCCcore-12.3.0}

REPEATS=${REPEATS:-1}         # runs per (impl, n); plot the median

C_SIZES=${C_SIZES:-"32 64 96 128 256"};      C_STEPS=${C_STEPS:-50}
C_THREADS=${C_THREADS:-"1 2 4 8 16 32 64"}           # thread counts above the allocated cores are skipped
NP_SIZES=${NP_SIZES:-"32 64 96 128 256"};     NP_STEPS=${NP_STEPS:-50}
NP_NAIVE_SIZES=${NP_NAIVE_SIZES:-"32 64 96 128 256"};           NP_NAIVE_STEPS=${NP_NAIVE_STEPS:-10}
# ---------------------------------------------------------------------------

set -u
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

module purge
module load "$PY_MODULE"
source venv/bin/activate

OUT="results/tgv_scaling_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
RES="$OUT/results.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# One thread per physical core, packed together, so timings don't depend on where the OS puts threads
export OMP_PROC_BIND=close OMP_PLACES=cores
MAX_THREADS=${SLURM_CPUS_PER_TASK:-$(nproc)}

{
    echo "# job=${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Iseconds)"
    echo "# cpu=$(lscpu | sed -n 's/^Model name: *//p')"
    echo "# git=$(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"
    echo "# gcc=$(gcc -dumpfullversion) python=$(python -c 'import sys; print(sys.version.split()[0])') numpy=$(python -c 'import numpy; print(numpy.__version__)')"
} > "$RES"
cat "$RES"

# Build C on the compute node so -march=native matches it.
make -C c clean >/dev/null && make -C c tgv || { echo "C build failed"; exit 1; }

# run <impl> <n> <rep> <threads> <cmd...>: runs cmd with OMP_NUM_THREADS=<threads> and
# appends its RESULT line (+ threads, rep) to $RES
run() {
    local impl=$1 n=$2 rep=$3 t=$4; shift 4
    local log="$OUT/${impl}_n${n}_t${t}_r${rep}.log"
    echo ">>> $impl n=$n threads=$t rep=$rep"
    if OMP_NUM_THREADS=$t "$@" > "$log" 2>&1; then
        grep '^RESULT' "$log" | sed "s/\$/ threads=$t rep=$rep/" | tee -a "$RES"
    else
        echo "!!! $impl n=$n threads=$t rep=$rep failed (exit $?), see $log" | tee -a "$RES"
    fi
}

for rep in $(seq 1 "$REPEATS"); do
    for t in $C_THREADS; do
        if [ "$t" -gt "$MAX_THREADS" ]; then
            echo "skip threads=$t: only $MAX_THREADS cores allocated (raise #SBATCH -c)"; continue
        fi
        for n in $C_SIZES; do run c "$n" "$rep" "$t" ./c/build/tgv "$n" "$C_STEPS"; done
    done
    for n in $NP_SIZES;    do run numpy       "$n" "$rep" 1 python numpy/samples/taylor_green_vortex.py --n "$n" --steps "$NP_STEPS"; done
    for n in $NP_NAIVE_SIZES; do run numpy-naive "$n" "$rep" 1 python numpy-naive/samples/taylor_green_vortex.py --n "$n" --steps "$NP_NAIVE_STEPS"; done
done

echo "done: $RES"
