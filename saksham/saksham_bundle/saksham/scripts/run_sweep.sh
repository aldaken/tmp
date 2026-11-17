#!/bin/bash
#SBATCH --job-name=saksham-sweep
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --gpus=4
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/sweep_%j.out
#SBATCH --error=results/logs/sweep_%j.err

# Sweep of Saksham's rows with bin/redist_yz (CPU), bin/redist_yz_gpu (GPU) and, if 2DECOMP&FFT
# is installed, bin/redist_yz_lib (library). Submit from the saksham/ directory:
#   mkdir -p results/logs && sbatch scripts/run_sweep.sh
# Only some sizes:          NS="64 128" sbatch scripts/run_sweep.sh
# Grid-shape rows P19/P20:  BEST_METHOD=alltoallv sbatch scripts/run_sweep.sh
#                           (the best of M1-M3, decided from the team's core runs)
#
#   row   backend  case                              method     grid
#   P15   cpu      ypencil_zpencil (y- -> z-pencils) alltoallw  M3  sqrt(P) x sqrt(P)
#   P17   cpu      ypencil_zpencil                   library    M4  sqrt(P) x sqrt(P)  (needs bin/redist_yz_lib)
#   P19   cpu      ypencil_zpencil                   BEST       2 x P/2   (P/2 partners)  only if BEST_METHOD is set
#   P20   cpu      ypencil_zpencil                   BEST       P/2 x 2   (2 partners)    only if BEST_METHOD is set
#   B11   cpu      block_zslab (3D blocks -> z-slabs) alltoallw M3  near-cubic 3D grid
#   P15g  gpu      ypencil_zpencil                   alltoallw  M3  (GPU versions, extra to the sheet)
#   B11g  gpu      block_zslab                       alltoallw  M3
# P16/P18/B12 are the "several nodes" versions: the course QoS allows 1 node per job, so they
# cannot run on this cluster. P19/P20 are listed for several nodes too; here they run on 1 node.
#
# Results: results/<row>.csv (median + 95% CI per run), results/raw/<row>.csv (every iteration).
# Running the sweep again appends.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from saksham/: sbatch scripts/run_sweep.sh" >&2; exit 1; }

NS=${NS:-"64 128 256 512"}
P_PENCIL=${P_PENCIL:-"1 4 16"}   # square grids 1x1, 2x2, 4x4 (8x8 needs 64 cores: --ntasks=64)
P_BLOCK=${P_BLOCK:-"1 2 4 8 16"}
P_SHAPE=${P_SHAPE:-"8 16"}       # grid-shape rows: 2x4/4x2 and 2x8/8x2
P_GPU_PENCIL=${P_GPU_PENCIL:-"1 4"}
P_GPU_BLOCK=${P_GPU_BLOCK:-"1 2 4"}   # redist_yz_gpu: one rank per GPU, at most 4 GPUs
BEST_METHOD=${BEST_METHOD:-}
ITERS=${ITERS:-50}
WARMUP=${WARMUP:-10}

# Same flags and reasons as leo's and vatsal's jobs:
# --oversubscribe: Open MPI miscounts Slurm slots and refuses to start without it.
# btl_vader_single_copy_mechanism none: CMA is not permitted here; it would log errors and distort timings.
MPIRUN_FLAGS="--oversubscribe --mca btl_vader_single_copy_mechanism none"

# Build on the compute node: -march=native must match the CPU we run on.
make -B
HAVE_LIB=0
if make -B lib > /dev/null 2>&1; then HAVE_LIB=1; else echo "2DECOMP&FFT not found: skipping P17"; fi

mkdir -p results/raw results/logs
echo "host=$(hostname) cores=$(nproc) job=${SLURM_JOB_ID:-} date=$(date -Is)"
echo "cpu=$(lscpu | sed -n 's/^Model name: *//p')"
nvidia-smi -L || true

isqrt() { awk -v p="$1" 'BEGIN { print int(sqrt(p) + 0.5) }'; }

# run row binary case method grid-kind P-list
#   grid-kind: square (sqrt(P) x sqrt(P)), skinny (2 x P/2), flat (P/2 x 2), block (default 3D grid)
run() {
    local row=$1 bin=$2 case=$3 method=$4 kind=$5 plist=$6
    for P in ${plist}; do
        local grid=()
        case "${kind}" in
            square) local s; s=$(isqrt "${P}")
                    if [ $((s * s)) -ne "${P}" ]; then echo "skip ${row} P=${P}: not a square"; continue; fi
                    grid=(--pgrid "${s},${s}") ;;
            skinny) grid=(--pgrid "2,$((P / 2))") ;;
            flat)   grid=(--pgrid "$((P / 2)),2") ;;
            block)  grid=() ;;
        esac
        for N in ${NS}; do
            echo "=== ${row} ${method} P=${P} N=${N} ${grid[*]}"
            mpirun ${MPIRUN_FLAGS} -np "${P}" "${bin}" --case "${case}" --method "${method}" -N "${N}" \
                ${grid[@]+"${grid[@]}"} --warmup "${WARMUP}" --iters "${ITERS}" --id "${row}" --placement 1node \
                --csv "results/${row}.csv" --raw "results/raw/${row}.csv" < /dev/null > /dev/null \
                || echo "FAILED: ${row} P=${P} N=${N} (exit $?)"
        done
    done
}

run P15  bin/redist_yz     ypencil_zpencil alltoallw square "${P_PENCIL}"
[ "${HAVE_LIB}" = 1 ] && run P17 bin/redist_yz_lib ypencil_zpencil library square "${P_PENCIL}"
if [ -n "${BEST_METHOD}" ]; then
    run P19 bin/redist_yz  ypencil_zpencil "${BEST_METHOD}" skinny "${P_SHAPE}"
    run P20 bin/redist_yz  ypencil_zpencil "${BEST_METHOD}" flat   "${P_SHAPE}"
else
    echo "BEST_METHOD not set: skipping P19/P20"
fi
run B11  bin/redist_yz     block_zslab     alltoallw block  "${P_BLOCK}"
run P15g bin/redist_yz_gpu ypencil_zpencil alltoallw square "${P_GPU_PENCIL}"
run B11g bin/redist_yz_gpu block_zslab     alltoallw block  "${P_GPU_BLOCK}"

if [ -f scripts/plot.py ]; then
    echo "=== plots"
    python3 scripts/plot.py
fi
echo "=== done"
