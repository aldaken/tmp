#!/bin/bash
#SBATCH --job-name=vatsal-sweep
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --gpus=4
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/sweep_%j.out
#SBATCH --error=results/logs/sweep_%j.err

# Sweep of our rows with bin/redist (CPU) and bin/redist_gpu (GPU), then plots.
# Submit from the Personal/vatsal/ directory:   sbatch scripts/run_sweep.sh
# Only some sizes:                     NS="64 128" sbatch scripts/run_sweep.sh
#
#   row  backend  method     (case slab_zy = z-slabs -> y-slabs)
#   S01  cpu      alltoallv  M1
#   S03  cpu      p2p        M2
#   G01  gpu      alltoallv  M1
#   G03  gpu      p2p        M2
#   row  backend  method     (case pencil_xy = x-pencils -> y-pencils, sqrt(P) x sqrt(P) grid)
#   P01  cpu      alltoallv  M1 (Alltoallv inside the grid row)
#   P03  cpu      p2p        M2
# S02/S04/G02/G04/P02/P04 are the "several nodes" versions: the course QoS allows 1 node per job,
# so they cannot run on this cluster.
#
# Results: results/<row>.csv (median + 95% CI per run), results/raw/<row>.csv (every iteration).
# Running the sweep again appends; scripts/plot.py takes the median over jobs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from Personal/vatsal/: sbatch scripts/run_sweep.sh" >&2; exit 1; }

NS=${NS:-"64 128 256 512"}
P_CPU=${P_CPU:-"1 2 4 8 16"}
P_GPU=${P_GPU:-"1 2 4"}          # redist_gpu: one rank per GPU, at most 4 GPUs
P_PENCIL=${P_PENCIL:-"1 4 16"}   # square grids 1x1, 2x2, 4x4 (8x8 needs 64 cores: --ntasks=64)
ITERS=${ITERS:-50}
WARMUP=${WARMUP:-10}

# Same flags and reasons as leo's jobs/run_list.sbatch:
# --oversubscribe: Open MPI miscounts Slurm slots and refuses to start without it.
# btl_vader_single_copy_mechanism none: CMA is not permitted here; it would log errors and distort timings.
MPIRUN_FLAGS="--oversubscribe --mca btl_vader_single_copy_mechanism none"

# Build on the compute node: -march=native must match the CPU we run on.
make -B

mkdir -p results/raw
echo "host=$(hostname) cores=$(nproc) job=${SLURM_JOB_ID:-} date=$(date -Is)"
echo "cpu=$(lscpu | sed -n 's/^Model name: *//p')"
nvidia-smi -L

run() {   # row binary case method P-list
    local row=$1 bin=$2 case=$3 method=$4 plist=$5
    for P in ${plist}; do
        for N in ${NS}; do
            echo "=== ${row} ${method} P=${P} N=${N}"
            mpirun ${MPIRUN_FLAGS} -np "${P}" "${bin}" --case "${case}" --method "${method}" -N "${N}" \
                --warmup "${WARMUP}" --iters "${ITERS}" --id "${row}" --placement 1node \
                --csv "results/${row}.csv" --raw "results/raw/${row}.csv" < /dev/null > /dev/null \
                || echo "FAILED: ${row} P=${P} N=${N} (exit $?)"
        done
    done
}

run S01 bin/redist     slab_zy   alltoallv "${P_CPU}"
run S03 bin/redist     slab_zy   p2p       "${P_CPU}"
run G01 bin/redist_gpu slab_zy   alltoallv "${P_GPU}"
run G03 bin/redist_gpu slab_zy   p2p       "${P_GPU}"
run P01 bin/redist     pencil_xy alltoallv "${P_PENCIL}"
run P03 bin/redist     pencil_xy p2p       "${P_PENCIL}"

echo "=== plots"
python3 scripts/plot.py
