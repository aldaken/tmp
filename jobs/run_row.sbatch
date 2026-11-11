#!/bin/bash
# One Slurm job = one plan row (e.g. S07) at one rank count P, swept over all N.
# Do not call directly: use jobs/submit.sh, which sets --nodes/--ntasks and the
# variables below.
#
#   ROW        plan row id            (S07, B03, ...)
#   CASE       benchmark case         (slab_zx, block_xpencil, ...)
#   METHOD     alltoallv | p2p | ...
#   PLACEMENT  1node | nodes
#   NS         sizes to sweep         ("64 128 256 512 1024")
#   BIN        benchmark binary       (default: leo/redist)
#   EXTRA      extra binary args      (e.g. "--grid 4,4,4")
#
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

BIN=${BIN:-leo/redist}
NS=${NS:-"64 128 256 512 1024"}
EXTRA=${EXTRA:-}
P=${SLURM_NTASKS}
OUT=results/${ROW}.csv
RAW=results/raw/${ROW}.csv
mkdir -p results/raw

echo "row=${ROW} case=${CASE} method=${METHOD} placement=${PLACEMENT} P=${P} nodes=${SLURM_JOB_NUM_NODES} host=$(hostname)"

for N in ${NS}; do
    # Skip sizes the layout can't split evenly; the binary also checks this.
    if (( N % P != 0 )) && [[ ${CASE} == slab_* ]]; then
        echo "skip N=${N}: P=${P} does not divide N"; continue
    fi
    # Pin ranks to cores and fill one node before the next (block distribution).
    srun --cpu-bind=cores --distribution=block:block \
        "${BIN}" --case "${CASE}" --method "${METHOD}" -N "${N}" \
        --id "${ROW}" --placement "${PLACEMENT}" \
        --csv "${OUT}" --raw "${RAW}" ${EXTRA} \
        || echo "FAILED: N=${N} (exit $?), see log"
done
