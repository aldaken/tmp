#!/bin/bash
# Submit the microbenchmarks of T6 (alpha, beta, gamma for the model, T14) as ONE short job on the
# 16-core account, through jobs/run_list.sbatch. Run from the repository root after
# `make -C microbenchmarks`.
#
#   DRY=1 jobs/t6_submit.sh      show the runs, submit nothing
#   jobs/t6_submit.sh            submit
#   OUT=Results/test jobs/t6_submit.sh   CSV folder (default Results): <OUT>/T6.csv, <OUT>/raw/T6.csv
#
# Runs (protocol of common.h: 20 warm-up + 5 x 20 timed runs):
#   ping-pong, P=2, 8 B - 64 MiB: same socket (placement compact: cores 0 and 1) and across the sockets
#     (halves: one rank per socket), each with a cold cache (every message from a new slot of a 256 MiB
#     pool) and hot (one buffer, as the old ping-pong did): alpha, beta, and how much the cache hides.
#   copy_bw, P = 1, 2, 4, 8, 16 (halves), N = 64 - 512, cold and hot: gamma per rank, alone and with all
#     ranks copying at the same time (shared memory bandwidth).
#
# Budget: about 10 minutes of job time (estimate, nothing measured yet) = about 0.7 GPU-hours; the time
# limit of 30 minutes caps it at 2 GPU-hours.

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-Results}
PREFER=${PREFER:-1080ti}   # node type: see jobs/submit.sh
common="--id T6 --csv ${OUT}/T6.csv --raw ${OUT}/raw/T6.csv"

runs=""
for place in compact halves; do
    label=$([[ ${place} == compact ]] && echo 1node-same-socket || echo 1node-cross-socket)
    for mode in "" "--hot"; do
        runs+="T6@${place} 2 pingpong microbenchmarks/pingpong ${mode} --placement ${label} ${common}"$'\n'
    done
done
for P in 1 2 4 8 16; do
    for N in 64 128 256 512; do
        for mode in "" "--hot"; do
            runs+="T6 ${P} ${N} microbenchmarks/copy_bw -N ${N} ${mode} --placement 1node-halves ${common}"$'\n'
        done
    done
done

n=$(grep -c . <<< "${runs}")
if [[ -n ${DRY:-} ]]; then
    echo "--- T6: ${n} runs, estimated 10 min (0.7 GPU-hours), would submit with --time=00:30:00"
    printf '%s' "${runs}" | sed "s| ${common}||"
    exit 0
fi
for b in pingpong copy_bw; do
    [[ -x microbenchmarks/${b} ]] || { echo "microbenchmarks/${b} is not built: run make -C microbenchmarks first" >&2; exit 1; }
done
mkdir -p Results/logs "${OUT}/raw"
list="Results/logs/runs-t6-$(date +%Y%m%d-%H%M%S).txt"
printf '%s' "${runs}" > "${list}"
echo "--- T6: ${n} runs, list in ${list}"
sbatch --job-name=t6-micro --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER}" \
    --time=00:30:00 --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
