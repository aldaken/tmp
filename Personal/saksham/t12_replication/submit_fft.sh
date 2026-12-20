#!/bin/bash
# Submit the FFT part of T12 (slab_fft). Its "partitioned" rows are also our own slab FFT in the
# library comparison (T11). Run from anywhere; build first:
#   source tools/env.sh && make -C Personal/saksham/t12_replication
#
#   DRY=1 Personal/saksham/t12_replication/submit_fft.sh     show the runs and the estimated cost only
#   Personal/saksham/t12_replication/submit_fft.sh           submit one job
#
# Settings (environment variables):
#   SHAPES   Nx,Ny,Nz                    (default: T11's three shapes, and 128^3 and 256^3)
#   P        rank count, even            (default: 16)
#   ITERS / WARMUP                       (default: 60 / 5, as T11)
#   ROT_K    buffer sets                 (default: automatic as in T11 and T12: 1 from 256^3 on)
#   OUT      CSV folder                  (default: Results; writes T12_fft.csv, T12_fft_stages.csv and
#                                         raw/T12_fft.csv)
#
# Cost: dphpc_4gpu bills 4 GPU-hours per hour of job time. Estimate: the six versions of one run take
# 8 s per iteration at 512^3.
set -euo pipefail
cd "$(dirname "$0")/../../.."

BIN=Personal/saksham/t12_replication/slab_fft
SHAPES=${SHAPES:-"128,128,128 256,256,256 512,512,512 2048,256,256 1024,1024,128"}
P=${P:-16}
ITERS=${ITERS:-60}
WARMUP=${WARMUP:-5}
ROT_K=${ROT_K:-0}
OUT=${OUT:-Results}
MAP_BY=halves; export MAP_BY
(( P % 2 == 0 && P >= 2 && P <= 16 )) || { echo "P=${P}: must be even, 2..16" >&2; exit 1; }

runs="" secs=0 n=0
for shape in ${SHAPES}; do
    IFS=, read -r nx ny nz <<< "${shape}"
    runs+="T12 ${P} ${nx}x${ny}x${nz} ${BIN} --Nx ${nx} --Ny ${ny} --Nz ${nz} --iters ${ITERS} --warmup ${WARMUP}"
    runs+=" --rot-k ${ROT_K} --id T12 --placement 1node-halves -v --csv ${OUT}/T12_fft.csv"
    runs+=" --raw ${OUT}/raw/T12_fft.csv --stages ${OUT}/T12_fft_stages.csv"$'\n'
    secs=$(awk -v s="${secs}" -v e="$(( nx * ny * nz ))" -v it="$(( ITERS + WARMUP + 1 ))" -v p="${P}" \
        'BEGIN { print s + 15 + 8 * it * e / 512 ^ 3 * 16 / p }')
    n=$(( n + 1 ))
done
cost=$(awk -v s="${secs}" 'BEGIN { printf "%.0f min of job time = %.1f GPU-hours", s / 60, 4 * s / 3600 }')
limit=$(awk -v s="${secs}" 'BEGIN { m = int(s * 1.5 / 60) + 5; printf "%02d:%02d:00", int(m / 60), m % 60 }')
echo "--- ${n} runs, estimated ${cost}; --time=${limit}"
if [[ -n ${DRY:-} ]]; then printf '%s' "${runs}"; exit 0; fi

[[ -x ${BIN} ]] || { echo "${BIN} is not built: make -C Personal/saksham/t12_replication" >&2; exit 1; }
mkdir -p Results/logs "${OUT}/raw"
list="Results/logs/runs-t12fft-$(date +%Y%m%d-%H%M%S).txt"
printf '%s' "${runs}" > "${list}"
sbatch --job-name=t12-fft --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER:-1080ti}" \
    --time="${limit}" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
