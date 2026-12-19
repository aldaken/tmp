#!/bin/bash
# Submit the T12 replication runs (redistribution part). Run from anywhere; build first:
#   source tools/env.sh && make -C Personal/saksham/t12_replication
#
#   DRY=1 Personal/saksham/t12_replication/submit.sh     show the runs and the estimated cost only
#   Personal/saksham/t12_replication/submit.sh           submit one job
#
# Settings (environment variables):
#   CASES    transposes to measure        (default: slab_zx pencil_xy ypencil_zpencil block_xpencil)
#   METHODS  alltoallv p2p alltoallw      (default: alltoallv = M1)
#   NS       sizes                        (default: 64 128 256 512; 1024 does not fit: 2 copies)
#   PS       rank counts, even            (default: 4 8 16)
#   ONLY     measure only some operations, e.g. partitioned,copy,shared,copy+shared (default: all)
#   ITERS / WARMUP                        (default: 100 / 20, the workplan's protocol)
#   OUT      CSV folder                   (default: Results; writes <OUT>/T12.csv, <OUT>/raw/T12.csv)
#
# Every run goes through jobs/run_list.sbatch: the same mpirun flags, node check (1080 Ti only) and
# the halves placement, which puts ranks 0..P/2-1 on socket 0 and the rest on socket 1. replicate
# checks that itself and refuses to measure otherwise.
#
# Cost: the 16-core account (dphpc_4gpu, 50 h budget) bills 4 GPU-hours per hour of job time. The
# estimate assumes one run costs 9 normal transposes per iteration (all six operations; in job 17890
# the first four took 6.6 for slab_zx and up to 9.6 for block_xpencil) and uses the
# measured slab_zx M1 times at N = 512 (Results/S07.csv, 0.27 s at P = 16 up to 1 s at P = 2),
# scaled with N^3.
set -euo pipefail
cd "$(dirname "$0")/../../.."

BIN=Personal/saksham/t12_replication/replicate
CASES=${CASES:-"slab_zx pencil_xy ypencil_zpencil block_xpencil"}
METHODS=${METHODS:-alltoallv}
NS=${NS:-"64 128 256 512"}
PS=${PS:-"4 8 16"}
ONLY=${ONLY:-}
ITERS=${ITERS:-100}
WARMUP=${WARMUP:-20}
OUT=${OUT:-Results}
MAP_BY=halves; export MAP_BY
PLACEMENT=1node-halves
PREFER=${PREFER:-1080ti}

declare -A T512=( [2]=1.0 [4]=0.6 [8]=0.35 [16]=0.27 )   # seconds per transpose at N = 512

runs="" secs=0
for P in ${PS}; do
    (( P % 2 == 0 && P >= 2 && P <= 16 )) || { echo "skip P=${P}: must be even, 2..16" >&2; continue; }
    for N in ${NS}; do
        (( N <= 512 )) || { echo "skip N=${N}: two full copies do not fit in 96 GB" >&2; continue; }
        for c in ${CASES}; do
            for m in ${METHODS}; do
                runs+="T12 ${P} ${N} ${BIN} --case ${c} --method ${m} -N ${N} --iters ${ITERS} --warmup ${WARMUP}${ONLY:+ --only ${ONLY}}"
                runs+=" --id T12 --placement ${PLACEMENT} --csv ${OUT}/T12.csv --raw ${OUT}/raw/T12.csv"$'\n'
                secs=$(awk -v s="${secs}" -v t="${T512[${P}]:-1.0}" -v n="${N}" -v it="$(( ITERS + WARMUP ))" \
                    'BEGIN { print s + 10 + 9 * it * t * (n / 512) ^ 3 }')
            done
        done
    done
done
n=$(grep -c . <<< "${runs}" || true)
(( n > 0 )) || { echo "nothing to run" >&2; exit 1; }
hours=$(awk -v s="${secs}" 'BEGIN { printf "%.1f h of job time = %.0f GPU-hours", s / 3600, 4 * s / 3600 }')
limit=$(awk -v s="${secs}" 'BEGIN { m = int(s * 1.5 / 60) + 20; printf "%02d:%02d:00", int(m / 60), m % 60 }')

if [[ -n ${DRY:-} ]]; then
    printf '%s' "${runs}" | sed "s| --id T12.*||"
    echo "--- ${n} runs, estimated ${hours} for the job; --time=${limit}"
    exit 0
fi
[[ -x ${BIN} ]] || { echo "${BIN} is not built: make -C Personal/saksham/t12_replication" >&2; exit 1; }
mkdir -p Results/logs "${OUT}/raw"
list="Results/logs/runs-t12-$(date +%Y%m%d-%H%M%S).txt"
printf '%s' "${runs}" > "${list}"
echo "--- ${n} runs, estimated ${hours}, list in ${list}"
sbatch --job-name=t12-replication --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER}" \
    --time="${limit}" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
