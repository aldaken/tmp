#!/bin/bash
# Submit the T10 sweep (fft3d with the data on rank 0) through jobs/run_list.sbatch: same mpirun flags,
# halves placement and 1080 Ti node check as every other experiment. Build first:
#   source tools/env.sh && make -C Personal/vatsal/t9_fft
#
#   DRY=1 Personal/vatsal/t9_fft/t10_submit.sh     show the runs and the estimated cost only
#   Personal/vatsal/t9_fft/t10_submit.sh           submit JOBS jobs (default 1; the workplan wants 3)
#
# T10: rank 0 holds the whole tensor; distribute -> distributed FFT (T9) -> collect on rank 0, compared
# with the FFT on rank 0 alone (T5: fft/mkl_fft, 1 and 16 threads, Results/T5.csv). For every N and P,
# slab and pencil (default grid), forward and backward:
#   --io root        distribute directly into the FFT's first layout, collect directly from its last
#   --io root-slab   distribute into z-slabs (contiguous on rank 0), then transpose; and the reverse
#   --io native      the FFT alone, data already distributed (what distributing adds on top of it)
# The FFT's transposes use METHOD; the distribution and collection use each of IO_METHODS: M1 and T8's
# shared-memory window (shm: every rank copies its own box out of rank 0's tensor, or into it; with
# root-slab only the steps to and from rank 0 use it, the slab transposes use METHOD). If a P = 1 reference (for the error against P = 1) is missing in REF, the job
# writes it first (untimed).
#
# Settings (environment variables):
#   NS           cube sizes          (default 16 32 64 128 256 512)
#   PS           rank counts         (default 2 4 8 16)
#   DECOMPS      (default slab pencil)
#   IOS          (default native root root-slab)
#   METHOD       FFT transposes      (default alltoallv)
#   IO_METHODS   distribute/collect  (default alltoallv shm)
#   Runs: N <= 256: ITERS/WARMUP (default 100 / 20, groups of 20); N >= 512: ITERS_BIG/WARMUP_BIG
#         (default 20 / 3, groups of 4): T5's protocol
#   JOBS, REF, OUT: as in submit.sh (CSVs: T10.csv, T10_stages.csv, raw/T10.csv)
#
# Cost: dphpc_4gpu bills 4 GPU-hours per hour of job time. The estimate assumes, at 512^3, 1.8 s for
# forward + backward of the FFT at P = 16 (scaled with 1/P), 2.0 s more for root and 2.6 s more for
# root-slab (not scaled: rank 0 sends and receives everything; the same for shm, not measured yet), all
# scaled with N^3; 15 s per run for setup and checks.
set -euo pipefail
cd "$(dirname "$0")/../../.."

BIN=Personal/vatsal/t9_fft/fft3d
NS=${NS:-"16 32 64 128 256 512"}
PS=${PS:-"2 4 8 16"}
DECOMPS=${DECOMPS:-"slab pencil"}
IOS=${IOS:-"native root root-slab"}
METHOD=${METHOD:-alltoallv}
IO_METHODS=${IO_METHODS:-"alltoallv shm"}
ITERS=${ITERS:-100}
WARMUP=${WARMUP:-20}
ITERS_BIG=${ITERS_BIG:-20}
WARMUP_BIG=${WARMUP_BIG:-3}
JOBS=${JOBS:-1}
# shellcheck source=tools/site.sh
source tools/site.sh
REF=${REF:-${DPHPC_BASE}/t9_ref}
OUT=${OUT:-Results}
MAP_BY=halves; export MAP_BY

runs="" secs=0 n=0
for N in ${NS}; do
    if (( N >= 512 )); then it=${ITERS_BIG} wu=${WARMUP_BIG} gs=4; else it=${ITERS} wu=${WARMUP} gs=20; fi
    for d in ${DECOMPS}; do
        if [[ ! -f ${REF}/ref_${d}_${N}x${N}x${N}_bwd.bin ]]; then
            runs+="T10ref 1 ${N} ${BIN} --decomp ${d} --method alltoallw -N ${N} --rot-k 1 --ref ${REF}"
            runs+=" --write-ref --ref-only -v"$'\n'
            secs=$(awk -v s="${secs}" -v e="$(( N * N * N ))" 'BEGIN { print s + 10 + 90 * e / 512 ^ 3 }')
            n=$(( n + 1 ))
        fi
    done
    for P in ${PS}; do
        for d in ${DECOMPS}; do
            for io in ${IOS}; do
                ioms=${IO_METHODS}
                [[ ${io} == native ]] && ioms=${METHOD}
                for iom in ${ioms}; do
                    runs+="T10 ${P} ${N} ${BIN} -N ${N} --decomp ${d} --method ${METHOD} --io ${io} --io-method ${iom}"
                    runs+=" --iters ${it} --warmup ${wu} --group-size ${gs} --rot-k 0 --id T10"
                    runs+=" --placement 1node-halves -v --csv ${OUT}/T10.csv --raw ${OUT}/raw/T10.csv"
                    runs+=" --stages ${OUT}/T10_stages.csv --ref ${REF}"$'\n'
                    extra=0
                    [[ ${io} == root ]] && extra=2.0
                    [[ ${io} == root-slab ]] && extra=2.6
                    secs=$(awk -v s="${secs}" -v x="${extra}" -v e="$(( N * N * N ))" -v k="$(( it + wu + 1 ))" \
                        -v p="${P}" 'BEGIN { print s + 15 + k * (1.8 * 16 / p + x) * e / 512 ^ 3 }')
                    n=$(( n + 1 ))
                done
            done
        done
    done
done
cost=$(awk -v s="${secs}" -v j="${JOBS}" 'BEGIN { printf "%.0f min of job time = %.1f GPU-hours per job, %.1f GPU-hours for %d job(s)", s / 60, 4 * s / 3600, j * 4 * s / 3600, j }')
limit=$(awk -v s="${secs}" 'BEGIN { m = int(s * 1.5 / 60) + 10; printf "%02d:%02d:00", int(m / 60), m % 60 }')
echo "--- ${n} runs, estimated ${cost}; --time=${limit}"
if [[ -n ${DRY:-} ]]; then printf '%s' "${runs}"; exit 0; fi

[[ -x ${BIN} ]] || { echo "${BIN} is not built: make -C Personal/vatsal/t9_fft" >&2; exit 1; }
mkdir -p Results/logs "${OUT}/raw" "${REF}"
for (( j = 1; j <= JOBS; j++ )); do
    list="Results/logs/runs-t10-$(date +%Y%m%d-%H%M%S)-${j}.txt"
    printf '%s' "${runs}" > "${list}"
    sbatch --job-name=t10-e2e --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER:-1080ti}" \
        --time="${limit}" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
    runs=$(grep -v '^T10ref ' <<< "${runs}")$'\n'   # the first job writes the references
    n=$(grep -c . <<< "${runs}")
done
