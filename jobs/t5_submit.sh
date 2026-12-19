#!/bin/bash
# Submit the single-rank baseline T5: the whole 3D FFT with oneMKL on one rank (fft/mkl_fft), with
# 16 threads and with 1 thread. Run from the repository root after `make -C fft`. One call = one job
# on the 16-core account, through jobs/run_list.sbatch (same node check and CSV as everything else).
#
#   DRY=1 jobs/t5_submit.sh                 show the runs and the estimated cost, submit nothing
#   jobs/t5_submit.sh                       one full job: every size, 16 threads and 1 thread
#   ONE_THREAD_MAX=256 jobs/t5_submit.sh    1-thread runs only up to N=256 (the cheap repeat jobs)
#   SIZES="512 2048x256x256" jobs/t5_submit.sh      other sizes: N for N^3, or NXxNYxNZ
#   THREADS="16" jobs/t5_submit.sh          other thread counts
#   OUT=Results/test jobs/t5_submit.sh      CSV folder (default Results): <OUT>/T5.csv, <OUT>/raw/T5.csv
#
# Protocol: common.h's 20 warm-up + 100 timed runs up to N=256. From N=512 on (the three T9 shapes
# count as 512^3) the data does not fit in any cache and one FFT takes seconds, so fewer runs:
# WARMUP_BIG=3, ITERS_BIG=20, and for N=1024 WARMUP_HUGE=1, ITERS_HUGE=10 (the report says so).
# The plan's 3 jobs: one full job, then two with ONE_THREAD_MAX=256 (large 1-thread FFTs are
# compute-bound and stable; one job is enough for them). Always 5 groups (--group-size = runs / 5),
# so every row has a standard deviation of the group medians.
#
# Budget: every job holds 4 GPUs, so 1 hour of job time costs 4 GPU-hours. The estimate ASSUMES
# 1 thread = 2 GFLOP/s and 16 threads = 8 times faster (5 N log2 N flops per FFT), with nothing measured
# yet: check the first job's log and correct T1_GFLOPS and SPEEDUP16 below.

set -euo pipefail
cd "$(dirname "$0")/.."

SIZES=${SIZES:-"16 32 64 128 256 512 1024 2048x256x256 1024x1024x128"}
THREADS=${THREADS:-"16 1"}
ONE_THREAD_MAX=${ONE_THREAD_MAX:-1024}
ITERS=${ITERS:-100}
WARMUP=${WARMUP:-20}
ITERS_BIG=${ITERS_BIG:-20}
WARMUP_BIG=${WARMUP_BIG:-3}
ITERS_HUGE=${ITERS_HUGE:-10}
WARMUP_HUGE=${WARMUP_HUGE:-1}
OUT=${OUT:-Results}
PREFER=${PREFER:-1080ti}   # node type: see jobs/submit.sh
T1_GFLOPS=${T1_GFLOPS:-2}
SPEEDUP16=${SPEEDUP16:-8}

runs="" secs=0
for T in ${THREADS}; do          # 16 threads first: cheap, so a job that runs out of time has them
    for s in ${SIZES}; do
        if [[ ${s} == *x* ]]; then IFS=x read -r nx ny nz <<< "${s}"; else nx=${s} ny=${s} nz=${s}; fi
        n=$(( nx * ny * nz ))
        N=$(awk -v n="${n}" 'BEGIN { printf "%d", exp(log(n) / 3) + 0.5 }')
        (( T == 1 && N > ONE_THREAD_MAX )) && continue
        if (( N >= 1024 )); then it=${ITERS_HUGE} wu=${WARMUP_HUGE}
        elif (( N >= 512 )); then it=${ITERS_BIG} wu=${WARMUP_BIG}; else it=${ITERS} wu=${WARMUP}; fi
        runs+="T5 1 ${s} fft/mkl_fft --Nx ${nx} --Ny ${ny} --Nz ${nz} --threads ${T} --iters ${it} --warmup ${wu} --group-size $(( it / 5 ))"
        runs+=" --id T5 --placement 1node-${T}cores --csv ${OUT}/T5.csv --raw ${OUT}/raw/T5.csv"$'\n'
        # per run: (warm-up + timed + check) x 2 directions, plus filling the input (~30 ns per element and
        # set; sets = common.h's ceil(200 MiB / tensor))
        secs=$(awk -v n="${n}" -v T="${T}" -v r="$(( it + wu + 1 ))" -v g="${T1_GFLOPS}" -v sp="${SPEEDUP16}" -v s="${secs}" \
            'BEGIN { t = 5 * n * log(n) / log(2) / (g * 1e9); if (T > 1) t /= sp * T / 16;
                     print s + 5 + 2 * r * t + 3e-8 * n * int((200 * 2^20 + 16 * n - 1) / (16 * n)) }')
    done
done

n=$(grep -c . <<< "${runs}")
hours=$(awk -v s="${secs}" 'BEGIN { printf "%.1f h (%.1f GPU-hours)", s / 3600, 4 * s / 3600 }')
limit=$(awk -v s="${secs}" 'BEGIN { m = int(s * 1.5 / 60) + 15; printf "%02d:%02d:00", int(m / 60), m % 60 }')
if [[ -n ${DRY:-} ]]; then
    echo "--- T5: ${n} runs, estimated ${hours} (assumed speeds, see the header), would submit with --time=${limit}"
    printf '%s' "${runs}" | sed 's| --id T5.*||'
    exit 0
fi
[[ -x fft/mkl_fft ]] || { echo "fft/mkl_fft is not built: run make -C fft first" >&2; exit 1; }
mkdir -p Results/logs "${OUT}/raw"
list="Results/logs/runs-t5-$(date +%Y%m%d-%H%M%S).txt"
printf '%s' "${runs}" > "${list}"
echo "--- T5: ${n} runs, estimated ${hours}, list in ${list}"
sbatch --job-name=t5-mkl --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER}" \
    --time="${limit}" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
