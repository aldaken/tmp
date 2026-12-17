#!/bin/bash
# Submit the library FFT runs of T11 (fft/heffte_fft, fft/decomp_fft, fft/cdft_fft). Run from the
# repository root after `make -C fft`. One job per shape (the workplan's 3 jobs), on the 16-core
# account; the runs go through jobs/run_list.sbatch, so they get the same mpirun flags, rank
# placement and node check as the redistribution runs.
#
#   DRY=1 jobs/fft_submit.sh        show the runs and the estimated time, submit nothing
#   jobs/fft_submit.sh              submit all three shapes
#   SHAPES=512x512x512 jobs/fft_submit.sh       only some shapes
#   PS="8 16" jobs/fft_submit.sh                only some rank counts (default 4 8 16)
#   ITERS=60 WARMUP=5 jobs/fft_submit.sh        fewer runs per configuration (default: common.h's 100 and 20)
#   FULL=1 jobs/fft_submit.sh                   heFFTe: every combination of its options (see below)
#   OUT=results/test jobs/fft_submit.sh         CSV folder (default results): <OUT>/T11.csv, <OUT>/raw/T11.csv
#   MAP_BY=compact jobs/fft_submit.sh           rank placement, as in jobs/submit.sh (default halves)
#
# Configurations for each shape and P:
#   heFFTe, slab (z-slabs -> y-slabs) and pencil on the squarest grid: its default options
#     (alltoallv, pencils, reorder), then one option changed at a time: algorithm alltoall, p2p,
#     p2p_plined; use_pencils off; use_reorder off. FULL=1: all 4 x 2 x 2 combinations instead.
#   heFFTe, pencil on the other grids (pr >= 2): default options.
#   2DECOMP&FFT: slab (1 x P) and pencil on every grid pr x pc with 2 <= pr <= pc.
#   oneMKL Cluster FFT: slab, with transposed output (y-slabs) and without (z-slabs).
#
# Budget: the 16-core account has about 50 h for the whole team. DRY=1 prints an estimate for each job,
# scaled from job 17180 (256^3 on 16 ranks), assuming the time grows with N log N and falls with 1/P.
# It is rough; check the first job's log against it.

set -euo pipefail
cd "$(dirname "$0")/.."

SHAPES=${SHAPES:-"512x512x512 2048x256x256 1024x1024x128"}
PS=${PS:-"4 8 16"}
ITERS=${ITERS:-100}
WARMUP=${WARMUP:-20}
FULL=${FULL:-0}
OUT=${OUT:-results}
MAP_BY=${MAP_BY:-halves}; export MAP_BY
PLACEMENT=${PLACEMENT:-1node-${MAP_BY}}
PREFER=${PREFER:-1080ti}   # node type: see jobs/submit.sh

# Grids pr x pc with 2 <= pr <= pc; the last one is the squarest.
grids() { local P=$1 pr; for (( pr = 2; pr * pr <= P; pr++ )); do (( P % pr == 0 )) && echo "${pr} $(( P / pr ))"; done; }

# Estimated seconds for one FFT (one direction) of 512^3 elements on 16 ranks, from job 17180 (x9 for 8x the
# elements, N log N).
declare -A T16=( [heffte_fft]=1.35 [decomp_fft]=0.9 [cdft_fft]=0.85 )

common="--iters ${ITERS} --warmup ${WARMUP} --id T11 --placement ${PLACEMENT} --csv ${OUT}/T11.csv --raw ${OUT}/raw/T11.csv"

heffte_opts() {   # option sets for heFFTe
    if [[ ${FULL} == 1 ]]; then
        for a in alltoall alltoallv p2p p2p_plined; do for p in 1 0; do for r in 1 0; do
            echo "--algo ${a} --pencils ${p} --reorder ${r}"; done; done; done
    else
        echo "--algo alltoallv --pencils 1 --reorder 1"
        for a in alltoall p2p p2p_plined; do echo "--algo ${a} --pencils 1 --reorder 1"; done
        echo "--algo alltoallv --pencils 0 --reorder 1"
        echo "--algo alltoallv --pencils 1 --reorder 0"
    fi
}

for shape in ${SHAPES}; do
    IFS=x read -r nx ny nz <<< "${shape}"
    size="--Nx ${nx} --Ny ${ny} --Nz ${nz}"
    runs="" secs=0
    add() {   # P binary args...: one run in the list, and its estimated time
        local P=$1 bin=$2; shift 2
        runs+="T11 ${P} ${shape} fft/${bin} ${size} $* ${common}"$'\n'
        secs=$(awk -v t="${T16[${bin}]}" -v P="${P}" -v n="$(( nx * ny * nz ))" -v it="$(( ITERS + WARMUP ))" -v s="${secs}" \
            'BEGIN { print s + 10 + 2 * it * t * (16 / P) * (n / 134217728) * (log(n) / log(134217728)) }')
    }
    for P in ${PS}; do
        mapfile -t gs < <(grids "${P}")
        square=""; (( ${#gs[@]} )) && square=${gs[-1]}
        while read -r o; do
            add "${P}" heffte_fft --decomp slab ${o}
            [[ -n ${square} ]] && add "${P}" heffte_fft --decomp pencil --pr ${square% *} --pc ${square#* } ${o}
        done < <(heffte_opts)
        for g in "${gs[@]}"; do
            [[ ${g} == "${square}" ]] || add "${P}" heffte_fft --decomp pencil --pr ${g% *} --pc ${g#* }
        done
        add "${P}" decomp_fft --decomp slab
        for g in "${gs[@]}"; do add "${P}" decomp_fft --decomp pencil --pr ${g% *} --pc ${g#* }; done
        add "${P}" cdft_fft --transpose 1
        add "${P}" cdft_fft --transpose 0
    done

    n=$(grep -c . <<< "${runs}")
    hours=$(awk -v s="${secs}" 'BEGIN { printf "%.1f", s / 3600 }')
    limit=$(awk -v s="${secs}" 'BEGIN { m = int(s * 1.5 / 60) + 30; printf "%02d:%02d:00", int(m / 60), m % 60 }')
    if [[ -n ${DRY:-} ]]; then
        echo "--- ${shape}: ${n} runs, estimated ${hours} h, would submit with --time=${limit}"
        printf '%s' "${runs}" | sed "s| ${common}||"
        continue
    fi
    for b in heffte_fft decomp_fft cdft_fft; do
        [[ -x fft/${b} ]] || { echo "fft/${b} is not built: run make -C fft first" >&2; exit 1; }
    done
    mkdir -p results/logs "${OUT}/raw"
    list="results/logs/runs-fft-${shape}-$(date +%Y%m%d-%H%M%S).txt"
    printf '%s' "${runs}" > "${list}"
    echo "--- ${shape}: ${n} runs, estimated ${hours} h, list in ${list}"
    sbatch --job-name="fft-${shape}" --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER}" \
        --time="${limit}" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
done
[[ -n ${DRY:-} ]] && echo "(dry run: nothing submitted; the full arguments also contain: ${common})"
exit 0
