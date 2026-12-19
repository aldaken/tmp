#!/bin/bash
# Submit the library FFT runs of T11 (fft/heffte_fft, fft/decomp_fft, fft/cdft_fft). Run from the
# repository root after `make -C fft`. One job per shape (the workplan's 3 jobs), on the 16-core
# account; the runs go through jobs/run_list.sbatch, so they get the same mpirun flags, rank
# placement and node check as the redistribution runs.
#
#   DRY=1 jobs/fft_submit.sh        show the runs and the estimated cost, submit nothing
#   jobs/fft_submit.sh              submit all three shapes
#   SHAPES=512x512x512 jobs/fft_submit.sh       only some shapes
#   PS="8 16" jobs/fft_submit.sh                other rank counts (default 16)
#   ITERS=100 WARMUP=20 jobs/fft_submit.sh      runs per configuration (default 60 timed, 5 warm-up;
#                                               common.h's protocol is 100 and 20)
#   FULL=1 jobs/fft_submit.sh                   heFFTe: every combination of its options (see below)
#   OUT=Results/test jobs/fft_submit.sh         CSV folder (default Results): <OUT>/T11.csv, <OUT>/raw/T11.csv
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
# Budget: the 16-core account is billed in GPU-hours, and every job holds 4 GPUs (the only way to get
# 16 cores), so 1 hour of job time costs 4 GPU-hours. DRY=1 prints both for each job. The estimate uses
# the times measured in job 17186 (512^3, P=16, 60 + 5 runs: 16 configurations in 42 minutes), scaled
# with N log N and 1/P for other shapes and rank counts. Smaller P costs much more: P=4 is 4 times P=16.

set -euo pipefail
cd "$(dirname "$0")/.."

SHAPES=${SHAPES:-"512x512x512 2048x256x256 1024x1024x128"}
PS=${PS:-16}
ITERS=${ITERS:-60}
WARMUP=${WARMUP:-5}
FULL=${FULL:-0}
OUT=${OUT:-Results}
MAP_BY=${MAP_BY:-halves}; export MAP_BY
PLACEMENT=${PLACEMENT:-1node-${MAP_BY}}
PREFER=${PREFER:-1080ti}   # node type: see jobs/submit.sh

# Grids pr x pc with 2 <= pr <= pc; the last one is the squarest.
grids() { local P=$1 pr; for (( pr = 2; pr * pr <= P; pr++ )); do (( P % pr == 0 )) && echo "${pr} $(( P / pr ))"; done; }

# Seconds for one FFT (one direction) of 512^3 elements on 16 ranks, measured in job 17186
# (heFFTe 1.06-1.31 s, 2DECOMP 0.73-0.90 s; the MKL Cluster FFT value is assumed, as for 2DECOMP).
declare -A T16=( [heffte_fft]=1.2 [decomp_fft]=0.85 [cdft_fft]=0.85 )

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
    hours=$(awk -v s="${secs}" 'BEGIN { printf "%.1f h (%.0f GPU-hours)", s / 3600, 4 * s / 3600 }')
    limit=$(awk -v s="${secs}" 'BEGIN { m = int(s * 1.5 / 60) + 30; printf "%02d:%02d:00", int(m / 60), m % 60 }')
    if [[ -n ${DRY:-} ]]; then
        echo "--- ${shape}: ${n} runs, estimated ${hours}, would submit with --time=${limit}"
        printf '%s' "${runs}" | sed "s| ${common}||"
        continue
    fi
    for b in heffte_fft decomp_fft cdft_fft; do
        [[ -x fft/${b} ]] || { echo "fft/${b} is not built: run make -C fft first" >&2; exit 1; }
    done
    mkdir -p Results/logs "${OUT}/raw"
    list="Results/logs/runs-fft-${shape}-$(date +%Y%m%d-%H%M%S).txt"
    printf '%s' "${runs}" > "${list}"
    echo "--- ${shape}: ${n} runs, estimated ${hours}, list in ${list}"
    sbatch --job-name="fft-${shape}" --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER}" \
        --time="${limit}" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
done
[[ -n ${DRY:-} ]] && echo "(dry run: nothing submitted; the full arguments also contain: ${common})"
exit 0
