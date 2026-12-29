#!/bin/bash
# Submit the T9 sweep (fft3d) through jobs/run_list.sbatch: same mpirun flags, halves placement and
# 1080 Ti node check as every other experiment. Run from anywhere; build first:
#   source tools/env.sh && make -C Personal/vatsal/t9_fft
#
#   DRY=1 Personal/vatsal/t9_fft/submit.sh     show the runs and the estimated cost only
#   Personal/vatsal/t9_fft/submit.sh           submit JOBS jobs (default 1; the workplan wants 3 in total)
#
# One job = for every shape, at P:
#   slab, native input/output        x alltoallv, p2p, alltoallw
#   pencil, native, every grid pr x pc of P (1 x P ... P x 1)   x alltoallv, p2p, alltoallw
#   slab and pencil (every grid), block input/output             x BLOCK_METHODS (default alltoallv)
# and, if the P = 1 reference of a shape is not in REF yet, the two P = 1 runs that write it (untimed,
# first in the job). Every run reports its error against that reference.
#
# Settings (environment variables):
#   SHAPES         Nx,Ny,Nz ...      (default: T9's 512^3, 2048x256x256, 1024x1024x128)
#   P              rank count        (default 16)
#   METHODS        native runs       (default: alltoallv p2p alltoallw)
#   BLOCK_METHODS  block runs        (default: alltoallv; empty = no block runs)
#   ITERS/WARMUP/GROUP   timed runs, warm-up runs, runs per group (default 20 / 3 / 4: 5 groups of 4)
#   JOBS           jobs to submit    (default 1)
#   REF            folder of the P = 1 references (default t9_ref/ in tools/site.sh's DPHPC_BASE)
#   OUT            CSV folder        (default Results: T9.csv, T9_stages.csv, raw/T9.csv)
#
# Cost: dphpc_4gpu bills 4 GPU-hours per hour of job time. The estimate assumes, at 512^3 and P = 16,
# 1.5 s for forward + backward of a slab FFT, 2.0 s for a pencil FFT, 0.6 s more with block
# input/output, and 20 s per run for setup and checks; scaled with the number of elements and 1/P.
set -euo pipefail
cd "$(dirname "$0")/../../.."

BIN=Personal/vatsal/t9_fft/fft3d
SHAPES=${SHAPES:-"512,512,512 2048,256,256 1024,1024,128"}
P=${P:-16}
METHODS=${METHODS-"alltoallv p2p alltoallw"}
BLOCK_METHODS=${BLOCK_METHODS-"alltoallv"}
ITERS=${ITERS:-20}
WARMUP=${WARMUP:-3}
GROUP=${GROUP:-4}
JOBS=${JOBS:-1}
# shellcheck source=tools/site.sh
source tools/site.sh
REF=${REF:-${DPHPC_BASE}/t9_ref}
OUT=${OUT:-Results}
MAP_BY=halves; export MAP_BY
(( P >= 2 && P <= 16 && (P % 2 == 0) )) || { echo "P=${P}: must be even, 2..16" >&2; exit 1; }

grids="1,${P}"
for (( pr = 2; pr <= P; pr++ )); do (( P % pr == 0 )) && grids+=" ${pr},$(( P / pr ))"; done
common="--iters ${ITERS} --warmup ${WARMUP} --group-size ${GROUP} --rot-k 0 --id T9 --placement 1node-halves -v"
common+=" --csv ${OUT}/T9.csv --raw ${OUT}/raw/T9.csv --stages ${OUT}/T9_stages.csv --ref ${REF}"

runs="" secs=0 n=0
add() {   # seconds per forward+backward at 512^3 and P=16, then the arguments
    local t=$1; shift
    runs+="T9 ${P} ${nx}x${ny}x${nz} ${BIN} --Nx ${nx} --Ny ${ny} --Nz ${nz} $* ${common}"$'\n'
    secs=$(awk -v s="${secs}" -v t="${t}" -v e="$(( nx * ny * nz ))" -v it="$(( ITERS + WARMUP + 1 ))" -v p="${P}" \
        'BEGIN { print s + 20 + it * t * e / 512 ^ 3 * 16 / p }')
    n=$(( n + 1 ))
}
for shape in ${SHAPES}; do
    IFS=, read -r nx ny nz <<< "${shape}"
    for d in slab pencil; do
        if [[ ! -f ${REF}/ref_${d}_${nx}x${ny}x${nz}_bwd.bin ]]; then
            # alltoallw: no staging buffers, so the P = 1 run of 512^3 needs less memory
            runs+="T9ref 1 ${nx}x${ny}x${nz} ${BIN} --decomp ${d} --method alltoallw --Nx ${nx} --Ny ${ny} --Nz ${nz}"
            runs+=" --rot-k 1 --ref ${REF} --write-ref --ref-only -v"$'\n'
            secs=$(awk -v s="${secs}" -v e="$(( nx * ny * nz ))" 'BEGIN { print s + 90 * e / 512 ^ 3 }')
            n=$(( n + 1 ))
        fi
    done
    for m in ${METHODS}; do
        add 1.5 --decomp slab --method "${m}" --io native
        for g in ${grids}; do add 2.0 --decomp pencil --pr "${g%,*}" --pc "${g#*,}" --method "${m}" --io native; done
    done
    for m in ${BLOCK_METHODS}; do
        add 2.1 --decomp slab --method "${m}" --io block
        for g in ${grids}; do add 2.6 --decomp pencil --pr "${g%,*}" --pc "${g#*,}" --method "${m}" --io block; done
    done
done
cost=$(awk -v s="${secs}" -v j="${JOBS}" 'BEGIN { printf "%.0f min of job time = %.1f GPU-hours per job, %.1f GPU-hours for %d job(s)", s / 60, 4 * s / 3600, j * 4 * s / 3600, j }')
limit=$(awk -v s="${secs}" 'BEGIN { m = int(s * 1.5 / 60) + 10; printf "%02d:%02d:00", int(m / 60), m % 60 }')
echo "--- ${n} runs, estimated ${cost}; --time=${limit}"
if [[ -n ${DRY:-} ]]; then printf '%s' "${runs}"; exit 0; fi

[[ -x ${BIN} ]] || { echo "${BIN} is not built: make -C Personal/vatsal/t9_fft" >&2; exit 1; }
mkdir -p Results/logs "${OUT}/raw" "${REF}"
for (( j = 1; j <= JOBS; j++ )); do
    list="Results/logs/runs-t9-$(date +%Y%m%d-%H%M%S)-${j}.txt"
    printf '%s' "${runs}" > "${list}"
    sbatch --job-name=t9-fft --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER:-1080ti}" \
        --time="${limit}" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
    # the first job writes the references; the next ones only read them
    runs=$(grep -v '^T9ref ' <<< "${runs}")$'\n'
    n=$(grep -c . <<< "${runs}")
done
