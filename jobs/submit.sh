#!/bin/bash
# Submit plan rows to Slurm on the D-INFK student cluster. Run from the repository root.
#
#   jobs/submit.sh S07 B01          submit some rows
#   jobs/submit.sh leo              submit a group of rows (see ROW_GROUPS)
#   DRY=1 jobs/submit.sh leo        show what would run, submit nothing
#   NS="64 128" jobs/submit.sh S07  only some sizes
#   PS="2 8" jobs/submit.sh S07 S09  only some rank counts (to add P values to a finished sweep)
#   PGRID="2,4" PS="8" jobs/submit.sh P01 P11 B01 X01   pencil grid override
#   OUT=Results/test jobs/submit.sh leo      write the CSV files to this folder (default: Results)
#   MAP_BY=compact jobs/submit.sh leo   rank placement: halves (default: first half of the ranks on socket 0,
#       second half on socket 1), scatter (alternate) or compact (socket 0 first); the CSV placement
#       column says which ("1node-halves", ...)
#
# What the cluster allows (measured November 2026):
#   - 1 node per job on every partition: the plan's "Several nodes" rows cannot run here.
#   - account dphpc:       4 cores, 24 GB
#   - account dphpc_4gpu: 16 cores, 96 GB, 4 GPUs (50 h budget: only used when needed)
#   - 3 submitted jobs per user at a time
# So every run (row, P, N) goes into one of two jobs: "small" (fits dphpc) or "big"
# (needs dphpc_4gpu). Runs that fit neither are skipped with a message.
#
# Adding rows: one line per row in ROWS. The arguments are a template: {N} {P} {ROW} {CSV}
# {RAW} {PLACEMENT} are filled in for every run. Any MPI binary can be listed here.

set -euo pipefail
cd "$(dirname "$0")/.."

NS=${NS:-"16 32 64 128 256 512"}
PS=${PS:-}                 # e.g. PS="2 8": only these P values (those a row does not list are skipped)
OUT=${OUT:-Results}        # folder for <row>.csv and raw/<row>.csv
MAP_BY=${MAP_BY:-halves}; export MAP_BY   # rank placement over the two sockets: halves, scatter, compact
PLACEMENT=${PLACEMENT:-1node-${MAP_BY}}   # written into the CSV; follows MAP_BY (see run_list.sbatch)
TIME_SMALL=${TIME_SMALL:-02:00:00}
TIME_BIG=${TIME_BIG:-04:00:00}
BYTES_PER_ELEM=${BYTES_PER_ELEM:-16}     # complex double, as in the Sweep sheet
ONE_JOB=${ONE_JOB:-1}      # 1: put all runs in the 16-core job, so they share one machine
NODE=${NODE:-}             # --nodelist: the cluster IGNORES it (asked for node02, got node10), so leave it empty
# Node type: all results must come from the 1080 Ti nodes (2 x Xeon E5-2630 v4). How to ask for them
# (checked with sbatch --test-only, December 2026):
#   --gpus=1080ti:4, --constraint=1080ti   only 8 CPUs instead of 16 (2 per GPU once a model is named)
#   --exclude, --nodelist                  ignored by the cluster
#   --gpus=4 --prefer=1080ti               16 CPUs, on a 1080 Ti node whenever one is free  <- what we use
# --prefer is only a wish, so jobs/run_list.sbatch checks the CPU and stops on any other node.
# (For the 4-core dphpc account the wish is usually not met: use the default ONE_JOB=1.)
PREFER=${PREFER:-1080ti}
PGRID=${PGRID:-}
GRID_ARGS=""
[[ -z ${PGRID} ]] || GRID_ARGS="--pgrid ${PGRID}"

# Block rows: Source/redist picks the grids itself. P=8: 2x2x2 blocks -> 4x2 x-pencils,
# P=16: 2x2x4 blocks -> 4x4 x-pencils.
REDIST_ARGS="-N {N} --id {ROW} --placement {PLACEMENT} --csv {CSV} --raw {RAW} ${GRID_ARGS}"
ROWS="
# row | P list | binary     | arguments
S01   | 1,2,4,8,16 | Source/redist | --case slab_zy --method alltoallv ${REDIST_ARGS}
S03   | 1,2,4,8,16 | Source/redist | --case slab_zy --method p2p ${REDIST_ARGS}
S05   | 1,2,4,8,16 | Source/redist | --case slab_zy --method alltoallw ${REDIST_ARGS}
S07   | 1,2,4,8,16 | Source/redist | --case slab_zx --method alltoallv ${REDIST_ARGS}
S09   | 1,2,4,8,16 | Source/redist | --case slab_zx --method p2p ${REDIST_ARGS}
S11   | 1,2,4,8,16 | Source/redist | --case slab_zx --method alltoallw ${REDIST_ARGS}
P01   | 1,2,4,8,16 | Source/redist | --case pencil_xy --method alltoallv ${REDIST_ARGS}
P03   | 1,2,4,8,16 | Source/redist | --case pencil_xy --method p2p ${REDIST_ARGS}
P05   | 1,2,4,8,16 | Source/redist | --case pencil_xy --method alltoallw ${REDIST_ARGS}
P11   | 1,2,4,8,16 | Source/redist | --case ypencil_zpencil --method alltoallv ${REDIST_ARGS}
P13   | 1,2,4,8,16 | Source/redist | --case ypencil_zpencil --method p2p ${REDIST_ARGS}
P15   | 1,2,4,8,16 | Source/redist | --case ypencil_zpencil --method alltoallw ${REDIST_ARGS}
B01   | 1,2,4,8,16 | Source/redist | --case block_xpencil --method alltoallv ${REDIST_ARGS}
B03   | 1,2,4,8,16 | Source/redist | --case block_xpencil --method p2p ${REDIST_ARGS}
B05   | 1,2,4,8,16 | Source/redist | --case block_xpencil --method alltoallw ${REDIST_ARGS}
B07   | 1,2,4,8,16 | Source/redist | --case block_zslab --method alltoallv ${REDIST_ARGS}
B09   | 1,2,4,8,16 | Source/redist | --case block_zslab --method p2p ${REDIST_ARGS}
B11   | 1,2,4,8,16 | Source/redist | --case block_zslab --method alltoallw ${REDIST_ARGS}
X01   | 1,2,4,8,16 | Source/redist | --case slab_xpencil --method alltoallv ${REDIST_ARGS}
X02   | 1,2,4,8,16 | Source/redist | --case slab_xpencil --method p2p ${REDIST_ARGS}
X03   | 1,2,4,8,16 | Source/redist | --case slab_xpencil --method alltoallw ${REDIST_ARGS}
# M4 (T4): the libraries, rows of WORKPLAN's 'Plan rows' table. P07/P17 are the plan sheet's rows.
P07   | 1,2,4,8,16 | Source/redist | --case pencil_xy --method heffte ${REDIST_ARGS}
P17   | 1,2,4,8,16 | Source/redist | --case ypencil_zpencil --method 2decomp ${REDIST_ARGS}
M4_pencil_xy_2decomp | 1,2,4,8,16 | Source/redist | --case pencil_xy --method 2decomp ${REDIST_ARGS}
M4_ypencil_zpencil_heffte | 1,2,4,8,16 | Source/redist | --case ypencil_zpencil --method heffte ${REDIST_ARGS}
M4_slab_zy_costa | 1,2,4,8,16 | Source/redist | --case slab_zy --method costa ${REDIST_ARGS}
M4_slab_zx_costa | 1,2,4,8,16 | Source/redist | --case slab_zx --method costa ${REDIST_ARGS}
M4_pencil_xy_costa | 1,2,4,8,16 | Source/redist | --case pencil_xy --method costa ${REDIST_ARGS}
M4_ypencil_zpencil_costa | 1,2,4,8,16 | Source/redist | --case ypencil_zpencil --method costa ${REDIST_ARGS}
M4_block_xpencil_costa | 1,2,4,8,16 | Source/redist | --case block_xpencil --method costa ${REDIST_ARGS}
M4_block_zslab_costa | 1,2,4,8,16 | Source/redist | --case block_zslab --method costa ${REDIST_ARGS}
M4_slab_xpencil_costa | 1,2,4,8,16 | Source/redist | --case slab_xpencil --method costa ${REDIST_ARGS}
# T8: one rank holds all the data. root_*: rank 0 distributes, *_root: rank 0 collects (Source/README.md)
T8_root_zslab_alltoallv | 1,2,4,8,16 | Source/redist | --case root_zslab --method alltoallv ${REDIST_ARGS}
T8_root_zslab_p2p | 1,2,4,8,16 | Source/redist | --case root_zslab --method p2p ${REDIST_ARGS}
T8_root_zslab_alltoallw | 1,2,4,8,16 | Source/redist | --case root_zslab --method alltoallw ${REDIST_ARGS}
T8_root_zslab_shm | 1,2,4,8,16 | Source/redist | --case root_zslab --method shm ${REDIST_ARGS}
T8_root_xpencil_alltoallv | 1,2,4,8,16 | Source/redist | --case root_xpencil --method alltoallv ${REDIST_ARGS}
T8_root_xpencil_p2p | 1,2,4,8,16 | Source/redist | --case root_xpencil --method p2p ${REDIST_ARGS}
T8_root_xpencil_alltoallw | 1,2,4,8,16 | Source/redist | --case root_xpencil --method alltoallw ${REDIST_ARGS}
T8_root_xpencil_shm | 1,2,4,8,16 | Source/redist | --case root_xpencil --method shm ${REDIST_ARGS}
T8_root_block_alltoallv | 1,2,4,8,16 | Source/redist | --case root_block --method alltoallv ${REDIST_ARGS}
T8_root_block_p2p | 1,2,4,8,16 | Source/redist | --case root_block --method p2p ${REDIST_ARGS}
T8_root_block_alltoallw | 1,2,4,8,16 | Source/redist | --case root_block --method alltoallw ${REDIST_ARGS}
T8_root_block_shm | 1,2,4,8,16 | Source/redist | --case root_block --method shm ${REDIST_ARGS}
T8_zslab_root_alltoallv | 1,2,4,8,16 | Source/redist | --case zslab_root --method alltoallv ${REDIST_ARGS}
T8_zslab_root_p2p | 1,2,4,8,16 | Source/redist | --case zslab_root --method p2p ${REDIST_ARGS}
T8_zslab_root_alltoallw | 1,2,4,8,16 | Source/redist | --case zslab_root --method alltoallw ${REDIST_ARGS}
T8_zslab_root_shm | 1,2,4,8,16 | Source/redist | --case zslab_root --method shm ${REDIST_ARGS}
T8_xpencil_root_alltoallv | 1,2,4,8,16 | Source/redist | --case xpencil_root --method alltoallv ${REDIST_ARGS}
T8_xpencil_root_p2p | 1,2,4,8,16 | Source/redist | --case xpencil_root --method p2p ${REDIST_ARGS}
T8_xpencil_root_alltoallw | 1,2,4,8,16 | Source/redist | --case xpencil_root --method alltoallw ${REDIST_ARGS}
T8_xpencil_root_shm | 1,2,4,8,16 | Source/redist | --case xpencil_root --method shm ${REDIST_ARGS}
T8_block_root_alltoallv | 1,2,4,8,16 | Source/redist | --case block_root --method alltoallv ${REDIST_ARGS}
T8_block_root_p2p | 1,2,4,8,16 | Source/redist | --case block_root --method p2p ${REDIST_ARGS}
T8_block_root_alltoallw | 1,2,4,8,16 | Source/redist | --case block_root --method alltoallw ${REDIST_ARGS}
T8_block_root_shm | 1,2,4,8,16 | Source/redist | --case block_root --method shm ${REDIST_ARGS}
# Example for another binary (uncomment and adapt):
# S01 | 4,16   | Personal/vatsal/s01_slab_z_to_y | -N {N} -iter 50 -warmup 10 -check
"

# Rows of the plan that need several nodes.
BLOCKED="S02 S04 S06 S08 S10 S12 P02 P04 P06 P08 P12 P14 P16 P18 B02 B04 B06 B08 B10 B12"

declare -A ROW_GROUPS=(
    [leo]="S07 S09 B01 B03"
    [prathamesh]="B05 X01 X02 X03"
    [djordje]="P11 P13 B07 B09"
    [vatsal]="S01 S03 P01 P03"
    [maximilian]="S05 S11 P05"
    [saksham]="P15 B11"
    [unified]="S01 S03 S05 S07 S09 S11 P01 P03 P05 P11 P13 P15 B01 B03 B05 B07 B09 B11 X01 X02 X03"
    [m4]="P07 P17 M4_pencil_xy_2decomp M4_ypencil_zpencil_heffte M4_slab_zy_costa M4_slab_zx_costa M4_pencil_xy_costa M4_ypencil_zpencil_costa M4_block_xpencil_costa M4_block_zslab_costa M4_slab_xpencil_costa"
    [t8]="T8_root_zslab_alltoallv T8_root_zslab_p2p T8_root_zslab_alltoallw T8_root_zslab_shm T8_root_xpencil_alltoallv T8_root_xpencil_p2p T8_root_xpencil_alltoallw T8_root_xpencil_shm T8_root_block_alltoallv T8_root_block_p2p T8_root_block_alltoallw T8_root_block_shm T8_zslab_root_alltoallv T8_zslab_root_p2p T8_zslab_root_alltoallw T8_zslab_root_shm T8_xpencil_root_alltoallv T8_xpencil_root_p2p T8_xpencil_root_alltoallw T8_xpencil_root_shm T8_block_root_alltoallv T8_block_root_p2p T8_block_root_alltoallw T8_block_root_shm"
)

trim() { local s=$1; s="${s#"${s%%[![:space:]]*}"}"; s="${s%"${s##*[![:space:]]}"}"; printf '%s' "$s"; }

want=()
for a in "$@"; do
    if [[ -n ${ROW_GROUPS[$a]:-} ]]; then
        read -r -a group <<< "${ROW_GROUPS[$a]}"; want+=("${group[@]}")
    else
        want+=("$a")
    fi
done
(( ${#want[@]} )) || { sed -n '2,7p' "$0"; exit 1; }

small="" big=""
for id in "${want[@]}"; do
    if [[ " ${BLOCKED} " == *" ${id} "* ]]; then
        echo "skip ${id}: needs several nodes, this cluster allows 1 node per job"; continue
    fi
    line=$(grep -v '^[[:space:]]*#' <<< "${ROWS}" | awk -F'|' -v id="${id}" '{k=$1; gsub(/[ \t]/, "", k)} k == id')
    [[ -n ${line} ]] || { echo "unknown row: ${id}"; continue; }
    IFS='|' read -r row plist bin args <<< "${line}"
    row=$(trim "${row}"); plist=$(trim "${plist}"); bin=$(trim "${bin}"); args=$(trim "${args}")
    [[ -x ${bin} || -n ${DRY:-} ]] || { echo "skip ${row}: ${bin} is not built"; continue; }
    for P in ${plist//,/ }; do
        [[ -z ${PS} || " ${PS} " == *" ${P} "* ]] || continue
        for N in ${NS}; do
            # Memory: input, output, send and receive buffer, each one full tensor in total.
            mem_gb=$(( 4 * BYTES_PER_ELEM * N * N * N / 1073741824 ))
            a=${args//\{N\}/${N}}; a=${a//\{P\}/${P}}; a=${a//\{ROW\}/${row}}
            a=${a//\{CSV\}/${OUT}/${row}.csv}; a=${a//\{RAW\}/${OUT}/raw/${row}.csv}
            a=${a//\{PLACEMENT\}/${PLACEMENT}}
            run="${row} ${P} ${N} ${bin} ${a}"
            if   (( P <= 4  && mem_gb <= 16 )); then small+="${run}"$'\n'
            elif (( P <= 16 && mem_gb <= 72 )); then big+="${run}"$'\n'
            else echo "skip ${row} P=${P} N=${N}: needs ${P} cores and about ${mem_gb} GB"
            fi
        done
    done
done

submit() {   # tier, run list, sbatch options...
    local tier=$1 runs=$2; shift 2
    [[ -n ${runs} ]] || return 0
    local n; n=$(grep -c . <<< "${runs}")
    if [[ -n ${DRY:-} ]]; then
        echo "--- ${tier}: ${n} runs, would submit: sbatch --job-name=redist-${tier} $* jobs/run_list.sbatch"
        printf '%s' "${runs}"
        return 0
    fi
    mkdir -p Results/logs "${OUT}/raw"
    local list; list="Results/logs/runs-${tier}-$(date +%Y%m%d-%H%M%S).txt"
    printf '%s' "${runs}" > "${list}"
    echo "--- ${tier}: ${n} runs, list in ${list}"
    sbatch --job-name="redist-${tier}" "$@" --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch
}

# Results from different machines or accounts are not comparable (different CPUs), so by
# default everything runs in the 16-core job. ONE_JOB=0 moves small runs to the dphpc account.
if [[ ${ONE_JOB} == 1 ]]; then big="${small}${big}"; small=""; fi
node_opt=(); [[ -n ${NODE} ]] && node_opt=(--nodelist="${NODE}")

submit small "${small}" --account=dphpc --ntasks=4 --prefer="${PREFER}" --time="${TIME_SMALL}" "${node_opt[@]}"
submit big   "${big}"   --account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer="${PREFER}" --time="${TIME_BIG}" "${node_opt[@]}"
