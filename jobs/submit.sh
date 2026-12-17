#!/bin/bash
# Submit plan rows to Slurm on the D-INFK student cluster. Run from the repository root.
#
#   jobs/submit.sh S07 B01          submit some rows
#   jobs/submit.sh leo              submit a group of rows (see ROW_GROUPS)
#   DRY=1 jobs/submit.sh leo        show what would run, submit nothing
#   NS="64 128" jobs/submit.sh S07  only some sizes
#   PS="2 8" jobs/submit.sh S07 S09  only some rank counts (to add P values to a finished sweep)
#   OUT=results/test jobs/submit.sh leo      write the CSV files to this folder (default: results)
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
# {RAW} {PLACEMENT} are filled in for every run. Any MPI binary works; it does not need leo/redist's flags.

set -euo pipefail
cd "$(dirname "$0")/.."

NS=${NS:-"64 128 256 512 1024"}
PS=${PS:-}                 # e.g. PS="2 8": only these P values (those a row does not list are skipped)
OUT=${OUT:-results}        # folder for <row>.csv and raw/<row>.csv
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

# Block rows: leo/redist picks the grids itself. P=8: 2x2x2 blocks -> 4x2 x-pencils,
# P=16: 2x2x4 blocks -> 4x4 x-pencils.
LEO_ARGS="-N {N} --id {ROW} --placement {PLACEMENT} --csv {CSV} --raw {RAW}"
ROWS="
# row | P list | binary     | arguments
S07   | 2,4,8,16 | leo/redist | --case slab_zx --method alltoallv ${LEO_ARGS}
S09   | 2,4,8,16 | leo/redist | --case slab_zx --method p2p ${LEO_ARGS}
B01   | 8,16   | leo/redist | --case block_xpencil --method alltoallv ${LEO_ARGS}
B03   | 8,16   | leo/redist | --case block_xpencil --method p2p ${LEO_ARGS}
B05   | 8,16   | leo/redist | --case block_xpencil --method alltoallw ${LEO_ARGS}
# Example for another binary (uncomment and adapt):
# S01 | 4,16   | vatsal/s01_slab_z_to_y | -N {N} -iter 50 -warmup 10 -check
# djordje's executables
 P11   | 4,16   | djordje/p11_pencil_y_to_z_m1 | -N {N} -check --id {ROW} --csv {CSV} --raw {RAW} --placement {PLACEMENT}
 B07   | 8      | djordje/b07_block_to_slab_m1 | -N {N} -check --id {ROW} --csv {CSV} --raw {RAW} --placement {PLACEMENT}
 B09   | 8      | djordje/b09_block_to_slab_m2 | -N {N} -check --id {ROW} --csv {CSV} --raw {RAW} --placement {PLACEMENT}
 P13   | 4,16   | djordje/p13_pencil_y_to_z_m2 | -N {N} -check --id {ROW} --csv {CSV} --raw {RAW} --placement {PLACEMENT}
"

# Rows of the plan that need several nodes.
BLOCKED="S02 S04 S06 S08 S10 S12 P02 P04 P06 P08 P09 P10 P12 P14 P16 P18 P19 P20 B02 B04 B06 B08 B10 B12 X01 X02 X03"

declare -A ROW_GROUPS=( [leo]="S07 S09 B01 B03" [prathamesh]="B05" [djordje]="P11 P13 B07 B09" )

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
    mkdir -p results/logs "${OUT}/raw"
    local list; list="results/logs/runs-${tier}-$(date +%Y%m%d-%H%M%S).txt"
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
