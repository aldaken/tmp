#!/bin/bash
# T7: submit the remaining sweep jobs automatically, as soon as the account allows another one.
# Run from the repository root, on the login node, inside tmux (it keeps running when you log out):
#
#   jobs/t7_queue.sh init      write the queue file (repeats 2 and 3 of unified + m4, pencil grids at P = 16)
#   jobs/t7_queue.sh status    show the queue
#   jobs/t7_queue.sh run       loop: submit, watch, resubmit WRONG NODE jobs, until the queue is done
#
# Queue file (QUEUE, default Results/logs/t7_queue.txt), one job per line:
#   account | P list | pencil grid or - | time limit | rows or groups | job id or - | status
# Status: todo -> submitted -> done. "#" lines are ignored, so the grid jobs at the end can be enabled
# by removing the "#". Lines are submitted in file order.
#
# dphpc:       P = 1 only. The account gets 2 cores on a 1080 Ti node (--gpus=1080ti:1); P = 2 cannot
#              run there with the halves placement (both cores are on the same socket).
# dphpc_4gpu:  16 cores, --prefer=1080ti; a job that lands on another node stops with WRONG NODE
#              (jobs/run_list.sbatch) and is put back into the queue here.
#
# Limits (sacctmgr, December 2026): per account 1 running job and 3 submitted jobs.
# The loop stops submitting when a job fails (FAILED lines, time limit, not "done:"), so a broken
# build does not burn the budget; the jobs already in the queue keep running.

set -euo pipefail
cd "$(dirname "$0")/.."

QUEUE=${QUEUE:-Results/logs/t7_queue.txt}
MAX_SUBMITTED=${MAX_SUBMITTED:-3}   # per account
POLL=${POLL:-300}                   # seconds between checks
GRID_ROWS="P01 P03 P05 P11 P13 P15 P07 P17 M4_pencil_xy_2decomp M4_ypencil_zpencil_heffte M4_pencil_xy_costa M4_ypencil_zpencil_costa"

log() { echo "[t7 $(date '+%m-%d %H:%M')] $*"; }

init() {
    [[ -e ${QUEUE} ]] && { echo "${QUEUE} exists already; delete it first to start over"; exit 1; }
    mkdir -p "$(dirname "${QUEUE}")"
    {
        echo "# account | P list | pgrid | time | rows | job | status"
        for rep in 2 3; do
            echo "# repeat ${rep}"
            echo "dphpc      | 1         | - | 08:00:00 | unified m4 | - | todo"
            echo "dphpc_4gpu | 2 4 8 16  | - | 05:00:00 | unified m4 | - | todo"
        done
        # Pencil grids (WORKPLAN T7): skinny 2 x P/2 and flat P/2 x 2, at P = 8 and 16, 3 repeats each.
        # About 1-1.5 GPU-hours per line. P = 16 is enabled for both layouts; P = 8 is commented out
        # until the budget allows (remove the '#' to enable).
        echo "# pencil grids, layout 1: skinny 2 x P/2"
        for rep in 1 2 3; do
            echo "#dphpc_4gpu | 8  | 2,4 | 01:30:00 | ${GRID_ROWS} | - | todo"
            echo "dphpc_4gpu | 16 | 2,8 | 01:30:00 | ${GRID_ROWS} | - | todo"
        done
        echo "# pencil grids, layout 2: flat P/2 x 2"
        for rep in 1 2 3; do
            echo "#dphpc_4gpu | 8  | 4,2 | 01:30:00 | ${GRID_ROWS} | - | todo"
            echo "dphpc_4gpu | 16 | 8,2 | 01:30:00 | ${GRID_ROWS} | - | todo"
        done
    } > "${QUEUE}"
    log "wrote ${QUEUE}"
    status
}

status() { grep -v '^[[:space:]]*$' "${QUEUE}" | column -t -s '|'; }

trim() { local s=$1; s="${s#"${s%%[![:space:]]*}"}"; printf '%s' "${s%"${s##*[![:space:]]}"}"; }

# set field (1-based, of 7) of line number n
set_field() {
    local n=$1 field=$2 value=$3 tmp
    tmp=$(mktemp "${QUEUE}.XXXX")
    awk -F'|' -v OFS=' | ' -v n="${n}" -v f="${field}" -v v="${value}" \
        'NR == n { for (i = 1; i <= NF; i++) { gsub(/^[ \t]+|[ \t]+$/, "", $i) } $f = v } { print }' \
        "${QUEUE}" > "${tmp}"
    mv "${tmp}" "${QUEUE}"
}

what() { [[ $2 == - ]] && echo "P=$1" || echo "P=$1 grid $2"; }

submitted_count() { squeue -h -u "${USER}" -A "$1" 2> /dev/null | wc -l; }

# submit one queue line; prints the job id
submit_line() {
    local account=$1 ps=$2 pgrid=$3 limit=$4 rows=$5 name list n
    name=$([[ ${account} == dphpc ]] && echo redist-small || echo redist-big)
    list=Results/logs/runs-${name#redist-}-$(date +%Y%m%d-%H%M%S)-$$-${RANDOM}.txt
    local -a env=(DRY=1 PS="${ps}")
    [[ ${pgrid} != - ]] && env+=(PGRID="${pgrid}")
    # shellcheck disable=SC2086   # rows are meant to be split into words
    env "${env[@]}" jobs/submit.sh ${rows} | grep -E '^[A-Za-z0-9_]+ [0-9]+ [0-9]+ ' > "${list}" || true
    n=$(wc -l < "${list}")
    (( n > 0 )) || { log "no runs for: ${account} PS=${ps} ${rows}" >&2; return 1; }
    local -a opts
    if [[ ${account} == dphpc ]]; then
        opts=(--account=dphpc --gpus=1080ti:1 --ntasks=2)
    else
        opts=(--account=dphpc_4gpu --gpus=4 --ntasks=16 --prefer=1080ti)
    fi
    sbatch --parsable --job-name="${name}" "${opts[@]}" --time="${limit}" \
           --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/run_list.sbatch 2> /dev/null
}

# outcome of a finished job: running | wrongnode | ok | bad:<reason>
check_job() {
    local id=$1 state f
    squeue -h -j "${id}" 2> /dev/null | grep -q . && { echo running; return; }
    state=$(sacct -X -n -j "${id}" -o State 2> /dev/null | head -1 | tr -d ' ')
    [[ -z ${state} || ${state} == RUNNING || ${state} == PENDING ]] && { echo running; return; }
    f=$(ls Results/logs/*-"${id}".out 2> /dev/null | head -1)
    [[ -n ${f} ]] || { echo "bad:no log (${state})"; return; }
    grep -q "WRONG NODE" "${f}" && { echo wrongnode; return; }
    [[ ${state} == COMPLETED ]] || { echo "bad:${state}"; return; }
    grep -q '^FAILED' "${f}" && { echo "bad:$(grep -c '^FAILED' "${f}") FAILED runs in ${f}"; return; }
    grep -q '^done:' "${f}" || { echo "bad:no 'done:' in ${f}"; return; }
    echo ok
}

csv_check() {
    local bad
    bad=$( { awk -F, 'NF != 34 { print FILENAME": "FNR }' Results/[SPBXM]*.csv
             awk -F, 'NF != 10 { print FILENAME": "FNR }' Results/raw/[SPBXM]*.csv; } 2> /dev/null | head -5 || true)
    [[ -z ${bad} ]] || { log "WARNING: CSV lines with the wrong number of columns:"; echo "${bad}"; }
}

run() {
    [[ -f ${QUEUE} ]] || { echo "no ${QUEUE}: run '$0 init' first"; exit 1; }
    local stop=0
    while :; do
        local open=0 n=0 line account ps pgrid limit rows job st outcome id
        while IFS= read -r line; do
            n=$((n + 1))
            [[ -z ${line//[[:space:]]/} || ${line} =~ ^[[:space:]]*# ]] && continue
            IFS='|' read -r account ps pgrid limit rows job st <<< "${line}"
            account=$(trim "${account}"); ps=$(trim "${ps}"); pgrid=$(trim "${pgrid}")
            limit=$(trim "${limit}"); rows=$(trim "${rows}"); job=$(trim "${job}"); st=$(trim "${st}")
            case ${st} in
                done) continue ;;
                submitted)
                    open=$((open + 1))
                    outcome=$(check_job "${job}")
                    case ${outcome} in
                        running) ;;
                        ok) set_field "${n}" 7 done; log "job ${job} done (${account}, $(what "${ps}" "${pgrid}"): ${rows:0:40})"; csv_check ;;
                        wrongnode) set_field "${n}" 6 -; set_field "${n}" 7 todo; log "job ${job} landed on a wrong node: back into the queue" ;;
                        bad:*) set_field "${n}" 7 failed; stop=1; log "job ${job} FAILED: ${outcome#bad:}. No new submissions; fix it, set the line back to '- | todo' and restart" ;;
                    esac ;;
                failed) open=$((open + 1)); stop=1 ;;
                todo)
                    open=$((open + 1))
                    (( stop )) && continue
                    (( $(submitted_count "${account}") < MAX_SUBMITTED )) || continue
                    set_field "${n}" 7 submitting   # marked before sbatch: a restart never submits twice
                    if id=$(submit_line "${account}" "${ps}" "${pgrid}" "${limit}" "${rows}") && [[ ${id} =~ ^[0-9]+ ]]; then
                        id=${id%%;*}
                        set_field "${n}" 6 "${id}"; set_field "${n}" 7 submitted
                        log "submitted ${id}: ${account}, $(what "${ps}" "${pgrid}"), ${rows:0:40}"
                    else
                        set_field "${n}" 7 todo; log "sbatch refused (${account}); retry later"
                    fi ;;
                submitting) set_field "${n}" 7 failed; stop=1
                    log "line ${n} was being submitted when the script stopped: check squeue, then set its job id and status by hand" ;;
            esac
        done < "${QUEUE}"
        if (( open == 0 )); then log "queue finished"; status; break; fi
        if (( stop )) && ! grep -q '| submitted$' "${QUEUE}"; then log "stopped after a failure"; status; exit 1; fi
        sleep "${POLL}"
    done
}

case ${1:-} in
    init) init ;;
    status) status ;;
    run) run ;;
    *) sed -n '2,8p' "$0"; exit 1 ;;
esac
