#!/bin/bash
# One Slurm job = a list of benchmark runs, executed one after the other.
# Do not call directly: use jobs/submit.sh, which writes the list and sets RUNS.
#
#   RUNS          file with one run per line:  ROW P N BINARY ARGS...
#                 (ROW@placement, e.g. T6@compact, overrides MAP_BY for that run only)
#   NRUNS         number of runs in RUNS (set by submit.sh); the job waits until it sees them all
#   MPIRUN_FLAGS  flags for mpirun (default below)
#   MAP_BY        rank placement over the two sockets: halves (default), scatter or compact
#   REQUIRE_CPU   the job stops unless the node has this CPU (default: the 1080 Ti nodes' E5-2630 v4;
#                 REQUIRE_CPU= runs anywhere, e.g. for tests)
#
#SBATCH --nodes=1
#SBATCH --output=Results/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p Results/raw
# The team's toolchain: oneAPI libraries for the binaries, one thread per rank (see tools/env.sh).
# shellcheck source=tools/env.sh
source tools/env.sh

# --oversubscribe: Open MPI miscounts the slots inside these Slurm jobs and refuses to start
#   without it. We never start more ranks than the job has cores (submit.sh checks that).
# btl_vader_single_copy_mechanism none: the default in-node copy path (CMA) is not permitted
#   on this cluster; every large message then logs "Read -1, expected ..., errno = 1" and
#   falls back, which distorts the timings.
# Pinning: without it the OS may move ranks between cores and sockets, and consecutive runs differ.
#   --bind-to core     every rank stays on one core for the whole run
#   --report-bindings  writes the placement of every rank into the log
#   If a run has more ranks than cores, mpirun stops with an error instead of oversubscribing.
MPIRUN_FLAGS=${MPIRUN_FLAGS:-"--oversubscribe --mca btl_vader_single_copy_mechanism none --bind-to core --report-bindings"}

# Rank placement (MAP_BY): which of the node's two sockets each rank runs on.
#   halves   first half of the ranks on socket 0, second half on socket 1 (--map-by ppr:P/2:socket):
#            both sockets carry the same number of ranks AND neighbouring ranks share a socket.
#   scatter  ranks alternate between the sockets (--map-by socket): balanced, but neighbours are split.
#   compact  socket 0 is filled first (--map-by core): P=4 and P=8 then run on one socket only.
# Why it matters (block rows, studgpu-node02, N >= 256): with compact, 8 ranks share one socket's memory
# and run 28-36% slower than unpinned; with scatter at P=16 the 4 ranks that exchange data with each
# other (r // 4 is the same) end up on both sockets, and it is about 30% slower than compact.
MAP_BY=${MAP_BY:-halves}
map_flags() {   # arguments: number of ranks P, placement (default MAP_BY)
    case ${2:-${MAP_BY}} in
        halves)  if (( $1 == 1 )); then echo "--map-by core"
                 elif (( $1 >= 2 && $1 % 2 == 0 )); then echo "--map-by ppr:$(( $1 / 2 )):socket"
                 else echo "--map-by socket"; fi ;;
        scatter) echo "--map-by socket" ;;
        compact) echo "--map-by core" ;;
        *) echo "unknown placement ${2:-${MAP_BY}} (use halves, scatter or compact)" >&2; exit 1 ;;
    esac
}

cpu=$(lscpu | sed -n 's/^Model name: *//p')
echo "host=$(hostname) cores=$(env -u OMP_NUM_THREADS nproc) job=${SLURM_JOB_ID} date=$(date -Is)"   # nproc obeys OMP_NUM_THREADS
echo "cpu=${cpu}"

# Node guard. All results must come from the same CPU, the one of the 1080 Ti nodes. submit.sh asks
# for these nodes with --prefer, which Slurm may ignore when they are all busy, so check here and stop
# before anything is measured. Resubmit the same rows later (jobs/submit.sh ...).
REQUIRE_CPU=${REQUIRE_CPU-E5-2630 v4}
if [[ -n ${REQUIRE_CPU} && ${cpu} != *"${REQUIRE_CPU}"* ]]; then
    echo "WRONG NODE: $(hostname) has '${cpu}', but results must come from a '${REQUIRE_CPU}' node" \
         "(1080 Ti). Nothing was run; submit the same rows again." >&2
    exit 1
fi
echo "mpirun flags: ${MPIRUN_FLAGS}   placement: ${MAP_BY}"

# submit.sh writes the run list on the login node right before sbatch. A job that starts within the
# same second on another node may not see the file's contents yet (shared file system): job 17112
# read an empty list, ran nothing and still ended as COMPLETED. So wait until all runs are visible.
count_runs() { grep -c -v -E '^[[:space:]]*(#|$)' "${RUNS}" 2> /dev/null || true; }
for (( waited = 0; waited < 60; waited++ )); do
    seen=$(count_runs)
    (( seen > 0 )) && [[ -z ${NRUNS:-} || ${seen} -ge ${NRUNS} ]] && break
    echo "waiting for the run list ${RUNS}: ${seen} of ${NRUNS:-?} runs visible"
    sleep 1
done
echo "run list: ${RUNS} (${seen} runs)"

# The list is read on file descriptor 3, so mpirun cannot swallow it through stdin.
ran=0
while read -r -u 3 row P N bin args; do
    [[ -z ${row} || ${row} == \#* ]] && continue
    ran=$((ran + 1))
    place=""
    if [[ ${row} == *@* ]]; then place=${row#*@}; row=${row%@*}; fi
    map=$(map_flags "${P}" "${place}") || { echo "FAILED: ${row}: unknown placement ${place}"; continue; }
    # Threaded runs (only the single-rank baseline fft/mkl_fft --threads T, T5): the rank gets T cores
    # instead of one, and OpenMP pins one thread per core (close: socket 0 first).
    threads=$(sed -n 's/.*--threads \([0-9]*\).*/\1/p' <<< "${args}")
    omp=""
    if [[ -n ${threads} && ${threads} -gt 1 ]]; then
        map="--map-by slot:PE=${threads}"
        omp="-x OMP_NUM_THREADS=${threads} -x OMP_PLACES=cores -x OMP_PROC_BIND=close"
    fi
    echo "=== ${row} P=${P} N=${N}${place:+ placement=${place}}: ${bin} ${args}"
    # shellcheck disable=SC2086   # flags and args are meant to be split into words
    mpirun ${MPIRUN_FLAGS} ${map} ${omp} -np "${P}" "${bin}" ${args} < /dev/null \
        || echo "FAILED: ${row} P=${P} N=${N} (exit $?), see above"
done 3< "${RUNS}"

# A job that ran nothing must not look successful.
if (( ran == 0 )); then
    echo "NO RUNS: the run list ${RUNS} was empty for this job; nothing was measured" >&2
    exit 1
fi
echo "done: ${ran} runs"
