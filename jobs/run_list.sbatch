#!/bin/bash
# One Slurm job = a list of benchmark runs, executed one after the other.
# Do not call directly: use jobs/submit.sh, which writes the list and sets RUNS.
#
#   RUNS          file with one run per line:  ROW P N BINARY ARGS...
#   MPIRUN_FLAGS  flags for mpirun (default below)
#   MAP_BY        rank placement over the two sockets: halves (default), scatter or compact
#
#SBATCH --nodes=1
#SBATCH --output=results/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p results/raw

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
map_flags() {   # argument: number of ranks P
    case ${MAP_BY} in
        halves)  if (( $1 >= 2 && $1 % 2 == 0 )); then echo "--map-by ppr:$(( $1 / 2 )):socket"
                 else echo "--map-by socket"; fi ;;
        scatter) echo "--map-by socket" ;;
        compact) echo "--map-by core" ;;
        *) echo "unknown MAP_BY=${MAP_BY} (use halves, scatter or compact)" >&2; exit 1 ;;
    esac
}

echo "host=$(hostname) cores=$(nproc) job=${SLURM_JOB_ID} date=$(date -Is)"
echo "cpu=$(lscpu | sed -n 's/^Model name: *//p')"
echo "mpirun flags: ${MPIRUN_FLAGS}   placement: ${MAP_BY}"

# The list is read on file descriptor 3, so mpirun cannot swallow it through stdin.
while read -r -u 3 row P N bin args; do
    [[ -z ${row} || ${row} == \#* ]] && continue
    map=$(map_flags "${P}")
    echo "=== ${row} P=${P} N=${N}: ${bin} ${args}"
    # shellcheck disable=SC2086   # flags and args are meant to be split into words
    mpirun ${MPIRUN_FLAGS} ${map} -np "${P}" "${bin}" ${args} < /dev/null \
        || echo "FAILED: ${row} P=${P} N=${N} (exit $?), see above"
done 3< "${RUNS}"
