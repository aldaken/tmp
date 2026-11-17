#!/bin/bash
# One Slurm job = a list of benchmark runs, executed one after the other.
# Do not call directly: use jobs/submit.sh, which writes the list and sets RUNS.
#
#   RUNS          file with one run per line:  ROW P N BINARY ARGS...
#   MPIRUN_FLAGS  flags for mpirun (default below)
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
#   --bind-to core   every rank stays on one core for the whole run
#   --map-by socket  ranks are dealt out alternately to the two sockets (P=8: 4+4, P=16: 8+8), so every
#                    socket carries the same number of ranks. "--map-by core" would fill socket 0 first:
#                    then 8 ranks share one socket and the block rows were 28-36% slower (memory copies).
#   --report-bindings  writes the placement of every rank into the log
#   If a run has more ranks than cores, mpirun now stops with an error instead of oversubscribing.
MPIRUN_FLAGS=${MPIRUN_FLAGS:-"--oversubscribe --mca btl_vader_single_copy_mechanism none --bind-to core --map-by socket --report-bindings"}

echo "host=$(hostname) cores=$(nproc) job=${SLURM_JOB_ID} date=$(date -Is)"
echo "cpu=$(lscpu | sed -n 's/^Model name: *//p')"
echo "mpirun flags: ${MPIRUN_FLAGS}"

# The list is read on file descriptor 3, so mpirun cannot swallow it through stdin.
while read -r -u 3 row P N bin args; do
    [[ -z ${row} || ${row} == \#* ]] && continue
    echo "=== ${row} P=${P} N=${N}: ${bin} ${args}"
    # shellcheck disable=SC2086   # flags and args are meant to be split into words
    mpirun ${MPIRUN_FLAGS} -np "${P}" "${bin}" ${args} < /dev/null \
        || echo "FAILED: ${row} P=${P} N=${N} (exit $?), see above"
done 3< "${RUNS}"
