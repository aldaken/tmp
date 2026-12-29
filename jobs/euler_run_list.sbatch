#!/bin/bash
# Euler's counterpart of run_list.sbatch: one Slurm job = a list of runs, one after the other, where every
# run chooses how many of the job's nodes it uses. So the same P on 1, 2 and 4 nodes is measured in one
# job, on the same nodes, minutes apart. Do not call directly: use jobs/euler_submit.sh.
#
#   RUNS          file with one run per line:  ROW NODES PLACEMENT MPI P N BINARY ARGS...
#                   NODES      the run uses the first NODES nodes of the job, P/NODES ranks on each;
#                              consecutive ranks share a node
#                   PLACEMENT  halves (as on the student cluster: on every node, the first half of its ranks
#                              on socket 0, the rest on socket 1) or compact (socket 0 first)
#                   MPI        ucx: InfiniBand between nodes, UCX's shared memory within one
#                              ob1: the student cluster's setup (vader without single copy), 1 node only
#   NRUNS         number of runs in RUNS; the job waits until it sees them all
#   REQUIRE_CPU   the job stops unless every node has this CPU
#
#SBATCH --output=Results/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p Results/logs
# shellcheck source=tools/env.sh
source tools/env.sh

mapfile -t HOSTS < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
NNODES=${#HOSTS[@]}
SLOTS=${SLURM_NTASKS_PER_NODE:?submit with --ntasks-per-node}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}   # seconds: a hung run must not use up the whole job
echo "hosts=${HOSTS[*]} slots_per_node=${SLOTS} job=${SLURM_JOB_ID} date=$(date -Is)"

# Every node must have the same CPU (other EPYC models have other caches and clocks).
REQUIRE_CPU=${REQUIRE_CPU-EPYC 7763}
cpus=$(srun --ntasks-per-node=1 -n "${NNODES}" bash -c 'echo "$(hostname -s): $(lscpu | sed -n "s/^Model name: *//p")"' | sort)
echo "${cpus}"
if [[ -n ${REQUIRE_CPU} ]] && grep -v -F -q "${REQUIRE_CPU}" <<< "${cpus}"; then
    echo "WRONG NODE: not every node has a '${REQUIRE_CPU}'. Nothing was run; submit again." >&2
    exit 1
fi

# The nodes are shared: write down which cores we got and who else is there, at the start and at the end.
node_state() {
    echo "--- nodes at the $1 ($(date +%T)): allocated cores and load, all users"
    local h
    for h in "${HOSTS[@]}"; do
        scontrol show node "${h}" | tr '\n' ' ' | sed -E 's/.*NodeName=([^ ]+).*CPUAlloc=([0-9]+).*CPUTot=([0-9]+).*CPULoad=([^ ]+).*/\1: \2 of \3 cores allocated, load \4\n/'
    done
}
node_state start

MPI_COMMON="--bind-to core --report-bindings"
mpi_flags() {   # MPI NODES
    case $1 in
        # asked for by name, so that a run fails instead of falling back to TCP
        ucx) echo "--mca pml ucx" ;;
        ob1) (( $2 == 1 )) || { echo "ob1 is only for runs on one node" >&2; return 1; }
             echo "--mca pml ob1 --mca btl self,vader --mca btl_vader_single_copy_mechanism none" ;;
        *) echo "unknown MPI setup $1 (use ucx or ob1)" >&2; return 1 ;;
    esac
}
map_flags() {   # P NODES PLACEMENT
    local P=$1 n=$2 k hosts="" i
    (( n >= 1 && n <= NNODES )) || { echo "needs ${n} nodes, the job has ${NNODES}" >&2; return 1; }
    (( P % n == 0 )) || { echo "P=${P} is not a multiple of ${n} nodes" >&2; return 1; }
    k=$(( P / n ))
    (( k <= SLOTS )) || { echo "${k} ranks per node, the job has ${SLOTS} cores per node" >&2; return 1; }
    for (( i = 0; i < n; i++ )); do hosts+="${hosts:+,}${HOSTS[i]}:${SLOTS}"; done
    case $3 in
        halves)  if   (( k == 1 ));     then echo "--host ${hosts} --map-by ppr:1:node"
                 elif (( k % 2 == 0 )); then echo "--host ${hosts} --map-by ppr:$(( k / 2 )):socket"
                 else echo "halves needs an even number of ranks per node, not ${k}" >&2; return 1; fi ;;
        compact) (( n == 1 )) || { echo "compact is only for runs on one node" >&2; return 1; }
                 echo "--host ${hosts} --map-by core" ;;
        *) echo "unknown placement $3 (use halves or compact)" >&2; return 1 ;;
    esac
}

# The run list was written just before sbatch: wait until this node sees all of it (see run_list.sbatch).
count_runs() { grep -c -v -E '^[[:space:]]*(#|$)' "${RUNS}" 2> /dev/null || true; }
for (( waited = 0; waited < 60; waited++ )); do
    seen=$(count_runs)
    (( ${seen:-0} > 0 )) && [[ -z ${NRUNS:-} || ${seen} -ge ${NRUNS} ]] && break
    sleep 1
done
echo "run list: ${RUNS} (${seen} runs)"

ran=0 failed=0
while read -r -u 3 row n place mpi P N bin args; do
    [[ -z ${row} || ${row} == \#* ]] && continue
    ran=$((ran + 1))
    echo "=== $(date +%T) ${row} P=${P} N=${N} nodes=${n} ${place} ${mpi}: ${bin} ${args}"
    if ! map=$(map_flags "${P}" "${n}" "${place}") || ! mpi_opt=$(mpi_flags "${mpi}" "${n}"); then
        echo "FAILED: ${row} P=${P} N=${N}: invalid run, see above"; failed=$((failed + 1)); continue
    fi
    # shellcheck disable=SC2086   # flags and args are meant to be split into words
    timeout --kill-after=30 "${RUN_TIMEOUT}" mpirun ${mpi_opt} ${MPI_COMMON} ${map} -np "${P}" "${bin}" ${args} < /dev/null \
        || { echo "FAILED: ${row} P=${P} N=${N} nodes=${n} (exit $?), see above"; failed=$((failed + 1)); }
done 3< "${RUNS}"
node_state end

(( ran > 0 )) || { echo "NO RUNS: the run list ${RUNS} was empty for this job" >&2; exit 1; }
echo "done: ${ran} runs, ${failed} failed"
(( failed == 0 ))   # a job with failed runs must not look successful
