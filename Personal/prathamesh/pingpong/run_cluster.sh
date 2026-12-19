#!/bin/bash
# Ping-pong on the D-INFK student cluster: 1, 2, 4, 8 pairs inside one node.
#
# Submit from this folder (Personal/prathamesh/pingpong):
#   sbatch run_cluster.sh                                       16-core job, up to 8 pairs
#   sbatch --account=dphpc --gpus=1 --ntasks=4 run_cluster.sh   4-core account: 1 and 2 pairs
#   sbatch --nodelist=<node> run_cluster.sh                     same machine as other results
#
# The cluster allows one node per job (MaxNodes=1 on every partition), so every
# pair is inside one node: this measures copying through shared memory, not
# the network. Jobs share machines with other users, so repeat the run in a
# few jobs before trusting one result.
#
# Optional environment variables:
#   PINGPONG_ARGS  extra arguments for ./pingpong (e.g. "-s 100")
#   MPIRUN_FLAGS   flags for mpirun (default below)
#
#SBATCH --job-name=pingpong
#SBATCH --account=dphpc_4gpu
#SBATCH --gpus=4                # dphpc_4gpu gives 16 cores with 4 GPUs, as jobs/submit.sh asks
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --time=00:10:00
#SBATCH --output=pingpong.log    # overwritten by every run, like results/

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f pingpong.c ]] || { echo "error: submit from Personal/prathamesh/pingpong"; exit 1; }

# Same flags as jobs/run_list.sbatch, plus --report-bindings:
#   --oversubscribe: Open MPI miscounts the job's slots and refuses to start without it
#   btl_vader_single_copy_mechanism none: the in-node copy path (CMA) is not permitted
#     here; without this, large messages log errors and fall back, distorting timings
#   --report-bindings: write which cores every rank was bound to into the log
MPIRUN_FLAGS=${MPIRUN_FLAGS:-"--oversubscribe --mca btl_vader_single_copy_mechanism none --report-bindings"}
PINGPONG_ARGS=${PINGPONG_ARGS:-}
NTASKS=${SLURM_NTASKS:-2}
# Results always live in results/ and hold the latest complete run only. This run
# writes to results.new/ and replaces results/ at the end, unless a run failed.
OUT=results.new
FAILED=0
HEADER="# job=${SLURM_JOB_ID:-local} host=$(hostname -s)"   # first line of every CSV

echo "host=$(hostname) cores=$(nproc 2>/dev/null || echo ?) tasks=${NTASKS} job=${SLURM_JOB_ID:-local}"
echo "cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p')"
echo "sockets=$(lscpu 2>/dev/null | sed -n 's/^Socket(s): *//p')" \
     "$(lscpu 2>/dev/null | grep -E '^NUMA node[0-9]+ CPU' | tr -s ' ' | paste -sd ';' -)"
echo "cpus allowed for this job: $(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
echo "mpirun flags: ${MPIRUN_FLAGS}"

make -s pingpong
rm -rf "${OUT}"
mkdir -p "${OUT}/raw"    # every timed sample, for fit.py's confidence intervals

# Unpinned runs (Open MPI's default here: no binding). k pairs = 2k ranks, all on
# this node. k = 1 gives the classic alpha and beta; larger k shows how much
# bandwidth each pair gets while others copy at the same time. Kept to compare
# with the pinned runs below and with other unpinned experiment runs.
for k in 1 2 4 8; do
    (( 2 * k <= NTASKS )) || break
    echo "=== ${k} pair(s), unpinned"
    # shellcheck disable=SC2086   # flags and args are meant to be split into words
    { echo "${HEADER} pinned=0"
      mpirun ${MPIRUN_FLAGS} -np $(( 2 * k )) ./pingpong ${PINGPONG_ARGS} \
          -r "${OUT}/raw/intranode_${k}pairs.csv" < /dev/null
    } > "${OUT}/intranode_${k}pairs.csv" \
        || { echo "FAILED: ${k} pair(s), see above"; FAILED=1; }
done

# Pinned runs, 1 to 8 pairs. The machine has two CPU sockets; a pair whose ranks sit
# on different sockets copies over the link between them, and unpinned ranks land on
# either side at random. So pin them, both ways:
#   samesocket   both ranks of every pair on one socket. Up to half the job's cores:
#                fill cores in order (all pairs on the first socket). Beyond that:
#                alternate sockets, so pair (r, r+k) shares one (needs k even).
#   crosssocket  ranks 0..k-1 on one socket, k..2k-1 on the other: every pair crosses
for k in 1 2 4 8; do
    (( 2 * k <= NTASKS )) || break
    for place in samesocket crosssocket; do
        if [[ ${place} == crosssocket ]]; then map="--map-by ppr:${k}:socket"
        elif (( 2 * k <= NTASKS / 2 )); then map="--map-by core"
        else map="--map-by socket"
        fi
        echo "=== ${k} pair(s), ${place}"
        # shellcheck disable=SC2086
        { echo "${HEADER} pinned=1 ${map}"
          mpirun ${MPIRUN_FLAGS} ${map} --bind-to core:overload-allowed -np $(( 2 * k )) \
              ./pingpong ${PINGPONG_ARGS} -r "${OUT}/raw/intranode_${k}pairs_${place}.csv" < /dev/null
        } > "${OUT}/intranode_${k}pairs_${place}.csv" \
            || { echo "FAILED: ${k} pair(s) ${place}, see above"; FAILED=1; }
    done
done

if (( FAILED )); then
    echo "Some runs failed: kept the previous results/; this run's output is in ${OUT}/"
    exit 1
fi
rm -rf results
mv "${OUT}" results
cd results

# Fit here if numpy is installed; otherwise fit on your own machine.
if python3 -c 'import numpy' 2>/dev/null; then
    has_mpl=0; python3 -c 'import matplotlib' 2>/dev/null && has_mpl=1
    for set in pairs samesocket crosssocket; do        # unpinned, then the two pinned sets
        name=${set/pairs/unpinned}
        plot=(); (( has_mpl )) && plot=(--plot "${name}.png")
        python3 ../fit.py intranode_*${set}.csv ${plot[@]+"${plot[@]}"} | tee "fit_${name}.txt"
    done
else
    echo "numpy not found here. Copy results/ to your machine and run, inside it, for each set:"
    echo "  python3 ../fit.py intranode_*pairs.csv       --plot unpinned.png    > fit_unpinned.txt"
    echo "  python3 ../fit.py intranode_*samesocket.csv  --plot samesocket.png  > fit_samesocket.txt"
    echo "  python3 ../fit.py intranode_*crosssocket.csv --plot crosssocket.png > fit_crosssocket.txt"
fi
echo "results in results/ (job ${SLURM_JOB_ID:-local})"
