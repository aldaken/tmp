#!/bin/bash
# Slab -> pencil (X01-X03) on the D-INFK student cluster: one node, P = 4 and 16,
# N = 64 ... 1024, methods M1, M2, M3. Every run checks every element first.
#
# Submit from this folder (Personal/prathamesh/slab2pencil):
#   sbatch run_cluster.sh
#   NS=64,128 sbatch run_cluster.sh            only some sizes
#
# Results always live in results/ and hold the latest complete run only:
#   results/X_P<P>_pinned1.csv, X_P<P>_pinned2.csv, X_P<P>_unpinned1.csv
# The job writes to results.new/ and replaces results/ at the end, unless a run
# failed. The log goes to slab2pencil.log, overwritten by every run.
#
# The plan runs X01-X03 on several nodes; this cluster allows one node per job,
# so these are 1-node numbers: all traffic is copying inside one machine.
#
# Optional environment variables:
#   NS            cube sizes, comma-separated (default 64,128,256,512,1024)
#   PS            rank counts, space-separated (default "4 16"; squares for a square grid)
#   S2P_ARGS      extra arguments for ./slab2pencil (e.g. "-r grouped", "-s 100")
#   RUNS          passes over all sizes, in order (default "pinned pinned unpinned").
#                 pinned: rank i on the job's i-th core, filling the first socket
#                 before the second, so every run places ranks the same way.
#                 unpinned: Open MPI's default here (no binding), for comparison.
#   MPIRUN_FLAGS  flags for mpirun (default below)
#
# Memory: slab, pencil and send buffer are each one full cube in total, so
# 3 x 8 B x N^3 = 24 GiB at N = 1024; the 16-core job has 96 GB.
#
#SBATCH --job-name=slab2pencil
#SBATCH --account=dphpc_4gpu
#SBATCH --gpus=4                # dphpc_4gpu gives 16 cores with 4 GPUs, as jobs/submit.sh asks
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --time=00:45:00
#SBATCH --output=slab2pencil.log    # overwritten by every run, like results/

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f slab2pencil.c ]] || { echo "error: submit from Personal/prathamesh/slab2pencil"; exit 1; }

# Same flags as jobs/run_list.sbatch, plus --report-bindings (see ../pingpong/run_cluster.sh).
MPIRUN_FLAGS=${MPIRUN_FLAGS:-"--oversubscribe --mca btl_vader_single_copy_mechanism none --report-bindings"}
# Unpinned ranks land on either socket at random, which moved the ping-pong's bandwidth
# by 20-40% between jobs (../pingpong/README.md). Pinning makes placement repeatable.
PIN_FLAGS="--map-by core --bind-to core:overload-allowed"
RUNS=${RUNS:-"pinned pinned unpinned"}
NS=${NS:-64,128,256,512,1024}
PS=${PS:-"4 16"}
S2P_ARGS=${S2P_ARGS:-}
NTASKS=${SLURM_NTASKS:-4}
OUT=results.new
FAILED=0

echo "host=$(hostname) cores=$(nproc 2>/dev/null || echo ?) tasks=${NTASKS} job=${SLURM_JOB_ID:-local}"
echo "cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p')"
echo "sockets=$(lscpu 2>/dev/null | sed -n 's/^Socket(s): *//p')" \
     "$(lscpu 2>/dev/null | grep -E '^NUMA node[0-9]+ CPU' | tr -s ' ' | paste -sd ';' -)"
echo "cpus allowed for this job: $(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
echo "mpirun flags: ${MPIRUN_FLAGS}"

make -s slab2pencil
rm -rf "${OUT}"
mkdir -p "${OUT}"

n_pinned=0; n_unpinned=0
for kind in ${RUNS}; do
    case ${kind} in                                     # name: pinned1, pinned2, unpinned1, ...
        pinned)   n_pinned=$(( n_pinned + 1 )); name=pinned${n_pinned}
                  flags="${MPIRUN_FLAGS} ${PIN_FLAGS}"; pinned=1 ;;
        unpinned) n_unpinned=$(( n_unpinned + 1 )); name=unpinned${n_unpinned}
                  flags="${MPIRUN_FLAGS}"; pinned=0 ;;
        *) echo "error: RUNS may only contain pinned and unpinned"; exit 1 ;;
    esac
    for P in ${PS}; do
        (( P <= NTASKS )) || { echo "skip P=${P}: this job has ${NTASKS} tasks"; continue; }
        echo "=== ${name}: P=${P}, N=${NS} $(date +%T)"
        # shellcheck disable=SC2086   # flags and args are meant to be split into words
        {   # first line of the CSV: how this was run, so a result file explains itself
            echo "# job=${SLURM_JOB_ID:-local} host=$(hostname -s) pinned=${pinned} run=${name} mpirun ${flags}"
            mpirun ${flags} -np "${P}" ./slab2pencil -n "${NS}" ${S2P_ARGS} < /dev/null
        } > "${OUT}/X_P${P}_${name}.csv" || { echo "FAILED: ${name} P=${P}, see above"; FAILED=1; }
    done
done
if (( FAILED )); then
    echo "Some runs failed: kept the previous results/; this run's output is in ${OUT}/"
    exit 1
fi
rm -rf results
mv "${OUT}" results
echo "=== done $(date +%T). Results in results/ (job ${SLURM_JOB_ID:-local})."
echo "Sheet, rows X01-X03: exchange_us at N=256, P=16 (X01 = M1, X02 = M2, X03 = M3)."
