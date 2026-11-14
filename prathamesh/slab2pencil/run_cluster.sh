#!/bin/bash
# Slab -> pencil (X01-X03) on the D-INFK student cluster: one node, P = 4 and 16,
# N = 64 ... 1024, methods M1, M2, M3. Every run checks every element first.
#
# Submit from this folder (prathamesh/slab2pencil):
#   sbatch run_cluster.sh
#   NS=64,128 sbatch run_cluster.sh            only some sizes
#
# The plan runs X01-X03 on several nodes; this cluster allows one node per job,
# so these are 1-node numbers: all traffic is copying inside one machine.
#
# Optional environment variables:
#   NS            cube sizes, comma-separated (default 64,128,256,512,1024)
#   PS            rank counts, space-separated (default "4 16"; squares for a square grid)
#   S2P_ARGS      extra arguments for ./slab2pencil (e.g. "-r grouped", "-s 100")
#   PIN           1 (default): pin rank i to the i-th core of the job, filling the
#                 first socket before the second, so every job places ranks the same
#                 way. 0: no pinning (Open MPI's default here), placement varies.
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
#SBATCH --output=slab2pencil_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f slab2pencil.c ]] || { echo "error: submit from prathamesh/slab2pencil"; exit 1; }

# Same flags as jobs/run_list.sbatch, plus --report-bindings (see ../pingpong/run_cluster.sh).
MPIRUN_FLAGS=${MPIRUN_FLAGS:-"--oversubscribe --mca btl_vader_single_copy_mechanism none --report-bindings"}
# Unpinned ranks land on either socket at random, which moved the ping-pong's bandwidth
# by 20-40% between jobs (../pingpong/README.md). Pinning makes placement repeatable.
PIN=${PIN:-1}
(( PIN )) && MPIRUN_FLAGS+=" --map-by core --bind-to core:overload-allowed"
NS=${NS:-64,128,256,512,1024}
PS=${PS:-"4 16"}
S2P_ARGS=${S2P_ARGS:-}
NTASKS=${SLURM_NTASKS:-4}
OUT=results_${SLURM_JOB_ID:-local}

echo "host=$(hostname) cores=$(nproc 2>/dev/null || echo ?) tasks=${NTASKS} job=${SLURM_JOB_ID:-local}"
echo "cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p')"
echo "sockets=$(lscpu 2>/dev/null | sed -n 's/^Socket(s): *//p')" \
     "$(lscpu 2>/dev/null | grep -E '^NUMA node[0-9]+ CPU' | tr -s ' ' | paste -sd ';' -)"
echo "cpus allowed for this job: $(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
echo "mpirun flags: ${MPIRUN_FLAGS}"

make -s slab2pencil
mkdir -p "${OUT}"

for P in ${PS}; do
    (( P <= NTASKS )) || { echo "skip P=${P}: this job has ${NTASKS} tasks"; continue; }
    echo "=== P=${P}, N=${NS} $(date +%T)"
    # shellcheck disable=SC2086   # flags and args are meant to be split into words
    {   # first line of the CSV: how this was run, so a result file explains itself
        echo "# job=${SLURM_JOB_ID:-local} host=$(hostname -s) pinned=${PIN} mpirun ${MPIRUN_FLAGS}"
        mpirun ${MPIRUN_FLAGS} -np "${P}" ./slab2pencil -n "${NS}" ${S2P_ARGS} < /dev/null
    } > "${OUT}/X_P${P}.csv" || echo "FAILED: P=${P} (exit $?), see above"
done
echo "=== done $(date +%T). Results in ${OUT}/."
echo "Sheet, rows X01-X03: exchange_us at N=256, P=16 (X01 = M1, X02 = M2, X03 = M3)."
