#!/bin/bash
# submit.sh - run any MPI binary on the student cluster.
# Usage:   ./submit.sh <nodes> <ranks-per-node> <minutes> <binary> [args...]
# Example: ./submit.sh 2 16 30 ./Prathamesh/pingpong/pingpong -m 8 -M 67108864
#          ./submit.sh 1 4  10 ./djordje/p11_pencil_y_to_z_m1 -N 256
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,4p' "$0"; exit 1; }
NODES=$1 TPN=$2 MIN=$3; shift 3

# Uncomment + edit if your cluster needs a module (e.g. openmpi):
# SETUP=". /etc/profile.d/modules.sh; module add openmpi"
SETUP=""

# Course tag: dphpc (or dphpc_4gpu if you need 4 GPUs)
ACCOUNT=dphpc

BIN=$(basename "$1")
NTASKS=$((NODES * TPN))

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=$BIN
#SBATCH --nodes=$NODES
#SBATCH --ntasks=$NTASKS          # explicit total: without it Slurm defaults to 1 and "Task count invalid" results
#SBATCH --ntasks-per-node=$TPN    # tells Slurm how to spread the tasks across the nodes
#SBATCH --time=$MIN
#SBATCH --account=$ACCOUNT
#SBATCH --output=slurm-%j.out
#SBATCH --exclusive

set -euo pipefail
$SETUP
# --oversubscribe: Open MPI miscounts slots inside Slurm and refuses to launch without it
# args are expanded here (submit time) and baked in: slurm runs the script with no args, so "\$@" would be empty
# -- before "\$@": keeps the binary's own flags (e.g. -N 256) from being eaten by mpirun/srun
mpirun --oversubscribe -np $NTASKS -- $(printf '%q ' "$@")
EOF
