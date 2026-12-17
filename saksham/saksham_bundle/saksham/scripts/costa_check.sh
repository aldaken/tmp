#!/bin/bash
#SBATCH --job-name=saksham-costachk
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-socket=8
#SBATCH --gpus=4
#SBATCH --time=00:10:00
#SBATCH --output=eval/logs/costachk_%j.out
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1
echo "host=$(hostname) job=${SLURM_JOB_ID}"
make -B costa >/dev/null || { echo BUILD FAILED; exit 1; }
F="--oversubscribe --mca btl_vader_single_copy_mechanism none --bind-to core"
rm -f eval/costa_check.csv
for spec in "2 1,2" "4 2,2" "8 2,4" "16 4,4" "16 2,8" "16 8,2"; do set -- $spec
  for N in 16 64; do
    mpirun $F -np $1 bin/redist_yz_costa --case ypencil_zpencil --method costa -N $N --pgrid $2 --warmup 1 --iters 3 --id CHK --csv eval/costa_check.csv 2>&1 | grep -iE "error|abort|COSTA layout" | head -3
  done
done
mpirun $F -np 16 bin/redist_yz_costa --case block_zslab --method costa -N 64 --warmup 1 --iters 3 --id CHK --csv eval/costa_check.csv 2>&1 | grep -iE "error|abort" | head -3
echo "=== results"; cut -d, -f2,3,4,5,6,12,21 eval/costa_check.csv
