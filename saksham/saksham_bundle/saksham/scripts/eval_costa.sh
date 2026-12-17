#!/bin/bash
#SBATCH --job-name=saksham-costa
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-socket=8
#SBATCH --gpus=4
#SBATCH --time=01:00:00
#SBATCH --output=eval/logs/costa_%j.out
# M1, M2, M3 and COSTA (M4) on one node, same boxes, same placement as the main figures:
# ranks 0 .. P/2-1 on socket 0, P/2 .. P-1 on socket 1, one core each.
#   vary_N : P = 16 (4 x 4), N = 16 .. 512        -> eval/costa_<id>/vary_N/
#   vary_P : N = 512, P = 2, 4, 8, 16 (default)   -> eval/costa_<id>/vary_P/
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1
D=eval/costa_${SLURM_JOB_ID}; mkdir -p $D/vary_N $D/vary_P eval/logs
echo "host=$(hostname) job=${SLURM_JOB_ID} date=$(date -Is)"
make -B bin/redist_yz >/dev/null && make -B costa >/dev/null || { echo "BUILD FAILED"; exit 1; }
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
idof() { case $1 in alltoallv) echo YZ-M1;; p2p) echo YZ-M2;; alltoallw) echo P15;; costa) echo COSTA;; esac; }
grid() { case $1 in 2) echo 1,2;; 4) echo 2,2;; 8) echo 2,4;; 16) echo 4,4;; esac; }
run() { # method P N iters rankfile outdir
  local m=$1 P=$2 N=$3 it=$4 rf=$5 out=$6 bin=bin/redist_yz
  [ $m = costa ] && bin=bin/redist_yz_costa
  echo "=== $(idof $m) P=$P N=$N"
  mpirun $F --rankfile $rf --report-bindings -np $P $bin --case ypencil_zpencil --method $m -N $N --pgrid $(grid $P) \
      --warmup $(( it >= 50 ? 10 : 3 )) --iters $it --id $(idof $m) --placement 1node-half \
      --csv $out/results.csv --raw $out/raw.csv --setup $out/setup.csv 2>&1 >/dev/null \
    | python3 socket/check_bindings.py ${rf}.plan || echo "FAILED run"
}
for N in 16 32 64 128 256 512; do
  it=50; [ $N -le 64 ] && it=200
  for m in alltoallv p2p alltoallw costa; do run $m 16 $N $it eval/rankfiles/half_p16 $D/vary_N; done
done
for P in 2 4 8 16; do
  it=30; [ $P -le 4 ] && it=20
  for m in alltoallv p2p alltoallw costa; do run $m $P 512 $it eval/rankfiles/half_p$P $D/vary_P; done
done
echo "=== correctness"; cat $D/vary_N/results.csv $D/vary_P/results.csv | cut -d, -f21 | sort | uniq -c
echo "=== done $(date -Is)"
