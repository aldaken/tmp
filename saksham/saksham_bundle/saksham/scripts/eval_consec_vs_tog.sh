#!/bin/bash
#SBATCH --job-name=saksham-cvt
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-socket=8
#SBATCH --gpus=4
#SBATCH --time=00:30:00
#SBATCH --output=eval/logs/cvt_%j.out
# Same node, same job: every method at P = 16 with two placements, alternated run by run.
#   consec   : ranks 0-7 socket 0, 8-15 socket 1 for all methods          -> eval/job_<id>/
#   together : exchange groups kept on one socket (P15_/P17_together)      -> eval/cmp_<id>/
cd "${SLURM_SUBMIT_DIR}"
C=eval/job_${SLURM_JOB_ID}; T=eval/cmp_${SLURM_JOB_ID}; mkdir -p $C $T eval/logs
echo "host=$(hostname) job=${SLURM_JOB_ID} date=$(date -Is)"
make -B bin/redist_yz bin/copy_bw >/dev/null && make -B lib >/dev/null || { echo "BUILD FAILED"; exit 1; }
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
idof() { case $1 in alltoallv) echo YZ-M1;; p2p) echo YZ-M2;; alltoallw) echo P15;; library) echo P17;; esac; }
run() { # method N placement-tag rankfile outdir
  local m=$1 N=$2 tag=$3 rf=$4 out=$5 bin=bin/redist_yz it=50
  [ $m = library ] && bin=bin/redist_yz_lib; [ $N -le 64 ] && it=200
  echo "=== $tag $(idof $m) N=$N"
  mpirun $F --rankfile $rf --report-bindings -np 16 $bin --case ypencil_zpencil --method $m -N $N --pgrid 4,4 \
      --warmup 10 --iters $it --id $(idof $m) --placement 1node-$tag \
      --csv $out/results.csv --raw $out/raw.csv --setup $out/setup.csv 2>&1 >/dev/null \
    | python3 socket/check_bindings.py ${rf}.plan || echo "FAILED run"
}
CON=socket/rankfiles/P17_together
for N in 16 32 64 128 256 512; do
  for m in alltoallv p2p alltoallw library; do
    TOGRF=socket/rankfiles/P15_together; [ $m = library ] && TOGRF=socket/rankfiles/P17_together
    run $m $N consec $CON $C
    run $m $N together-samejob $TOGRF $T
  done
  mpirun $F --rankfile $CON -np 16 bin/copy_bw -N $N --csv $C/copy.csv --placement 1node-consec
  mpirun $F --rankfile socket/rankfiles/P15_together -np 16 bin/copy_bw -N $N --csv $T/copy.csv --placement 1node-together-samejob
done
echo "=== correctness"; cat $C/results.csv $T/results.csv | cut -d, -f21 | sort | uniq -c
echo "=== done $(date -Is)"
