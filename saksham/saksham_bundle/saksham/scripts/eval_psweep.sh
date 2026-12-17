#!/bin/bash
#SBATCH --job-name=saksham-psweep
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-socket=8
#SBATCH --gpus=4
#SBATCH --time=00:45:00
#SBATCH --output=eval/logs/psweep_%j.out
# N = 512, P = 2, 4, 8, 16, all methods, default near-square grid.
# Half partitioning: ranks 0 .. P/2-1 on socket 0 (cores 0..), ranks P/2 .. P-1 on socket 1 (cores 0..).
cd "${SLURM_SUBMIT_DIR}"
OUT=eval/psweep_${SLURM_JOB_ID}; mkdir -p "$OUT" eval/logs eval/rankfiles
echo "host=$(hostname) job=${SLURM_JOB_ID} date=$(date -Is)"
make -B bin/redist_yz bin/copy_bw >/dev/null && make -B lib >/dev/null || { echo "BUILD FAILED"; exit 1; }
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
idof() { case $1 in alltoallv) echo YZ-M1;; p2p) echo YZ-M2;; alltoallw) echo P15;; library) echo P17;; esac; }
grid() { case $1 in 2) echo 1,2;; 4) echo 2,2;; 8) echo 2,4;; 16) echo 4,4;; esac; }
N=512
for P in 2 4 8 16; do
  RF=eval/rankfiles/half_p$P; : > $RF; : > $RF.plan; h=$((P / 2))
  for r in $(seq 0 $((P - 1))); do
    if [ $r -lt $h ]; then s=0; c=$r; else s=1; c=$((r - h)); fi
    echo "rank $r=+n0 slot=$s:$c" >> $RF; echo "$r $s" >> $RF.plan
  done
  for m in alltoallv p2p alltoallw library; do
    bin=bin/redist_yz; [ $m = library ] && bin=bin/redist_yz_lib
    it=30; [ $P -le 4 ] && it=20
    echo "=== $(idof $m) P=$P N=$N grid $(grid $P)"
    mpirun $F --rankfile $RF --report-bindings -np $P $bin --case ypencil_zpencil --method $m -N $N --pgrid $(grid $P) \
        --warmup 3 --iters $it --id $(idof $m) --placement 1node-half \
        --csv $OUT/results.csv --raw $OUT/raw.csv --setup $OUT/setup.csv 2>&1 >/dev/null \
      | python3 socket/check_bindings.py $RF.plan || echo "FAILED run"
  done
  mpirun $F --rankfile $RF -np $P bin/copy_bw -N $N --iters 20 --csv $OUT/copy.csv --placement 1node-half
done
echo "=== correctness"; cut -d, -f21 $OUT/results.csv | sort | uniq -c
echo "=== done $(date -Is)"
