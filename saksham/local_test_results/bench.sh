cd /work
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
mkdir -p test; rm -f test/bench.csv test/bench_raw.csv
r() { mpirun $F -np $1 bin/redist_yz --case $2 --method $3 -N $4 "${@:5}" --warmup 10 --iters 50 --placement 1node --csv test/bench.csv --raw test/bench_raw.csv >/dev/null 2>&1 || echo "FAIL $*"; }
for N in 64 128 256; do for m in alltoallw alltoallv p2p; do
  r 4 ypencil_zpencil $m $N --pgrid 2,2 --id P15
  r 16 ypencil_zpencil $m $N --pgrid 4,4 --id P15
  r 16 ypencil_zpencil $m $N --pgrid 2,8 --id P19
  r 16 ypencil_zpencil $m $N --pgrid 8,2 --id P20
  r 4 block_zslab $m $N --id B11
  r 8 block_zslab $m $N --id B11
  r 16 block_zslab $m $N --id B11
done; done
echo done
