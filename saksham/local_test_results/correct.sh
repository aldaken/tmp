cd /work
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
rm -f test/correct.csv; mkdir -p test
run() { # P N case method extra...
  P=$1 N=$2 c=$3 m=$4; shift 4
  out=$(mpirun $F -np $P bin/redist_yz --case $c --method $m -N $N "$@" --warmup 1 --iters 3 --id T --csv test/correct.csv 2>&1); rc=$?
  ok=$(echo "$out" | tail -1 | cut -d, -f21)
  printf "%-16s %-10s P=%-2s N=%-3s %-18s rc=%s correct=%s\n" $c $m $P $N "$*" $rc "$ok"
  [ $rc -ne 0 ] && echo "$out" | tail -5
}
for m in alltoallw alltoallv p2p; do
  for spec in "1 1,1" "2 2,1" "2 1,2" "4 2,2" "4 4,1" "4 1,4" "8 2,4" "8 4,2" "16 4,4" "16 2,8" "16 8,2"; do
    set -- $spec; run $1 48 ypencil_zpencil $m --pgrid $2
  done
  run 16 64 ypencil_zpencil $m          # default grid
  for spec in "1 1,1,1" "2 2,1,1" "4 2,2,1" "8 2,2,2" "16 2,2,4" "16 4,2,2" "16 1,4,4" "16 4,4,1"; do
    set -- $spec; run $1 64 block_zslab $m --grid $2
  done
  run 16 64 block_zslab $m            # default grid
  run 6 24 block_zslab $m --grid 1,2,3  # non power of 2
done
# bad inputs should abort cleanly
echo "--- expected failures"
run 4 50 ypencil_zpencil alltoallw --pgrid 4,1 ; run 4 48 block_zslab alltoallw --grid 3,1,1; run 2 48 ypencil_zpencil library
