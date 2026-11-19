# Ping-pong: measuring α and β (Person 5, shared task)

Part of [`Prathamesh/`](../README.md).

Measures the two numbers in the α-β model, `time = α + β × bytes`, for the
'Alpha-beta model' sheet of the DPHPC Redistribution Benchmark Plan.

## Files
- `pingpong.c`: MPI benchmark. Ranks r and r+P/2 form a pair; all pairs run
  at once. P=2 is classic ping-pong; P=2k with k ranks per node measures the
  bandwidth each rank gets when k ranks share a network card.
- `fit.py`: fits α (from small messages) and β (from large messages),
  prints bandwidth = 1/β and the break-even message size, and plots
  measured vs model.
- `run_cluster.sh`: Slurm job running in-node, cross-node 1 pair, and
  cross-node k = 2, 4, 8, 16 pairs.
- `Makefile`: `make` builds; `make test` runs a quick local check.

## Quick start
    make test                      # laptop sanity check (2 and 4 ranks)
    sbatch run_cluster.sh          # on the cluster, after editing #SBATCH lines

## Options
    ./pingpong -m 8 -M 67108864 -s 50 -w 10
    -m/-M  smallest/largest message in bytes (doubles each step)
    -s     timed samples per size (median reported)   -w  warm-up samples

## Reading the output
- Each CSV starts with `#` lines listing the host of every rank. Check that
  `cross_node_pairs` equals `pairs` for the cross-node runs.
- `oneway_us_median`: median over pairs of each pair's median one-way time.
- `oneway_us_worst_pair`: slowest pair (a collective waits for it).
- `bw_GBps_aggregate`: total bytes moved by all pairs ÷ slowest pair time.
- `p25/p75_pair0`: spread for pair 0 only.

## What goes into the sheet
- Calculator `B12` (α, µs) and `B13` (bandwidth, GB/s): use the cross-node
  fit at the ranks-per-node your experiments actually use, not the 1-pair
  best case.
- Keep the in-node fit too: it explains the "1 node vs several nodes" analysis.
- Where the measured curve leaves the model line (e.g. a cache bump for
  mid-size in-node messages) is a result for the "α-β model fit" analysis.
