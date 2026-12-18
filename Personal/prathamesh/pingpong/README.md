# Ping-pong: measuring α and β (Person 5, shared task)

Part of [`Personal/prathamesh/`](../README.md).

Measures the two numbers in the α-β model, `time = α + β × bytes`, for the
'Alpha-beta model' sheet of the DPHPC Redistribution Benchmark Plan.

## What it can measure on the student cluster

The D-INFK student cluster allows one node per job (`MaxNodes=1` on every
partition) and at most 16 cores. So both ranks of every pair sit on the
same node, and α and β describe copying through shared memory, not the
network. That is still the cost every 1-node experiment pays. Network α and
β need a machine that allows multi-node jobs; `pingpong.c` already supports
that (see "Pairing" below) once one is available.

## Files
- `pingpong.c`: MPI benchmark. Ranks r and r+P/2 form a pair; all pairs run
  at once. P=2 is classic ping-pong; P=2k measures the bandwidth each pair
  gets while k pairs copy at the same time.
- `fit.py`: fits α (from small messages) and β (from large messages),
  prints bandwidth = 1/β and the break-even message size, and plots
  measured vs model. With the raw samples (`-r`), it adds 95% confidence
  intervals for α, the bandwidth and every point (error bars).
- `run_cluster.sh`: Slurm job for the student cluster, all in one node:
  1, 2, 4, 8 pairs unpinned, then the same pinned so that every pair is on
  one socket (`samesocket`) or split across both (`crosssocket`), then the
  fit (if numpy is installed there). The log records which core every rank
  ran on.
- `Makefile`: `make` builds; `make test` runs a quick local check.

## Quick start
    make test                       # laptop sanity check (2 and 4 ranks)
    sbatch run_cluster.sh           # student cluster, from this folder

`run_cluster.sh` asks for the 16-core account (`dphpc_4gpu`, 4 GPUs) like
`jobs/submit.sh`, so up to 8 pairs fit. The run takes a few minutes. Other
options:

    sbatch --account=dphpc --gpus=1 --ntasks=4 run_cluster.sh   # 4-core account: 1, 2 pairs
    sbatch --nodelist=<node> run_cluster.sh                     # request a machine (not always honoured)
    PINGPONG_ARGS="-s 100" sbatch run_cluster.sh                # more samples per size

Results go to `results/`, which always holds the latest complete run only:
the job writes to `results.new/` and replaces `results/` at the end, unless a
run failed (then the old `results/` stays). Each CSV's first line names the
job and host. One CSV per run, its raw samples under `results/raw/` (same
name), and a fit and plot per set:

| Set | CSVs | Fit and plot |
|---|---|---|
| unpinned | `intranode_<k>pairs.csv` | `fit_unpinned.txt`, `unpinned.png` |
| pinned, pairs on one socket | `intranode_<k>pairs_samesocket.csv` | `fit_samesocket.txt`, `samesocket.png` |
| pinned, pairs across sockets | `intranode_<k>pairs_crosssocket.csv` | `fit_crosssocket.txt`, `crosssocket.png` |

The log goes to `pingpong.log`, also overwritten by every run. The current
`results/` is job 4397 (studgpu-node18), the first with raw samples and
confidence intervals; the previous run was job 3960 (studgpu-node06, same CPU).

**Sockets matter.** The cluster's machines have two CPU sockets, and a pair
split across them is slower: one pair gets 4.3–4.9 GB/s on one socket and
3.5–3.7 GB/s across (jobs 4397 and 3960), and with 8 pairs at once 4.3 GB/s
each on one socket but only 1.26 GB/s across. With `--oversubscribe`, Open MPI does not pin ranks to
cores, so unpinned ranks land on either side at random: in earlier unpinned
jobs, the bandwidth per pair with 8 pairs ranged from 1.6 to 3.7 GB/s. Use
the pinned numbers.

## Options
    ./pingpong -m 8 -M 67108864 -s 50 -w 10 [-r raw.csv]
    -m/-M  smallest/largest message in bytes (doubles each step)
    -s     timed samples per size (median reported)   -w  warm-up samples
    -r     also write every timed sample (pair,bytes,sample,oneway_us) to this file

## Reading the output
- Each CSV starts with `#` lines listing the host of every rank.
  `cross_node_pairs` is 0 on the student cluster.
- `oneway_us_median`: median over pairs of each pair's median one-way time.
- `oneway_us_worst_pair`: slowest pair (a collective waits for it).
- `bw_GBps_aggregate`: total bytes moved by all pairs ÷ slowest pair time.
- `p25/p75_pair0`: spread for pair 0 only.

## Confidence intervals
`fit.py` reads the raw samples from `raw/<CSV name>` next to each CSV
(`--raw-dir` to change). It resamples each pair's samples with replacement,
redoes the median over pairs and both fits 1000 times (a bootstrap, fixed
seed), and reports the middle 95% as the interval for α, the bandwidth and
every plotted point. The intervals cover the noise within one job only: a
different job, machine or rank placement can move the numbers further, as
the unpinned runs showed.

Jobs 4397 and 3960 (two machines) show both sides of this. With 4 and 8
pairs, the bandwidths agree within 1–2% and the intervals are ±0.1–1%. With
1 pair on one socket, job 4397 gives 4.30 GB/s (95% CI 3.73–4.43) against
4.94 in job 3960: at 16 MiB the two buffers (32 MiB) just exceed the
socket's 25 MB L3, and the samples switch between about 3 ms and 8–10 ms.

## What goes into the sheet
- Calculator `B12` (α, µs) and `B13` (bandwidth, GB/s): use the fit with
  k = P/2 pairs for the experiment's P (e.g. 8 pairs for P = 16), not the
  1-pair best case. Note in the sheet that these are in-node numbers.
- Where the measured curve leaves the model line (e.g. a cache bump for
  mid-size messages) is a result for the "α-β model fit" analysis.

## Pairing on a multi-node machine
Launch 2k ranks on two nodes with k ranks per node, filling one node before
the next (block distribution): ranks 0…k−1 land on node A and k…2k−1 on
node B, so every pair crosses the network. Check that `cross_node_pairs`
equals `pairs` in the CSV header.
