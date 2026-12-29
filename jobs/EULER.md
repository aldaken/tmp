# Multi-node runs on Euler

The student cluster allows one node per job, so the plan's "several nodes" rows run on ETH's Euler cluster.
Its CPUs differ, so **times from the two clusters are never compared directly**. Every multi-node time is
compared with a one-node run *on Euler*, and the clusters are linked by ratios and by the model (T14).

| Comparison | Valid? |
|---|---|
| Euler, 1 node against 2 or 4 nodes, same P | yes: this is the multi-node result |
| ranking and ratios of methods and decompositions, across the clusters | yes, as trends |
| the model's error on each cluster | yes: does it carry over to other hardware? |
| student cluster against Euler, in ms | **no**: CPU, memory, MPI transport and network all differ |

## What differs from the student cluster

| | Student cluster | Euler |
|---|---|---|
| Node | 2 × 10-core Xeon E5-2630 v4, 2 × 25 MB L3 | 2 × 64-core EPYC 7763, 2 × 256 MiB L3 (32 MiB per 8 cores) |
| Between nodes | not possible | InfiniBand |
| MPI | Open MPI 4.1.6, vader without single copy | Open MPI 4.1.6, UCX |
| Compiler and flags | icx 2026.2, `-O3 -march=broadwell -fp-model=precise` | the same |
| Placement | `halves` | `halves` on every node |
| Buffer rotation (4 × the node's L3) | 200 MiB | 2 GiB: `--rot-k` 512, 8, 1 at N = 64, 256, 512 |
| Protocol | 20 warm-up + 5 × 20 runs, 3 jobs | the same (exceptions as in WORKPLAN.md), but 532 warm-up runs at N = 64, see below |

Limits of the guest account (`public`): 48 cores and 128 GiB in use at once, no GPUs. Nodes are shared with
other users; the job log records how busy each node was at the start and at the end.

**Warm-up at N = 64.** With 512 buffer sets and 20 + 100 runs, every timed run sent from a buffer that had never
been used. Between nodes that made M1 and M2 80 to 160 times slower (P = 16: 38 ms instead of 0.46 ms for M1). A
warm-up over all sets (512 + 20) removes it; one-node times do not change beyond noise. The likely reason is that
UCX registers a buffer with the InfiniBand card on first use; we did not test that separately. The first jobs' rows
without the longer warm-up are kept in `Results/euler/superseded_N64_short_warmup/` and are not used.

## Set up, once

Euler is reachable from the ETH network or VPN only.

```bash
# on Euler, in the repository
tools/install.sh download                                         # login node, 0.8 GB
sbatch -A public --ntasks=4 --mem-per-cpu=4G tools/install.sh     # install-<job>.log must end with "check passed"
source tools/env.sh
make -C Source redist && make -C microbenchmarks && make -C Personal/vatsal/t9_fft fft3d
```

`tools/site.sh` detects the cluster and sets the folders; nothing has to be edited.

**Do not copy scripts to Euler while a job or an install that uses them is running**: bash reads a script while
it runs, and replacing the file stops it with "Stale file handle". From Windows, copy files with LF line endings.

## Run

```bash
DRY=1 jobs/euler_submit.sh redist2     # the runs and the sbatch command, submits nothing
jobs/euler_submit.sh redist2           # submits 3 jobs, which run one after the other
```

| Experiment | Job | Measures |
|---|---|---|
| `check` | 2 × 8 | a few short runs of everything: run this first |
| `bridge` | 1 × 16 | one node, P = 1, 4, 8, 16: the reference; at P = 16 also with the student cluster's MPI setup (`ob1`) |
| `micro` | 2 × 16 | ping-pong (same socket, across sockets, between nodes) and `copy_bw`: the model's α, β, γ |
| `redist2` | 2 × 16 | redistribution, P = 16 on 1 and 2 nodes |
| `pair2` | 2 × 16 | N = 512, P = 16 on 1 and 2 nodes, back to back, 6 short jobs spread over the day (`SPACING=3`) |
| `pair4` | 4 × 8 | the same for 2 and 4 nodes, 6 short jobs (`SPACING=2`) |
| `redist4` | 4 × 8 | redistribution, P = 8 on 1, 2, 4 nodes and P = 16 on 2, 4 nodes |
| `fft2`, `fft4` | 2 × 16, 4 × 8 | T9's FFT at 512³, P = 16: slab and 4 × 4 pencils, M1 and M3 |

- **Paired:** all layouts of a configuration run directly after one another in the same job, on the same nodes.
  Every second job runs the list backwards.
- **Order:** `check`, then `bridge` and `micro`. Commit the model's predictions for `redist2` and `redist4`
  **before** submitting them, as for T8 and T9.
- **Results:** `Results/euler/<experiment>/<row>.csv`, in the usual format. Column `nodes` is counted by the
  program itself, so it shows whether a run really was on that many nodes.

## Reading the results

More nodes at the same P also means more L3 and more memory bandwidth per rank. Pack and unpack can therefore
get *faster* on more nodes, and a total can hide a slower exchange. So:

- compare `exchange_us` and `pack_us + unpack_us` separately, not only `total_us`;
- `copy_bw` runs in the same jobs and layouts and shows how much of a change is memory, not network;
- M3 (datatypes) has no separate pack time, so for M3 use `copy_bw` and the model.

## Shared nodes: what counts as a result

Times of the same run differ by about 2× between jobs, also for plain memory copies, most likely because other
users load the same nodes. So we compare only within a job and report the median ratio and the range over jobs,
not absolute times. The rules for `pair2` (1 against 2 nodes, N = 512, P = 16) were written on 2026-12-29, before
its jobs ran:

1. **Main result:** for each method, the geometric mean over the 7 cases of `total_us`(2 nodes) / `total_us`(1 node),
   one value per job. If all 6 jobs are on the same side of 1, we report a difference (by chance: 2/64 ≈ 3% per
   method). Otherwise we report "no clear difference on shared nodes".
2. The earlier `redist2` jobs are shown next to it, but do not count towards the 6.
3. **Flag:** a pair is flagged if the `copy_bw` runs directly before and after it differ by more than 25%. The main
   result uses all pairs; we also give it without the flagged ones and say so if the answer changes.
4. Single cases are shown as they are. With 21 of them, about one in 32 would agree in all jobs by chance.

### FFT repeats

The first 3 `fft2` and 3 `fft4` jobs all ran between 02:05 and 02:30 in one night. So 6 more jobs of each are spread
over a day, with the same runs (`OUT=Results/euler/repeat SPACING=2 REPEATS=6 jobs/euler_submit.sh fft2`, and `fft4`).
Rules, written on 2026-12-29 before these jobs ran:

1. One value per job: the geometric mean of forward and backward, for 2 / 1 nodes, 4 / 2 nodes and pencil / slab,
   each with M1 and M3. A difference is reported only if all 6 new jobs are on the same side of 1.
2. The first 3 jobs are shown next to them, but do not count towards the 6.

### `pair4`: 2 against 4 nodes

Redistribution on 2 against 4 nodes had only the 3 `redist4` jobs. All agreed that 4 nodes are faster, but so did the
first 3 FFT jobs, and their repeats did not confirm it. So `pair4` measures it like `pair2`, with 6 new jobs. The rules
of `pair2` apply unchanged, with `total_us`(4 nodes) / `total_us`(2 nodes); the `redist4` jobs are shown next to it, but
do not count. Written on 2026-12-29, before the jobs ran.
