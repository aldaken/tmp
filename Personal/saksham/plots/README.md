# Figures: y-pencils → z-pencils on one cluster node (CPU)

Three analyses of M1–M4 for the y → z pencil redistribution: varying N, varying P, and the time breakdown. They
exist twice, once for each library used as M4:

| Folder | M4 | Figures and data |
|---|---|---|
| [2decomp/](2decomp/README.md) | 2DECOMP&FFT (`transpose_y_to_z`; the library chooses its own rank numbering) | `vary_N`, `vary_P`, `breakdown` (.png, .pdf, .csv) |
| [costa/](costa/README.md) | COSTA (`costa::transform`, given the same boxes as M1–M3) | `vary_N`, `vary_P`, `breakdown` (.png, .pdf, .csv) |

This README explains the methods and the 2DECOMP&FFT set; [costa/README.md](costa/README.md) explains the COSTA set.
Everything else is in [archive/](archive/README.md): the two explanatory diagrams (`methods_diagram`,
`data_division`, shown below) and the other experiments (scaling from P = 1, setup cost, efficiency, copy model,
socket placement, message size, reproducibility).

How to build and run the benchmark itself: [../saksham_bundle/saksham/README.md](../saksham_bundle/saksham/README.md).

Regenerate with `python Personal/saksham/plots/make_plots.py` (`2decomp/` and `costa/`) and
`python Personal/saksham/plots/make_plots.py --archive` (diagrams and archived figures); needs matplotlib + numpy.

**Values behind each figure:** in each set folder, `vary_N.csv` (24 rows: 6 sizes × 4 methods), `vary_P.csv`
(16 rows: 4 rank counts × 4 methods) and `breakdown.csv` (4 rows). They use the same format as `emit_csv()` in the team's `common.h`: the
same 24 columns (`id,case,method,N,P,from_grid,to_grid,placement,nodes,iters,pack_us,exchange_us,unpack_us,
total_us,total_ci_lo_us,total_ci_hi_us,exchange_ci_lo_us,exchange_ci_hi_us,max_bytes_per_rank,max_msgs_per_rank,
correct,backend,host,job`), times in µs with 3 decimals. Each row is copied unchanged from the benchmark's own output
in `cluster_results/`, so the files can be read by the same scripts as every other team CSV.

- Method names are the benchmark's: `alltoallv` = M1, `p2p` = M2, `alltoallw` = M3, `library` = M4 (ids `YZ-M1`,
  `YZ-M2`, `P15`, `P17`).
- `pack_us`, `exchange_us` and `unpack_us` are each the median over the runs, and `total_us` is the median of the
  per-run totals, so the phases do not add up exactly to the total (M1 at N = 512: 96.1 + 129.3 + 80.5 = 305.9 ms
  against a total of 279.7 ms).
- M3 and M4 report `pack_us` and `unpack_us` as 0 and the whole call as `exchange_us`, because their internal steps
  cannot be timed separately.

## The four methods

Each rank holds a y-pencil. A quarter of it stays on the rank and the rest goes to 3 partners. The part for each
partner is not contiguous in memory: at N = 512 it is 16,384 rows of 2 KB, spaced 8 KB apart.

- **M1 · Alltoallv + pack**: the code copies each partner's rows into a contiguous send buffer (pack).
  `MPI_Alltoallv` exchanges the buffers, and the code copies the received blocks into the output array (unpack).
- **M2 · Isend/Irecv + pack**: same pack and unpack as M1. The exchange is one `MPI_Isend`/`MPI_Irecv` pair per
  partner instead of one collective.
- **M3 · Alltoallw + datatypes** (row P15): one `MPI_Type_create_subarray` per partner describes where its rows lie.
  `MPI_Alltoallw` reads them directly from the input array and writes them directly into the output array. There is
  no pack or unpack in the code.
- **M4 · 2DECOMP&FFT** (row P17): the library's `transpose_y_to_z`. It packs into its own buffer (`mem_split_yz`).
  On CPU, `MPI_Alltoallv` then writes directly into the output array, so there is no unpack.

![How the tensor is divided in the y → z step](archive/data_division.png)

How the tensor is divided for N = 512, P = 16, grid 4 × 4, in blocks of 128³. Ranks 0, 4, 8, 12 form one exchange
group: they all own x 0–127, before and after. Rank 0's y-pencil is cut along y into 4 pieces, one for each group
member. Its z-pencil is assembled from 4 pieces stacked along z, one from each member.

![Rank 0's memory at every stage of each method](archive/methods_diagram.png)

The diagram follows one small example (2 ranks, N = 4, one x-slice) through each method, seen from rank 0. One cell
is one contiguous row of x values. The top shows which rows each rank owns before and after. Each panel shows one
method:
- the setup done once: counts and displacements, subarray datatypes, or `decomp_2d_init`;
- rank 0's memory at every stage: input, send buffer, shared memory to and from rank 1, receive buffer and output;
- one line per copy of one row;
- the exact calls with their arguments, and the number of row copies per step.

Rank 0 makes 28 row copies with M1/M2, 20 with M4 and 12 with M3. Two things the example shows:
- The rows rank 0 sends (blue) are scattered through its input. M1, M2 and M4 must pack them; M3 lets the datatype
  describe them.
- The rows rank 0 receives (orange) form one contiguous block of the output, in the same order as in M1's receive
  buffer. That is why M4 can receive directly into the output, and why M1's unpack is a copy that changes nothing.

## Setup and rank placement

All runs are on one node (2 × Xeon E5-2630 v4, Slurm gives 8 cores on each socket) with Open MPI and
`btl_vader_single_copy_mechanism none`. Every pack, exchange and unpack is therefore a memory copy; the exchange goes
sender → shared-memory segment → receiver. Times are the slowest rank's, median of 50 runs (200 for N ≤ 64).

**Placement for varying N and the breakdown (P = 16):** one rankfile for all four methods, ranks 0–7 on socket 0 and
ranks 8–15 on socket 1, each rank on one core (the same placement `--map-by core` gives). `--report-bindings`
confirmed every rank's core in every run. Data: job 4629 on `studgpu-node06`.

| rank | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| socket:core | 0:0 | 0:1 | 0:2 | 0:3 | 0:4 | 0:5 | 0:6 | 0:7 | 1:0 | 1:1 | 1:2 | 1:3 | 1:4 | 1:5 | 1:6 | 1:7 |

The same placement affects the methods differently, because their exchange groups differ:

| | exchange groups | with ranks 0–7 / 8–15 per socket |
|---|---|---|
| M1, M2, M3 | {0,4,8,12} {1,5,9,13} {2,6,10,14} {3,7,11,15} | every group split 2 + 2: 2 of each rank's 3 partners are on the other socket |
| M4 | {0,1,2,3} {4,5,6,7} {8,9,10,11} {12,13,14,15} | every group on one socket: no traffic crosses sockets |

**Same-node comparison.** Job 4629 also ran every method with the "together" placement (each group on one socket;
rankfiles `P15_together`, `P17_together`), alternating run by run with the placement above. Time with this placement
÷ time with "together":

| N | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| 128 | 1.23 | 1.23 | 1.78 | 1.00 |
| 256 | 1.26 | 1.25 | 1.83 | 1.00 |
| 512 | 1.39 | 1.27 | 1.87 | 0.98 |

The "memcpy" unit below is the time one rank needs to `memcpy` its whole share of the tensor while all 16 ranks do
the same with this placement: 46.2 ms at N = 512 (`copy_bw`).

## The three analyses, with 2DECOMP&FFT as M4 (`2decomp/`)

### 1 · Varying N — `2decomp/vary_N.png`

![M1–M4 vs N](2decomp/vary_N.png)

**M3 is fastest from N = 128, M4 close behind, M1 ≈ M2 about 2–2.6× slower.**
Two effects add up: the number of copies each method makes, and how much of its exchange crosses sockets.

| at N = 512, in memcpy units | pack | exchange | unpack | total |
|---|---|---|---|---|
| M1 | 2.08 | 2.80 | 1.74 | 6.05 |
| M3 | – | (one call) | – | 2.36 |
| M4 | (inside the library) | | – | 3.11 |

- *Copies.* M1 and M2 pack and unpack; M4 packs only; M3 does neither (see the diagram). This is why M1/M2 are slowest
  at every size.
- *Cross-socket traffic.* With ranks 0–7 / 8–15, two of the three partners of every M1–M3 rank are on the other
  socket, so their MPI exchange crosses the link between the CPUs. M3's whole time is that exchange, so it slows down
  1.8× (vs "together"). M1/M2 slow down 1.2–1.4× because their pack and unpack (half their time or more) are local.
  M4's groups stay on one socket, so M4 does not slow down at all.
- *Result.* M3 does fewer copies but crosses sockets; M4 does one more copy but stays local. M3 still wins from
  N = 128 (M4 takes 1.10–1.32× as long), but by much less than with "together" (2.0–2.1×). The extra time M3 pays
  matches the cross-socket link speed measured in the archived socket experiment (`archive/socket_cost`): at N = 256, 13.7 − 7.5 = 6.2 ms for 134 MB crossing, i.e. 22 GB/s.
- *N ≤ 64:* the data fits in the L3 cache, copies are cheap and fixed per-call costs dominate. M4 is slightly faster
  than M3 here (0.85–0.94×): it sends contiguous buffers, while M3's datatype handling costs a few µs per call.

### 2 · Varying P — `2decomp/vary_P.png`

![M1–M4 vs P](2decomp/vary_P.png)

**Time falls with P up to P = 8, then flattens; the ranking M3 < M4 < M2 ≈ M1 holds at every P.**
N = 512, P = 2, 4, 8, 16 (powers of 2 only, because N must be divisible by the grid), default near-square grid,
ranks 0 … P/2−1 on socket 0 and P/2 … P−1 on socket 1 (job 4634, `studgpu-node06`, all four P values in one job).

| P | grid | partners | M1 | M2 | M3 | M4 | memcpy, all ranks together |
|---|---|---|---|---|---|---|---|
| 2 | 1 × 2 | 1 | 1090 ms | 1001 ms | 581 ms | 779 ms | 16.8 GB/s |
| 4 | 2 × 2 | 1 | 610 ms | 573 ms | 312 ms | 397 ms | 36.5 GB/s |
| 8 | 2 × 4 | 3 | 377 ms | 361 ms | 131 ms | 231 ms | 46.1 GB/s |
| 16 | 4 × 4 | 3 | 276 ms | 276 ms | 108 ms | 138 ms | 46.5 GB/s |

The figure shows medians only. With 20–30 runs per point at N = 512, the 95% confidence intervals are wide and
uneven (widest: M3 at P = 8, median 131 ms, interval 131–205 ms, from a few slow runs on the shared node), but no
interval changes the ranking. All intervals are in `cluster_results/2decomp/vary_P/results.csv`.

- *Why the gain shrinks:* every method is bound by memory bandwidth. Total copy bandwidth grows from 16.8 GB/s
  (2 ranks) to 46 GB/s (8 ranks) and then stops growing: 16 ranks copy no faster in total than 8. From P = 8 to 16
  each rank has half the data but also half the bandwidth, so times drop by only 1.2–1.7×. M3 gets 1.9× and 2.4×
  faster with each doubling up to P = 8 (581 → 312 → 131 ms), then only 1.2× (108 ms at P = 16).
- *Why the ranking does not change:* the number of copies per method (see the diagram) is the same at every P:
  M3 none extra, M4 one pack, M1/M2 pack and unpack.
- *Partners and socket crossing:* at P = 2 and 4 the grid has 2 ranks per exchange group (1 partner, half the data
  leaves the rank); at P = 8 and 16 it has 4 (3 partners, ¾ leaves). With the half/half placement, the M1–M3 groups
  are split across the sockets at every P. M4's groups are split only at P = 2 (one group of 2 ranks, one per
  socket); from P = 4 they stay on one socket. Crossing at 22 GB/s (`archive/socket_cost`) costs about 49 ms at P = 2 and 4 — a small
  part of 300–1100 ms — but a large part of M3's 108 ms at P = 16.
- *Few ranks:* at P = 2, M3 takes 4.5× the time of one memcpy of a rank's data, against 2.3× at P = 16. With one or
  two ranks per socket, a plain `memcpy` gets a large share of the socket's bandwidth, while MPI's copy through
  small shared-memory segments is limited by how fast one core can copy and synchronise. This is a likely
  explanation, not verified.

### 3 · Time breakdown — `2decomp/breakdown.png`

![Time per phase](2decomp/breakdown.png)

**Most of M1's and M2's time is pack and unpack, and the exchange grows with cross-socket traffic.**

*Why M3 and M4 have one hatched bar:* the benchmark reads the clock only around calls in its own code. M1 and M2 pack,
call MPI and unpack in separate steps, so each step is timed. M3 is one `MPI_Alltoallw` call, which gathers and
scatters the rows internally. M4 is one `transpose_y_to_z` call, which runs the library's pack (`mem_split_yz`) and
then `MPI_Alltoallv` into the output. Their internal steps cannot be timed from outside, so each bar is the whole call.

At N = 512, M1 spends 96 ms in pack, 129 ms in the exchange and 80 ms in unpack. Compared with "together" in the same
job, the exchange is 2.2× longer (58 → 129 ms) because 2 of 3 partners are on the other socket. Pack and unpack copy
the data row by row (65,536 `memcpy` calls of 2 KB per rank). A 2 KB `memcpy` uses normal stores, which first load each
destination cache line from main memory (write-allocate); a large `memcpy` uses non-temporal stores and skips that.
This is the likely reason one pack costs more than one memcpy (not verified with hardware counters). At N ≤ 256, pack
and unpack take exactly as long as with "together", as expected for local work. At N = 512 they are 20–40% longer and
vary more between runs; the cause is not known (the node was shared with other jobs).

## Caveats

- One node type, one Open MPI version, single-copy disabled (CMA is not permitted on this cluster). With single-copy
  enabled, MPI's exchange would copy once and the ratios would change.
- The main P = 16 data comes from `studgpu-node06`, which other jobs were sharing. At N ≤ 256 its memcpy and pack times
  match `studgpu-node02`; at N = 512 pack and unpack were slower and more variable for unknown reasons.
- The write-allocate explanation for pack and unpack is not verified with hardware counters.
- 2DECOMP&FFT was built with the default `EVEN=OFF` (`MPI_Alltoallv` into the output array).
