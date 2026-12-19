# Figures with COSTA as M4

The same three analyses as in [../README.md](../README.md) (varying N, varying P, time breakdown), with the
2DECOMP&FFT library replaced by **COSTA** (github.com/eth-cscs/COSTA), the redistribution library named in the
project description. The same analyses with 2DECOMP&FFT as M4 are in [../2decomp/](../2decomp/README.md).
Regenerate with `python Personal/saksham/plots/make_plots.py` (both sets) or `--costa` (this set only).

| File | Contents |
|---|---|
| `vary_N.png/.pdf/.csv` | M1–M4 total time vs N (16–512), P = 16, grid 4 × 4 |
| `vary_P.png/.pdf/.csv` | M1–M4 total time vs P (2, 4, 8, 16), N = 512 |
| `breakdown.png/.pdf/.csv` | pack / exchange / unpack per method, N = 512, P = 16 |

The CSVs use the format of `emit_csv()` in the team's `common.h` (same 24 columns, times in µs), with each row
copied unchanged from the benchmark output in `cluster_results/costa/`. COSTA appears as method `costa`
(id `COSTA`); like M3 it reports the whole call as `exchange_us`.

## Why this comparison is fair

- **Same boxes.** COSTA gets exactly the boxes M1–M3 use (`costa_wrap.cpp`), so every method has the same exchange
  groups ({0,4,8,12}, … at P = 16). With 2DECOMP&FFT the library chose its own rank numbering.
- **Same placement.** Ranks 0 … P/2−1 on socket 0, P/2 … P−1 on socket 1, one core each, for all four methods.
- **Same node, same job.** All 40 runs come from job 4636 on `studgpu-node06`, all correct, every binding checked.
- **No rank relabeling.** COSTA's paper describes relabeling ranks to reduce communication, but its general
  `costa::transform` (used here) does not do it; only its ScaLAPACK-compatible routines do.
- **Same timing.** One `costa::transform` call per run, 10 warm-up + 50 timed runs (200 for N ≤ 64; 20–30 in
  `vary_P`), slowest rank, median. Building the two layouts is done once and measured separately (0.17–0.68 ms).
- `OMP_NUM_THREADS=1`: COSTA can use OpenMP threads for its copies; with one rank per core, extra threads would
  compete with other ranks.

## How the tensor is given to COSTA

COSTA redistributes matrices. The N × N × N tensor is viewed as an N × N² matrix with row = z and column = y·N + x,
which keeps the benchmark's memory order (x fastest, then y, then z), so nothing is copied to set it up. Each box
becomes a grid of blocks: one block per (z range, y value, x range), stored row-major with leading dimension
nx·ny. At N = 512, P = 16 the y-pencil layout has 4 × 2048 blocks.

## What COSTA does inside one call

From COSTA's source (`grid2grid/transform.cpp`, `communication_data.cpp`), every `costa::transform` call:

1. computes the communication plan from the two layouts (which blocks overlap, message sizes);
2. **packs** all outgoing pieces into a send buffer (`copy_to_buffer`);
3. sends and receives with `MPI_Isend` / `MPI_Irecv`;
4. **unpacks** each message as soon as it arrives (`MPI_Waitany` + `copy_from_buffer`).

That is the same work as M2 (pack, Isend/Irecv, unpack), plus the plan computation on every call.

## Why the trends

**Varying N: COSTA is as slow as M1/M2 from N = 128, and slower than everything at small N.**

| N | M1 | M2 | M3 | COSTA | COSTA ÷ M3 |
|---|---|---|---|---|---|
| 16 | 0.011 ms | 0.012 ms | 0.011 ms | 0.037 ms | 3.5 |
| 64 | 0.22 ms | 0.23 ms | 0.15 ms | 0.27 ms | 1.8 |
| 128 | 3.54 ms | 3.47 ms | 1.64 ms | 3.47 ms | 2.1 |
| 256 | 29.4 ms | 29.2 ms | 13.7 ms | 27.6 ms | 2.0 |
| 512 | 269 ms | 275 ms | 109 ms | 236 ms | 2.2 |

- From N = 128, COSTA copies the data as often as M1/M2 (pack + MPI + unpack), so it lands at their level. It is
  6–12% faster than M1 at N = 256–512, probably because it unpacks each message while others are still arriving.
  M1 and M2 unpack only after the whole exchange.
- M3 stays about 2× faster than COSTA, for the same reason as against M1/M2: MPI reads and writes the scattered rows
  directly, without a separate pack and unpack.
- At small N, COSTA is the slowest method (0.037 ms vs 0.011 ms at N = 16). It recomputes the communication plan
  from the layouts in every call. At N = 16 the data is tiny, so that fixed cost (about 25 µs) dominates.

**Varying P: COSTA follows M1/M2 at every P, 6–18% below them.**

| P | M1 | M2 | M3 | COSTA |
|---|---|---|---|---|
| 2 | 1118 ms | 1032 ms | 584 ms | 915 ms |
| 4 | 608 ms | 572 ms | 314 ms | 540 ms |
| 8 | 372 ms | 355 ms | 135 ms | 328 ms |
| 16 | 278 ms | 274 ms | 108 ms | 233 ms |

The ranking M3 < COSTA < M2 ≈ M1 holds at every P. All methods flatten from P = 8 to 16 because the node's total
memory bandwidth stops growing (see the main README). COSTA's gap to M3 is largest at P = 8 and 16 (2.2–2.4×),
where each rank has 3 partners and sends ¾ of its data, so its extra pack and unpack copy more.

**Breakdown: COSTA is one call, about 2.2× M3.**
COSTA is timed as one call (hatched bar), like M3, because its pack, exchange and unpack happen inside
`costa::transform`. Its time (236 ms) sits between M3 (109 ms) and M1/M2 (269–275 ms): it does the same copies as
M1/M2 but overlaps unpacking with receiving.

## Caveats

- COSTA's per-call plan computation could be avoided if the library offered a reusable plan for repeated transforms
  with the same layouts. The generic `costa::transform` used here plans on every call;
  `costa::transformer` batches several layouts into one call, and I have not checked whether it reuses the plan.
- COSTA works on 2D matrices; this 3D use depends on the row/column mapping above. A different mapping (for example
  row = (z, y), column = x) would give fewer, larger blocks and could change COSTA's time.
- One node (`studgpu-node06`, shared with other jobs), one job. At N = 512 the confidence intervals of M1, M2 and
  COSTA are wide (for example COSTA 224–247 ms); the ranking does not change within them.
