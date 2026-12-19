# Microbenchmarks for the model (T6)

Two programs on the team's `common.h` (protocol 20 warm-up + 5 × 20 timed runs, CSV, build stamp), built
with `flags.mk`:

| Program | Measures | From |
|---|---|---|
| `pingpong` | one-way time per message, 8 B – 64 MiB, P/2 pairs (r ↔ r + P/2): α and β | `Personal/prathamesh/pingpong/pingpong.c` |
| `copy_bw` | `memcpy` of each rank's share (N³ × 16 B / P), all ranks at once: γ | saksham's `copy_bw.c` |

**Cold cache by default.** The old ping-pong sent every message from one buffer, so on one socket messages
of 128 KB – 8 MB came from the L3 and ran 2–2.5× faster than in a transpose. Now every message uses the next
slot of a 200 MiB pool per rank (`--pool-mib`), and `copy_bw` rotates over buffer pairs with `common.h`'s rule
(`--rot-k`, 4 × the L3).
`--hot` restores the old behaviour, to show what the cache hides.

CSV columns (common.h): `case` = `pingpong_cold/_hot` or `copy_cold/_hot`; for the ping-pong `method` =
`same-socket` / `cross-socket` (read from the cores the ranks run on), `N` = message bytes, `total_us` =
one-way time; for `copy_bw` `max_bytes_per_rank` = bytes copied per rank, `total_us` = slowest rank.

```bash
source tools/env.sh && make -C microbenchmarks
DRY=1 jobs/t6_submit.sh    # the 44 runs of the one T6 job (~10 min, ~0.7 GPU-hours, capped at 2)
jobs/t6_submit.sh          # results in Results/T6.csv
```

The job places the ping-pong per run (`T6@compact`: both ranks on socket 0; `T6@halves`: one per socket),
using `jobs/run_list.sbatch`'s `ROW@placement`.

## Results: job 17842 (studgpu-node06, 1080 Ti node, 19 Dec 2026)

`python3 microbenchmarks/fit_t6.py` → `Results/T6_fit.csv` (values with 95% bootstrap intervals) and
`Results/plots/T6.png`. Cold cache:

| | same socket | across sockets |
|---|---|---|
| α (8 B – 1 KiB, intercept) | 0.73 µs | 0.87 µs |
| bandwidth 1/β (64 KiB – 64 MiB) | 5.13 GB/s | 3.65 GB/s |
| α of the large-message line | 6.3 µs | 9.3 µs |
| old (hot) / new (cold) speed, 64 KiB – 8 MiB | 2.1–2.2× | 1.2–1.3× |

| memcpy, GB/s per rank (node total) | P=1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| N=512 | 8.5 (8.5) | 9.0 (18.1) | 8.2 (32.8) | 5.7 (45.7) | 2.9 (45.8) |
| N=128 | 9.2 (9.2) | 9.2 (18.3) | 4.4 (17.7) | 4.0 (31.6) | 2.7 (42.6) |

What it means for the model (T14):

- **The old ping-pong overstated the bandwidth by 2× on one socket** for 64 KiB – 8 MiB, exactly the
  message sizes of our transposes: its single buffer stayed in the L3. From 16 MiB on, hot and cold agree.
- **β is about half the memcpy rate** (5.1 vs 9.2 GB/s). This is consistent with Open MPI copying every
  message twice (into the shared segment and out of it), because CMA single-copy is disabled on this cluster.
  Not verified separately.
- **γ depends on P:** one or two ranks copy at about 9 GB/s each, but the node saturates at about 46 GB/s
  from P = 8 on, so at P = 16 each rank gets about 2.9 GB/s. The model has to use γ(P), not one γ.
- **Smaller copies are slower:** copies of at most 8 MiB per rank reach only about 4.4 GB/s (N = 64 at
  every P, N = 128 at P ≥ 4) against about 9 GB/s for larger ones. A likely cause, not yet verified, is glibc's
  memcpy switching to non-temporal stores above a size threshold. It matters for pack/unpack, which copy
  short rows.
