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
