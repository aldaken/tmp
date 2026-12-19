# T12 replication, c = 2: redistribution part

Does it pay to keep **two copies** of the tensor, one per socket? The node has 2 sockets with 8 cores
each, and data between them crosses the inter-socket link (about 10 GB/s per direction). With a
copy on each socket, a transpose can stay inside one socket.

This folder covers the redistribution part of T12 (`WORKPLAN.md`). The FFT part (slab FFT with
redundant x-FFTs) needs Person D's pipeline (T9) and is not here yet.

## What one run measures

`replicate` builds on the unified engine (`Source/redist.h`) and measures six things for the same
case, method, N and P:

| CSV `method` | What is timed | Layout |
|---|---|---|
| `<m>-partitioned` | the normal transpose, as `Source/redist` | tensor split over all P ranks |
| `copy-alltoallv` | creating the copies: every rank sends its part to the rank on **each** socket that owns it in the copy | partitioned over P → one full copy per socket, split over P/2 ranks |
| `<m>-replicated` | the transpose on the copies: both sockets at the same time, each with its own P/2 ranks | stays on one socket |
| `<m>-copy+replicated` | copy, then transpose, back to back | partitioned → transposed copies |
| `<m>-shared` | every rank builds only its own 1/P of the normal result, from its socket's copy | one copy per socket → split over all P ranks; stays on one socket |
| `<m>-copy+shared` | copy, then shared, back to back | same start and result as `partitioned` |

`<m>` is the transpose method: `alltoallv` (M1), `p2p` (M2) or `alltoallw` (M3). The copy always
uses pack + `MPI_Alltoallv`.

`replicated` repeats work: both sockets transpose the whole tensor, so every rank handles 2/P of it. Use
it only when the result must be replicated too. **`shared` is the comparison with `partitioned`**: same
result, no repeated work, and the same engine code for packing, exchange and unpacking (M1-M3).

- **The data is already replicated:** `shared` against `partitioned`.
- **The copy has to be made first:** `copy+shared` against `partitioned`. If one copy serves k transposes of
  the same data, replication pays off from `k > copy / (partitioned - shared)`. The result of `shared` is
  partitioned, so a following transpose of *that* result needs a new copy.

What can be saved depends on the case. With the halves placement, P = 16 and the default grids, the normal
transpose sends 1/4 of the tensor per direction between the sockets for `slab_zx` and `ypencil_zpencil`, and
**nothing** for `pencil_xy` and `block_xpencil` (counted from the plans' boxes). Making the copy sends 1/2.

## Results (P = 16, M1, one job each, no repeats planned)

N = 512, in ms. `replicated` is from job 17890, the rest from job 17926:

| case | partitioned | shared | copy | copy+shared | replicated | pays off from k |
|---|---|---|---|---|---|---|
| `slab_zx` | 321 | 212 (-34%) | 494 | 699 | 408 | 5 |
| `ypencil_zpencil` | 246 | 194 (-21%) | 486 | 674 | 367 | 10 |
| `pencil_xy` | 206 | 217 (+5%) | 478 | 686 | 384 | never |
| `block_xpencil` | 205 | 204 (-1%) | 458 | 679 | 369 | no real gain |

For N = 64-256, `shared` is 14-22% faster for `slab_zx`, 15-16% for `ypencil_zpencil`, and 10-18% slower for
the other two. For one transpose, making the copy first is 1.8-3.6 times slower than `partitioned` everywhere.

## Build and run

```bash
source tools/env.sh
make -C Personal/saksham/t12_replication

# one run by hand (inside a job, with the halves placement)
mpirun --map-by ppr:8:socket --bind-to core -np 16 \
    Personal/saksham/t12_replication/replicate --case slab_zx --method alltoallv -N 256

# the sweep: look at the runs and the cost first, then submit (3 times for 3 jobs)
DRY=1 Personal/saksham/t12_replication/submit.sh
Personal/saksham/t12_replication/submit.sh
```

Options: those of `Source/redist` (`--case`, `--method`, `-N` / `--Nx --Ny --Nz`, `--pgrid`, `--iters`,
`--warmup`, `--rot-k`, `--id`, `--csv`, `--raw`, `--placement`) and:

- `--rep-pgrid px,pz`: the pencil grid of each socket's copy (default: as square as possible for P/2).
- `--only partitioned,copy,shared,copy+shared,replicated,copy+replicated`: measure only some of them.
- `--no-socket-check`: run without two sockets (laptop, WSL). On the cluster, leave it out.

`submit.sh` defaults: cases `slab_zx pencil_xy ypencil_zpencil block_xpencil`, method M1,
N = 64–512, P = 4, 8, 16, 100 timed and 20 warm-up runs. That is 48 runs; `DRY=1` prints the
estimated cost. Change it with `CASES`, `METHODS`, `NS`, `PS`, `ONLY` (see the top of the script).
N = 1024 is not possible: the two copies plus the buffers need more than the node's 96 GB.

## Checks

- **Sockets:** ranks 0..P/2−1 must run on one socket and P/2..P−1 on the other. That is the
  `halves` placement that `jobs/run_list.sbatch` uses. `replicate` reads each rank's socket from
  `/sys` and stops before measuring if this does not hold.
- **Correctness**, before anything is timed: the copy is compared element by element with the
  expected data, and every transpose is checked. A wrong run is written with `correct=NO` and is
  not timed.
- **Local test** of all 7 cases × 3 methods at P = 2, 4, 8 (no socket check):
  `DPHPC_COMPILER=gcc make -C Personal/saksham/t12_replication test`. All 63 pass. A deliberately
  broken copy is reported as `correct=NO`.

## Output

`Results/T12.csv`, in the format of `common.h`, one row per operation. `P` is the total number of ranks.
For the replicated rows `pr`/`pc` and the grids belong to one socket's copy (P/2 ranks), written
as `2x<grid>`. In the `copy+...` rows the pack / exchange / unpack columns are the sums of both steps.
