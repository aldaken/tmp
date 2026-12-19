# Leo's results (rows S07, S09, B01, B03)

Files in this folder that belong to Leo: `S07.csv`, `S09.csv`, `B01.csv`, `B03.csv` and the same names in `raw/`
(`raw/` holds every single iteration). Other people's rows (`P*`, `S05`, `S11`, `B07`, `B09`) are described by their owners.

One line per run: 10 warm-up + 50 timed runs, median of the slowest rank. Columns: see `Personal/leo/redist.c`.
One node only (the student cluster allows 1 node per job); Xeon E5-2630 v4 with 2 sockets, 1080 Ti machines.

## What these files are
Pinned runs with the **halves** placement: the first half of the ranks runs on socket 0, the second half on
socket 1 (`--map-by ppr:P/2:socket`). Three jobs: 4370, 4371, 4372.
Slab z→x: P = 2, 4, 8, 16. Block→x-pencil: P = 8, 16. N = 64 to 1024.

Halves is the default of `jobs/run_list.sbatch`. Use the same placement as the others, otherwise the numbers
are not comparable.

## Older datasets: `Personal/leo/old_results/`
Kept for the placement comparison (`Personal/leo/plot_placement.py`); do not mix them with the files above.

| Folder | Placement | Jobs |
|---|---|---|
| `Personal/leo/old_results/unpinned/` | not pinned (first sweep) | 3884, 3885, 3886 |
| `Personal/leo/old_results/compact/` | pinned, `--map-by core`: socket 0 filled first | 4316-4318, 4322 |
| `Personal/leo/old_results/scatter/` | pinned, `--map-by socket`: ranks alternate between the sockets | 4339 |

`Personal/leo/old_results/scatter/binary_check.csv` (job 4340) is a test run, not a dataset.

## Placement effect
Total time of halves relative to the other placements (N = 256..1024):

| | compact | scatter | unpinned |
|---|---|---|---|
| block P=8 | 0.67-0.78 | 0.75-0.88 | 0.78-0.96 |
| block P=16 | 1.00-1.01 | 0.71-0.78 | 0.83-0.90 |
| slab P=4 | 0.93-0.98 | 0.97-1.01 | 0.98-1.00 |
| slab P=16 | 0.99-1.00 | 0.99-1.01 | 0.92-1.00 |

## Figures
- `python3 Personal/leo/plot.py` makes the shared figures from `Results/*.csv`.
- `python3 Personal/leo/plot_placement.py` compares the four placements (reads `Results/` and `Personal/leo/old_results/`).
- `python3 Personal/leo/plot_messages.py` plots messages per rank.
