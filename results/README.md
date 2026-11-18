# Results

One line per run (10 warm-up + 50 timed runs, median of the slowest rank). Columns: see `leo/redist.c`.
Single node (student cluster allows 1 node per job), Xeon E5-2630 v4 (2 sockets), 1080 Ti machines.

| Where | What | Placement | Jobs | Binary |
|---|---|---|---|---|
| `results/<row>.csv` (jobs 3884-3886) | first sweep | **not pinned** | 3884, 3885, 3886 | laptop-built (alderlake) |
| `results/compact/` | rows S07, S09, B01, B03 | pinned, `--map-by core`: socket 0 filled first | 4316-4318, 4322 | laptop-built |
| `results/scatter/` | same rows | pinned, `--map-by socket`: ranks alternate sockets | 4339 | laptop-built |
| `results/scatter/binary_check.csv` | A/B test laptop-built vs cluster-built binary | scatter | 4340 | both |
| `results/halves/` | same rows | pinned, `--map-by ppr:P/2:socket`: first half of ranks on socket 0, second half on socket 1 | 4370, 4371, 4372 | cluster-built (broadwell) |

Notes
- `results/B07.csv`, `B09.csv` (job 4170) are Djordje's rows, only 5 lines each, from the unpinned sweep. Not used here.
- The binary built on a laptop (`-march=native`, alderlake) was run on broadwell nodes. The A/B test (job 4340) showed the same times (ratio 1.00 in every configuration and phase), so compact/scatter/unpinned are comparable with halves.
- Figures: `python3 leo/plot.py` (shared figures, uses the top-level CSVs) and `python3 leo/plot_placement.py` (compares the four placements).
- Which placement to use for new results: `halves` (default of `jobs/run_list.sbatch`). Use the same one as the others, otherwise numbers are not comparable.

Placement effect (total time, N = 256..1024, halves relative to ...):

| | compact | scatter | unpinned |
|---|---|---|---|
| block P=8 | 0.67-0.78 | 0.75-0.88 | 0.78-0.96 |
| block P=16 | 1.00-1.01 | 0.71-0.78 | 0.83-0.90 |
| slab P=4 | 0.93-0.98 | 0.97-1.01 | 0.98-1.00 |
| slab P=16 | 0.99-1.00 | 0.99-1.01 | 0.92-1.00 |
