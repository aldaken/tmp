# Slab z -> y (rows S01-S04 CPU, G01-G04 GPU) and pencil x -> y (rows P01-P04) redistribution

The benchmark code is copied from `Personal/leo/` (`redist.c`, `redist_gpu.cu`, `plot.py`) and extended
with our cases `slab_zy` (z-slabs -> y-slabs) and `pencil_xy` (x-pencils -> y-pencils). Same box-based redistribution, same timing
(slowest rank per iteration, median + 95% CI over iterations) and same CSV format as Leo's rows,
so the results can be compared directly. `Personal/leo/` itself is not modified.

```
Personal/vatsal/
├── Makefile             builds src/ -> bin/
├── src/redist.c         CPU benchmark   (--case slab_zy|slab_zx|block_xpencil|pencil_xy, --method alltoallv|p2p)
├── src/redist_gpu.cu    GPU benchmark   (pack/unpack as CUDA kernels, host-staged MPI)
├── bin/                 compiled binaries (git-ignored)
├── scripts/run_sweep.sh Slurm job: all our rows over N and P, then plots
├── scripts/plot.py      figures + summary table from results/*.csv
└── results/
    ├── S01 S03 G01 G03 P01 P03 .csv      one line per (P, N) per job
    ├── raw/                              every timed iteration
    ├── plots/                            scaling, breakdown, m2_vs_m1 (.png; pencil_*.png for P rows)
    ├── logs/                             Slurm output (git-ignored)
    └── old/                              results of the previous s01-s04 / g01-g04 code
```

| Row | Backend | Method | Program |
|---|---|---|---|
| S01 | CPU | M1 Alltoallv | `bin/redist --case slab_zy --method alltoallv` |
| S03 | CPU | M2 Isend/Irecv | `bin/redist --case slab_zy --method p2p` |
| G01 | GPU | M1 Alltoallv | `bin/redist_gpu --case slab_zy --method alltoallv` |
| G03 | GPU | M2 Isend/Irecv | `bin/redist_gpu --case slab_zy --method p2p` |
| P01 | CPU | M1 Alltoallv (grid row) | `bin/redist --case pencil_xy --method alltoallv` |
| P03 | CPU | M2 Isend/Irecv | `bin/redist --case pencil_xy --method p2p` |

Pencil rows: x-pencils (y and z cut) -> y-pencils (x and z cut) on a √P x √P grid
(`--pgrid a,b` for another a x b grid). Rank r = i + a*j in both layouts, so a rank only exchanges
data with the a = √P ranks of its grid row (j), and x gets cut, so every packed run is a short
strip of N/√P elements. M1 calls `MPI_Alltoallv` on the grid-row sub-communicator (what pencil
FFT codes do); M2 posts Isend/Irecv to the same √P partners. The sweep runs P = 1, 4, 16
(1x1, 2x2, 4x4); 8x8 needs 64 cores (`P_PENCIL=64` with `--ntasks=64`).

S02/S04/G02/G04/P02/P04 are the multi-node versions of these: the course QoS allows **1 node per job**,
so they cannot run on the student cluster.

## Run (from this `Personal/vatsal/` directory)
```bash
sbatch scripts/run_sweep.sh                    # N = 64..512, P = 1..16 (CPU), 1..4 (GPU), 1/4/16 (pencil)
NS="64 128" sbatch scripts/run_sweep.sh        # only some sizes
python3 scripts/plot.py                        # re-plot from results/*.csv
```
Running the sweep again appends to the CSVs; the plots use the median over jobs.

Single run:
```bash
mpirun --oversubscribe --mca btl_vader_single_copy_mechanism none -np 4 \
    bin/redist --case slab_zy --method alltoallv -N 256
```
`bin/redist_gpu` needs one GPU per rank (at most 4 here).
