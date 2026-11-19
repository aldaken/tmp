# Cluster results

All measurements behind the figures in `../plots/`, grouped the same way: by library, then by analysis.
All runs are on one node (`studgpu-node02` or `studgpu-node06`, 2 × Xeon E5-2630 v4, 8 + 8 cores), y-pencil →
z-pencil, every rank pinned to one core with a rankfile and its binding checked.

Every data folder has the same files:

| File | Contents |
|---|---|
| `results.csv` | one summary line per run, format of `emit_csv()` in the team's `common.h` (median of the slowest rank, 95% CI) |
| `raw.csv` | every timed run (slowest rank per run), no header: id, case, method, N, P, run, pack, exchange, unpack, total (µs) |
| `setup.csv` | one-off setup per run (M3 datatypes, 2DECOMP&FFT init, COSTA layouts; 0 for M1/M2) |
| `copy.csv` | `memcpy` time per rank at the same P, N and placement (reference; not in `costa/`) |
| `job_<id>.out` | the Slurm job log: node, build, every binding check, correctness summary |

## Folders

| Folder | Methods | Sizes | Placement | Job, script | Used for |
|---|---|---|---|---|---|
| `2decomp/vary_N/` | M1–M3 + 2DECOMP&FFT | P = 16, N = 16–512 | ranks 0–7 socket 0, 8–15 socket 1 | 4629, `eval_consec_vs_tog.sh` | `plots/2decomp/vary_N`, `breakdown` |
| `2decomp/vary_N_together/` | same | same | each exchange group on one socket | 4629 (same job, alternated run by run) | same-node placement comparison in `plots/README.md` |
| `2decomp/vary_P/` | M1–M3 + 2DECOMP&FFT | N = 512, P = 2, 4, 8, 16 | ranks 0 … P/2−1 socket 0, rest socket 1 | 4634, `eval_psweep.sh` | `plots/2decomp/vary_P` |
| `costa/vary_N/` | M1–M3 + COSTA | P = 16, N = 16–512 | ranks 0–7 socket 0, 8–15 socket 1 | 4636, `eval_costa.sh` | `plots/costa/vary_N`, `breakdown` |
| `costa/vary_P/` | M1–M3 + COSTA | N = 512, P = 2, 4, 8, 16 | ranks 0 … P/2−1 socket 0, rest socket 1 | 4636 | `plots/costa/vary_P` |
| `costa/correctness_check/` | COSTA | small N, all grids, block case | `--bind-to core` | 4635, `costa_check.sh` | log only |
| `archive/together_run1/` | M1–M3 + 2DECOMP&FFT | P = 1, 4, 16, N = 16–512 | each exchange group on one socket | 4184, `eval_job.sh` | `plots/archive/` |
| `archive/together_run2/` | same | same | same | 4185 (identical repeat) | `plots/archive/reproducibility` |
| `archive/socket_placement/` | M3, 2DECOMP&FFT | P = 2, 16, N = 64–512 | together / oneout / split / unbound | 4182, `scripts/socket_job.sh` | `plots/archive/socket_*`, `reproducibility` |

The job scripts are in `../saksham_bundle/saksham/scripts/` (for `socket_placement/`, in its own `scripts/`
folder together with its rankfiles and the binding checker).

Notes:
- The `placement` column in the CSVs keeps the label written at run time: `1node-consec` and `1node-half` both mean
  ranks 0 … P/2−1 on socket 0; `1node-together` means each exchange group on one socket.
- Method names in the CSVs: `alltoallv` = M1, `p2p` = M2, `alltoallw` = M3, `library` = 2DECOMP&FFT,
  `costa` = COSTA.
- `archive/socket_placement/binding_check_job_4180_cancelled.out` is the log of a check job that was cancelled
  because it requested too few cores; it is kept only for completeness.
