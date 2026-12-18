# Figures with 2DECOMP&FFT as M4

M1–M3 and the 2DECOMP&FFT library (`transpose_y_to_z`, row P17) for the y → z pencil redistribution.
The explanation of every trend is in [../README.md](../README.md) ("The three analyses"); the same analyses with
COSTA as M4 are in [../costa/](../costa/README.md). Regenerate with `python Personal/saksham/plots/make_plots.py`.

| File | Contents | Data |
|---|---|---|
| `vary_N.png/.pdf/.csv` | M1–M4 total time vs N (16–512), P = 16, grid 4 × 4 | `cluster_results/2decomp/vary_N/` (job 4629) |
| `vary_P.png/.pdf/.csv` | M1–M4 total time vs P (2, 4, 8, 16), N = 512 | `cluster_results/2decomp/vary_P/` (job 4634) |
| `breakdown.png/.pdf/.csv` | pack / exchange / unpack per method, N = 512, P = 16 | `cluster_results/2decomp/vary_N/` (job 4629) |

Placement for all three: ranks 0 … P/2−1 on socket 0, P/2 … P−1 on socket 1, one core each.

The CSVs use the format of `emit_csv()` in the team's `common.h` (same 24 columns, times in µs), with each row
copied unchanged from the benchmark output in `cluster_results/2decomp/`. Method names: `alltoallv` = M1, `p2p` = M2,
`alltoallw` = M3, `library` = M4. M3 and M4 report the whole call as `exchange_us` (pack and unpack 0).

Note: 2DECOMP&FFT numbers its process grid differently from M1–M3, so its exchange groups are {0,1,2,3}, …
instead of {0,4,8,12}, …. With the placement above, M4's groups stay on one socket while M1–M3's are split across
the sockets. The COSTA set avoids this difference because COSTA is given the same boxes as M1–M3.
