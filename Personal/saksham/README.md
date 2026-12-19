# Saksham: T11 and T12 (Person E)

| Folder | Contents |
|---|---|
| [`t11_library_fft/`](t11_library_fft/) | T11: how the library FFTs were run, analysis script |
| [`t12_replication/`](t12_replication/) | T12: replication benchmark (redistribution part), submit script, results |
| `cluster_results/`, `plots/`, `saksham_bundle/` | earlier experiments, kept as reference |

Measurements: [`Results/T11.csv`](../../Results/T11.csv) and [`Results/T12.csv`](../../Results/T12.csv), every
iteration in `Results/raw/`. All runs are on one GTX 1080 Ti node (2 x Xeon E5-2630 v4), P = 16, `halves`
placement, and passed their correctness check. **One job per configuration, no repeats planned** (the workplan
asks for 3), so differences of a few percent are not meaningful.

## T11: library FFTs

Best configuration of each library, forward 3D FFT, ms (60 timed + 5 warm-up runs):

| Shape | MKL Cluster FFT, slab | 2DECOMP&FFT, slab | 2DECOMP&FFT, pencil | heFFTe, slab | heFFTe, pencil |
|---|---|---|---|---|---|
| 512 x 512 x 512 | 767 | 788 | 892 | 1062 | 1201 |
| 2048 x 256 x 256 | 718 | 711 | 840 | 1017 | 1190 |
| 1024 x 1024 x 128 | 720 | 723 | 832 | 942 | 1117 |

- Slab is faster than pencil for both libraries that offer both.
- MKL and 2DECOMP&FFT slabs are within 3% of each other forward; backward, 2DECOMP&FFT is 10-13% faster.
- heFFTe's best configuration is 31-43% slower than the fastest library. For slabs, `use_reorder` off is
  11-24% faster than its defaults.
- Do not compare 512 x 512 x 512 (Leo, job 17186) with the other shapes: it used 6 buffer sets instead of 1.

## T12: replication, redistribution part

One full copy of the tensor per socket. `shared` gives the same result as the normal transpose, but reads only
from the socket's own copy. N = 512, M1, ms (100 timed + 20 warm-up runs):

| Case | normal | `shared` | making the copy | reuses of the copy to pay off |
|---|---|---|---|---|
| `slab_zx` | 321 | 212 (-34%) | 494 | 5 |
| `ypencil_zpencil` | 246 | 194 (-21%) | 486 | 10 |
| `pencil_xy` | 206 | 217 (+5%) | 478 | never |
| `block_xpencil` | 205 | 204 (-1%) | 458 | no real gain |

Replication helps only when the normal transpose crosses the sockets (the first two cases) **and** the copy
already exists or is reused. For a single transpose, making the copy first is always slower.

## Open

- T11: comparison with our own FFT pipeline. Needs T9 (Vatsal).
- T12, FFT part: slab FFT with redundant x-FFTs. Needs a slab FFT (T9).
- Report: related work on the libraries, results sections.
