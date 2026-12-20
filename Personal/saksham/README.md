# Saksham: T11 and T12 (Person E)

| Folder | Contents |
|---|---|
| [`t11_library_fft/`](t11_library_fft/) | T11: how the library FFTs were run, analysis script |
| [`t12_replication/`](t12_replication/) | T12: replication benchmarks (transposes and 3D FFT), submit scripts, results |
| `cluster_results/`, `plots/`, `saksham_bundle/` | earlier experiments, kept as reference |

Measurements: [`T11.csv`](../../Results/T11.csv), [`T12.csv`](../../Results/T12.csv),
[`T12_fft.csv`](../../Results/T12_fft.csv) and [`T12_fft_stages.csv`](../../Results/T12_fft_stages.csv) in
`Results/`, every iteration in `Results/raw/`. All runs are on one GTX 1080 Ti node (2 x Xeon E5-2630 v4), P = 16, `halves`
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

### Against our own slab FFT

Our slab FFT is the small one from T12 (xy-FFTs, M1 transpose, z-FFTs, local FFTs with oneMKL), **not the T9
pipeline**. Same input and output layout as the library slabs. Forward only, no pencil version. ms:

| Shape | ours | fastest library | difference |
|---|---|---|---|
| 2048 x 256 x 256 | 681 | 711 (2DECOMP&FFT) | -4% |
| 1024 x 1024 x 128 | 595 | 720 (MKL) | -17% |
| 512 x 512 x 512 | 719 | 767 (MKL) | not comparable: 6 buffer sets and another node for MKL |

It is level with or faster than the fastest library. The 17% is measured, but we have not looked into its cause.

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

## T12: replication, FFT part

Forward slab FFT: x-FFTs, transpose, y- and z-FFTs. With a copy of the input on each socket, both sockets do
all x-FFTs, and the transpose stays on the socket. P = 16, M1, ms (60 timed + 5 warm-up runs):

| Shape | normal | copy exists | copy made first |
|---|---|---|---|
| 512 x 512 x 512 | 695 | 701 (+1%) | 1240 (+78%) |
| 2048 x 256 x 256 | 651 | 641 (-1%) | 1105 (+70%) |
| 1024 x 1024 x 128 | 587 | 619 (+5%) | 1093 (+86%) |

- **Replication does not pay off in the FFT, even if the copy already exists.** At 512 x 512 x 512 the
  transpose gets 100 ms faster (313 to 213), but doing the x-FFTs twice costs 108 ms (107 to 215).
- Splitting it as xy-FFTs, transpose, z-FFTs is worse for replication (+19 to +25% against its own normal
  version): more FFT work is doubled.
- If the copy has to be made first, the FFT takes 1.7-2.2 times as long (all five shapes).

## Open

- When T9 (Vatsal) has results: compare its pipeline, including pencil and backward, with the libraries.
- Report: related work on the libraries, results sections.
