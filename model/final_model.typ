#set page(paper: "a4", margin: 2cm)
#set text(font: "New Computer Modern", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

#align(center)[
  #text(size: 18pt, weight: "bold")[Physical Model of Redistribution Time]
  #v(4pt)
  #text(size: 10pt)[A simple explanation based on the actual layout and communication geometry]
]

Assuming
- all ranks start/stop sending at the same time $->$ we can take the maximum time of all ranks
- 

A redistribution is modeled in three stages:

$
  T_"redist" = T_"pack" + T_"exchange" + T_"unpack".
$

with coefficients in each stage tied to quantities in `Source/layout.c` and `exchnge.c`:
- bytes sent or copied by each rank;
- number of messages to same-socket and cross-socket peers;
- contiguous and strided memory runs;
- rank count and shared node-memory contention;
- cross-socket traffic.

The model is calibrated for one Broadwell Xeon E5-2630 v4 node and one ICX build.
It is not yet validated for other CPUs or multi-node systems.

= Packing and unpacking

For a rank $r$, packing is modeled as

$
  T_"pack" = max_r
  (a_0 + a_"run" S_r^p + B_r^p/g_1 + P B_r^p/G_"node").
$

Here:

- $S_r^p$ is the number of strided memory runs;
- $B_r^p$ is the bytes copied while packing;
- $g_1$ is the one-stream copy rate;
- $G_"node"$ is the shared node-memory bandwidth limit;
- $P$ is the rank count.

Unpacking is the same structure with receive-side bytes and receive-side runs:

$
  T_"unpack" = max_r
  (a_0 + a_"run" S_r^u + B_r^u/g_1 + P B_r^u/G_"node").
$

The important physical effect is that a rank does not just copy a fixed number
of bytes. It may copy strided runs, while all ranks also share node memory
bandwidth. These terms explain why pack and unpack time can grow with both
byte volume and rank count.

#figure(
  image("final_plots/01_total_parity.png", width: 78%),
  caption: [Total predicted time versus measured time.],
)

= Exchange

For `alltoallv` and p2p, the exchange time is

$
  T_"exchange" = max_r
  (a_0
  + a_s M_r^s
  + a_c M_r^c
  + B_r^0/g_0
  + B_r^s/g_s
  + B_r^c/g_c
  + P B_r^"tot"/G_"node"
  + Q/G_"QPI").
$

The symbols have direct meanings:

- $M_r^s$, $M_r^c$: same-socket and cross-socket messages;
- $B_r^0$: bytes exchanged with the rank itself or through a local path;
- $B_r^s$, $B_r^c$: same-socket and cross-socket bytes;
- $Q$: aggregate one-way cross-socket traffic;
- $G_"node"$: shared node-memory bandwidth;
- $G_"QPI"$: cross-socket link bandwidth.

For `alltoallw`, the function also includes strided send and receive runs,
because the MPI implementation performs packing and unpacking as part of the
collective.

Separate coefficients are fitted for `alltoallv`, p2p, and `alltoallw`.

#figure(
  image("final_plots/02_exchange_parity.png", width: 78%),
  caption: [Exchange prediction versus exchange measurement.],
)

= Limitations

= What the layout reconstruction verifies

The exact source and destination boxes overlap through
`redist_intersect_boxes()` in `Source/layout.c` and are assigned to exchange
peers in `Source/exchange.c`. The reconstruction was checked against the CSV
summaries:

```
2,106 M1--M3 rows checked
0 mismatches in max_bytes_per_rank
0 mismatches in max_msgs_per_rank
```

This is more than an empirical feature lookup. The same-socket and cross-socket
byte counts are derived from the process grid and the `1node-halves` placement.
It explains, for example, why equal $N$, $P$, bytes, and message counts can still
have very different exchange times.

#figure(
  image("final_plots/07_socket_effect.png", width: 82%),
  caption: [Measured exchange times for four layouts at N=512 and P=16.],
)

A 4-by-4 grid can keep exchange groups on one socket, while a layout that splits
ranks across both sockets sends traffic over the shared cross-socket link.

= Validation

All fitted coefficients are non-negative. The model uses held-out testing:

- leave out one tensor size $N$;
- leave out one complete redistribution case;
- leave out one rank count $P$.

For the 2,106 M1--M3 measurements:

```
leave-one-N-out:
  total median APE = 7.4%
  total p90 APE    = 24.7%

leave-one-case-out:
  total median APE = 6.6%
  total p90 APE    = 18.0%

leave-one-P-out:
  total median APE = 12.2%
  total p90 APE    = 25.9%
```

#figure(
  image("final_plots/03_exchange_error_by_N.png", width: 82%),
  caption: [Exchange prediction error by held-out tensor size.],
)

#figure(
  image("final_plots/04_exchange_error_by_P.png", width: 82%),
  caption: [Exchange prediction error by held-out rank count.],
)

= Comparison with the empirical model

The physical model is not uniformly better at every phase. On identical M1--M3
rows with an observed-time floor of 1 µs for pack and unpack:

#table(
  columns: 3,
  align: (left, center, center),
  [*Quantity*], [*Empirical median / p90*], [*Physical median / p90*],
  [Pack], [5.1% / 14.2%], [8.8% / 52.8%],
  [Exchange], [14.6% / 48.5%], [9.0% / 29.6%],
  [Unpack], [13.6% / 35.9%], [15.2% / 37.4%],
  [Total], [10.4% / 31.1%], [7.4% / 24.5%],
)

The physical model clearly wins exchange and total time. The empirical model is
slightly better for pack and unpack. This makes the physical model preferable
as the main explanation, while the empirical model remains a useful baseline.

#figure(
  image("final_plots/05_total_model_comparison.png", width: 82%),
  caption: [Median total-time error for the two approaches.],
)

#figure(
  image("final_plots/06_exchange_model_comparison.png", width: 82%),
  caption: [Median exchange error for the two approaches.],
)

= Pack and unpack metric caveat

Observed pack and unpack times below 1 µs have denominator-scale relative errors.
For those rows, a sub-microsecond absolute error can become a 100% relative
error. The 1 µs floor therefore prevents meaningless APE spikes.

Rows below 1 µs are still included in total-time error and absolute-error
analysis. They are simply removed from phase-relative pack/unpack APE.

= Scope and limits

- Validated only on M1--M3 one-node redistribution measurements;
- only alltoallv, p2p, and alltoallw are represented;
- the placement is assumed to be `1node-halves`;
- coefficients are fitted for this CPU, compiler, and runtime;
- no multi-node or cross-CPU calibration is available;
- FFT full-total rows include FFT compute stages and should be modeled by stage;
- T8 root, shared-memory, T10 FFT, and library variants need separate equations
  or calibration.

= Summary

The model keeps the simple critical-rank structure,

$
  T_"redist" = T_"pack" + T_"exchange" + T_"unpack",
$

but replaces abstract log-space trends with readable quantities:

- copies and strided memory runs;
- same-socket and cross-socket messages;
- self, same-socket, cross-socket, and node-memory bytes;
- cross-socket aggregate traffic;
- rank-count contention.

It is easier to explain than an empirical regression because every important
term can be traced to a layout or communication operation. It is also testable:
the layout-derived features match the CSV aggregates exactly on all 2,106 M1--M3
rows, and the held-out total and exchange fits improve substantially.

= Experiment-style scaling plots

The following figures compare measured and held-out-predicted curves directly.
Solid lines show measurements and dashed lines show predictions.

#figure(
  image("final_plots/08_slab_zy_total_vs_N_P16.png", width: 82%),
  caption: [slab_zy total time versus tensor size at P=16.],
)

#figure(
  image("final_plots/09_slab_zy_total_vs_P_N512.png", width: 82%),
  caption: [slab_zy total time versus rank count at N=512.],
)

#figure(
  image("final_plots/10_slab_zy_exchange_vs_N_P16.png", width: 82%),
  caption: [slab_zy exchange time versus tensor size at P=16.],
)

#figure(
  image("final_plots/11_slab_zy_alltoallv_phases_vs_N_P16.png", width: 82%),
  caption: [slab_zy, alltoallv phase times versus tensor size at P=16.],
)

#figure(
  image("final_plots/12_socket_layout_exchange_vs_N_P16.png", width: 82%),
  caption: [Socket-sensitive pencil layouts: exchange time versus N at P=16.],
)

= Linearity and the microbenchmark curves

The physical model is linear in the fitted coefficients and additive in each
hardware effect. It is not a constant-bandwidth model: the terms $P B_r^p$,
$P B_r^"tot"$, $B_r^c$, and $Q$ make the prediction grow differently with rank
count, message size, and socket traffic.

The earlier ping-pong bandwidth curve is a separate two-rank microbenchmark.
Its cache/warm-state transitions are not fitted as free knots in the final
model. The model uses the measured redistribution geometry instead. It therefore
captures the major rank-count and cross-socket behavior that is visible in the
M1--M3 measurements, but it does not claim to reproduce every nonlinear
ping-pong, cache, NUMA, or network-size transition.
