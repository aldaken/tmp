#set page(paper: "a4", margin: 2cm)
#set text(font: "New Computer Modern", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

#let tightUnder(body, label) = {
  math.underbrace(
    body,
    box(width: 0pt, place(top + center, box(width: 20em, align(center, text(size: 0.75em, label))))),
  )
}

#let tightOver(body, label) = {
  math.overbrace(
    body,
    box(width: 0pt, place(bottom + center, box(width: 20em, align(center, text(size: 0.75em, label))))),
  )
}

#align(center)[
  #text(size: 18pt, weight: "bold")[Physical Model of Redistribution Time]
  #v(4pt)
  #text(size: 10pt)[Simplified model based on layout and communication geometry]
]

Assuming:
- all ranks start/stop sending at the same time (so we take the maximum over ranks)
- we have $R$ ranks, $r in [R]$

#line(length: 100%, stroke: 0.5pt)

Total redistribution time:
$
  T_"redist" = T_"pack" + T_"exchange" + T_"unpack"
$

= Packing and Unpacking

Packing and unpacking follow the same structure, using send-side quantities ($p$) for packing and receive-side quantities ($u$) for unpacking:

$
  T_"pack" = max_r (
    tightUnder(a_0 + a_"run" S_r^p, "overhead and runs") +
    tightUnder(1/g_1 + P/G_"node", "local and shared memory") dot
    tightOver(B_r^p, "bytes")
  )
$

$
  T_"unpack" = max_r (
    tightUnder(a_0 + a_"run" S_r^u, "overhead and runs") +
    tightUnder(1/g_1 + P/G_"node", "local and shared memory") dot
    tightOver(B_r^u, "bytes")
  )
$

- $S_r^p, S_r^u$: strided memory runs
- $B_r^p, B_r^u$: bytes copied during pack/unpack
- $g_1$: single-stream copy rate
- $G_"node"$: shared node-memory bandwidth limit
- $P$: rank count (captures contention as $P$ grows)

#figure(
  image("final_plots/01_total_parity.png", width: 70%),
  caption: [Total predicted time versus measured time.],
)

= Exchange

Exchange uses an extended $alpha$-$beta$ model with socket-aware message and byte terms, plus shared-node and cross-socket contention:

$
  T_"exchange" = max_r (
    a_0 + a_s M_r^s + a_c M_r^c +
    B_r^0 / g_0 + B_r^s / g_s + B_r^c / g_c +
    (P B_r^"tot") / G_"node" + Q / G_"QPI"
  )
$

- $M_r^s, M_r^c$: same-socket and cross-socket messages
- $B_r^0$: local / self-exchange bytes
- $B_r^s, B_r^c$: same-socket and cross-socket bytes
- $B_r^"tot"$: total exchanged bytes for rank $r$
- $Q$: aggregate one-way cross-socket traffic
- $G_"QPI"$: cross-socket link bandwidth

Notes on collectives:
- `alltoallw` also includes strided send/receive run terms because MPI performs packing/unpacking inside the collective.
- Coefficients are fitted separately for `alltoallv`, p2p, and `alltoallw`.

#figure(
  image("final_plots/02_exchange_parity.png", width: 70%),
  caption: [Exchange prediction versus exchange measurement.],
)

// #figure(
//   image("final_plots/07_socket_effect.png", width: 82%),
//   caption: [Measured exchange times for four layouts at N=512 and P=16.],
// )

= Limitations

- Hardware and build scope: calibrated for one Broadwell Xeon E5-2630 v4 node, one ICX build, and `1node-halves` placment; not validated on other CPUs or multi-node runs.
- Collectives and variants: only `alltoallv`, p2p, and `alltoallw` are modeled (M1, M2, M3); T8 root, shared-memory, T10 FFT, and library variants need separate equations or fits.
- FFT totals: full FFT rows include compute stages and should be modeled per stage.
- Metric floor: pack/unpack relative error uses a 1 us floor to avoid denominator spikes; sub-1 us rows stay in total and absolute error checks.
- Non-linear effects: additive linear terms do not capture every ping-pong, cache, NUMA, or network-size transition.

= Validation and Parameter Extraction

Layout quantities come from `redist_intersect_boxes()` in `Source/layout.c` and peer assignment in `Source/exchange.c`. Parameter fitting uses non-negative regression on measured stage times and geometry features, checked with held-out splits (leave-one-$N$-out, leave-one-case-out, leave-one-$P$-out) on 2,106 M1--M3 rows.

#figure(
  image("final_plots/03_exchange_error_by_N.png", width: 82%),
  caption: [Exchange prediction error by held-out tensor size.],
)

#figure(
  image("final_plots/04_exchange_error_by_P.png", width: 82%),
  caption: [Exchange prediction error by held-out rank count.],
)

= Tables and Comparisons

== Layout Check Summary

#table(
  columns: 2,
  align: (left, right),
  [*Check*], [*Result*],
  [M1--M3 rows checked], [2,106],
  [max_bytes_per_rank mismatches], [0],
  [max_msgs_per_rank mismatches], [0],
)

== Held-Out Validation (2,106 M1--M3 Rows)

#table(
  columns: 3,
  align: (left, center, center),
  [*Split*], [*Median APE*], [*p90 APE*],
  [leave-one-$N$-out], [7.4%], [24.7%],
  [leave-one-case-out], [6.6%], [18.0%],
  [leave-one-$P$-out], [12.2%], [25.9%],
)

== Empirical vs. Physical Model (1 us Pack/Unpack Floor)

#table(
  columns: 3,
  align: (left, center, center),
  [*Quantity*], [*Empirical median / p90*], [*Physical median / p90*],
  [Pack], [5.1% / 14.2%], [8.8% / 52.8%],
  [Exchange], [14.6% / 48.5%], [9.0% / 29.6%],
  [Unpack], [13.6% / 35.9%], [15.2% / 37.4%],
  [Total], [10.4% / 31.1%], [7.4% / 24.5%],
)

// #figure(
//   image("final_plots/05_total_model_comparison.png", width: 82%),
//   caption: [Median total-time error for the two approaches.],
// )

// #figure(
//   image("final_plots/06_exchange_model_comparison.png", width: 82%),
//   caption: [Median exchange error for the two approaches.],
// )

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