#set page(paper: "a4", margin: 2cm)
#set text(font: "New Computer Modern", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

#align(center)[
  #text(size: 18pt, weight: "bold")[A Physical Model of Redistribution Time]
  #v(4pt)
  #text(size: 10pt)[Exact-layout geometry, measured on the M1--M3 one-node data]
]

= Purpose

The model is reconstructed from `Source/layout.c` and `Source/exchange.c` rather
than from aggregate trends in $N$ and $P$. It predicts the slowest rank's time:

$
  T = T_"pack" + T_"exchange" + T_"unpack".
$

The pack and unpack components describe copy work. The exchange component
separates self, same-socket, and cross-socket traffic. Shared node memory and
one-way QPI traffic are represented explicitly.

This is a machine-calibrated model for one Broadwell Xeon E5-2630 v4 node and
one ICX build. It is not a claim about a different CPU or a multi-node network.

= Exact layout features

For every rank $r$, the implementation intersects its source box with every
peer's destination box. This gives:

- $B_r^s$, $B_r^c$, $B_r^0$: same-socket, cross-socket, and self bytes;
- $M_r^s$, $M_r^c$: same-socket and cross-socket message counts;
- $S_r^s$, $S_r^u$: strided send and receive runs;
- $Q = max(Q_(0 -> 1), Q_(1 -> 0))$: aggregate one-way cross-socket bytes.

The 2-socket placement is reconstructed as the first $P/2$ ranks on socket 0
and the remaining ranks on socket 1.

The reconstructed remote bytes and messages were checked against the CSV
columns `max_bytes_per_rank` and `max_msgs_per_rank`:

```
physical-model rows=2106
geometry verification: checked=2106 mismatches=0
```

= Pack and unpack

For the ranks that require packing, the model is

$
  T_"pack"
  = max_r
  (a_0 + a_"run" S_r^p
  + B_r^p / g_1
  + P B_r^p / G_"node").
$

The four terms are:

- $a_0$: fixed phase overhead;
- $a_"run" S_r^p$: strided `memcpy` run cost;
- $B_r^p/g_1$: bytes copied on a single copy stream;
- $P B_r^p/G_"node"$: aggregate memory-bandwidth contention as rank count grows.

Unpack has the same form with receive-side bytes and strided runs:

$
  T_"unpack"
  = max_r
  (a_0 + a_"run" S_r^u
  + B_r^u / g_1
  + P B_r^u / G_"node").
$

= Exchange

For `alltoallv` and p2p:

$
  T_"exchange"
  = max_r
  (a_0
  + a_s M_r^s
  + a_c M_r^c
  + B_r^0/g_0
  + B_r^s/g_s
  + B_r^c/g_c
  + P B_r^"tot"/G_"node"
  + Q/G_"QPI").
$

This makes the hardware categories visible:

- $a_s M_r^s$, $a_c M_r^c$: message overhead for same- and cross-socket peers;
- $B_r^0/g_0$: self-transfer or local path;
- $B_r^s/g_s$: same-socket transfer;
- $B_r^c/g_c$: cross-socket transfer;
- $P B_r^"tot"/G_"node"$: shared node-memory bandwidth;
- $Q/G_"QPI"$: cross-socket aggregate-link contention.

For `alltoallw`, packing and unpacking are handled by the MPI implementation,
so the exchange model adds strided send and receive run terms:

$
  T_"exchange"^"alltoallw"
  = T_"exchange" + a_"run"
    (S_r^"send" + S_r^"receive").
$

Separate coefficients are fitted for `alltoallv`, p2p, and `alltoallw`.

= Fitted coefficients

The coefficients fitted on all M1--M3 rows are listed without renormalization:

```text
pack:
  [0.425381, 0.00865086, 0.000159171, 2.02408e-05]

alltoallv exchange:
  [0.703291, 1.11902, 1.00431, 0.000175490,
   0.000263683, 0.000408314, 1.07589e-05, 6.7677e-05]

p2p exchange:
  [3.42714, 0.390275, 0.501469, 7.66389e-05,
   0.000296085, 0.000422123, 1.05675e-05, 6.77368e-05]

alltoallw exchange:
  [1.58027, 1.17951, 0.995441, 0.0169685,
   0.000248421, 0.000253185, 0.00041152,
   1.71031e-05, 5.81877e-05]

unpack:
  [0.175344, 0.00489807, 0.000146263, 1.42265e-05]
```

The coefficient $1/(b \cdot 10^3)$ gives bandwidth in GB/s when $b$ is in
microseconds per byte.

The byte coefficients imply useful inverse-bandwidth scales: the fitted pack
$g_1$ is approximately 6.28 GB/s and $G_"node"$ approximately 49.4 GB/s.
The aggregate terms should be interpreted as fitted system limits, not single
hardware specifications.

= Validation

All 2,106 M1--M3 rows are phase-valid redistribution measurements for
`alltoallv`, p2p, and `alltoallw`. Each coefficient set is fitted with
non-negative relative-error least squares. Three held-out protocols are used:

1. leave out every repetition at one tensor size $N$;
2. leave out one complete redistribution case;
3. leave out one rank count $P$.

#figure(
  image("physical_model_fit.png", width: 100%),
  caption: [Held-out exact-geometry model predictions.],
)

Measured held-out results:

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

Exchange errors are much lower than the empirical model:

```
leave-one-N-out exchange median APE = 9.0%
leave-one-case-out exchange median APE = 7.7%
leave-one-P-out exchange median APE = 14.4%
```

= Honest empirical versus physical comparison

The physical model should not be described as uniformly better. On the identical
2,106 M1--M3 leave-$N$-out rows, a direct comparison is:

#table(
  columns: 4,
  align: (left, center, center, center),
  [*Quantity*], [*Empirical median / p90*], [*Physical median / p90*], [*Better*],
  [Pack], [5.1% / 14.2%], [8.8% / 52.8%], [Empirical],
  [Exchange], [14.6% / 48.5%], [9.0% / 29.6%], [Physical],
  [Unpack], [13.6% / 35.9%], [15.2% / 37.4%], [Similar],
  [Total], [10.4% / 31.1%], [7.4% / 24.5%], [Physical],
)

Pack and unpack percentages use a $1" µs"$ lower bound on observed phase time.
Without this floor, denominator-scale noise makes p90 values appear as 100%
for both physical phases. Rows below 1 µs are retained in absolute-error and
total-time analysis, but excluded from relative phase APE. Absolute physical
residuals are about 41.1 µs median and 12990.7 µs p90 for pack, and 63.9 µs
median and 14117.4 µs p90 for unpack, for rows at or above the floor.

The physical model is therefore strongest for exchange and weakest at the
pack/unpack tails. This is a real limitation, not only a small-value percentage
artifact. At $N=16$, physical pack/unpack relative error is large but absolute
median residuals are only about 1.8/2.9 µs. At $N=512$, pack/unpack residuals
can still be tens of thousands of microseconds. The absolute and relative views
must both be reported.

A hybrid result keeps the exact-geometry exchange fit and uses the empirical
log model for pack and unpack. On leave-$N$-out M1--M3 data it gives:

```
total median/p90 = 6.4% / 21.6%
pack median/p90  = 5.1% / 14.3% (1 µs floor)
exchange median/p90 = 9.0% / 29.6%
unpack median/p90 = 13.6% / 35.9% (1 µs floor)
```

The hybrid improves total and exchange fit and avoids the raw physical
pack/unpack denominator tail. Absolute residuals should still be reported
because relative APE does not describe timer-scale accuracy by itself.

#figure(
  image("fig10_empirical_vs_physical.png", width: 100%),
  caption: [Empirical and physical phase errors on identical M1--M3 rows.],
)

= Why it improves the empirical model

The physical model uses exact geometry instead of indirect features. It separates
measurements that the aggregate CSV features cannot distinguish:

- same-socket versus cross-socket traffic;
- self copies versus remote traffic;
- strided versus contiguous copy runs;
- `alltoallv`, p2p, and `alltoallw`;
- rank-count memory contention.

For example, `pencil_xy` and `ypencil_zpencil` can have equal $N$, $P$, bytes,
and message counts while different cross-socket traffic. The process-grid
coloring determines that split, so the empirical aggregate features miss a real
hardware bottleneck.

= FFT and aggregate-total caveat

The FFT stage CSVs separate compute and transpose stages. In T10,
`tr1_us` equals `exchange_us`, while `total_us` includes FFT computation.
T12 stage data separately reports copy, pre-transpose FFT, transpose,
post-transpose FFT, and full total.

The M1--M3 validation therefore covers raw redistribution and transpose data,
not full FFT total-time prediction. FFT totals require stage-aware modeling.

= Scope and limits

- The validation is one-node, one Broadwell CPU build, and ICX 2026.2.1.
- The placement is explicitly assumed to be `1node-halves` for the socket split.
- No inter-node data is present.
- Coefficients are fitted, but the geometry terms are reconstructed from source.
- The model is most reliable for the seven M1--M3 redistribution families and
  the three tested communication methods.

= Summary

This model is still fitted, but the fitted quantities correspond to visible
mechanisms: run overhead, copy bandwidth, message latency, same-socket transfer,
cross-socket transfer, node-memory contention, and QPI contention. It validates
more strongly than the empirical log-model and provides a direct link
from `Source/layout.c` and `Source/exchange.c` to the measured timings.
