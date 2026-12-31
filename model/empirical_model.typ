#set page(paper: "a4", margin: 2cm)
#set text(font: "New Computer Modern", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

#align(center)[
  #text(size: 18pt, weight: "bold")[A Simple Model of Redistribution Time]
  #v(4pt)
  #text(size: 10pt)[Empirical geometry-aware model for the measured data]
]

= Purpose and assumptions

Redistribution is split into three phases:

$
  T = T_p + T_e + T_u,
$

where $T_p$ is packing, $T_e$ is communication, and $T_u$ is unpacking.
For each case and communication method, the model is fitted independently.
It is a prediction model, not a complete MPI or hardware simulator.

The measured implementation has one node, a Broadwell Xeon E5-2630 v4,
and one ICX compiler build. The model does not claim multi-node or cross-CPU
accuracy.

= Model

A log-linear model is used for each phase:

$
  log T_"phi"
  = b_0
  + b_1 log N
  + b_2 log P
  + b_3 log N log P
  + b_4 log(A_r / A_c)
  + b_5 log B
  + b_6 log M
  + b_7 log B log P
  + b_8 h(B).
$

The variables are:

- $N$: tensor size,
- $P$: number of ranks,
- $B = "max bytes per rank"$: maximum data carried by a rank,
- $M = "max messages per rank"$: maximum number of nonempty messages,
- $A_r / A_c$: process-grid row/column aspect ratio.

The size-regime term is

$
  h(B) = max(0, log B - log("1 MiB")).
$

It allows behavior above 1 MiB per rank to differ from behavior below 1 MiB.
The 1 MiB boundary is fixed before fitting; it is not selected by minimizing
error on the held-out folds.

Each fitted phase is transformed back from log space:

$
  hat(T)_"phi" = exp(log T_"phi"),
  quad
  hat(T) = hat(T)_"p" + hat(T)_"e" + hat(T)_"u".
$

= Human-readable interpretation

The terms describe different hardware and algorithm effects:

- $N$ and $P$ describe the scale and concurrency of the redistribution.
- $B$ describes the volume that must pass through a rank's memory or network.
- $M$ describes message startup and scheduling overhead.
- $log B log P$ captures contention: increasing rank count changes the cost
  of moving the same bytes.
- The aspect ratio captures grid geometry and the layout of sending ranks.
- The 1 MiB hinge represents a changed regime: smaller transfers are more
  latency- and cache-sensitive, while larger transfers become increasingly
  limited by streaming memory bandwidth or shared communication resources.

The model is deliberately not a detailed $alpha$--$beta$ fit. The available
redistribution rows contain $B$ and $M$ that vary together, so independently
fitted $alpha$ and $beta$ coefficients become unreliable. The current form
estimates their combined scaling effect directly.

= Validation

Each case/method group is fitted separately. The evaluator performs
leave-one-tensor-size-out validation:

1. hold out every repetition at one value of $N$;
2. fit on the remaining tensor sizes;
3. predict pack, exchange, unpack, and total time;
4. repeat for every $N$ with enough training observations.

Microbenchmark rows with no three phase fields are excluded from redistribution
scoring.

Before interpreting FFT-specific fit error, the measured data must be separated
into transpose and compute stages. The raw stage files verify this distinction:

- in T9, `T10_stages.csv`, and `T12_fft_stages.csv`, FFT and transpose stages
  are stored independently;
- in T10, the transpose stage (`tr1_us`) equals the summary `exchange_us`
  for `fft_slab_fwd` at $P = 16$, $N = 512$;
- the summary `total_us` is the full FFT total, not simply
  `pack_us + exchange_us + unpack_us`;
- T12 stage data includes copy, FFT-before-transpose, transpose, and
  FFT-after-transpose stages, plus a separately measured full total.

Therefore, the 14.0% result of the empirical evaluator is a useful baseline,
but it is not a clean transpose-only FFT validation. It mixes rows whose total
includes FFT computation with rows measuring redistribution alone. The FFT
$N = 512$ error cannot be interpreted as transpose scaling alone until
`T9`/`T10`/`T12_fft` totals are compared with their stage files.

#figure(
  image("human_model_fit.png", width: 100%),
  caption: [Held-out fit of the simple model.],
)

The measured result is:

- median absolute percentage error: 14.0%,
- 90th-percentile absolute percentage error: 48.5%,
- pack median error: 5.2%,
- exchange median error: 14.7%,
- unpack median error: 11.6%.

On the identical 2,106 M1--M3 leave-$N$-out rows, the exact-geometry physical
model has a better exchange fit (9.0%/29.6% versus 14.6%/48.5% median/p90)
and a better total fit (7.4%/24.5% versus 10.4%/31.1%). With a $1" µs"$
floor applied to pack/unpack relative errors, empirical pack/unpack are
5.1%/14.2% and 13.6%/35.9%; physical pack/unpack are 8.8%/52.8% and
15.2%/37.4%. The empirical model remains preferable for pack, while unpack
is similar. Exchange is the clear physical-model advantage.

#figure(
  image("fig10_empirical_vs_physical.png", width: 100%),
  caption: [Empirical and physical phase errors on identical M1--M3 rows.],
)

= Why the fit is useful

The model is substantially better than the original four-feature log-log
baseline, whose median total error was 19.6% and p90 error was 60.1%.
It improves phase prediction by giving pack, exchange, and unpack explicit
geometry information rather than treating every $N$ and $P$ combination as
an abstract power-law trend.

The prediction-versus-observation plot also shows why absolute error should
not be judged only visually: time spans many orders of magnitude, and small
relative misses become more visible only after separating phase error and
errors at each tensor size.

= Hardware and data limits

This is not an unconditional physical model. It has the following limits:

- validation covers one node and one Broadwell build only;
- same-socket, cross-socket, NUMA, and inter-node paths are not explicitly
  separated;
- the 1 MiB hinge is a practical fixed regime split, not a measured cache-size
  boundary;
- CSV summaries provide aggregate maximum bytes and messages per rank, not
  the complete per-rank segment or peer-destination histogram;
- coefficients are fitted separately by case and method;
- the model does not account for multi-node links or contention on a network;
- FFT cases remain a source of systematic error, especially at
  $N = 512$, but their totals combine transpose and FFT compute stages;
  a clean model must validate the stages separately;
- the empirical total-time result should not be extrapolated to unseen FFT
  implementations without matching stage-aware data.

Therefore, the model should be reported as a simple empirical description for
this dataset. It is suitable for interpolation and comparative predictions
within the measured machine and node scope, not as proof of general scaling
on different hardware.

= Summary

A simple equation structure is enough to represent the major measured effects:
volume, concurrency, message count, grid geometry, and a streaming-size regime.
It avoids fitting arbitrary ping-pong peaks or many curve-selected knots.
The remaining hardware limitations are explicit, and the model is still
validated against held-out data rather than in-sample measurements.
