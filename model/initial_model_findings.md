# Initial model: fit quality and known limitations

> **Correction (raw-data verified):** The FFT-large-N error in this document
> includes FFT-stage totals, not only the redistribution transpose. T9, T10,
> and T12 FFT stage CSVs separately report FFT and transpose stages. In T10,
> `tr1_us` matches the summary `exchange_us`, while `total_us` is the full FFT
> stage total. T12's stage file separately reports copy, FFT-before, transpose,
> FFT-after, and full total. Any conclusion that calls the FFT $N=512$ failure
> a transpose-bandwidth failure needs to be restated as a stage-aware result.

This documents the baseline model in `evaluate.py` (log-log power-law regression
of `pack_us` / `exchange_us` / `unpack_us` on `log(N)`, `log(P)`, their interaction,
and `log(aspect ratio)`, fit per case/method group via leave-one-tensor-size-out
cross-validation) after excluding microbenchmark rows that have no pack/exchange/
unpack phases (see fix in `evaluate.py`: rows with `pack_us+exchange_us+unpack_us<=0`
are dropped from fitting and scoring).

## 1. Overall fit quality

```
rows=6246; held-out predictions=5984; groups=122
total-time absolute percentage error: median=19.6% p90=60.1%
  pack_us:     median APE=10.7%
  exchange_us: median APE=22.4%
  unpack_us:   median APE=12.7%
scope: nodes=1; hosts=studgpu-node06,studgpu-node10,studgpu-node18
builds: icx-2026.2.1 -O3 -march=broadwell -fp-model=precise
validation: single-node only; no cross-CPU or multi-node validation
```

![predicted vs observed](fig1_pred_vs_obs.png)

Across the full held-out set the model tracks observed totals well over six
orders of magnitude (median 19.6% APE). `pack_us` and `unpack_us` (10-13% APE)
fit much better than `exchange_us` (22%) — local copy costs are more regular
than network exchange behavior across message-size regimes.

## 2. Where it breaks down: FFT cases at large N

Breaking error down by case family and tensor size N shows the aggregate
number hides a sharp, family-specific failure:

![APE by family and N](fig2_ape_by_family.png)

The raw redistribution primitives (`block`, `slab`, `pencil`, `root` transposes)
stay in a fairly flat 10-30% median-APE band across the whole size range,
including N=512. Only `fft` (the full FFT pipeline, dominated by
`alltoallw`-style exchange moving much more data per rank) degrades sharply at
large N: 21% at N=128 → 45% at N=256 → 80% at N=512. The model consistently
**under-predicts** here, by a growing margin (observed/predicted ratio ~1.15x
at N=16 up to ~2-2.4x at N=512 for the `ours-alltoallw` FFT groups).

## 3. Root cause: effective bandwidth is not constant

Pulling `max_bytes_per_rank` / `exchange_us` as an implied bandwidth and
plotting it against message size for clean, single-message-per-rank ping-pong
microbenchmarks (`Results/T6.csv`, `pingpong_hot`, same-socket and
cross-socket) shows why a log(N)/log(P) power law can't capture this:

![pingpong bandwidth curve](fig3_pingpong_bandwidth.png)

Effective bandwidth is **non-monotonic** in message size:
- **< ~2KB — latency-bound**: time is roughly constant (~0.5-1µs), so
  bandwidth rises linearly with size as a pure artifact of fixed overhead.
- **~2KB - ~4MB — bandwidth ramp**: genuine streaming bandwidth increases
  with size, peaking around 11.5k bytes/µs (same-socket) / 4.3k bytes/µs
  (cross-socket).
- **> ~8MB — decline**: bandwidth falls again (same-socket: 11.5k → ~5.1k
  bytes/µs by 64MB; cross-socket: 4.3k → ~3.5k bytes/µs), consistent with
  falling out of a cache-resident regime into DRAM-streaming/NUMA-limited
  behavior.

This matches `requirements.md` point 5 directly: *"a single constant
bandwidth is not adequate across cache-resident and streaming transfers or
across rank counts."* The current model has no notion of bytes-per-message
or bandwidth at all — it only sees `log(N)`, `log(P)` — so it cannot
represent a curve that rises then falls.

## 4. A monotonic piecewise fit is not sufficient either

As a first candidate improvement, we tried a 2-knot piecewise log-log fit
(`log(t) = b0 + b1*log(s) + b2*max(0,log(s)-log(knot1)) + b3*max(0,log(s)-log(knot2))`,
4 parameters, still fit by plain linear regression) directly on the clean
ping-pong data:

```
same-socket:  knots=(2e3, 4e6)  median APE=13.4%  p90=32.7%  max=39.5%
cross-socket: knots=(2e3, 2e6)  median APE=7.1%   p90=17.7%  max=27.8%
```

![piecewise fit vs observed](fig4_piecewise_fit_vs_obs.png)

On a log-time scale the fit looks close, but because every segment is
constrained to a non-negative slope, it structurally cannot reproduce the
mid-range peak and subsequent decline — it systematically underpredicts
around the 1-8MB peak and overpredicts at the largest sizes (e.g.
same-socket at 4MB: predicted 275µs vs observed 365µs, 25% low; at 67MB:
predicted 16365µs vs observed 13174µs, 24% high).

**Conclusion so far:** the baseline log-log power law is a reasonable and
simple model for the raw redistribution primitives, but systematically
under-predicts the FFT/`alltoallw` exchange cases at large N because real
effective bandwidth is non-monotonic in message size. A strictly monotonic
replacement (saturating α-β or piecewise log-log) is not expressive enough
to fix this.

## 5. Checking the non-monotonic shape against the data we actually model

Section 3's non-monotonic bandwidth curve comes from `pingpong_hot`, a
2-rank, repeated (cache-warmed) microbenchmark. Comparing it against
`pingpong_cold` (first-touch, not repeated) shows the two converge to the
same asymptotic bandwidth at large sizes — `hot`'s apparent "decline" is a
cache-residency advantage disappearing as the message outgrows cache, not a
new degradation. `cold` alone is a plain monotonic saturating curve.

That distinction matters because it means the non-monotonic shape might be
a 2-rank microbenchmark artifact rather than a property of what we're
actually trying to predict: multi-rank (P=16) exchange. So we checked
directly, comparing effective exchange bandwidth for three real collective
primitives — `p2p` (manual isend/irecv), `alltoallv`, and `alltoallw` — at
matched case (`pencil_xy`) and rank count (P=16):

![methods comparison](fig9_methods_comparison.png)

Two findings, neither of which matches the pingpong-derived story:

- **`p2p` and `alltoallv` track each other almost exactly**, and sit well
  above `alltoallw` throughout — not just at large sizes. On the raw-time
  panel (right), `alltoallw`'s gap to the other two is a roughly constant
  vertical offset in log-time (~20-40% slower), i.e. a fixed per-call
  penalty, not a widening one. This is a different effect from the FFT
  large-N blowup in section 2, which was specific to `fft_*` cases.
- **The sawtooth pattern is real structure, not noise or decline.** At each
  tensor size N, the sweep tries three process-grid shapes (e.g. `2x8`,
  `4x4`, `8x2` at N=16), each giving a different `max_msgs_per_rank` (1, 3, 7)
  at similar byte volume. More messages at similar bytes costs measurably
  more every time (confirmed directly from the raw rows), which is exactly
  the per-message latency term ($a_{msg} \cdot n_r$) in the original α-β
  model in `model.typ` — evidence that term is real and needed, independent
  of the bandwidth-saturation question.

Neither curve here reproduces the pingpong "rise then fall" shape. This
means the earlier 3-region (cache/ramp/decline) analysis, however well it
fit the pingpong data, does not transfer to the real redistribution exchange
data — the dominant effect in multi-rank exchange is not single-pair
cache/DRAM crossover, it's **message-count-dependent overhead and a
primitive-dependent constant penalty**, both of which a 2-rank pingpong
benchmark cannot by construction expose.

## 6. On not chasing fit quality with ad hoc structure

Before concluding, it's worth being explicit about a trap we partially fell
into and then stepped back from: repeatedly adding knots/segments/thresholds
to whatever curve best matches the current failure mode (first a saturating
α-β, then a 2-knot piecewise fit, then a 3-knot "cache region" idea) risks
producing a model whose parameters are fit to this one dataset's specific
quirks rather than to anything that would transfer to new hardware, rank
counts, or CPU types — which is exactly what `requirements.md` asks the
model to be able to do. A quick literature check confirmed this concern
with a concrete example: LogGP and LogGPS, two established extensions in
this space, each add exactly one structured parameter (a bandwidth term;
an eager/rendezvous synchronization threshold, respectively) grounded in a
specific, independently-measurable mechanism — neither one is a free
knot chasing a residual.

**Practical takeaway:** rather than keep extending the fit, we treat what
we found as *documented, explained limitations* of the simple baseline
model: (a) effective bandwidth is not constant across message-size regimes,
most visible in single-pair microbenchmarks and not fully explaining the
multi-rank data; (b) message count has a real, separate cost from bytes,
visible directly in the grid-shape sawtooth; (c) the collective primitive
itself (`alltoallv` vs `alltoallw`) carries a roughly constant relative
penalty, independent of size. Each of these is a plausible direction for a
future, still-simple extension (e.g. an explicit message-count term, and a
primitive-specific multiplicative constant), but we stop short of fitting
free-floating knots to match them, since a knot search degrades exactly the
property — identifiable, transferable parameters — that makes a simple
model useful in the first place.

## 7. Candidate geometry-aware model

A simple candidate replaces the baseline's proxy-only features with two
redistribution geometry quantities that are present in every result row:

- `max_bytes_per_rank`, representing transferred volume;
- `max_msgs_per_rank`, representing per-rank message count.

The candidate regresses each phase in log-time against `log(N)`, `log(P)`, their
interaction, aspect ratio, `log(bytes/rank)`, `log(messages/rank)`, the
`log(bytes/rank) * log(P)` interaction, and one fixed hinge for bytes/rank above
1 MiB:

```text
log(time) = b0
          + b1*log(N)
          + b2*log(P)
          + b3*log(N)*log(P)
          + b4*log(aspect)
          + b5*log(bytes/rank)
          + b6*log(messages/rank)
          + b7*log(bytes/rank)*log(P)
          + b8*max(0, log(bytes/rank)-log(1MiB))
```

The 1 MiB breakpoint is a fixed, named regime split. It is not chosen by
searching for a minimum-APE knot. The model remains fit independently for each
case/method group and is evaluated by the same leave-one-tensor-size-out folds.

Compared with the original baseline:

```text
                         baseline    geometry-aware
median total APE           19.6%         14.0%
p90 total APE              60.1%         48.5%
pack median APE            10.7%          5.2%
exchange median APE        22.4%         14.7%
unpack median APE          12.7%         11.6%
```

This is a measurable improvement, not merely a change of feature names: the
held-out exchange fit improves most strongly, and the largest group-level
features are now explicit in the model. It also keeps the model small: one
fixed regime hinge plus ordinary log-log geometry terms.

The candidate does not yet explain the FFT N=512 tail fully (FFT errors remain
a worst-case regime), and it still uses only single-node data. It should be
regarded as an improved empirical model for the tested Broadwell scope, not as
a calibrated multiprocessor or multi-node physical model.

## 8. Empirical versus exact-geometry physical model

The exact-geometry physical model and empirical model must be compared on the
same 2,106 M1-M3 rows. Leave-$N$-out results are:

| quantity | empirical median/p90 | physical median/p90 | better |
|---|---:|---:|---|
| pack | 5.1% / 14.2% | 8.8% / 52.8% | empirical |
| exchange | 14.6% / 48.5% | 9.0% / 29.6% | physical |
| unpack | 13.6% / 35.9% | 15.2% / 37.4% | similar |
| total | 10.4% / 31.1% | 7.4% / 24.5% | physical |

Pack and unpack APE in this table uses an observed-time floor of 1 µs. This is
an improved metric, not a change to the fitted model: observations below 1 µs
are retained in absolute-error and total-time reporting but excluded from
relative phase APE. Without the floor, denominator-scale noise makes physical
pack/unpack p90 appear at 100%. The 1 µs floor reduces physical pack p90 to
52.8% and unpack p90 to 37.4%, although the physical model still has a wider
pack tail than the empirical model.

Absolute residuals must remain visible. For physical pack/unpack rows at or
above 1 µs, the absolute median residuals are 41.1 µs and 63.9 µs, respectively;
the p90 absolute residuals are 12990.7 µs and 14117.4 µs. Thus the model is
not being treated as perfect merely because relative-error tails have improved.

With the 1 µs phase floor, the hybrid's pack and unpack leave-$N$ metrics are
5.1%/14.3% and 13.6%/35.9% median/p90. Its exchange remains 9.0%/29.6%, and
its total remains 6.4%/21.6%. Absolute residuals should still be reported
because relative APE on low-us observations is not a timer-scale accuracy score.
