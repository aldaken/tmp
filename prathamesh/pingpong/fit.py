#!/usr/bin/env python3
"""Fit the alpha-beta model  time = alpha + beta * bytes  to pingpong.c output.

  alpha (latency)   = intercept of a line fitted to the SMALL messages
  beta  (s / byte)  = slope of a line fitted to the LARGE messages
  bandwidth         = 1 / beta

Usage:
  python3 fit.py run1.csv [run2.csv ...] [--alpha-max 1024] [--beta-min 1048576]
                 [--plot out.png] [--raw-dir DIR]

Confidence intervals: if the raw samples of a CSV exist (pingpong -r; by
default raw/<same name> next to the CSV), the fit also prints 95% confidence
intervals for alpha, the bandwidth and every plotted point, and the plot shows
them as error bars. They come from a bootstrap: each pair's samples are
resampled with replacement, the median over pairs and both fits are redone,
1000 times, and the middle 95% of the results is the interval. They cover the
noise within this one job, not differences between jobs or machines.

Each CSV gets its own fit (e.g. 1 pair vs 8 pairs, in-node vs cross-node).
Into the sheet's calculator ('Alpha-beta model'!B12 = alpha (µs),
B13 = bandwidth (GB/s)) goes the fit whose placement and number of pairs
match the experiment. On the student cluster (one node per job) that is the
in-node run with k = P/2 pairs.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np


def load(path):
    meta, rows = [], []
    with open(path) as f:
        lines = [ln for ln in f if ln.strip()]
    meta = [ln[1:].strip() for ln in lines if ln.startswith("#")]
    data = [ln for ln in lines if not ln.startswith("#")]
    for r in csv.DictReader(data):
        rows.append(r)
    if not rows:
        sys.exit(f"{path}: no data rows")
    b = np.array([float(r["bytes"]) for r in rows])
    t = np.array([float(r["oneway_us_median"]) for r in rows])
    worst = np.array([float(r["oneway_us_worst_pair"]) for r in rows])
    label = f"{rows[0]['pairs']} pair(s), cross-node={rows[0]['cross_node']}"
    # Placement runs are named like intranode_2pairs_crosssocket.csv: add the suffix.
    stem = os.path.splitext(os.path.basename(path))[0]
    if "pairs_" in stem:
        label += ", " + stem.split("pairs_", 1)[1]
    return label, meta, b, t, worst


def load_raw(path, raw_dir, b):
    """Raw samples for one CSV as an array [size][pair][sample], or None if absent."""
    rp = os.path.join(raw_dir or os.path.join(os.path.dirname(path), "raw"), os.path.basename(path))
    if not os.path.exists(rp):
        return None
    d = defaultdict(list)                                   # (bytes, pair) -> samples
    with open(rp) as f:
        for r in csv.DictReader(ln for ln in f if not ln.startswith("#")):
            d[(int(r["bytes"]), int(r["pair"]))].append(float(r["oneway_us"]))
    pairs = sorted({p for _, p in d})
    cells = [[d.get((int(x), p), []) for p in pairs] for x in b]
    n = {len(c) for row in cells for c in row}
    if len(n) != 1 or 0 in n:
        sys.exit(f"{rp}: every size and pair needs the same number of samples")
    return np.array(cells)


def bootstrap(raw, b, small, large, n_boot=1000, seed=1):
    """95% intervals for the plotted medians, alpha and beta (see the top of this file)."""
    rng = np.random.default_rng(seed)                       # fixed: same input, same output
    n_size, n_pair, n_s = raw.shape
    med = np.empty((n_boot, n_size))
    rows = np.arange(n_pair)[None, :, None]
    for i in range(n_size):
        idx = rng.integers(0, n_s, size=(n_boot, n_pair, n_s))
        med[:, i] = np.median(np.median(raw[i][rows, idx], axis=2), axis=1)
    alphas = np.polyfit(b[small], med[:, small].T, 1)[1]
    betas = np.polyfit(b[large], med[:, large].T, 1)[0]
    ci = lambda v: np.percentile(v, [2.5, 97.5], axis=0)
    return ci(med), ci(alphas), ci(betas)


def linfit(x, y):
    """Least-squares line y = a + s*x; returns (a, s)."""
    s, a = np.polyfit(x, y, 1)
    return a, s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--alpha-max", type=float, default=1024,
                    help="largest message (bytes) used for the alpha fit")
    ap.add_argument("--beta-min", type=float, default=1 << 20,
                    help="smallest message (bytes) used for the beta fit")
    ap.add_argument("--plot", help="save a log-log plot to this file")
    ap.add_argument("--raw-dir", help="folder with the raw samples (default: raw/ next to each CSV)")
    args = ap.parse_args()

    results = []
    for path in args.csv:
        label, meta, b, t, worst = load(path)
        small, large = b <= args.alpha_max, b >= args.beta_min
        if small.sum() < 2 or large.sum() < 2:
            sys.exit(f"{path}: need >= 2 points in each fit range; "
                     f"adjust --alpha-max / --beta-min")
        alpha, _ = linfit(b[small], t[small])               # µs
        _, beta = linfit(b[large], t[large])                # µs per byte
        _, beta_w = linfit(b[large], worst[large])          # slowest pair
        bw = 1.0 / beta / 1e3                               # bytes/µs -> GB/s
        bw_w = 1.0 / beta_w / 1e3
        n_half = alpha / beta                               # bytes where alpha == beta term
        raw = load_raw(path, args.raw_dir, b)
        ci = None
        if raw is not None:
            check = np.median(np.median(raw, axis=2), axis=1)
            if np.max(np.abs(check / t - 1)) > 1e-3:
                sys.exit(f"{path}: raw samples do not match the CSV's medians")
            ci = bootstrap(raw, b, small, large)
        results.append((path, label, b, t, alpha, beta, ci))
        print(f"{path}  [{label}]")
        print(f"  alpha (latency)          = {alpha:8.3f} µs   (fit over <= {int(args.alpha_max)} B)")
        print(f"  bandwidth, median pair   = {bw:8.3f} GB/s (fit over >= {int(args.beta_min)} B)")
        print(f"  bandwidth, slowest pair  = {bw_w:8.3f} GB/s")
        print(f"  break-even message size  = {n_half:8.0f} B    "
              f"(smaller: latency-bound, larger: bandwidth-bound)")
        if ci is None:
            print("  95% confidence intervals: no raw samples (run pingpong with -r)")
        else:
            pts, a_ci, b_ci = ci
            half = np.maximum(t - pts[0], pts[1] - t) / t
            print(f"  alpha 95% CI             = {a_ci[0]:8.3f} – {a_ci[1]:.3f} µs")
            print(f"  bandwidth 95% CI         = {1 / b_ci[1] / 1e3:8.3f} – {1 / b_ci[0] / 1e3:.3f} GB/s")
            print(f"  points, 95% CI           = within ±{100 * half.max():.1f}% of the median "
                  f"(widest at {int(b[half.argmax()])} B)")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.set_xscale("log")                                # before plotting, so limits fit the data
        ax.set_yscale("log")
        handles = []                                        # legend: measured, then its model
        for path, label, b, t, alpha, beta, ci in results:
            model = f"model: α={alpha:.2f} µs, BW={1/beta/1e3:.2f} GB/s"
            if ci is None:
                line, = ax.plot(b, t, "o", ms=4, label=f"{label} (measured)")
                handles.append(line)
            else:
                pts, a_ci, b_ci = ci
                bars = ax.errorbar(b, t, yerr=[t - pts[0], pts[1] - t], fmt="o", ms=4, capsize=2,
                                   elinewidth=1, label=f"{label} (measured, 95% CI)")
                handles.append(bars)
                line = bars.lines[0]
                model = (f"model: α={alpha:.2f} µs [{a_ci[0]:.2f}–{a_ci[1]:.2f}], "
                         f"BW={1/beta/1e3:.2f} GB/s [{1/b_ci[1]/1e3:.2f}–{1/b_ci[0]/1e3:.2f}]")
            xs = np.logspace(np.log10(b.min()), np.log10(b.max()), 200)
            handles += ax.plot(xs, alpha + beta * xs, "-", color=line.get_color(), alpha=0.6, label=model)
        sizes = np.concatenate([r[2] for r in results])
        ax.set_xlim(sizes.min() / 2, sizes.max() * 2)      # error bars would widen it to 1 B
        ax.set_xlabel("message size (bytes)")
        ax.set_ylabel("one-way time (µs)")
        ax.set_title("Ping-pong: measured vs α-β model")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(handles=handles, fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
