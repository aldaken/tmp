#!/usr/bin/env python3
"""Fit the alpha-beta model  time = alpha + beta * bytes  to pingpong.c output.

  alpha (latency)   = intercept of a line fitted to the SMALL messages
  beta  (s / byte)  = slope of a line fitted to the LARGE messages
  bandwidth         = 1 / beta

Usage:
  python3 fit.py run1.csv [run2.csv ...] [--alpha-max 1024] [--beta-min 1048576]
                 [--plot out.png]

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
        results.append((path, label, b, t, alpha, beta))
        print(f"{path}  [{label}]")
        print(f"  alpha (latency)          = {alpha:8.3f} µs   (fit over <= {int(args.alpha_max)} B)")
        print(f"  bandwidth, median pair   = {bw:8.3f} GB/s (fit over >= {int(args.beta_min)} B)")
        print(f"  bandwidth, slowest pair  = {bw_w:8.3f} GB/s")
        print(f"  break-even message size  = {n_half:8.0f} B    "
              f"(smaller: latency-bound, larger: bandwidth-bound)")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for path, label, b, t, alpha, beta in results:
            line, = ax.loglog(b, t, "o", ms=4, label=f"{label} (measured)")
            xs = np.logspace(np.log10(b.min()), np.log10(b.max()), 200)
            ax.loglog(xs, alpha + beta * xs, "-", color=line.get_color(), alpha=0.6,
                      label=f"model: α={alpha:.2f} µs, BW={1/beta/1e3:.2f} GB/s")
        ax.set_xlabel("message size (bytes)")
        ax.set_ylabel("one-way time (µs)")
        ax.set_title("Ping-pong: measured vs α-β model")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
