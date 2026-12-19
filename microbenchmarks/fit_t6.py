#!/usr/bin/env python3
"""Fit the model parameters of T6 (alpha, beta, gamma) from Results/T6.csv and Results/raw/T6.csv.

  python3 microbenchmarks/fit_t6.py [--results Results] [--boot 500]

Ping-pong (one-way time t for n bytes), per placement (same socket / across the sockets), cold cache:
  small messages (8 B - 1 KiB, eager protocol):  t = alpha + n * beta_small
  large messages (64 KiB - 64 MiB):              t = alpha_large + n / B,   B = 1 / beta in GB/s
  Weighted least squares on the per-size medians, weights 1/t (relative errors, so the largest messages
  do not decide alone). The hot runs (one buffer, the old ping-pong) are not fitted: they show what the
  cache hides, as the ratio hot/cold per size.
copy_bw (gamma): copy rate per rank = bytes per rank / median time, per P and N, cold; and the node's
  total (P x per rank).
95% confidence intervals: bootstrap over the raw runs (each size's runs resampled with replacement,
  medians and fits redone). They cover the noise within this one job, not between jobs or nodes.

Writes <results>/T6_fit.csv and <results>/plots/T6.png and prints a summary.
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np

SMALL = (8, 1024)
LARGE = (64 << 10, 64 << 20)


def load_raw(path):
    runs = defaultdict(list)   # (case, method, N, P) -> times in us
    with open(path) as f:
        for r in csv.reader(f):
            if not r or r[0] == "id":
                continue
            runs[(r[1], r[2], int(r[3]), int(r[4]))].append(float(r[9]))
    return {k: np.array(v) for k, v in runs.items()}


def wls(n, t):
    """t = a + b n, weights 1/t. Returns (a, b)."""
    w = 1.0 / t
    A = np.vstack([np.ones_like(n), n]).T * w[:, None]
    a, b = np.linalg.lstsq(A, t * w, rcond=None)[0]
    return a, b


def fit_pingpong(runs, case, placement, rng, boot):
    sizes = sorted(N for (c, m, N, P) in runs if c == case and m == placement)
    data = {n: runs[(case, placement, n, 2)] for n in sizes}

    def fits(med):
        s = np.array([n for n in sizes if SMALL[0] <= n <= SMALL[1]], float)
        l = np.array([n for n in sizes if LARGE[0] <= n <= LARGE[1]], float)
        a_s, b_s = wls(s, np.array([med[n] for n in s]))
        a_l, b_l = wls(l, np.array([med[n] for n in l]))
        return np.array([a_s, b_s * 1e6, a_l, 1e-3 / b_l])   # us, ps/byte, us, GB/s

    med = {n: np.median(v) for n, v in data.items()}
    best = fits(med)
    samples = np.array([fits({n: np.median(rng.choice(v, v.size)) for n, v in data.items()}) for _ in range(boot)])
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return sizes, med, best, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="Results")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()
    rng = np.random.default_rng(1)
    runs = load_raw(os.path.join(args.results, "raw", "T6.csv"))

    out = []   # rows of T6_fit.csv
    pp = {}
    print("## Ping-pong, cold cache (95% CI)\n")
    print("| placement | alpha (us) | beta small (ps/B) | alpha large (us) | bandwidth (GB/s) |")
    print("|---|---|---|---|---|")
    for placement in ("same-socket", "cross-socket"):
        sizes, med, best, lo, hi = fit_pingpong(runs, "pingpong_cold", placement, rng, args.boot)
        pp[placement] = (sizes, med, best)
        cells = [f"{b:.3g} [{l:.3g}, {h:.3g}]" for b, l, h in zip(best, lo, hi)]
        print(f"| {placement} | " + " | ".join(cells) + " |")
        for name, unit, b, l, h, note in zip(
                ("alpha", "beta_small", "alpha_large", "bandwidth"), ("us", "ps/byte", "us", "GB/s"), best, lo, hi,
                ("intercept, 8 B - 1 KiB", "slope, 8 B - 1 KiB", "intercept, 64 KiB - 64 MiB",
                 "1 / slope, 64 KiB - 64 MiB")):
            out.append(["pingpong_cold", placement, name, f"{b:.4g}", f"{l:.4g}", f"{h:.4g}", unit, note])

    print("\n## Ping-pong: hot (one buffer, old method) vs cold, time ratio cold / hot\n")
    hot = {}
    for placement in ("same-socket", "cross-socket"):
        sizes = sorted(N for (c, m, N, P) in runs if c == "pingpong_hot" and m == placement)
        hot[placement] = {n: np.median(runs[("pingpong_hot", placement, n, 2)]) for n in sizes}
    print("| bytes | same socket | across sockets |")
    print("|---|---|---|")
    for n in (1 << 10, 64 << 10, 1 << 20, 4 << 20, 8 << 20, 16 << 20, 64 << 20):
        r = [pp[p][1][n] / hot[p][n] for p in ("same-socket", "cross-socket")]
        print(f"| {n:,} | {r[0]:.2f} | {r[1]:.2f} |")

    print("\n## copy_bw (gamma), cold cache: GB/s per rank (node total)\n")
    copies = defaultdict(dict)
    for (c, m, N, P), v in runs.items():
        if c == "copy_cold":
            b = N ** 3 * 16 // P
            rates = b / np.array([np.median(rng.choice(v, v.size)) for _ in range(args.boot)]) / 1e3
            rate = b / np.median(v) / 1e3
            lo, hi = np.percentile(rates, [2.5, 97.5])
            copies[N][P] = rate
            out.append(["copy_cold", f"P={P} N={N}", "gamma_per_rank", f"{rate:.4g}", f"{lo:.4g}", f"{hi:.4g}",
                        "GB/s", f"{b} bytes per rank; node total {P * rate:.4g} GB/s"])
    Ps = sorted({P for d in copies.values() for P in d})
    print("| N | bytes/rank at P=1 | " + " | ".join(f"P={P}" for P in Ps) + " |")
    print("|---|---|" + "---|" * len(Ps))
    for N in sorted(copies):
        print(f"| {N} | {N ** 3 * 16 >> 20} MiB | " +
              " | ".join(f"{copies[N][P]:.2f} ({P * copies[N][P]:.1f})" for P in Ps) + " |")

    path = os.path.join(args.results, "T6_fit.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "placement", "parameter", "value", "ci_lo", "ci_hi", "unit", "note"])
        w.writerows(out)
    print(f"\nwrote {path}")
    plot(pp, hot, copies, os.path.join(args.results, "plots", "T6.png"))


def plot(pp, hot, copies, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    color = {"same-socket": blue, "cross-socket": orange}
    label = {"same-socket": "same socket", "cross-socket": "across sockets"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))

    # (a) ping-pong time, cold measured + fit
    a = ax[0]
    for p in ("same-socket", "cross-socket"):
        sizes, med, best = pp[p]
        x = np.array(sizes, float)
        a.plot(x, [med[n] for n in sizes], color=color[p], lw=2, marker="o", ms=4, label=f"{label[p]}, measured")
        xl = x[x >= LARGE[0]]
        a.plot(xl, best[2] + xl / (best[3] * 1e3), color=ink, lw=1, ls="--", zorder=3,
               label=f"{label[p]}, fit: {best[3]:.2f} GB/s")
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xlabel("message size (bytes)")
    a.set_ylabel("one-way time (µs)")
    a.set_title("(a) Ping-pong, cold cache", loc="left", color=ink)
    a.legend(frameon=False, fontsize=8)

    # (b) cold / hot ratio
    b = ax[1]
    for p in ("same-socket", "cross-socket"):
        sizes, med, _ = pp[p]
        b.plot(sizes, [med[n] / hot[p][n] for n in sizes], color=color[p], lw=2, marker="o", ms=4, label=label[p])
    b.axhline(1, color=ink2, lw=1)
    b.set_xscale("log", base=2)
    b.set_xlabel("message size (bytes)")
    b.set_ylabel("time cold / time hot")
    b.set_title("(b) What the cache hid: old (hot) vs new (cold)", loc="left", color=ink)
    b.legend(frameon=False, fontsize=8)

    # (c) copy rate of the whole node
    c = ax[2]
    Ps = sorted({P for d in copies.values() for P in d})
    for N, col in ((128, blue), (512, orange)):
        if N in copies:
            c.plot(Ps, [P * copies[N][P] for P in Ps], color=col, lw=2, marker="o", ms=4,
                   label=f"N={N} ({N ** 3 * 16 >> 20} MiB in all)")
    c.set_xscale("log", base=2)
    c.set_xticks(Ps, [str(P) for P in Ps])
    c.set_ylim(bottom=0)
    c.set_xlabel("ranks copying at the same time")
    c.set_ylabel("node total memcpy rate (GB/s)")
    c.set_title("(c) copy_bw, cold cache", loc="left", color=ink)
    c.legend(frameon=False, fontsize=8)

    for x in ax:
        x.grid(True, color=grid, lw=0.8)
        x.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
