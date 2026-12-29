#!/usr/bin/env python3
"""The report's figure of T9: our forward 3D FFT by shape, decomposition and method, P = 16.

    python3 Personal/vatsal/t9_fft/plot_report.py [--results DIR] [--out Report/figures/vatsal]

Same look as Saksham's figures (Candara Bold, same colours). Pencil bars: each method on its fastest grid.
A configuration measured in several jobs (512^3) shows the median of the job medians; its error bar covers
the 95% CIs of all jobs.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHAPES = [((512, 512, 512), "512 × 512 × 512"), ((2048, 256, 256), "2048 × 256 × 256"), ((1024, 1024, 128), "1024 × 1024 × 128")]
METHODS = [("ours-alltoallv", "Alltoallv", "#1269b0"), ("ours-p2p", "Isend/Irecv", "#e07b28"), ("ours-alltoallw", "Alltoallw", "#2f7f88")]
INK, AXIS, GRID = "#333333", "#8a8a8a", "#dddddd"
STYLE = {"font.family": ["Candara", "DejaVu Sans"], "font.weight": "bold", "axes.labelweight": "bold",
         "axes.titleweight": "bold", "font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("Results"))
    ap.add_argument("--out", type=Path, default=Path("Report/figures/vatsal"))
    a = ap.parse_args()
    d = defaultdict(list)
    for r in csv.DictReader(open(a.results / "T9.csv")):
        if r["correct"] == "yes" and r["case"].endswith("_fwd"):
            shape = tuple(int(r[x]) for x in ("Nx", "Ny", "Nz"))
            d[(shape, r["case"], r["method"], r["pr"] + "x" + r["pc"])].append(
                [float(r[x]) / 1e3 for x in ("total_us", "total_ci_lo_us", "total_ci_hi_us")])
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.95), sharey=True)
    for ax, (shape, title) in zip(axes, SHAPES):
        for g, dec in enumerate(("slab", "pencil")):
            for k, (m, label, color) in enumerate(METHODS):
                best = min((median(x[0] for x in v), key, v) for key, v in d.items()
                           if key[0] == shape and key[1] == f"fft_{dec}_fwd" and key[2] == m)
                t, key, v = best
                lo, hi = min(x[1] for x in v), max(x[2] for x in v)
                x = g + (k - 1) * 0.29
                ax.bar(x, t, 0.27, color=color, zorder=2, label=label if g == 0 else None)
                ax.errorbar(x, t, [[max(0, t - lo)], [max(0, hi - t)]], color="black", lw=0.7, capsize=1.3, capthick=0.7, zorder=3)
                if m == "ours-alltoallw":
                    ax.text(x, hi + 12, f"{t:.0f}", ha="center", va="bottom", fontsize=6, color="black")
                print(title, dec, label, key[3], f"{t:.0f} ms [{lo:.0f}, {hi:.0f}], {len(v)} job(s)")
        ax.set_title(title, fontsize=6.6, color=INK, pad=5)
        ax.set_xticks([0, 1], ["slab", "pencil"])
        ax.set_xlim(-0.55, 1.55)
        ax.tick_params(length=0, labelcolor=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
    axes[0].set_ylabel("time per FFT (ms)", color=INK)
    axes[0].set_ylim(0, 1000)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncols=3, frameon=False, fontsize=7.5, handlelength=1.1, handleheight=0.9,
               handletextpad=0.4, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0, 1, 0.92))
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "fft_methods.pdf")


if __name__ == "__main__":
    main()
