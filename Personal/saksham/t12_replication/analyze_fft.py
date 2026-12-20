#!/usr/bin/env python3
"""T12, FFT part: where the time goes in the normal and the replicated slab FFT.

  python3 Personal/saksham/t12_replication/analyze_fft.py [--csv Results/T12_fft_stages.csv] [--out DIR]

Prints a table and writes t12_fft.png to --out (default: Results/plots/T12/). Every stage is the median over
the runs of the slowest rank, so the stages do not add up exactly to the measured total (the label).
"""
import argparse
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"     # as analyze_t11.py
STAGES = [("copy_us", "making the copy", "#2a78d6"), ("first_stage_us", "FFTs before the transpose", "#eb6834"),
          ("transpose_us", "transpose", "#1baf7a"), ("second_stage_us", "FFTs after the transpose", "#eda100")]
VERSIONS = [("partitioned", "normal"), ("shared", "copy exists"), ("copy+shared", "copy made first")]
SPLITS = [("x_yz", "x | yz"), ("xy_z", "xy | z")]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": TEXT,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "x",
    "grid.color": GRID, "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 10,
    "axes.titleweight": "bold", "xtick.major.size": 0, "ytick.major.size": 0})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(REPO, "Results", "T12_fft_stages.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "Results", "plots", "T12"))
    a = ap.parse_args()
    with open(a.csv, newline="") as f:
        rows = {(f'{r["Nx"]}x{r["Ny"]}x{r["Nz"]}', r["split"], r["version"]): r for r in csv.DictReader(f)}
    shapes = list(dict.fromkeys(k[0] for k in rows))

    print("| shape | split | version | copy | before | transpose | after | total (ms) | vs fastest normal |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in shapes:
        base = min(float(rows[s, sp, "partitioned"]["total_us"]) for sp, _ in SPLITS)
        for sp, sp_name in SPLITS:
            for v, v_name in VERSIONS:
                r = rows[s, sp, v]
                cells = " | ".join(f"{float(r[c]) / 1e3:.1f}" for c, _, _ in STAGES)
                t = float(r["total_us"])
                print(f"| {s} | {sp_name.replace('|', '/')} | {v_name} | {cells} | {t / 1e3:.1f} | {t / base - 1:+.0%} |")

    large = [s for s in shapes if math.prod(map(int, s.split("x"))) >= 2 ** 27]
    fig, axes = plt.subplots(1, len(large), figsize=(4.2 * len(large), 3.4), sharey=True, sharex=True, squeeze=False)
    for ax, s in zip(axes[0], large):
        ys, labels = [], []
        for i, (sp, sp_name) in enumerate(SPLITS):
            for j, (v, v_name) in enumerate(VERSIONS):
                r, y, left = rows[s, sp, v], i * 3.6 + j, 0.0
                for c, _, colour in STAGES:
                    ms = float(r[c]) / 1e3
                    if ms >= 1:
                        ax.barh(y, ms, 0.68, left=left, color=colour, edgecolor=SURFACE, linewidth=1.5)
                        left += ms
                ax.annotate(f'{float(r["total_us"]) / 1e3:.0f}', (left, y), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=9, color=TEXT2)
                ys.append(y)
                labels.append(f"{sp_name}, {v_name}")
        ax.set_yticks(ys, labels)
        ax.set_title(s)
        ax.set_xlabel("time per FFT (ms)")
    axes[0][0].invert_yaxis()
    axes[0][0].set_xlim(0, 1.12 * max(float(r["total_us"]) for r in rows.values()) / 1e3)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in STAGES], [n for _, n, _ in STAGES],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Slab FFT with one copy of the input per socket, forward, P = 16", y=1.08, fontweight="bold")
    fig.text(0.5, -0.04, "Labels: measured total. Stages: medians of the slowest rank in each stage, so a stack can be "
             "a little longer than the total.", ha="center", color=TEXT2, fontsize=8)
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "t12_fft.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
