#!/usr/bin/env python3
"""Box plots of the exchange time for Maximilian's rows (S05, S11, P05, P07).

  python3 Personal/Maximilian/plot_boxplots.py [results_dir] [out_dir]

Defaults: Personal/Maximilian/results/halves and <results_dir>/plots, from any working directory.

Reads, per row, the two files the test driver writes with ../../common.h:
  <row>_raw.csv   one line per timed iteration (finalize_timing, no header):
                  id, case, method, N, P, iteration, pack_us, exchange_us, unpack_us, total_us
  <row>.csv       one line per run (emit_csv): used to drop runs with correct != yes and
                  to warn about runs whose placement is not an even split over the sockets.

Every box is built from the per-iteration times (slowest rank per iteration) of one run
(row, method, P, N): box = quartiles, whiskers = fastest and slowest iteration, dot = median.
The dots of one series are connected.

Figures:
  p05_vs_p07.png   P05 (M3, Alltoallw with datatypes) against P07 (M4, heFFTe), one panel per P
  s05.png          S05 slab z->y, all P in one panel
  s11.png          S11 slab z->x, all P in one panel
"""
import glob
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Same look as Personal/leo/plot.py: validated categorical slots on a light surface.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
METHOD_COLOURS = [BLUE, ORANGE, AQUA, "#eda100", "#6250d6"]
# P is ordered: one hue from light to dark, the colour belongs to the value of P.
P_COLOUR = {2: "#5895df", 4: "#2873cd", 8: "#1d5496", 16: "#12355e"}
ROW_NAME = {"S05": "S05 slab z→y", "S11": "S11 slab z→x",
            "P05": "P05 x-pencil → y-pencil", "P07": "P07 x-pencil → y-pencil"}
METHOD_NAME = {"alltoallw": "M3: Alltoallw + datatypes"}
RAW_COLS = ["id", "case", "method", "N", "P", "iteration",
            "pack_us", "exchange_us", "unpack_us", "total_us"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def method_name(m):
    if m in METHOD_NAME:
        return METHOD_NAME[m]
    if m.startswith("heffte_"):
        return f"M4: heFFTe reshape ({m[len('heffte_'):]})"
    return m


# ---------------------------------------------------------------- data

def load(results_dir):
    """Per-iteration times of all rows; runs that failed the check are dropped."""
    raw_files = sorted(glob.glob(os.path.join(results_dir, "*_raw.csv")))
    if not raw_files:
        sys.exit(f"no <row>_raw.csv files in {results_dir}")
    raw = pd.concat((pd.read_csv(f, header=None, names=RAW_COLS) for f in raw_files),
                    ignore_index=True)
    raw = raw[raw["id"] != "id"].astype({"N": int, "P": int, "iteration": int, "total_us": float})
    key = ["id", "method", "P", "N"]

    # several runs of the same configuration in one folder are pooled: say so
    runs = raw[raw["iteration"] == 0].groupby(key).size()
    for k, n in runs[runs > 1].items():
        print(f"WARNING: {k[0]} {k[1]} P={k[2]} N={k[3]}: {n} runs pooled (use a fresh folder per campaign)")

    files = [f for f in glob.glob(os.path.join(results_dir, "*.csv"))
             if re.fullmatch(r"[SBPX][0-9][0-9]\.csv", os.path.basename(f))]
    summary = pd.concat((pd.read_csv(f) for f in files), ignore_index=True) if files else None
    iters = None
    if summary is not None:
        bad = summary[summary["correct"] != "yes"]
        if len(bad):
            print(f"WARNING: dropping {len(bad)} runs that failed the correctness check")
            raw = raw.merge(bad[key].drop_duplicates(), on=key, how="left", indicator=True)
            raw = raw[raw["_merge"] == "left_only"].drop(columns="_merge")
        uneven = [f"{r['id']} P={r['P']} N={r['N']} ({r['placement']})"
                  for _, r in summary.iterrows()
                  if not all(x.isdigit() for x in str(r["placement"]).split(":")[-1].split("+"))
                  or len(set(str(r["placement"]).split(":")[-1].split("+"))) != 1]
        if uneven:
            print(f"WARNING: {len(uneven)} runs are not one rank per core with an even split "
                  f"over the sockets, e.g. {', '.join(uneven[:3])}")
        iters = int(summary["iters"].median())
    return raw, iters


def series(raw, row, method, P, sizes):
    """Per-iteration times in ms for every N (None where the run is missing)."""
    d = raw[(raw["id"] == row) & (raw["method"] == method) & (raw["P"] == P)]
    return [d[d["N"] == n]["total_us"].to_numpy() / 1e3 if (d["N"] == n).any() else None
            for n in sizes]


# ---------------------------------------------------------------- drawing

def draw(ax, values, offset, width, colour, label):
    """Boxes (quartiles, whiskers min to max) without a median line, median as a dot,
    dots of the series connected."""
    pos = [i + offset for i, v in enumerate(values) if v is not None]
    data = [v for v in values if v is not None]
    if not data:
        return
    ax.boxplot(data, positions=pos, widths=width, whis=(0, 100), showfliers=False,
               patch_artist=True, manage_ticks=False,
               boxprops=dict(facecolor=colour + "33", edgecolor=colour, linewidth=1.2),
               whiskerprops=dict(color=colour, linewidth=1.2),
               capprops=dict(color=colour, linewidth=1.2),
               medianprops=dict(linewidth=0))
    ax.plot(pos, [np.median(v) for v in data], color=colour, linewidth=2, marker="o",
            markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, zorder=4)


def size_axis(ax, sizes):
    ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_xlabel("cube size N")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.grid(True, axis="both")


def offsets(k, span=0.64):
    """Centre offsets of k boxes side by side inside one N slot."""
    w = span / k
    return [-span / 2 + (j + 0.5) * w for j in range(k)], w * 0.78


def measure(iters):
    n = f"{iters} runs" if iters else "all runs"
    return ("Measured: time of one redistribution of an N³ cube of complex doubles (16 bytes each) on one node, "
            f"P/2 ranks per socket; slowest rank, {n}.\n"
            "Box: quartiles. Whiskers: fastest and slowest run. Dot: median, connected per series.")


def finish(fig, title, subtitle, path, legend=None, top=0.86):
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.925, subtitle, ha="left", va="top", color=TEXT2, fontsize=9, linespacing=1.5)
    if legend:
        fig.legend(*legend, loc="upper right", ncol=len(legend[0]), frameon=False,
                   bbox_to_anchor=(0.99, 0.995))
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- figures

def fig_p05_vs_p07(raw, iters, path):
    d = raw[raw["id"].isin(["P05", "P07"])]
    if d.empty:
        return
    pairs = sorted(set(zip(d["id"], d["method"])))             # P05 first, then P07 (per algorithm)
    sizes = sorted(set(d["N"]))
    ps = sorted(set(d["P"]))
    cols = min(4, len(ps))
    rows = math.ceil(len(ps) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols + 0.9, 3.6 * rows + 1.2),
                             sharey=True, squeeze=False)
    axes = list(axes.flat)
    for ax in axes[len(ps):]:
        ax.set_visible(False)
    offs, width = offsets(len(pairs))
    for ax, P in zip(axes, ps):
        for (row, method), off, colour in zip(pairs, offs, METHOD_COLOURS):
            draw(ax, series(raw, row, method, P, sizes), off, width, colour,
                 f"{row}  {method_name(method)}")
        size_axis(ax, sizes)
        ax.set_title(f"P = {P}", loc="left")
    for r in range(rows):
        axes[r * cols].set_ylabel("total time (ms)")
    handles, labels = [], []
    for ax in axes[:len(ps)]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    finish(fig, "Pencil x → y: own Alltoallw (P05) against the heFFTe library (P07)",
           measure(iters) + "\nSame grid Pr×Pc, same boxes, same memory order for both; heFFTe packs "
           "internally and calls one collective.", path, legend=(handles, labels), top=0.80)


def fig_row(raw, iters, row, path):
    d = raw[raw["id"] == row]
    if d.empty:
        return
    method = sorted(set(d["method"]))[0]
    sizes = sorted(set(d["N"]))
    ps = sorted(set(d["P"]))
    offs, width = offsets(len(ps), span=0.72)
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    for P, off in zip(ps, offs):
        colour = P_COLOUR.get(int(P), BLUE)
        draw(ax, series(raw, row, method, P, sizes), off, width, colour, f"P = {P}")
    size_axis(ax, sizes)
    ax.set_ylabel("total time (ms)")
    ax.set_title(method_name(method), loc="left")
    ax.legend(loc="upper left", frameon=False)   # data rises to the right: upper left is free
    finish(fig, f"{ROW_NAME.get(row, row)}: time of one redistribution against the cube size",
           measure(iters), path, top=0.86)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    results_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "results", "halves")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(results_dir, "plots")
    raw, iters = load(results_dir)
    os.makedirs(out_dir, exist_ok=True)
    fig_p05_vs_p07(raw, iters, os.path.join(out_dir, "p05_vs_p07.png"))
    fig_row(raw, iters, "S05", os.path.join(out_dir, "s05.png"))
    fig_row(raw, iters, "S11", os.path.join(out_dir, "s11.png"))
    print(f"\nfigures written to {out_dir}/")


if __name__ == "__main__":
    main()
