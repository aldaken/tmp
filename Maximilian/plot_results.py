#!/usr/bin/env python3
"""
plot_results.py - one box-plot diagram per experiment

    python3 plot_results.py
    python3 plot_results.py --results results --out results/diagramme

Reads every <ID>_raw.csv in --results (one row per timed iteration, written by
finalize_timing() of ../common.h; columns: id, case, method, N, P, iteration,
pack_us, exchange_us, unpack_us, total_us) and writes one PNG per experiment
and method into --out (default RESULTS/diagramme):

    x-axis  cube size N (tensor N x N x N)
    y-axis  total exchange time per iteration (log scale)
    boxes   one per process count P, side by side at every N:
            box = quartiles, line = median, whiskers = min / max

Raw files are appended to: if a configuration was run twice into the same
directory, its iterations are pooled (a warning is printed). Use a fresh
RESULTS directory per measurement campaign.

Needs: python3 and matplotlib.
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Fixed categorical order: P keeps the same colour in every diagram.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

LABELS = {
    "S05": "S05  slab z→y, 1 node",       "S06": "S06  slab z→y, several nodes",
    "S11": "S11  slab z→x, 1 node",       "S12": "S12  slab z→x, several nodes",
    "P05": "P05  pencil x→y, 1 node",     "P06": "P06  pencil x→y, several nodes",
    "P07": "P07  pencil x→y, 1 node",     "P08": "P08  pencil x→y, several nodes",
}


def load(results_dir):
    """{(id, method): {(N, P): [total_us, ...]}} from all *_raw.csv files."""
    files = sorted(glob.glob(os.path.join(results_dir, "*_raw.csv")))
    if not files:
        sys.exit(f"no *_raw.csv files in {results_dir}")
    data = defaultdict(lambda: defaultdict(list))
    first_iter = defaultdict(int)  # how often iteration 0 occurs = number of runs
    for path in files:
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if len(row) != 10 or row[0] == "id":
                    continue
                exp, _case, method, n, p, it = row[:6]
                key, cell = (exp, method), (int(n), int(p))
                data[key][cell].append(float(row[9]))
                if it == "0":
                    first_iter[(key, cell)] += 1
    for (key, cell), runs in sorted(first_iter.items()):
        if runs > 1:
            print(f"warning: {key[0]} {key[1]} N={cell[0]} P={cell[1]}: {runs} runs pooled")
    return data


def plot(exp, method, cells, procs_all, p_color, out):
    sizes = sorted({n for n, _ in cells})
    procs = [p for p in procs_all if any(q == p for _, q in cells)]
    vmax = max(max(v) for v in cells.values())
    scale, unit = (1e3, "ms") if vmax >= 1e3 else (1.0, "µs")

    group = 0.8
    width = group / len(procs)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.4 * len(sizes) + 2.5), 4.8))
    for j, p in enumerate(procs):
        vals, pos = [], []
        for i, n in enumerate(sizes):
            if (n, p) in cells:  # skipped runs leave a gap
                vals.append([v / scale for v in cells[(n, p)]])
                pos.append(i - group / 2 + (j + 0.5) * width)
        if not vals:
            continue
        c = p_color[p]
        ax.boxplot(vals, positions=pos, widths=width * 0.75, whis=(0, 100),
                   showfliers=False, patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=c + "55", edgecolor=c, linewidth=1.2),
                   medianprops=dict(color=c, linewidth=2.2),
                   whiskerprops=dict(color=c, linewidth=1),
                   capprops=dict(color=c, linewidth=1))

    ax.set_yscale("log")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"{n}³" for n in sizes])
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_xlabel("cube size N  (tensor N×N×N, double)", color=TEXT2)
    ax.set_ylabel(f"total exchange time per iteration [{unit}]", color=TEXT2)
    ax.set_title(f"{LABELS.get(exp, exp)}  ({method})\n"
                 "box = quartiles, line = median, whiskers = min–max",
                 color=TEXT, loc="left", fontsize=12, pad=10)
    ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.8)
    ax.grid(True, axis="y", which="minor", color=GRID, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, which="both")
    ax.legend(handles=[Patch(facecolor=p_color[p] + "55", edgecolor=p_color[p],
                             label=f"P = {p}") for p in procs],
              title="processes", frameon=False, fontsize=9, title_fontsize=9,
              labelcolor=TEXT2, loc="upper left", bbox_to_anchor=(1.01, 1.0))

    fig.tight_layout()
    path = os.path.join(out, f"{exp}_{method}.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="directory with <ID>_raw.csv")
    ap.add_argument("--out", default=None, help="output directory (default RESULTS/diagramme)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.results, "diagramme")
    os.makedirs(out, exist_ok=True)

    data = load(args.results)
    procs_all = sorted({p for cells in data.values() for _, p in cells})
    p_color = {p: PALETTE[i % len(PALETTE)] for i, p in enumerate(procs_all)}
    for (exp, method), cells in sorted(data.items()):
        plot(exp, method, cells, procs_all, p_color, out)


if __name__ == "__main__":
    main()
