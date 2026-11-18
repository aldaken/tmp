#!/usr/bin/env python3
"""
plot_results.py - one box-plot diagram per experiment

    python3 plot_results.py
    python3 plot_results.py --results results_gb10 --out results_gb10/diagramme

Reads every <ID>.csv in --results (written by `make S05` ... `make P08`) and
writes one PNG per experiment into --out (default RESULTS/diagramme):

    x-axis  cube size N (tensor N x N x N)
    y-axis  total exchange time (log scale)
    boxes   one per process count P, side by side at every N:
            whiskers = min / max, box = lower / upper quartile, line = median
            (exactly the five values the benchmark stores per run)

P07/P08 rows of different heFFTe algorithms get separate diagrams
(P07_alltoallv.png, ...). If a CSV holds several runs (run_id) of the same
configuration, only the newest is plotted. Non-cubic shapes are ignored.

Needs: python3 and matplotlib.
"""
import argparse
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Fixed categorical order: P keeps the same colour in every diagram.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

LABELS = {
    "S05": "S05  slab z→y, M3, 1 node",       "S06": "S06  slab z→y, M3, several nodes",
    "S11": "S11  slab z→x, M3, 1 node",       "S12": "S12  slab z→x, M3, several nodes",
    "P05": "P05  pencil x→y, M3, 1 node",     "P06": "P06  pencil x→y, M3, several nodes",
    "P07": "P07  pencil x→y, heFFTe, 1 node", "P08": "P08  pencil x→y, heFFTe, several nodes",
}


def load(results_dir):
    """Rows of all <ID>.csv files; the newest run_id wins per configuration."""
    files = sorted(glob.glob(os.path.join(results_dir, "*.csv")))
    if not files:
        sys.exit(f"no CSV files in {results_dir}")
    newest = {}
    for path in files:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                nx, ny, nz = int(r["Nx"]), int(r["Ny"]), int(r["Nz"])
                if not (nx == ny == nz):
                    continue
                series = r["experiment"]
                if r["method"] == "M4_heffte":
                    series += "_" + r["algorithm"]
                key = (series, r["grid_map"], int(r["P"]), nx)
                if key not in newest or r["run_id"] > newest[key]["run_id"]:
                    newest[key] = dict(r, series=series, N=nx, P=int(r["P"]))
    rows = list(newest.values())
    for r in rows:
        if r["pinning"] != "core":
            print(f"warning: {r['series']} N={r['N']} P={r['P']} pinning={r['pinning']}")
    return rows


def time_unit(rows):
    """ms if any median reaches 1 ms, else µs."""
    return (1e3, "ms") if max(float(r["median_us"]) for r in rows) >= 1e3 else (1.0, "µs")


def plot_experiment(series, rows, sizes, procs, p_color, out):
    mine = [r for r in rows if r["series"] == series]
    scale, unit = time_unit(mine)
    sizes_here = [n for n in sizes if any(r["N"] == n for r in mine)]
    procs_here = [p for p in procs if any(r["P"] == p for r in mine)]

    group = 0.8                       # width of all boxes at one N
    width = group / len(procs_here)   # width of one box
    fig, ax = plt.subplots(figsize=(max(7.5, 1.6 * len(sizes_here) + 2.5), 4.8))

    for j, p in enumerate(procs_here):
        stats, pos = [], []
        for i, n in enumerate(sizes_here):
            r = next((r for r in mine if r["N"] == n and r["P"] == p), None)
            if r is None:             # run skipped (e.g. 2 GiB limit) -> gap
                continue
            stats.append(dict(whislo=float(r["min_us"]) / scale,
                              q1=float(r["q1_us"]) / scale,
                              med=float(r["median_us"]) / scale,
                              q3=float(r["q3_us"]) / scale,
                              whishi=float(r["max_us"]) / scale,
                              fliers=[]))
            pos.append(i - group / 2 + (j + 0.5) * width)
        if not stats:
            continue
        c = p_color[p]
        ax.bxp(stats, positions=pos, widths=width * 0.75, showfliers=False,
               patch_artist=True,
               boxprops=dict(facecolor=c + "55", edgecolor=c, linewidth=1.2),
               medianprops=dict(color=c, linewidth=2.2),
               whiskerprops=dict(color=c, linewidth=1),
               capprops=dict(color=c, linewidth=1))

    ax.set_yscale("log")
    ax.set_xticks(range(len(sizes_here)))
    ax.set_xticklabels([f"{n}³" for n in sizes_here])
    ax.set_xlim(-0.6, len(sizes_here) - 0.4)
    ax.set_xlabel("cube size N  (tensor N×N×N, double)", color=TEXT2)
    ax.set_ylabel(f"total exchange time [{unit}]", color=TEXT2)
    exp = series.split("_")[0]
    title = LABELS.get(exp, exp)
    if "_" in series:
        title += f"  ({series.split('_', 1)[1]})"
    ax.set_title(title + "\nbox = quartiles, line = median, whiskers = min–max",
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
                             label=f"P = {p}") for p in procs_here],
              title="processes", frameon=False, fontsize=9, title_fontsize=9,
              labelcolor=TEXT2, loc="upper left", bbox_to_anchor=(1.01, 1.0))

    fig.tight_layout()
    path = os.path.join(out, f"{series}.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_gb10", help="directory with <ID>.csv")
    ap.add_argument("--out", default=None, help="output directory (default RESULTS/diagramme)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.results, "diagramme")
    os.makedirs(out, exist_ok=True)

    rows = load(args.results)
    sizes = sorted({r["N"] for r in rows})
    procs = sorted({r["P"] for r in rows})
    p_color = {p: PALETTE[i % len(PALETTE)] for i, p in enumerate(procs)}
    for series in sorted({r["series"] for r in rows}):
        plot_experiment(series, rows, sizes, procs, p_color, out)


if __name__ == "__main__":
    main()
