#!/usr/bin/env python3
"""Compare where the ranks run: unpinned, compact, scatter and halves.

  python3 leo/plot_placement.py [results_dir] [out_dir]

results_dir (default: the repository's results/ folder) holds the datasets:
  <results_dir>/*.csv       first sweep, NOT pinned: only the jobs in UNPINNED_JOBS are used
  <results_dir>/compact/    pinned, socket 0 filled first      (MAP_BY=compact, --map-by core)
  <results_dir>/scatter/    pinned, ranks alternate sockets    (MAP_BY=scatter, --map-by socket)
  <results_dir>/halves/     pinned, first half of the ranks on socket 0, second half on socket 1
Missing folders are skipped. The rows compared are S07, S09, B01 and B03.

Figures:
  placement.png         total time of every configuration relative to the unpinned runs
  placement_phases.png  pack / exchange / unpack in ms for the configurations that move most
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot as base            # shared colours and style

ROWS = ("S07", "S09", "B01", "B03")
UNPINNED_JOBS = {3884, 3885, 3886}          # the first sweep (other jobs in that folder belong to other rows)
POLICIES = [("compact", base.BLUE), ("scatter", base.ORANGE), ("halves", base.AQUA)]
NS = (256, 512, 1024)                       # sizes where the numbers are stable


def load_dir(folder, jobs=None):
    files = [f for f in sorted(glob.glob(os.path.join(folder, "[SB][0-9][0-9].csv")))
             if os.path.basename(f)[:3] in ROWS]
    if not files:
        return None
    d = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    d = d[d["correct"] == "yes"]
    if jobs is not None:
        d = d[d["job"].isin(jobs)]
    return d if len(d) else None


def medians(d):
    cols = ["pack_us", "exchange_us", "unpack_us", "total_us"]
    return d.groupby(["id", "method", "P", "N"])[cols].median()


def label(row, p):
    return f"{row}\nP = {p}"


def fig_relative(data, path):
    un = data["unpinned"]
    configs = sorted({(i, p) for (i, _, p, _) in un.index if True}, key=lambda c: (ROWS.index(c[0]), c[1]))
    configs = [c for c in configs if any(c[0] == i and c[1] == p for (i, _, p, _) in data.get("compact", un).index)]
    present = [(n, c) for n, c in POLICIES if n in data]
    if not present or not configs:
        print("placement.png skipped: no pinned dataset found")
        return
    fig, ax = plt.subplots(figsize=(1.35 * len(configs) + 1.6, 4.3))
    ax.axhline(1.0, color=base.TEXT2, linewidth=1.2, linestyle="--", zorder=1)
    ax.annotate("unpinned = 1", (1.0, 1.0), xycoords=ax.get_yaxis_transform(), xytext=(-4, 4),
                textcoords="offset points", ha="right", va="bottom", color=base.TEXT2, fontsize=8)
    width = 0.8 / len(present)
    for k, (name, colour) in enumerate(present):
        xs, med, lo, hi = [], [], [], []
        for x, (i, p) in enumerate(configs):
            r = []
            for n in NS:
                key = (i, "alltoallv" if i in ("S07", "B01") else "p2p", p, n)
                if key in data[name].index and key in un.index:
                    r.append(data[name].loc[key, "total_us"] / un.loc[key, "total_us"])
            if r:
                xs.append(x - 0.4 + width * (k + 0.5)); med.append(np.median(r)); lo.append(min(r)); hi.append(max(r))
        xs, med, lo, hi = map(np.array, (xs, med, lo, hi))
        ax.errorbar(xs, med, yerr=[med - lo, hi - med], fmt="o", color=colour, markersize=8,
                    markeredgecolor=base.SURFACE, markeredgewidth=1.2, capsize=3, elinewidth=1.4, label=name, zorder=3)
    ax.set_xticks(range(len(configs)), [label(i, p) for i, p in configs])
    ax.set_xlim(-0.5, len(configs) - 0.5)
    ax.grid(False, axis="x")
    ax.set_ylabel("total time / total time unpinned")
    base.finish(fig, "Where the ranks run changes the speed",
                "Dot: median over N = 256, 512, 1024. Whisker: lowest to highest N. Below 1 = faster than unpinned.",
                path, legend=ax.get_legend_handles_labels())


def fig_phases(data, path, n=1024):
    un = data["unpinned"]
    present = [("unpinned", base.TEXT2)] + [(nm, c) for nm, c in POLICIES if nm in data]
    cfgs = [("B03", "p2p", 8), ("B03", "p2p", 16), ("S07", "alltoallv", 4)]
    cfgs = [c for c in cfgs if (c[0], c[1], c[2], n) in un.index]
    if len(present) < 2 or not cfgs:
        print("placement_phases.png skipped")
        return
    fig, axes = plt.subplots(1, len(cfgs), figsize=(3.4 * len(cfgs) + 0.9, 3.8), sharey=False, squeeze=False)
    for ax, (i, m, p) in zip(axes.flat, cfgs):
        for x, (name, _) in enumerate(present):
            d = un if name == "unpinned" else data[name]
            key = (i, m, p, n)
            if key not in d.index:
                continue
            bottom = 0.0
            for col, ph, colour in base.PHASES:
                v = d.loc[key, col] / 1e3
                ax.bar(x, v, bottom=bottom, width=0.62, color=colour, edgecolor=base.SURFACE, linewidth=2,
                       label=ph if x == 0 else None)
                bottom += v
            ax.text(x, bottom, f"{d.loc[key, 'total_us'] / 1e3:,.0f}", ha="center", va="bottom",
                    color=base.TEXT, fontsize=8)
        ax.set_xticks(range(len(present)), [nm for nm, _ in present], rotation=20)
        ax.set_title(f"{i}, P = {p}, N = {n}", loc="left")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    axes.flat[0].set_ylabel("time (ms)")
    base.finish(fig, "Which phase changes with the placement?",
                "N = 1024, median over jobs. Bars: slowest rank per phase, so they sum to slightly more than the total (on top, ms).",
                path, legend=axes.flat[0].get_legend_handles_labels())


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "results")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    data = {}
    un = load_dir(results_dir, jobs=UNPINNED_JOBS)
    if un is None:
        sys.exit(f"no unpinned data (jobs {sorted(UNPINNED_JOBS)}) in {results_dir}")
    data["unpinned"] = medians(un)
    for name, _ in POLICIES:
        d = load_dir(os.path.join(results_dir, name))
        if d is not None:
            data[name] = medians(d)
            print(f"{name}: {len(d)} lines, jobs {sorted(set(d['job']))}")
    fig_relative(data, os.path.join(out_dir, "placement.png"))
    fig_phases(data, os.path.join(out_dir, "placement_phases.png"))
    print(f"figures written to {out_dir}/")


if __name__ == "__main__":
    main()
