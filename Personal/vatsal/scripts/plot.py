#!/usr/bin/env python3
"""Plots and a summary table for our rows (S01, S03 on CPU; G01, G03 on GPU; P01, P03 pencils).
Based on Personal/leo/plot.py (same style, same "median over jobs" rule).

  python3 scripts/plot.py [results_dir] [out_dir]

Defaults: Personal/vatsal/results/ and Personal/vatsal/results/plots/, from any working directory.

Reads results/<row>.csv as written by bin/redist and bin/redist_gpu. A run (row, P, N) may
appear several times, once per Slurm job: a point is the median over jobs.

Figures (slab z->y rows S/G; the same three with prefix pencil_ for the x->y pencil rows P):
  scaling.png     total time vs P, one panel per N (CPU vs GPU, Alltoallv vs Isend/Irecv)
  breakdown.png   pack / exchange / unpack at one P, one panel per N
  m2_vs_m1.png    exchange time of Isend/Irecv relative to Alltoallv, CPU and GPU
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Colours: validated categorical slots (blue, orange, aqua) on a light surface, as in Personal/leo/plot.py.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PHASES = [("pack_us", "pack", BLUE), ("exchange_us", "exchange", ORANGE), ("unpack_us", "unpack", AQUA)]
BACKEND = {"cpu": ("CPU", BLUE), "gpu": ("GPU", ORANGE)}
METHOD = {"alltoallv": ("Alltoallv (M1)", "-", "o"), "p2p": ("Isend/Irecv (M2)", "--", "s")}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def load(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, "[SGP][0-9][0-9].csv")))
    if not files:
        sys.exit(f"no row CSV files (S01.csv, G01.csv, ...) in {results_dir}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    bad = df[df["correct"] != "yes"]
    if len(bad):
        print(f"WARNING: dropping {len(bad)} runs that failed the correctness check")
        df = df[df["correct"] == "yes"]
    return df


def per_run(df):
    """Median, fastest and slowest job for every (row, P, N)."""
    cols = ["pack_us", "exchange_us", "unpack_us", "total_us"]
    g = df.groupby(["id", "backend", "method", "P", "N"])[cols]
    out = g.median().join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    out["jobs"] = g.size()
    return out.reset_index()


def series(runs):
    """(backend, method) pairs present, CPU first, M1 first."""
    keys = set(zip(runs["backend"], runs["method"]))
    return [(b, m) for b in BACKEND for m in METHOD if (b, m) in keys]


def fig_scaling(runs, path, title):
    ns = sorted(set(runs["N"]))
    fig, axes = plt.subplots(1, len(ns), figsize=(3.3 * len(ns), 3.6))
    axes = [axes] if len(ns) == 1 else list(axes)
    for ax, N in zip(axes, ns):
        for b, m in series(runs):
            d = runs[(runs["N"] == N) & (runs["backend"] == b) & (runs["method"] == m)].sort_values("P")
            if d.empty:
                continue
            ax.errorbar(d["P"], d["total_us"] / 1e3,
                        yerr=[(d["total_us"] - d["total_us_min"]) / 1e3, (d["total_us_max"] - d["total_us"]) / 1e3],
                        color=BACKEND[b][1], linestyle=METHOD[m][1], marker=METHOD[m][2], linewidth=2,
                        markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3, elinewidth=1,
                        label=f"{BACKEND[b][0]}, {METHOD[m][0]}")
        ps = sorted(set(runs["P"]))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.minorticks_off()
        ax.set_title(f"N = {N}", loc="left")
        ax.set_xlabel("ranks P")
    axes[0].set_ylabel("total time (ms, log scale)")
    # legend in its own row under the plots: four entries do not fit next to the title
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False,
               ncol=4 if len(ns) >= 3 else 2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{title}: total time vs ranks", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.93, "Whiskers: fastest and slowest job.", ha="left", va="top", color=TEXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0.16 if len(ns) < 3 else 0.09, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_breakdown(runs, path, title):
    """Stacked pack / exchange / unpack, at the largest P that both CPU and GPU ran."""
    common = set(runs[runs["backend"] == "cpu"]["P"]) & set(runs[runs["backend"] == "gpu"]["P"])
    P = max(common) if common else max(runs["P"])
    r = runs[runs["P"] == P]
    ns = sorted(set(r["N"]))
    keys = series(r)
    fig, axes = plt.subplots(1, len(ns), figsize=(3.3 * len(ns), 3.8))
    axes = [axes] if len(ns) == 1 else list(axes)
    for ax, N in zip(axes, ns):
        bottom = [0.0] * len(keys)
        vals = {k: r[(r["N"] == N) & (r["backend"] == k[0]) & (r["method"] == k[1])] for k in keys}
        for col, name, colour in PHASES:
            h = [vals[k][col].iloc[0] / 1e3 if len(vals[k]) else 0 for k in keys]
            ax.bar(range(len(keys)), h, bottom=bottom, width=0.62, color=colour,
                   edgecolor=SURFACE, linewidth=2, label=name)
            bottom = [b + v for b, v in zip(bottom, h)]
        ax.set_xticks(range(len(keys)), [f"{BACKEND[b][0]}\n{'M1' if m == 'alltoallv' else 'M2'}" for b, m in keys])
        ax.set_title(f"N = {N}", loc="left")
    axes[0].set_ylabel("time (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"{title}: where the time goes, P = {P}", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.9, "M1 = Alltoallv, M2 = Isend/Irecv.\nGPU exchange includes the GPU↔host copies "
             "(MPI is not CUDA-aware here).", ha="left", va="top", color=TEXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_m2_vs_m1(df, path, title):
    """Exchange time of p2p divided by alltoallv, paired inside the same job; P >= 2 only."""
    key = ["backend", "P", "N", "job"]
    a = df[df["method"] == "alltoallv"].groupby(key)["exchange_us"].median()
    b = df[df["method"] == "p2p"].groupby(key)["exchange_us"].median()
    ratio = (b / a).dropna().rename("ratio").reset_index()
    ratio = ratio[ratio["P"] >= 2]          # P = 1 has no real exchange, only a self-copy
    if ratio.empty:
        return
    g = ratio.groupby(["backend", "P", "N"])["ratio"]
    r = pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max()}).reset_index()
    backends = [x for x in BACKEND if x in set(r["backend"])]
    fig, axes = plt.subplots(1, len(backends), figsize=(4.6 * len(backends) + 0.6, 3.6), sharey=True)
    axes = [axes] if len(backends) == 1 else list(axes)
    for ax, be in zip(axes, backends):
        ax.axhline(1.0, color=TEXT2, linewidth=1)
        ps = sorted(set(r[r["backend"] == be]["P"]))[-3:]     # at most 3 lines: the largest P
        for P, colour, marker in zip(ps, (BLUE, ORANGE, AQUA), ("o", "s", "^")):
            d = r[(r["backend"] == be) & (r["P"] == P)].sort_values("N")
            ax.errorbar(d["N"], d["med"], yerr=[d["med"] - d["lo"], d["hi"] - d["med"]],
                        color=colour, linewidth=2, marker=marker, markersize=7,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3, elinewidth=1,
                        label=f"P = {P}")
        ns = sorted(set(r["N"]))
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_title(BACKEND[be][0], loc="left")
        ax.set_xlabel("cube size N")
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("exchange time, M2 / M1")
    fig.suptitle(f"{title}: Isend/Irecv (M2) relative to Alltoallv (M1)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.text(0.01, 0.9, "Above 1: Alltoallv is faster. Whiskers: fastest and slowest job.",
             ha="left", va="top", color=TEXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_table(runs):
    print("\nMedian over jobs, in ms (fastest and slowest job for the total):\n")
    print("| Row | Backend | Method | P | N | Pack | Exchange | Unpack | Total | Total range | Jobs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in runs.sort_values(["id", "P", "N"]).iterrows():
        print(f"| {r['id']} | {r['backend']} | {r['method']} | {r['P']} | {r['N']} "
              f"| {r['pack_us'] / 1e3:.3f} | {r['exchange_us'] / 1e3:.3f} | {r['unpack_us'] / 1e3:.3f} "
              f"| {r['total_us'] / 1e3:.3f} | {r['total_us_min'] / 1e3:.3f} to {r['total_us_max'] / 1e3:.3f} "
              f"| {r['jobs']} |")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Personal/vatsal/
    results_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "results")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    df = load(results_dir)
    groups = [("slab_zy", "", "Slab z→y"), ("pencil_xy", "pencil_", "Pencil x→y")]
    for case, prefix, title in groups:
        d = df[df["case"] == case]
        if d.empty:
            continue
        runs = per_run(d)
        fig_scaling(runs, os.path.join(out_dir, f"{prefix}scaling.png"), title)
        fig_breakdown(runs, os.path.join(out_dir, f"{prefix}breakdown.png"), title)
        fig_m2_vs_m1(d, os.path.join(out_dir, f"{prefix}m2_vs_m1.png"), title)
    print_table(per_run(df))
    print(f"\nfigures written to {out_dir}/")


if __name__ == "__main__":
    main()
