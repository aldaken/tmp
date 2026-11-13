#!/usr/bin/env python3
"""Plots and a summary table for Leo's rows (S07, S09, B01, B03).

  python3 leo/plot.py [results_dir] [out_dir]

Defaults: the repository's results/ folder and results/plots/, from any working directory.

Reads results/<row>.csv as written by leo/redist. A run (row, P, N) may appear several
times, once per Slurm job. A point is the median over jobs; whiskers show the fastest
and the slowest job.

Figures:
  phase_share.png   share of pack / exchange / unpack in the total, per N (method M1)
  m2_vs_m1.png      exchange time of M2 (Isend/Irecv) relative to M1 (Alltoallv)
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Colours: validated categorical slots (blue, orange, aqua) on a light surface.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PHASES = [("pack_us", "pack", BLUE), ("exchange_us", "exchange", ORANGE), ("unpack_us", "unpack", AQUA)]
CASE_NAME = {"slab_zx": "Slab z→x", "block_xpencil": "Block→x-pencil"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def load(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, "[SBPX][0-9][0-9].csv")))
    if not files:
        sys.exit(f"no row CSV files (S07.csv, ...) in {results_dir}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    bad = df[df["correct"] != "yes"]
    if len(bad):
        print(f"WARNING: dropping {len(bad)} runs that failed the correctness check")
        df = df[df["correct"] == "yes"]
    if "job" not in df.columns:              # old files: treat every line as its own job
        df["job"] = range(len(df))
    return df


def per_run(df):
    """Median, fastest and slowest job for every (row, P, N)."""
    cols = ["pack_us", "exchange_us", "unpack_us", "total_us"]
    g = df.groupby(["id", "case", "method", "P", "N"])[cols]
    out = g.median().join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    out["jobs"] = g.size()
    return out.reset_index()


def fig_phase_share(runs, path):
    m1 = runs[runs["method"] == "alltoallv"]
    panels = sorted(m1.groupby(["case", "P"]).groups, key=lambda k: (k[0] != "slab_zx", k[1]))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels) + 1.2, 3.4), sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (case, P) in zip(axes, panels):
        d = m1[(m1["case"] == case) & (m1["P"] == P)].sort_values("N")
        parts = d[[c for c, _, _ in PHASES]]
        share = 100 * parts.div(parts.sum(axis=1), axis=0)
        x, bottom = range(len(d)), [0.0] * len(d)
        for col, name, colour in PHASES:
            ax.bar(x, share[col], bottom=bottom, width=0.62, color=colour,
                   edgecolor=SURFACE, linewidth=2, label=name)
            bottom = [b + s for b, s in zip(bottom, share[col])]
        ax.set_xticks(list(x), [str(n) for n in d["N"]])
        ax.set_title(f"{CASE_NAME.get(case, case)}, P = {P}", loc="left")
        ax.set_xlabel("cube size N")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("share of pack + exchange + unpack (%)")
    # direct labels next to the last bar (the legend carries the same names)
    last, d = axes[-1], m1[(m1["case"] == panels[-1][0]) & (m1["P"] == panels[-1][1])].sort_values("N")
    parts = d[[c for c, _, _ in PHASES]].iloc[-1]
    y = 0.0
    for col, name, _ in PHASES:
        s = 100 * parts[col] / parts.sum()
        last.text(len(d) - 0.55, y + s / 2, name, va="center", ha="left", color=TEXT, clip_on=False)
        y += s
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Where the time goes (M1: pack + Alltoallv + unpack)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.95, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_m2_vs_m1(df, path):
    """Exchange time of p2p divided by alltoallv, paired inside the same job."""
    key = ["case", "P", "N", "job"]
    a = df[df["method"] == "alltoallv"].groupby(key)["exchange_us"].median()
    b = df[df["method"] == "p2p"].groupby(key)["exchange_us"].median()
    ratio = (b / a).dropna().rename("ratio").reset_index()
    if ratio.empty:
        return
    g = ratio.groupby(["case", "P", "N"])["ratio"]
    r = pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max()}).reset_index()
    cases = [c for c in ("slab_zx", "block_xpencil") if c in set(r["case"])]
    fig, axes = plt.subplots(1, len(cases), figsize=(4.3 * len(cases) + 0.6, 3.5), sharey=True)
    axes = [axes] if len(cases) == 1 else list(axes)
    for ax, case in zip(axes, cases):
        ax.axhline(1.0, color=TEXT2, linewidth=1)
        ps = sorted(set(r[r["case"] == case]["P"]))
        # end labels: push the two apart vertically when the lines end close together
        ends = {P: r[(r["case"] == case) & (r["P"] == P)].sort_values("N")["med"].iloc[-1] for P in ps}
        close = len(ps) == 2 and abs(ends[ps[0]] - ends[ps[1]]) < 0.4
        for P, colour in zip(ps, (BLUE, ORANGE)):
            d = r[(r["case"] == case) & (r["P"] == P)].sort_values("N")
            dy = 0 if not close else (7 if P == max(ends, key=ends.get) else -7)
            ax.errorbar(d["N"], d["med"], yerr=[d["med"] - d["lo"], d["hi"] - d["med"]],
                        color=colour, linewidth=2, marker="o", markersize=7,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3, elinewidth=1,
                        label=f"P = {P}")
            ax.annotate(f"P = {P}", (d["N"].iloc[-1], d["med"].iloc[-1]), xytext=(9, dy),
                        textcoords="offset points", va="center", color=TEXT,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
        ax.set_xscale("log", base=2)
        ns = sorted(set(r[r["case"] == case]["N"]))
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlim(ns[0] / 1.3, ns[-1] * 1.9)
        ax.set_title(CASE_NAME.get(case, case), loc="left")
        ax.set_xlabel("cube size N")
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("exchange time, M2 / M1")
    fig.suptitle("Isend/Irecv (M2) relative to Alltoallv (M1)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.text(0.01, 0.9, "Above 1: Alltoallv is faster. Whiskers: fastest and slowest job.",
             ha="left", va="top", color=TEXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_table(runs):
    print("\nMedian over jobs, in ms (fastest and slowest job for the total):\n")
    print("| Row | Case | Method | P | N | Pack | Exchange | Unpack | Total | Total range | Jobs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in runs.sort_values(["id", "P", "N"]).iterrows():
        print(f"| {r['id']} | {r['case']} | {r['method']} | {r['P']} | {r['N']} "
              f"| {r['pack_us'] / 1e3:.3f} | {r['exchange_us'] / 1e3:.3f} | {r['unpack_us'] / 1e3:.3f} "
              f"| {r['total_us'] / 1e3:.3f} | {r['total_us_min'] / 1e3:.3f} to {r['total_us_max'] / 1e3:.3f} "
              f"| {r['jobs']} |")


def main():
    # default: the repository's results/ folder, wherever the script is called from
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "results")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    df = load(results_dir)
    runs = per_run(df)
    fig_phase_share(runs, os.path.join(out_dir, "phase_share.png"))
    fig_m2_vs_m1(df, os.path.join(out_dir, "m2_vs_m1.png"))
    print_table(runs)
    print(f"\nfigures written to {out_dir}/")


if __name__ == "__main__":
    main()
