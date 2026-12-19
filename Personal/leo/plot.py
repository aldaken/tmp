#!/usr/bin/env python3
"""Plots and a summary table for Leo's rows (S07, S09, B01, B03).

  python3 Personal/leo/plot.py [results_dir] [out_dir]

Defaults: the repository's Results/ folder and Results/plots/, from any working directory.

Reads Results/<row>.csv as written by Personal/leo/redist. A run (row, P, N) may appear several
times, once per Slurm job. Every point is the median over jobs; bands and whiskers show the
fastest and the slowest job.

Figures (all use method M1 = Alltoallv unless the figure compares methods):
  time_per_element.png   time per element in pack / exchange / unpack, against N
  scaling.png            speedup against the number of ranks, with the ideal line
  exchange_bandwidth.png exchange time against bytes sent per rank; dashed lines = constant bandwidth
  m1_vs_m2.png           total time of M1 (Alltoallv) and M2 (Isend/Irecv) against N
  phase_share.png        share of pack / exchange / unpack in the total (overview)
  m2_vs_m1.png           exchange time of M2 relative to M1, with the spread between jobs
"""
import glob
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colours: validated categorical slots (blue, orange, aqua) on a light surface.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PHASES = [("pack_us", "pack", BLUE), ("exchange_us", "exchange", ORANGE), ("unpack_us", "unpack", AQUA)]
CASE_ORDER = ("slab_zx", "pencil_y2z", "block_xpencil", "block_to_zslab")
# P is ordered, so it gets one hue from light to dark (each step >= 3:1 against the surface).
# The colour belongs to the value of P, so it stays the same when P = 2 or 8 are added.
P_COLOUR = {2: "#5895df", 4: "#2873cd", 8: "#1d5496", 16: "#12355e"}
CASE_NAME = {"slab_zx": "Slab z→x", "block_xpencil": "Block→x-pencil",
             "pencil_y2z": "Y-pencil → Z-pencil", "block_to_zslab": "Block → Z-slab"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.major.size": 0, "ytick.major.size": 0,
})


# ---------------------------------------------------------------- data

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
    """Median, fastest and slowest job for every (row, case, method, P, N)."""
    cols = ["pack_us", "exchange_us", "unpack_us", "total_us"]
    g = df.groupby(["id", "case", "method", "P", "N"])
    out = g[cols].median().join(g[cols].min().add_suffix("_min")).join(g[cols].max().add_suffix("_max"))
    out["bytes"] = g["max_bytes_per_rank"].first()
    out["jobs"] = g.size()
    return out.reset_index()


def panels_of(runs, method="alltoallv"):
    """(case, P) pairs present for a method, slab first, P ascending."""
    d = runs[runs["method"] == method]
    return [(c, int(P)) for c in CASE_ORDER for P in sorted(set(d[d["case"] == c]["P"]))]


def grid(n, ncols=4, w=3.0, h=3.2):
    cols = min(ncols, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols + 0.9, h * rows + 0.9), sharey=True, squeeze=False)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def no_minor(ax):
    from matplotlib.ticker import NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())


def log2_n_axis(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("cube size N")


MEASURE = ("Measured: time of one redistribution of an N³ cube of complex doubles (16 bytes each) on one node; "
           "slowest rank, median of 50 runs.")


def finish(fig, title, subtitle, path, legend=None, top=0.88, bottom=0.0):
    lines = subtitle.count("\n") + 1
    top = top - 0.045 * (lines - 1)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.925, subtitle, ha="left", va="top", color=TEXT2, fontsize=9, linespacing=1.5)
    if legend:
        fig.legend(*legend, loc="upper right", ncol=len(legend[0]), frameon=False, bbox_to_anchor=(0.99, 0.995))
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figures

def fig_time_per_element(runs, path):
    panels = panels_of(runs)
    if not panels:
        return
    fig, axes = grid(len(panels))
    m1 = runs[runs["method"] == "alltoallv"]
    ymax = max((m1[c] * 1e3 / (m1["N"] ** 3 / m1["P"])).max() for c, _, _ in PHASES) * 1.08
    for ax, (case, P) in zip(axes, panels):
        d = m1[(m1["case"] == case) & (m1["P"] == P)].sort_values("N")
        elems = d["N"] ** 3 / P                       # elements per rank
        for col, name, colour in PHASES:
            ax.plot(d["N"], d[col] * 1e3 / elems, color=colour, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=name)
        log2_n_axis(ax, sorted(set(d["N"])))
        ax.set_ylim(0, ymax)
        ax.set_title(f"{CASE_NAME[case]}, P = {P}", loc="left")
    axes[0].set_ylabel("time per element (ns)")
    finish(fig, "Time per element in each phase (pack + Alltoallv + unpack)",
           MEASURE + "\nPer rank: N³ / P elements. Pack and unpack are memory copies, exchange is the MPI call.", path,
           legend=axes[0].get_legend_handles_labels())


def fig_scaling(runs, path):
    m1 = runs[runs["method"] == "alltoallv"]
    cases = [c for c in CASE_ORDER if len(set(m1[m1["case"] == c]["P"])) >= 2]
    if not cases:
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(max(4.6 * len(cases) + 0.8, 11.5), 4.0), squeeze=False)
    axes = list(axes.flat)
    for ax, case in zip(axes, cases):
        d = m1[m1["case"] == case]
        ps = sorted(set(d["P"]))
        p0 = ps[0]
        ax.plot(ps, [p / p0 for p in ps], color=TEXT2, linewidth=1.2, linestyle="--", label="ideal")
        for N, colour in zip((256, 512, 1024), (BLUE, ORANGE, AQUA)):
            dn = d[d["N"] == N].set_index("P")["total_us"]
            if p0 not in dn.index:
                continue
            xs = [p for p in ps if p in dn.index]
            ax.plot(xs, [dn[p0] / dn[p] for p in xs], color=colour, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"N = {N}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.set_yticks([2 ** k for k in range(0, int(math.log2(max(ps) / p0)) + 1)])
        ax.set_yticklabels([f"{2 ** k}×" for k in range(0, int(math.log2(max(ps) / p0)) + 1)])
        ax.minorticks_off()
        ax.set_xlabel("ranks P")
        ax.set_title(f"{CASE_NAME[case]}: speedup relative to P = {p0}", loc="left")
    for ax in axes:
        ax.set_ylabel("speedup of the total time")
    finish(fig, "Strong scaling on one node (pack + Alltoallv + unpack)",
           MEASURE + "\nSame cube, more ranks: speedup of the total time. Below the dashed line the extra ranks are not paying off.", path,
           legend=axes[0].get_legend_handles_labels())


def fig_exchange_bandwidth(runs, path):
    cases = [c for c in CASE_ORDER if c in set(runs["case"])]
    if not cases:
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(max(4.9 * len(cases) + 0.8, 11.5), 4.4), sharey=True, squeeze=False)
    axes = list(axes.flat)
    for ax, case in zip(axes, cases):
        d = runs[(runs["case"] == case) & (runs["bytes"] > 0)]
        mib = d["bytes"] / 2 ** 20
        lo, hi = mib.min() / 1.6, mib.max() * 1.6
        xs = np.array([lo, hi])
        for bw in (0.5, 1, 2, 4):                      # GB/s per rank, as lines of constant bandwidth
            ys = xs * 2 ** 20 / (bw * 1e9) * 1e6
            ax.plot(xs, ys, color=GRID, linewidth=1.2, linestyle="--", zorder=1)
            ax.annotate(f"{bw:g} GB/s", (hi, ys[1]), xytext=(4, 0), textcoords="offset points", va="center",
                        color=TEXT2, fontsize=8, annotation_clip=False)
        ends = []
        many = len(set(runs["P"])) > 3                 # then P is not coded by colour (ramp too crowded)
        for P in sorted(set(d["P"])):
            colour = BLUE if many else P_COLOUR[int(P)]
            x = d[(d["P"] == P) & (d["method"] == "alltoallv")]
            ax.scatter(x["bytes"] / 2 ** 20, x["exchange_us"], s=40, color=colour, marker="o",
                       edgecolor=SURFACE, linewidth=1.0, zorder=3)
            x = d[(d["P"] == P) & (d["method"] == "p2p")]
            ax.scatter(x["bytes"] / 2 ** 20, x["exchange_us"], s=120, facecolor="none", marker="s",
                       edgecolor=colour, linewidth=1.6, zorder=4)
            ends.append((P, d[(d["P"] == P) & (d["method"] == "alltoallv")].sort_values("bytes").iloc[-1]))
        # label the last point of each series: the left one above-left, the right one below, clear of the GB/s labels
        ends.sort(key=lambda e: e[1]["bytes"])
        for i, (P, last) in enumerate([] if many else ends):
            left = i < len(ends) - 1
            ax.annotate(f"P = {P}", (last["bytes"] / 2 ** 20, last["exchange_us"]),
                        xytext=(-6, 13) if left else (0, -17), textcoords="offset points",
                        ha="right" if left else "center", color=TEXT, fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        no_minor(ax)
        ax.set_xlabel("data sent to other ranks, per rank (MiB)")
        ax.set_title(CASE_NAME[case], loc="left")
        ax.grid(True, axis="both")
    axes[0].set_ylabel("exchange time (µs)")
    handles = [] if len(set(runs["P"])) > 3 else [
        plt.Line2D([], [], marker="o", color=P_COLOUR[int(P)], linestyle="", markersize=7, label=f"P = {P}")
        for P in sorted(set(runs["P"]))]
    handles += [plt.Line2D([], [], marker="o", color=TEXT2, linestyle="", markersize=6, label="Alltoallv (filled circle)"),
                plt.Line2D([], [], marker="s", markerfacecolor="none", markeredgecolor=TEXT2, linestyle="",
                           markersize=9, label="Isend/Irecv (open square)")]
    finish(fig, "How fast is the exchange?",
           "Exchange phase only: time of the MPI call against the data one rank sends to the other ranks (every size N and every P is one point).\nPoints on a dashed line move data at that speed per rank; points along one line = bandwidth-bound.",
           path, legend=(handles, [h.get_label() for h in handles]))


def fig_m1_vs_m2(runs, path):
    panels = panels_of(runs)
    if not panels:
        return
    fig, axes = grid(len(panels))
    for ax, (case, P) in zip(axes, panels):
        for method, name, colour in (("alltoallv", "Alltoallv", BLUE), ("p2p", "Isend/Irecv", ORANGE)):
            d = runs[(runs["case"] == case) & (runs["P"] == P) & (runs["method"] == method)].sort_values("N")
            if d.empty:
                continue
            ax.fill_between(d["N"], d["total_us_min"] / 1e3, d["total_us_max"] / 1e3, color=colour, alpha=0.18, linewidth=0)
            ax.plot(d["N"], d["total_us"] / 1e3, color=colour, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=name)
        log2_n_axis(ax, sorted(set(runs[(runs["case"] == case) & (runs["P"] == P)]["N"])))
        ax.set_yscale("log")
        no_minor(ax)
        ax.set_title(f"{CASE_NAME[case]}, P = {P}", loc="left")
        ax.grid(True, axis="both")
    axes[0].set_ylabel("total time (ms)")
    finish(fig, "Alltoallv and Isend/Irecv: total time of one redistribution",
           MEASURE + "\nLine: median over jobs. Band: fastest to slowest job. On this log scale differences below about 30% do not show.", path,
           legend=axes[0].get_legend_handles_labels())


# ---- Djordje's two overview figures (kept as on main; generalised to all four cases)

def fig_phase_share(runs, path):
    m1 = runs[runs["method"] == "alltoallv"]
    if m1.empty:
        return
    # Group panels by case family, then P. Slabs+pencils are column decompositions,
    # blocks are 3D decompositions — keeping them adjacent reads better than alphabetical.
    case_order = ["slab_zx", "pencil_y2z", "block_xpencil", "block_to_zslab"]
    panels = sorted(m1.groupby(["case", "P"]).groups,
                    key=lambda k: (case_order.index(k[0]) if k[0] in case_order else 99, k[1]))
    ncols = 4
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes_grid = plt.subplots(nrows, ncols,
                                  figsize=(2.9 * ncols + 0.6, 2.9 * nrows + 1.4),
                                  sharey=True, squeeze=False)
    axes = axes_grid.flatten()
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
    # hide empty trailing cells
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    # y-label only on the leftmost column
    for r in range(nrows):
        axes[r * ncols].set_ylabel("share of pack + exchange + unpack (%)")
    # phase labels on the right edge of the last used panel per row
    for r in range(nrows):
        last_idx = min((r + 1) * ncols, len(panels)) - 1
        case, P = panels[last_idx]
        d = m1[(m1["case"] == case) & (m1["P"] == P)].sort_values("N")
        parts = d[[c for c, _, _ in PHASES]].iloc[-1]
        y = 0.0
        for col, name, _ in PHASES:
            s = 100 * parts[col] / parts.sum()
            axes[last_idx].text(len(d) - 0.45, y + s / 2, name, va="center", ha="left",
                                color=TEXT, clip_on=False)
            y += s
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Where the time goes (M1: pack + Alltoallv + unpack)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.98, 0.94))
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
    case_order = ["slab_zx", "pencil_y2z", "block_xpencil", "block_to_zslab"]
    cases = [c for c in case_order if c in set(r["case"])]
    ncols = 2
    nrows = (len(cases) + ncols - 1) // ncols
    fig, axes_grid = plt.subplots(nrows, ncols,
                                  figsize=(4.3 * ncols + 0.6, 3.3 * nrows + 1.0),
                                  sharey=True, squeeze=False)
    axes = axes_grid.flatten()
    for ax, case in zip(axes, cases):
        ax.axhline(1.0, color=TEXT2, linewidth=1)
        ps = sorted(set(r[r["case"] == case]["P"]))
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
    for ax in axes[len(cases):]:
        ax.set_visible(False)
    axes[0].set_ylabel("exchange time, M2 / M1")
    if nrows > 1 and len(cases) > ncols:
        axes[ncols].set_ylabel("exchange time, M2 / M1")
    fig.suptitle("Isend/Irecv (M2) relative to Alltoallv (M1)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.text(0.01, 0.91, "Above 1: Alltoallv is faster. Whiskers: fastest and slowest job.",
             ha="left", va="top", color=TEXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- table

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
    # default: the repository's Results/ folder, wherever the script is called from
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    results_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "Results")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(results_dir, "plots")
    df = load(results_dir)
    runs = per_run(df)
    os.makedirs(out_dir, exist_ok=True)
    fig_time_per_element(runs, os.path.join(out_dir, "time_per_element.png"))
    fig_scaling(runs, os.path.join(out_dir, "scaling.png"))
    fig_exchange_bandwidth(runs, os.path.join(out_dir, "exchange_bandwidth.png"))
    fig_m1_vs_m2(runs, os.path.join(out_dir, "m1_vs_m2.png"))
    fig_phase_share(runs, os.path.join(out_dir, "phase_share.png"))
    fig_m2_vs_m1(df, os.path.join(out_dir, "m2_vs_m1.png"))
    print_table(runs)
    print(f"\nfigures written to {out_dir}/")


if __name__ == "__main__":
    main()
