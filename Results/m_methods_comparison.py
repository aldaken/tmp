#!/usr/bin/env python3
"""Compare M1, M2, M3 and the M4 libraries for the T7 redistribution cases.

Reads every top-level CSV in `<results>` (default: this folder) in the 34-column format of
`common.h`, keeps the correct rows of the T7 cases (`slab_zy`, `slab_zx`, `slab_xpencil`,
`pencil_xy`, `ypencil_zpencil`, `block_xpencil`, `block_zslab`) and draws, for each case, the
time per redistribution split into pack / send / unpack at one N and P. Other files in the folder
(T6, T11, T12, ...) have other cases or methods and are skipped.

- M4 is drawn per library (heFFTe, COSTA, 2DECOMP&FFT), not merged.
- The pencil cases are measured on several process grids (square, skinny 2 x P/2, flat P/2 x 2):
  one group of bars per grid.
- Each bar is the median over the repeats (one CSV line per job); the whisker spans the fastest
  and slowest repeat of the total time.

Writes `<out>/m_comparison/<case>_P<P>_N<N>.png`, by default into `Results/graphics/` (gitignored).

It also draws three scaling figures, `<out>/m_scaling/{p2p,s2s,b2p}.png`: time vs N for M1, M2, M3 and
M4 COSTA, one panel per P = 2, 4, 8, 16 (see SCALING_FIGURES). Lines are the median over the repeats,
the band spans the fastest and slowest repeat. Where a case was measured on several grids (pencils at
P = 16) the square grid is used, as at the other P.

Examples:
  python3 Results/m_methods_comparison.py                  # largest P of each case, N = 512
  python3 Results/m_methods_comparison.py --P 4 8 16 --N 256
  python3 Results/m_methods_comparison.py --cases pencil_xy ypencil_zpencil
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
import matplotlib.ticker
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent

# match reference palette and styling conventions
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PART_COLOR = {
    "exchange": "#eb6834",  # orange (send)
    "pack": "#1baf7a",      # green
    "unpack": "#2a78d6",    # blue
}
PARTS = [
    ("exchange", "send", None),
    ("pack", "pack", "////"),
    ("unpack", "unpack", "\\\\\\\\"),
]

# T7 cases in the order of WORKPLAN's "Plan rows" table
T7_CASES = ["slab_zy", "slab_zx", "slab_xpencil", "pencil_xy", "ypencil_zpencil",
            "block_xpencil", "block_zslab"]

# `method` column -> bar label, in drawing order (top to bottom)
METHODS = {
    "alltoallv": "M1 alltoallv",
    "p2p": "M2 p2p",
    "alltoallw": "M3 alltoallw",
    "heffte": "M4 heFFTe",
    "costa": "M4 COSTA",
    "2decomp": "M4 2DECOMP",
}
METHOD_ORDER = list(METHODS)

# scaling figures: file name -> (case, title)
SCALING_FIGURES = {
    "p2p": ("pencil_xy", "pencil to pencil (x-pencils -> y-pencils)"),
    "s2s": ("slab_zy", "slab to slab (z-slabs -> y-slabs)"),
    "b2p": ("block_xpencil", "block to pencil (3D blocks -> x-pencils)"),
}
SCALING_P = [2, 4, 8, 16]
SCALING_METHODS = {  # method -> (label, color, marker)
    "alltoallv": ("M1 alltoallv", "#2a78d6", "o"),
    "p2p": ("M2 p2p", "#eb6834", "s"),
    "alltoallw": ("M3 alltoallw", "#1baf7a", "^"),
    "costa": ("M4 COSTA", "#8a5cd1", "D"),
}


def style(ax):
    # apply consistent axis and grid styling
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(INK2)
        ax.spines[spine].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, path, title, subtitle="", header_in=1.15):
    # write figure to disk and close matplotlib handle; the header (title, subtitle, legend) keeps
    # the same height in inches whatever the figure's height
    height = fig.get_size_inches()[1]
    fig.suptitle(title, color=INK, fontsize=11, x=0.02, ha="left", y=1 - 0.08 / height, va="top")
    if subtitle:
        fig.text(0.02, 1 - 0.33 / height, subtitle, color=INK2, fontsize=7.5, ha="left", va="top")
    fig.tight_layout()
    fig.subplots_adjust(top=1 - header_in / height)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("saved", path)


def load_records(results_dir, cases):
    # load the correct T7 rows from every top-level csv in results_dir
    recs = []
    for path in sorted(Path(results_dir).glob("*.csv")):
        with open(path, newline="") as f:
            lines = (ln for ln in f if ln.strip() and not ln.lstrip().startswith("#"))
            for r in csv.DictReader(lines):
                case = (r.get("case") or "").strip()
                method = (r.get("method") or "").strip()
                if case not in cases or method not in METHODS:
                    continue
                if r.get("correct", "").strip().lower() != "yes":
                    continue
                recs.append(dict(
                    id=r["id"].strip(),
                    case=case,
                    method=method,
                    P=int(r["P"]),
                    N=int(r["N"]),
                    grid=f'{r["from_grid"]}->{r["to_grid"]}',
                    pr=int(r["pr"]),
                    pack=float(r["pack_us"]),
                    exchange=float(r["exchange_us"]),
                    unpack=float(r["unpack_us"]),
                    total=float(r["total_us"]),
                ))
    return recs


def plot_case(recs, case_name, P, N, out_path):
    # render stacked breakdown (send -> pack -> unpack) of every method and grid at one P and N
    recs = [r for r in recs if r["P"] == P and r["N"] == N]
    if not recs:
        print(f"skip {case_name}: no rows at P={P}, N={N}")
        return
    grouped = defaultdict(list)
    for r in recs:
        grouped[(r["grid"], r["method"])].append(r)
    # grids ordered by pr: skinny (2 x P/2), square, flat (P/2 x 2)
    grids = sorted({r["grid"] for r in recs}, key=lambda g: min(r["pr"] for r in recs if r["grid"] == g))
    several_grids = len(grids) > 1

    bar_entries = []  # top to bottom
    for grid in grids:
        for m in METHOD_ORDER:
            rows = grouped.get((grid, m))
            if not rows:
                continue
            med = {k: float(np.median([r[k] for r in rows])) / 1e3
                   for k in ("pack", "exchange", "unpack", "total")}
            totals = [r["total"] / 1e3 for r in rows]
            label = f"{grid.split('->')[0]}  {METHODS[m]}" if several_grids else METHODS[m]
            bar_entries.append((label, grid, med, min(totals), max(totals), len(rows)))

    fig, ax_bar = plt.subplots(1, 1, figsize=(6.2, max(2.4, 0.42 * len(bar_entries) + 1.4)),
                               facecolor=SURFACE)
    style(ax_bar)
    ax_bar.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax_bar.grid(False, axis="y")

    used_parts = set()
    xmax = 0.0
    for y_idx, (_label, grid, med, lo, hi, _n) in enumerate(bar_entries):
        left = 0.0
        part_sum = sum(med[k] for k, _, _ in PARTS)
        for key, _, hatch in PARTS:
            val = med[key]
            if part_sum > 0 and val < 0.01 * part_sum:
                continue
            used_parts.add(key)
            ax_bar.barh(y_idx, val, left=left, height=0.62, color=PART_COLOR[key],
                        edgecolor=SURFACE, linewidth=1.2, hatch=hatch)
            left += val
        if hi > lo:
            ax_bar.errorbar(med["total"], y_idx, xerr=[[med["total"] - lo], [hi - med["total"]]],
                            fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2.5)
        end = max(left, hi)
        xmax = max(xmax, end)
        ax_bar.text(end, y_idx, f"  {med['total']:.2f} ms", va="center", color=INK, fontsize=8)
        # thin line between the grid groups
        if several_grids and y_idx > 0 and bar_entries[y_idx - 1][1] != grid:
            ax_bar.axhline(y_idx - 0.5, color=INK2, linewidth=0.5, linestyle=":")

    ax_bar.set_yticks(range(len(bar_entries)), [b[0] for b in bar_entries])
    ax_bar.tick_params(axis="y", length=0)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, xmax * 1.38 if xmax > 0 else 1.0)
    ax_bar.set_xlabel("time per redistribution (ms), median over repeats", color=INK2, fontsize=9)
    repeats = sorted({b[5] for b in bar_entries})
    grid_note = "grid: from->to per group" if several_grids else f"grid {grids[0]}"
    ax_bar.set_title(f"P={P}, N={N}³, {grid_note}, repeats: {'/'.join(map(str, repeats))}",
                     color=INK2, fontsize=8.5, loc="left")

    part_handles = [Patch(facecolor=PART_COLOR[key], hatch=hatch, edgecolor=SURFACE, label=label)
                    for key, label, hatch in PARTS if key in used_parts]
    if part_handles:
        height = fig.get_size_inches()[1]
        fig.legend(handles=part_handles, frameon=False, fontsize=8, labelcolor=INK,
                   ncol=len(part_handles), loc="upper left", bbox_to_anchor=(0.015, 1 - 0.5 / height))

    # plan rows (S01, P07, ...) first, then the M4_* rows
    ids = sorted({r["id"] for r in recs}, key=lambda i: (i.startswith("M4_"), i))
    save(fig, out_path, f"Method comparison: {case_name.replace('_', ' ')}", "rows: " + ", ".join(ids))


def square_grid(recs):
    # the grid whose pr is closest to sqrt(P) (the only grid where just one was measured)
    grids = {(r["grid"], r["pr"]) for r in recs}
    P = recs[0]["P"]
    return min(grids, key=lambda g: (abs(g[1] * g[1] - P), g[1]))[0]


def plot_scaling(recs, name, case_name, title, out_path):
    # time vs N for every method, one panel per P
    recs = [r for r in recs if r["case"] == case_name and r["method"] in SCALING_METHODS]
    if not recs:
        print(f"skip {name}: no rows of {case_name}")
        return
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.4), sharex=True, sharey=True, facecolor=SURFACE)
    Ns = sorted({r["N"] for r in recs})
    grid_notes = []
    for ax, P in zip(axes.flat, SCALING_P):
        style(ax)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        rows_P = [r for r in recs if r["P"] == P]
        if not rows_P:
            ax.set_title(f"P={P}: no data", color=INK2, fontsize=9, loc="left")
            continue
        grid = square_grid(rows_P)
        grid_notes.append(f"P={P}: {grid}")
        rows_P = [r for r in rows_P if r["grid"] == grid]
        for m, (label, color, marker) in SCALING_METHODS.items():
            by_N = defaultdict(list)
            for r in rows_P:
                if r["method"] == m:
                    by_N[r["N"]].append(r["total"] / 1e3)
            if not by_N:
                continue
            x = sorted(by_N)
            med = [float(np.median(by_N[n])) for n in x]
            ax.fill_between(x, [min(by_N[n]) for n in x], [max(by_N[n]) for n in x],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(x, med, color=color, marker=marker, markersize=3.5, linewidth=1.3, label=label)
        ax.set_title(f"P={P}  (grid {grid})", color=INK, fontsize=9, loc="left")
    for ax in axes.flat:
        ax.set_xticks(Ns, [str(n) for n in Ns])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in axes[1]:
        ax.set_xlabel("N (tensor N x N x N)", color=INK2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("time per redistribution (ms)", color=INK2, fontsize=9)

    handles = [matplotlib.lines.Line2D([], [], color=c, marker=mk, markersize=4, linewidth=1.3, label=lb)
               for lb, c, mk in SCALING_METHODS.values()]
    fig.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK, ncol=len(handles),
               loc="upper left", bbox_to_anchor=(0.015, 1 - 0.5 / fig.get_size_inches()[1]))
    ids = sorted({r["id"] for r in recs}, key=lambda i: (i.startswith("M4_"), i))
    save(fig, out_path, f"Time vs N: {title}",
         f"case {case_name}, rows: {', '.join(ids)}; median over repeats, band = fastest to slowest repeat")


def main():
    # parse cli arguments and generate one plot per case and P
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=HERE, help="directory with the <row>.csv files (default: script directory)")
    ap.add_argument("--out", default=HERE / "graphics", help="base output directory; writes <out>/m_comparison/ (default: Results/graphics)")
    ap.add_argument("--cases", nargs="+", default=T7_CASES, choices=T7_CASES, metavar="CASE",
                    help="cases to plot (default: all T7 cases)")
    ap.add_argument("--P", nargs="+", type=int, help="process counts, one figure each (default: largest P of each case)")
    ap.add_argument("--N", type=int, default=512, help="tensor size N (default: 512)")
    args = ap.parse_args()

    out_dir = Path(args.out) / "m_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    scaling_cases = {case for case, _ in SCALING_FIGURES.values()}
    all_recs = load_records(args.results, set(args.cases) | scaling_cases)
    recs = [r for r in all_recs if r["case"] in args.cases]
    by_case = defaultdict(list)
    for r in recs:
        by_case[r["case"]].append(r)

    for case_name in args.cases:
        case_recs = by_case.get(case_name, [])
        if not case_recs:
            print(f"skip {case_name}: no rows")
            continue
        for P in args.P or [max(r["P"] for r in case_recs)]:
            plot_case(case_recs, case_name, P, args.N, out_dir / f"{case_name}_P{P}_N{args.N}.png")

    scaling_dir = Path(args.out) / "m_scaling"
    scaling_dir.mkdir(parents=True, exist_ok=True)
    for name, (case_name, title) in SCALING_FIGURES.items():
        plot_scaling(all_recs, name, case_name, title, scaling_dir / f"{name}.png")


if __name__ == "__main__":
    main()
