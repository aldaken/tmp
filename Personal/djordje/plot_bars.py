#!/usr/bin/env python3
"""Horizontal stacked-bar comparison of redistribution benchmarks.

Reads Results/{eid}.csv (written by Personal/djordje/redist --csv) and draws
one figure per group using the N and P specified in the EXPS dictionary:

  P11  M1 Alltoallv   1 node          |  pack  (blue)
  P13  M2 Isend/Irecv 1 node          |  exchange (orange)
                                      |  unpack (aqua)
                                      |  total time ± half-width printed to the right

Usage:
  python3 plot_bars.py
  python3 plot_bars.py --results /path/to/results
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# same palette as Personal/leo/plot.py and Personal/vatsal/scripts/plot.py, so figures sit
# side by side without clashing.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PACK_C, EXCH_C, UNP_C = "#2a78d6", "#eb6834", "#1baf7a"

EXPS = {
    "Pencil Y->Z": {
        "N": 512,
        "P": 16,
        "exps": [
            ("P11", "M1 · Alltoallv",   "1 node"),
            # ("P12", "M1 · Alltoallv",   "several nodes"),
            ("P13", "M2 · Isend/Irecv", "1 node"),
            # ("P14", "M2 · Isend/Irecv", "several nodes"),
        ]
    },
    "Block->Slab": {
        "N": 256,
        "P": 8,
        "exps": [
            ("B07", "M1 · Alltoallv",   "1 node"),
            # ("B08", "M1 · Alltoallv",   "several nodes"),
            ("B09", "M2 · Isend/Irecv", "1 node"),
            # ("B10", "M2 · Isend/Irecv", "several nodes"),
        ]
    }
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def load(results_dir, eid):
    path = os.path.join(results_dir, f"{eid}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "correct" in df.columns:
        df = df[df["correct"] == "yes"]
    return df if len(df) else None


def aggregate(df, N, P):
    sub = df[(df["N"] == N) & (df["P"] == P)]
    if sub.empty:
        return None
    
    # find the row closest to the median total_us to represent the typical run cleanly
    median_total = sub["total_us"].median()
    idx = (sub["total_us"] - median_total).abs().idxmin()
    row = sub.loc[idx]

    total_us = float(row["total_us"])
    lo = float(row["total_ci_lo_us"]) if "total_ci_lo_us" in row and pd.notna(row["total_ci_lo_us"]) else total_us
    hi = float(row["total_ci_hi_us"]) if "total_ci_hi_us" in row and pd.notna(row["total_ci_hi_us"]) else total_us

    agg = {
        "pack":     float(row["pack_us"]),
        "exchange": float(row["exchange_us"]),
        "unpack":   float(row["unpack_us"]),
        "total":    total_us,
        "lo":       lo,
        "hi":       hi,
        "jobs":     int(len(sub)),
    }
    return agg


def draw(group_name, rows, N, P, out_path):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    n = len(rows)
    ypos, ylabels = [], []

    # first pass: find xmax considering bar stack ends (no whiskers to factor in)
    xmax = 0.0
    for _, _, _, agg in rows:
        if agg is not None:
            stack_end = (agg["pack"] + agg["exchange"] + agg["unpack"]) / 1000
            xmax = max(xmax, stack_end)

    for i, (eid, method, placement, agg) in enumerate(rows):
        y = n - 1 - i
        ypos.append(y)
        ylabels.append(f"{eid}   {method}\n{placement}")

        if agg is None:
            ax.barh(y, 0.001, color=GRID, height=0.55, edgecolor="none")
            ax.text(0.002, y, "no data", va="center", ha="left",
                    color=TEXT2, fontsize=9, style="italic")
            continue

        p = agg["pack"] / 1000
        e = agg["exchange"] / 1000
        u = agg["unpack"] / 1000
        tot = agg["total"] / 1000
        lo = agg["lo"] / 1000
        hi = agg["hi"] / 1000

        bar_end = p + e + u

        ax.barh(y, p, color=PACK_C, height=0.55, edgecolor=SURFACE, linewidth=1.5,
                label="pack" if i == 0 else None)
        ax.barh(y, e, left=p, color=EXCH_C, height=0.55, edgecolor=SURFACE, linewidth=1.5,
                label="exchange" if i == 0 else None)
        ax.barh(y, u, left=p + e, color=UNP_C, height=0.55, edgecolor=SURFACE, linewidth=1.5,
                label="unpack" if i == 0 else None)

        # calculate symmetric or asymmetric half-width for ± representation
        err_plus = hi - tot
        err_minus = tot - lo
        err_half = (err_plus + err_minus) / 2.0

        ax.text(bar_end + 0.02 * max(xmax, 0.001), y, f"{tot:.2f} ± {err_half:.2f} ms",
                va="center", ha="left", color=TEXT, fontsize=10)

        for val, mid in ((p, p / 2), (e, p + e / 2), (u, p + e + u / 2)):
            if val >= 0.10 * max(bar_end, 0.001):
                ax.text(mid, y, f"{val:.1f}", va="center", ha="center",
                        color="white", fontsize=8, fontweight="bold")

    ax.set_xlim(right=xmax * 1.35)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel("time (ms)")
    ax.set_title(f"{group_name}  ·  N = {N}, P = {P}   "
                 f"(median over jobs, ± CI half-width)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def run_all(results_dir, out_path_prefix=None):
    success = False
    for group_name, info in EXPS.items():
        N = info["N"]
        P = info["P"]
        print(f"\nProcessing group: {group_name} (N = {N}, P = {P})")
        rows, found_any = [], False
        for eid, method, placement in info["exps"]:
            df = load(results_dir, eid)
            agg = aggregate(df, N, P) if df is not None else None
            if agg is None:
                reason = "file missing" if df is None else f"no row at N={N}, P={P}"
                print(f"  {eid}: {reason}")
            else:
                found_any = True
                print(f"  {eid}: pack={agg['pack']:8.1f}  exch={agg['exchange']:8.1f}  "
                      f"unpack={agg['unpack']:8.1f}  total={agg['total']:8.1f} µs  "
                      f"({agg['jobs']} job{'s' if agg['jobs'] != 1 else ''})")
            rows.append((eid, method, placement, agg))
        
        if not found_any:
            print(f"  no data at all for group '{group_name}' at N={N}, P={P} — skipping figure")
            continue
        
        safe_group = group_name.lower().replace("->", "_").replace(" ", "_")
        if out_path_prefix:
            base, ext = os.path.splitext(out_path_prefix)
            out_path = f"{base}_{safe_group}{ext}"
        else:
            out_path = os.path.join(results_dir, f"bars_{safe_group}_N{N}_P{P}.png")
        
        draw(group_name, rows, N, P, out_path)
        success = True
    return success


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default="Results",
                    help="directory containing result CSVs")
    ap.add_argument("--out", default=None,
                    help="output PNG path prefix or custom path")
    args = ap.parse_args()

    if not os.path.isdir(args.results):
        sys.exit(f"results directory does not exist: {args.results}")

    ok = run_all(args.results, args.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()