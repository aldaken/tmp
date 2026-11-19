#!/usr/bin/env python3
"""Generate plots from the redistribution benchmark CSV files.

Commands::

  python3 results/all_plots.py results [--results DIR] [--out DIR]
  python3 results/all_plots.py block [--results DIR] [--unpinned] [--out DIR]
  python3 results/all_plots.py slab2pencil [--results DIR] [--out DIR]

``results`` reads every top-level CSV in ``results/`` and writes one summary
figure per experiment case, such as ``block_xpencil.png``. ``block`` reads
the B-series files and ``slab2pencil`` reads the X-series run files. Both
legacy modes also print the numbers behind their figures as a table.

The default output directory is `results/plots/`.
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# Reference palette (validated with the dataviz skill's validate_palette.js, light mode).
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHOD_COLOR = {"M1": "#2a78d6", "M2": "#eb6834", "M3": "#1baf7a"}   # slots 1-3, fixed
METHOD_MARKER = {"M1": "o", "M2": "s", "M3": "^"}                    # second channel
METHOD_NAME = {"M1": "M1 Alltoallv", "M2": "M2 Isend/Irecv", "M3": "M3 datatypes"}
METHODS = ["M1", "M2", "M3"]
LEO_METHOD = {"alltoallv": "M1", "p2p": "M2", "alltoallw": "M3"}
PARTS = [("exchange", "exchange", None), ("pack", "pack", "////"), ("unpack", "unpack", "\\\\\\\\")]


# ---------------------------------------------------------------- loading --
# Every loader returns a list of records:
#   {job, pinned, P, N, method (M1/M2/M3), pack, exchange, unpack, total}  (times in µs)

def load_slab(results_dir):
    """Every results/X_P<P>_<run>.csv. A run's label is its Slurm job id (from the
    '# job=' first line), plus the run name when one job holds several runs."""
    files = []
    for path in sorted(glob.glob(os.path.join(results_dir, "X_P*_*.csv"))):
        run = os.path.splitext(os.path.basename(path))[0].split("_", 2)[2]   # pinned1, unpinned1, ...
        with open(path) as f:
            lines = [ln for ln in f if ln.strip()]
        head = next((ln for ln in lines if ln.startswith("# job=")), "")
        job = head.split()[1].split("=", 1)[1] if head else "?"
        files.append((path, run, job, "pinned=1" in head, lines))
    runs_of = defaultdict(set)
    for _, run, job, _, _ in files:
        runs_of[job].add(run)
    recs = []
    for path, run, job, pinned, lines in files:
        label = job if len(runs_of[job]) == 1 else f"{job}/{run}"
        for r in csv.DictReader(ln for ln in lines if not ln.startswith("#")):
            recs.append(dict(job=label, pinned=pinned, P=int(r["P"]), N=int(r["N"]), method=r["method"],
                             pack=float(r["pack_us"]), exchange=float(r["exchange_us"]),
                             unpack=float(r["unpack_us"]), total=float(r["total_us"])))
    return recs


def load_block(results_dir, pinned, rows=("B01", "B03", "B05")):
    recs = []
    for row in rows:
        path = os.path.join(results_dir, f"{row}_pinned.csv" if pinned else f"{row}.csv")
        if not os.path.exists(path):
            sys.exit(f"missing {path}")
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["id"] != row or r["correct"] != "yes":
                    continue
                recs.append(dict(job=r["job"], pinned=pinned, P=int(r["P"]), N=int(r["N"]),
                                 method=LEO_METHOD[r["method"]], pack=float(r["pack_us"]),
                                 exchange=float(r["exchange_us"]), unpack=float(r["unpack_us"]),
                                 total=float(r["total_us"])))
    return recs


def load_results(results_dir):
    """Load all top-level result CSVs, retaining the experiment case."""
    recs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("correct") != "yes":
                    continue
                method = {"alltoallv": "M1", "p2p": "M2", "alltoallw": "M3",
                          "heffte_alltoallv": "M1"}.get(r["method"])
                if method is None:
                    continue
                recs.append(dict(case=r["case"], job=r["job"], pinned=True,
                                 P=int(r["P"]), N=int(r["N"]), method=method,
                                 pack=float(r["pack_us"]), exchange=float(r["exchange_us"]),
                                 unpack=float(r["unpack_us"]), total=float(r["total_us"])))
    return recs


def fig_results(recs, path, case):
    """Compact total-time and measured-part breakdown for one experiment case."""
    methods = [m for m in METHODS if any(r["method"] == m for r in recs)]
    grouped = defaultdict(list)
    for r in recs:
        grouped[(r["P"], r["N"], r["method"])].append(r)
    center = {k: float(np.median([r["total"] for r in v])) for k, v in grouped.items()}
    Ps = sorted({r["P"] for r in recs})
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), facecolor=SURFACE)
    ax = axes[0]
    style(ax)
    for P in Ps:
        for m in methods:
            pts = sorted((n, center[(P, n, m)]) for (p, n, mm) in center
                         if p == P and mm == m)
            if not pts:
                continue
            ax.plot([n for n, _ in pts], [v / 1e3 for _, v in pts], marker=METHOD_MARKER[m],
                    color=METHOD_COLOR[m], linewidth=1.5, label=f"P={P}, {METHOD_NAME[m]}")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("cube size N", color=INK2); ax.set_ylabel("total time (ms)", color=INK2)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Total time", loc="left", color=INK)

    ax = axes[1]
    style(ax); ax.grid(True, axis="x", color=GRID); ax.grid(False, axis="y")
    labels = []
    bars = []
    for P in Ps:
        n = max(r["N"] for r in recs if r["P"] == P)
        for m in methods:
            if (P, n, m) not in center:
                continue
            rows = [r for r in recs if r["P"] == P and r["N"] == n and r["method"] == m]
            parts = [np.median([r[k] for r in rows]) / 1e3 for k in ("pack", "exchange", "unpack")]
            bars.append((labels.__len__(), m, parts)); labels.append(f"P={P}\n{m}")
    for i, m, parts in bars:
        left = 0
        for j, value in enumerate(parts):
            ax.bar(i, value, bottom=left, color=tint(METHOD_COLOR[m], 0.45 if j != 1 else 0),
                   edgecolor=SURFACE, linewidth=1)
            left += value
    ax.set_xticks(range(len(labels)), labels); ax.set_ylabel("time (ms)", color=INK2)
    ax.set_title("Breakdown at largest N", loc="left", color=INK)
    save(fig, path, case.replace("_", " ").title())


def agg(recs, key, stat):
    """(P, N, method) -> (center, min, max) of `key` over the records' jobs."""
    acc = defaultdict(list)
    for r in recs:
        acc[(r["P"], r["N"], r["method"])].append(r[key])
    f = np.mean if stat == "mean" else np.median
    return {k: (float(f(v)), min(v), max(v)) for k, v in acc.items()}


# ---------------------------------------------------------------- drawing --

def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def tint(hex_color, amount):
    """Mix a color toward the surface (amount 0 = color, 1 = surface)."""
    c = np.array(matplotlib.colors.to_rgb(hex_color))
    s = np.array(matplotlib.colors.to_rgb(SURFACE))
    return tuple(c + (s - c) * amount)


def save(fig, path, title, top=0.97):
    fig.suptitle(title, color=INK, fontsize=11, x=0.02, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("saved", path)


def fig_time_vs_n(tot, Ps, path, title, whiskers=False):
    fig, axes = plt.subplots(1, len(Ps), figsize=(3.6 * len(Ps), 3.4), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, P in zip(axes, Ps):
        style(ax)
        Ns = sorted({k[1] for k in tot if k[0] == P})
        for m in METHODS:
            pts = [(n, *tot[(P, n, m)]) for n in Ns if (P, n, m) in tot]
            x = [p[0] for p in pts]
            y = np.array([p[1] for p in pts]) / 1e3
            ax.plot(x, y, color=METHOD_COLOR[m], linewidth=1.6, marker=METHOD_MARKER[m], markersize=5.5,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label=METHOD_NAME[m], zorder=3)
            if whiskers:
                lo = np.array([p[2] for p in pts]) / 1e3
                hi = np.array([p[3] for p in pts]) / 1e3
                ax.vlines(x, lo, hi, color=METHOD_COLOR[m], linewidth=1.0, zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ns, [str(n) for n in Ns])
        ax.set_xlabel("cube size N", color=INK2, fontsize=9)
        ax.set_title(f"P = {P}", color=INK, fontsize=10, loc="left")
        n = Ns[-1]
        ax.annotate("M3", (n, tot[(P, n, "M3")][0] / 1e3), xytext=(6, -2), textcoords="offset points",
                    color=INK2, fontsize=8, va="center")
        ax.annotate("M1, M2", (n, max(tot[(P, n, m)][0] for m in ("M1", "M2")) / 1e3), xytext=(6, 4),
                    textcoords="offset points", color=INK2, fontsize=8, va="center")
        ax.set_xlim(Ns[0] / 1.3, Ns[-1] * 2.0)
    axes[0].set_ylabel("total time per redistribution (ms)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    save(fig, path, title)


def median_job_parts(recs):
    """(P, N, method) -> {pack, exchange, unpack, total} of the job with the median total,
    so a stacked bar is one real run and its length matches the reported total."""
    groups = defaultdict(list)
    for r in recs:
        groups[(r["P"], r["N"], r["method"])].append(r)
    out = {}
    for k, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["total"])
        out[k] = rs[(len(rs) - 1) // 2]
    return {key: {k: (v[key], v[key], v[key]) for k, v in out.items()}
            for key in ("pack", "exchange", "unpack", "total")}


def fig_breakdown(parts, Ps, N, path, title):
    """parts: {"pack": agg, "exchange": agg, "unpack": agg}; stacked bars per method."""
    fig, axes = plt.subplots(1, len(Ps), figsize=(3.6 * len(Ps), 2.6), facecolor=SURFACE, sharey=True)
    axes = np.atleast_1d(axes)
    used = set()
    for ax, P in zip(axes, Ps):
        style(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.grid(False, axis="y")
        xmax = 0
        for i, m in enumerate(reversed(METHODS)):
            left = 0.0
            total = sum(parts[k][(P, N, m)][0] for k, _, _ in PARTS) / 1e3
            for key, _, hatch in PARTS:
                v = parts[key][(P, N, m)][0] / 1e3
                if v < 0.01 * total:          # skip parts that are ~0 (e.g. M3's pack)
                    continue
                used.add(key)
                face = METHOD_COLOR[m] if hatch is None else tint(METHOD_COLOR[m], 0.55)
                ax.barh(i, v, left=left, height=0.6, color=face, edgecolor=SURFACE, linewidth=1.5,
                        hatch=hatch)
                left += v
            # Label: the measured total (slowest rank overall), which can be a little below the
            # sum of the parts, because each part is its own slowest rank.
            measured = parts["total"][(P, N, m)][0] / 1e3 if "total" in parts else total
            ax.text(left, i, f"  {measured:.1f} ms", va="center", color=INK, fontsize=8)
            xmax = max(xmax, left)
        ax.set_yticks(range(len(METHODS)), [METHOD_NAME[m] for m in reversed(METHODS)])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("time per redistribution (ms)", color=INK2, fontsize=9)
        ax.set_title(f"P = {P}, N = {N}", color=INK, fontsize=10, loc="left")
        ax.set_xlim(0, xmax * 1.35)
    legend = [matplotlib.patches.Patch(facecolor=INK2 if hatch is None else tint(INK2, 0.55),
                                       hatch=hatch, edgecolor=SURFACE, label=label)
              for key, label, hatch in PARTS if key in used]
    fig.legend(handles=legend, frameon=False, fontsize=8, labelcolor=INK, ncol=len(legend),
               loc="upper left", bbox_to_anchor=(0.015, 0.92))
    save(fig, path, title, top=0.84)


def fig_pinning(recs, tot, Ps, path):
    unpinned = sorted({r["job"] for r in recs if not r["pinned"]})
    shapes = ["o", "D", "v", "P"]
    fig, axes = plt.subplots(1, len(Ps), figsize=(3.6 * len(Ps) + 2.3, 3.2), facecolor=SURFACE,
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, P in zip(axes, Ps):
        style(ax)
        Ns = sorted({k[1] for k in tot if k[0] == P})
        lo = [min(tot[(P, n, m)][1] / tot[(P, n, m)][0] for m in METHODS) for n in Ns]
        hi = [max(tot[(P, n, m)][2] / tot[(P, n, m)][0] for m in METHODS) for n in Ns]
        ax.fill_between(Ns, lo, hi, color=GRID, linewidth=0)
        ax.axhline(1.0, color=INK2, linewidth=0.8)
        for j, job in enumerate(unpinned):
            rows = {(r["N"], r["method"]): r["total"] for r in recs if r["job"] == job and r["P"] == P}
            for k, m in enumerate(METHODS):
                xs = [n * 2 ** ((k - 1) * 0.07) for n in Ns if (n, m) in rows]
                ys = [rows[(n, m)] / tot[(P, n, m)][0] for n in Ns if (n, m) in rows]
                ax.scatter(xs, ys, s=30, marker=shapes[j % len(shapes)], color=METHOD_COLOR[m],
                           edgecolors=SURFACE, linewidths=0.8, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns, [str(n) for n in Ns])
        ax.set_xlabel("cube size N", color=INK2, fontsize=9)
        ax.set_title(f"P = {P}", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("total time ÷ pinned mean", color=INK2, fontsize=9)
    handles = [matplotlib.patches.Patch(color=GRID, label="pinned runs (spread)")]
    handles += [matplotlib.lines.Line2D([], [], linestyle="", marker=shapes[j % len(shapes)], color=INK2,
                                        markersize=6, label=f"unpinned, job {job}")
                for j, job in enumerate(unpinned)]
    handles += [matplotlib.lines.Line2D([], [], linestyle="", marker="o", color=METHOD_COLOR[m],
                                        markersize=6, label=METHOD_NAME[m]) for m in METHODS]
    fig.legend(handles=handles, frameon=False, fontsize=7.5, labelcolor=INK,
               loc="center left", bbox_to_anchor=(0.79, 0.5))
    worst = max(r["total"] / tot[(r["P"], r["N"], r["method"])][0] for r in recs if not r["pinned"])
    fig.suptitle(f"Without pinning, the same run took up to {worst:.1f}× as long",
                 color=INK, fontsize=11, x=0.02, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 0.78, 0.97))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("saved", path)


def table(parts, Ps, label):
    tot = parts["total"]
    print(f"{'P':>3} {'N':>5} {'method':<15} {'pack ms':>9} {'exchange ms':>12} {'unpack ms':>10}"
          f" {'total ms':>10}   {label} (total)")
    for P in Ps:
        for n in sorted({k[1] for k in tot if k[0] == P}):
            for m in METHODS:
                if (P, n, m) not in tot:
                    continue
                t = tot[(P, n, m)]
                print(f"{P:>3} {n:>5} {METHOD_NAME[m]:<15} {parts['pack'][(P, n, m)][0] / 1e3:>9.2f}"
                      f" {parts['exchange'][(P, n, m)][0] / 1e3:>12.2f}"
                      f" {parts['unpack'][(P, n, m)][0] / 1e3:>10.2f} {t[0] / 1e3:>10.2f}"
                      f"   {t[1] / 1e3:.2f} - {t[2] / 1e3:.2f}")


# ------------------------------------------------------------------ modes --

def mode_slab(args):
    recs = load_slab(args.results or os.path.join(HERE, "slab2pencil", "results"))
    pinned = [r for r in recs if r["pinned"]]
    if not pinned:
        sys.exit("no pinned slab2pencil results found (CSV first line with pinned=1)")
    jobs = sorted({(r["job"], r["pinned"]) for r in recs})
    print("jobs:", ", ".join(f"{j} ({'pinned' if p else 'unpinned'})" for j, p in jobs))
    parts = {k: agg(pinned, k, "mean") for k in ("pack", "exchange", "unpack", "total")}
    Ps = sorted({r["P"] for r in recs})
    table(parts, Ps, "pinned jobs min - max")
    out = lambda name: os.path.join(args.out, f"slab2pencil_{name}.png")
    fig_time_vs_n(parts["total"], Ps, out("time_vs_N"),
                  "Slab → pencil: M3 is fastest because it has no pack step")
    fig_breakdown(parts, Ps, 256, out("breakdown_N256"),
                  "Where the time goes: same exchange, M3 skips the pack")
    fig_pinning(recs, parts["total"], Ps, out("pinning"))


def mode_block(args):
    pinned = not args.unpinned
    recs = load_block(args.results, pinned)
    jobs = defaultdict(set)
    for r in recs:
        jobs[r["method"]].add(r["job"])
    print("jobs:", "; ".join(f"{METHOD_NAME[m]}: {', '.join(sorted(jobs[m]))}" for m in METHODS))
    parts = {k: agg(recs, k, "median") for k in ("pack", "exchange", "unpack", "total")}
    Ps = sorted({r["P"] for r in recs})
    table(parts, Ps, "fastest - slowest job")
    many = any(len(v) > 1 for v in jobs.values())
    out = lambda name: os.path.join(args.out, f"block_{name}{'' if pinned else '_unpinned'}.png")
    fig_time_vs_n(parts["total"], Ps, out("time_vs_N"),
                  "Block → pencil: M3 is fastest at every size" if all(
                      parts["total"][(P, n, "M3")][0] < min(parts["total"][(P, n, m)][0] for m in ("M1", "M2"))
                      for (P, n, mm) in parts["total"] if mm == "M3")
                  else "Block → pencil: M1, M2 and M3 by size", whiskers=many)
    fig_breakdown(median_job_parts(recs), Ps, 256, out("breakdown_N256"),
                  "Where the time goes: M3 skips both the pack and the unpack")


def mode_results(args):
    recs = load_results(args.results)
    if not recs:
        sys.exit(f"no valid result CSVs found in {args.results}")
    for case in sorted({r["case"] for r in recs}):
        case_recs = [r for r in recs if r["case"] == case]
        fig_results(case_recs, os.path.join(args.out, f"{case}.png"), case)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("slab2pencil", help="rows X01-X03")
    s.add_argument("--results", help="folder with X_P*_*.csv (default: prathamesh/slab2pencil/results)")
    b = sub.add_parser("block", help="B01, B03, B05 (block -> x-pencil)")
    b.add_argument("--results", default=os.path.join(REPO, "results"), help="folder with B01_pinned.csv ...")
    b.add_argument("--unpinned", action="store_true",
                   help="plot the older unpinned runs (B01.csv ...) instead of B0x_pinned.csv")
    r = sub.add_parser("results", help="plot every top-level CSV in a results folder")
    r.add_argument("--results", default=os.path.join(REPO, "results"),
                   help="folder containing the result CSVs")
    for p in (s, b):
        p.add_argument("--out", default=os.path.join(HERE, "plots"))
    r.add_argument("--out", default=os.path.join(HERE, "plots"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.mode == "slab2pencil":
        mode_slab(args)
    elif args.mode == "block":
        mode_block(args)
    else:
        mode_results(args)


if __name__ == "__main__":
    main()
