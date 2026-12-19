#!/usr/bin/env python3
"""T11 analysis: library FFTs (heFFTe, 2DECOMP&FFT, oneMKL Cluster FFT) and our own slab FFT.

  python3 Personal/saksham/t11_library_fft/analyze_t11.py [--csv Results/T11.csv] [--out DIR]
                                                         [--ours Results/T12_fft.csv]
                                                         [--direction fwd|bwd]

Reads the CSV written by fft/heffte_fft, fft/decomp_fft and fft/cdft_fft (branch
lamstutz/fft-drivers, run by jobs/fft_submit.sh). Every configuration may appear once per Slurm
job; a point is the median over the jobs, and the whiskers go from the fastest to the slowest job.
Runs with correct != yes are dropped.

Our own FFT is the small slab FFT of ../t12_replication/slab_fft.c, not the T9 pipeline: forward and slab
only. Only its split xy_z is used, which has the libraries' layouts (z-slabs in, y-slabs out).

Writes to --out (default: Results/plots/T11/):
  t11_summary.md          best configuration of each library, per shape, P, decomposition and direction;
                          heFFTe options relative to its defaults; 2DECOMP&FFT per process grid
  t11_best.png            best time of each library, slab and pencil, one panel per shape (largest P)
  t11_scaling.png         best time of each library against P (only if several P were measured)
  t11_heffte_options.png  heFFTe: change of each option against its defaults (pencil, largest P)
  t11_2decomp_grids.png   2DECOMP&FFT: time per process grid (largest P)
"""
import argparse
import csv
import os
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Same look as Personal/leo/plot.py: validated categorical slots on a light surface.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
YELLOW = "#eda100"
OURS = "Our slab FFT"
LIBS = ["heFFTe", "2DECOMP&FFT", "MKL Cluster FFT", OURS]    # fixed order = fixed colour
LIB_COLOUR = {"heFFTe": BLUE, "2DECOMP&FFT": ORANGE, "MKL Cluster FFT": AQUA, OURS: YELLOW}
HEFFTE_DEFAULT = ("alltoallv", "pencils", "reorder")
OPTION_NAME = {"alltoall": "algorithm alltoall", "p2p": "algorithm p2p", "p2p_plined": "algorithm p2p_plined",
               "alltoallv": "algorithm alltoallv", "slabs": "use_pencils off", "pencils": "use_pencils on",
               "noreorder": "use_reorder off", "reorder": "use_reorder on"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.major.size": 0, "ytick.major.size": 0,
})


# ---------------------------------------------------------------- data

def library_of(method):
    if method.startswith("heffte"):
        return "heFFTe"
    if method.startswith("2decomp"):
        return "2DECOMP&FFT"
    if method.startswith("mkl-cdft"):
        return "MKL Cluster FFT"
    if method.startswith("ours-xy_z-") and method.endswith("-partitioned"):
        return OURS
    return None


def load(path):
    """One record per CSV line (correct runs only)."""
    if not os.path.exists(path):
        sys.exit(f"no such file: {path} (run jobs/fft_submit.sh first, or pass --csv)")
    recs, dropped = [], 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("correct") != "yes":
                dropped += 1
                continue
            parts = r["case"].split("_")            # fft_<slab|pencil>_<fwd|bwd>
            lib = library_of(r["method"])
            if len(parts) != 3 or parts[0] != "fft" or lib is None:
                continue
            recs.append({
                "shape": f'{r["Nx"]}x{r["Ny"]}x{r["Nz"]}', "elements": int(r["Nx"]) * int(r["Ny"]) * int(r["Nz"]),
                "P": int(r["P"]), "decomp": parts[1], "dir": parts[2], "lib": lib,
                "method": r["method"], "grid": r["from_grid"], "out": r["to_grid"],
                "us": float(r["total_us"]), "job": r.get("job") or f"line{len(recs)}",
            })
    if dropped:
        print(f"WARNING: dropped {dropped} runs that failed the correctness check")
    if not recs:
        sys.exit(f"no library FFT rows in {path}")
    return recs


def configs(recs):
    """Median over jobs, and the fastest and slowest job, per configuration."""
    groups = defaultdict(list)
    for r in recs:
        key = (r["shape"], r["P"], r["dir"], r["decomp"], r["lib"], r["method"], r["grid"], r["out"])
        groups[key].append(r["us"])
    out = []
    for key, v in groups.items():
        shape, P, d, decomp, lib, method, grid, outg = key
        out.append({"shape": shape, "P": P, "dir": d, "decomp": decomp, "lib": lib, "method": method,
                    "grid": grid, "out": outg, "ms": statistics.median(v) / 1e3,
                    "lo": min(v) / 1e3, "hi": max(v) / 1e3, "jobs": len(v)})
    return out


def label(c):
    """Short description of a configuration."""
    if c["lib"] == "heFFTe":
        _, algo, pen, reo = c["method"].split("-")
        return f'{c["grid"]}, {algo}, {pen}, {reo}'
    if c["lib"] in ("MKL Cluster FFT", OURS):
        return f'{c["grid"]} -> {c["out"]}'
    return c["grid"]


PLAN_SHAPES = ["512x512x512", "2048x256x256", "1024x1024x128"]   # the order of WORKPLAN.md (T9)


def shape_order(cs):
    shapes = {c["shape"] for c in cs}
    return [s for s in PLAN_SHAPES if s in shapes] + sorted(shapes - set(PLAN_SHAPES))


def best(cs, **match):
    sel = [c for c in cs if all(c[k] == v for k, v in match.items())]
    return min(sel, key=lambda c: c["ms"]) if sel else None


# ---------------------------------------------------------------- tables

def summary(cs, direction):
    lines = ["# T11: library FFTs and our slab FFT", "",
             "Times in ms: median over jobs (fastest–slowest job in brackets). Correct runs only.", ""]
    for shape in shape_order(cs):
        for P in sorted({c["P"] for c in cs if c["shape"] == shape}):
            for d in ("fwd", "bwd"):
                rows = []
                for decomp in ("slab", "pencil"):
                    for lib in LIBS:
                        b = best(cs, shape=shape, P=P, dir=d, decomp=decomp, lib=lib)
                        if b:
                            rows.append((b["ms"], decomp, lib, b))
                if not rows:
                    continue
                fastest = min(r[0] for r in rows)
                lines += [f"## {shape}, P = {P}, {'forward' if d == 'fwd' else 'backward'}", "",
                          "| decomposition | library | best configuration | time (ms) | vs fastest |",
                          "|---|---|---|---|---|"]
                for ms, decomp, lib, b in sorted(rows, key=lambda r: r[0]):
                    lines.append(f'| {decomp} | {lib} | {label(b)} | {ms:.1f} ({b["lo"]:.1f}–{b["hi"]:.1f}) '
                                 f'| {ms / fastest:.2f}× |')
                lines.append("")

    lines += [f"## heFFTe options against its defaults (alltoallv, pencils, reorder), {direction}", "",
              "Positive = slower than the defaults.", "",
              "| shape | P | decomposition | grid | option | time (ms) | change |", "|---|---|---|---|---|---|---|"]
    for o in heffte_option_effects(cs, direction):
        lines.append(f'| {o["shape"]} | {o["P"]} | {o["decomp"]} | {o["grid"]} | {o["option"]} '
                     f'| {o["ms"]:.1f} | {o["change"]:+.0%} |')

    lines += ["", f"## 2DECOMP&FFT per process grid, {direction}", "",
              "| shape | P | grid | time (ms) |", "|---|---|---|---|"]
    for c in sorted((c for c in cs if c["lib"] == "2DECOMP&FFT" and c["dir"] == direction),
                    key=lambda c: (c["shape"], c["P"], c["ms"])):
        lines.append(f'| {c["shape"]} | {c["P"]} | {c["grid"]} | {c["ms"]:.1f} |')
    return "\n".join(lines) + "\n"


def heffte_option_effects(cs, direction):
    """Every heFFTe configuration against the defaults on the same shape, P and grid."""
    h = [c for c in cs if c["lib"] == "heFFTe" and c["dir"] == direction]
    base = {(c["shape"], c["P"], c["decomp"], c["grid"]): c for c in h
            if tuple(c["method"].split("-")[1:]) == HEFFTE_DEFAULT}
    out = []
    for c in h:
        opts = tuple(c["method"].split("-")[1:])
        b = base.get((c["shape"], c["P"], c["decomp"], c["grid"]))
        if not b or opts == HEFFTE_DEFAULT:
            continue
        changed = [OPTION_NAME.get(o, o) for o, d in zip(opts, HEFFTE_DEFAULT) if o != d]
        out.append({"shape": c["shape"], "P": c["P"], "decomp": c["decomp"], "grid": c["grid"],
                    "option": " + ".join(changed), "ms": c["ms"], "change": c["ms"] / b["ms"] - 1})
    return sorted(out, key=lambda o: (o["shape"], o["P"], o["decomp"], o["change"]))


# ---------------------------------------------------------------- figures

def whiskers(ax, x, c):
    ax.plot([x, x], [c["lo"], c["hi"]], color=TEXT2, linewidth=1, zorder=3)


def fig_best(cs, direction, out):
    shapes = shape_order(cs)
    Pmax = max(c["P"] for c in cs)
    fig, axes = plt.subplots(1, len(shapes), figsize=(3.6 * len(shapes), 3.6), squeeze=False)
    width = 0.21
    for ax, shape in zip(axes[0], shapes):
        ticks = []
        for i, decomp in enumerate(("slab", "pencil")):
            present = [(lib, b) for lib in LIBS
                       if (b := best(cs, shape=shape, P=Pmax, dir=direction, decomp=decomp, lib=lib))]
            for j, (lib, b) in enumerate(present):
                x = i + (j - (len(present) - 1) / 2) * width
                ax.bar(x, b["ms"], width - 0.03, color=LIB_COLOUR[lib], zorder=2)
                whiskers(ax, x, b)
                ax.annotate(f'{b["ms"]:.0f}', (x, b["hi"]), xytext=(0, 2), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXT2)
            if present:
                ticks.append((i, decomp))
        ax.set_xticks([t for t, _ in ticks], [d for _, d in ticks])
        ax.set_title(shape)
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("time per FFT (ms)")
    shown = [l for l in LIBS if any(c["lib"] == l and c["dir"] == direction for c in cs)]
    handles = [plt.Rectangle((0, 0), 1, 1, color=LIB_COLOUR[l]) for l in shown]
    fig.legend(handles, shown, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Best configuration of each library, {'forward' if direction == 'fwd' else 'backward'} "
                 f"3D FFT, P = {Pmax}", y=1.09, fontweight="bold")
    fig.text(0.5, -0.08, "Bars: median over jobs; whiskers: fastest and slowest job. "
             "MKL's Cluster FFT and our FFT have no pencil version.\n"
             "512x512x512: the libraries ran in another setup (6 buffer sets, other node) than our FFT.", ha="center", color=TEXT2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "t11_best.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_scaling(cs, direction, out):
    Ps = sorted({c["P"] for c in cs})
    if len(Ps) < 2:
        return False
    shapes = shape_order(cs)
    fig, axes = plt.subplots(1, len(shapes), figsize=(3.6 * len(shapes), 3.4), squeeze=False)
    for ax, shape in zip(axes[0], shapes):
        for lib in LIBS:
            pts = [(P, best(cs, shape=shape, P=P, dir=direction, lib=lib)) for P in Ps]
            pts = [(P, b) for P, b in pts if b]
            if not pts:
                continue
            ax.plot([p for p, _ in pts], [b["ms"] for _, b in pts], color=LIB_COLOUR[lib],
                    linewidth=2, marker="o", markersize=5, label=lib)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ps, [str(p) for p in Ps])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="y", which="minor", labelsize=7, colors=TEXT2)
        ax.set_xlabel("ranks P")
        ax.set_title(shape)
    axes[0][0].set_ylabel("time per FFT (ms)")
    handles = [plt.Line2D([], [], color=LIB_COLOUR[l], linewidth=2, marker="o", markersize=5) for l in LIBS]
    fig.legend(handles, LIBS, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Best configuration of each library against P, "
                 f"{'forward' if direction == 'fwd' else 'backward'} 3D FFT (log scales)",
                 y=1.09, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "t11_scaling.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def fig_heffte_options(cs, direction, out):
    effects = [o for o in heffte_option_effects(cs, direction) if o["decomp"] == "pencil"]
    if not effects:
        return False
    Pmax = max(o["P"] for o in effects)
    effects = [o for o in effects if o["P"] == Pmax]
    shapes = [s for s in shape_order(cs) if any(o["shape"] == s for o in effects)]
    # the squarest grid measured with options: the one with the most option rows
    fig, axes = plt.subplots(1, len(shapes), figsize=(4.0 * len(shapes), 3.2), squeeze=False, sharey=True)
    lim = max(10, 135 * max(abs(o["change"]) for o in effects))
    options = sorted({o["option"] for o in effects}, key=lambda s: (s.count("+"), s))
    for ax, shape in zip(axes[0], shapes):
        es = {o["option"]: o for o in effects if o["shape"] == shape}
        ys = range(len(options))
        vals = [100 * es[o]["change"] if o in es else 0 for o in options]
        ax.barh(list(ys), vals, height=0.6, color=BLUE, zorder=2)
        ax.axvline(0, color=TEXT2, linewidth=1)
        for y, v, o in zip(ys, vals, options):
            if o in es:
                ax.annotate(f"{v:+.0f}%", (v, y), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                            ha="left" if v >= 0 else "right", va="center", fontsize=8, color=TEXT2)
        ax.set_yticks(list(ys), options)
        ax.set_title(shape)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("change against defaults (%)")
        ax.set_xlim(-lim, lim)
    fig.suptitle(f"heFFTe, pencil decomposition, P = {Pmax}: each option changed from the defaults",
                 fontweight="bold")
    fig.text(0.5, -0.03, "Defaults: algorithm alltoallv, use_pencils on, use_reorder on. "
             "Right of 0 = slower than the defaults.", ha="center", color=TEXT2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "t11_heffte_options.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def fig_2decomp_grids(cs, direction, out):
    d = [c for c in cs if c["lib"] == "2DECOMP&FFT" and c["dir"] == direction]
    if not d:
        return False
    Pmax = max(c["P"] for c in d)
    d = [c for c in d if c["P"] == Pmax]
    shapes = shape_order(d)

    def grid_key(g):   # zslab-P first, then pencils by p_row
        if g.startswith("zslab"):
            return (0, 0)
        pr, pc = g.split("-")[1].split("x")
        return (1, int(pr))
    grids = sorted({c["grid"] for c in d}, key=grid_key)
    fig, axes = plt.subplots(1, len(shapes), figsize=(3.6 * len(shapes), 3.4), squeeze=False)
    for ax, shape in zip(axes[0], shapes):
        for i, g in enumerate(grids):
            c = next((c for c in d if c["shape"] == shape and c["grid"] == g), None)
            if c:
                ax.bar(i, c["ms"], 0.6, color=ORANGE, zorder=2)
                whiskers(ax, i, c)
        ax.set_xticks(range(len(grids)), [g.replace("xpencil-", "").replace("zslab-", "slab 1x") for g in grids],
                      rotation=0, fontsize=8)
        ax.set_title(shape)
        ax.set_xlabel("p_row x p_col")
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("time per FFT (ms)")
    fig.suptitle(f"2DECOMP&FFT: process grid, P = {Pmax} ({direction})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "t11_2decomp_grids.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(REPO, "Results", "T11.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "Results", "plots", "T11"))
    ap.add_argument("--direction", choices=("fwd", "bwd"), default="fwd")
    ap.add_argument("--ours", default=os.path.join(REPO, "Results", "T12_fft.csv"),
                    help="CSV of our own slab FFT; only the shapes in --csv are used")
    a = ap.parse_args()

    recs = load(a.csv)
    if os.path.exists(a.ours):
        shapes = {r["shape"] for r in recs}
        recs += [r for r in load(a.ours) if r["shape"] in shapes]
    cs = configs(recs)
    os.makedirs(a.out, exist_ok=True)
    text = summary(cs, a.direction)
    with open(os.path.join(a.out, "t11_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    fig_best(cs, a.direction, a.out)
    made = ["t11_summary.md", "t11_best.png"]
    if fig_scaling(cs, a.direction, a.out):
        made.append("t11_scaling.png")
    if fig_heffte_options(cs, a.direction, a.out):
        made.append("t11_heffte_options.png")
    if fig_2decomp_grids(cs, a.direction, a.out):
        made.append("t11_2decomp_grids.png")
    print(f"{len(cs)} configurations; wrote {', '.join(made)} to {a.out}")


if __name__ == "__main__":
    main()
