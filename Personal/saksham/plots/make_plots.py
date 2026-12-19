#!/usr/bin/env python3
"""Figures for P15 (M3) and P17 (M4): y-pencils -> z-pencils on one cluster node.

  python Personal/saksham/plots/make_plots.py             M4 = 2DECOMP&FFT -> plots/2decomp/, M4 = COSTA -> plots/costa/
  python Personal/saksham/plots/make_plots.py --costa     only plots/costa/
  python Personal/saksham/plots/make_plots.py --archive   diagrams + archived experiments -> plots/archive/
  (needs matplotlib + numpy)

Each set folder: vary_N (M1-M4 vs N, P = 16), vary_P (M1-M4 vs P, N = 512), breakdown (phases, N = 512, P = 16),
as .png, .pdf and .csv (CSV in the format of emit_csv() in common.h).
Archive: methods_diagram, data_division, scaling_from_P1, setup_cost, memcpy_efficiency, copy_model, socket_cost,
socket_placement, message_size, reproducibility.

Inputs, Personal/saksham/cluster_results/ (every data folder: results.csv, raw.csv, setup.csv, copy.csv, job_<id>.out):
  2decomp/vary_N/              P = 16, N = 16..512, M1-M4, ranks 0-7 socket 0, 8-15 socket 1
  2decomp/vary_P/              N = 512, P = 2..16, M1-M4, ranks 0..P/2-1 socket 0, rest socket 1
  costa/vary_N/, costa/vary_P/ the same with M4 = COSTA
  archive/together_run1/, _run2/   two identical jobs, every exchange group on one socket, P = 1, 4, 16
  archive/socket_placement/        socket placement experiment (results.csv, raw.csv)

Every raw block is matched to its summary row by order and checked: the median recomputed
from the raw block must equal the summary median.
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = HERE                  # plots/archive/ with --archive, plots/costa/ with --costa
PSWEEP_DIR = None               # data for vary_P; set by --costa
CLU = os.path.join(os.path.dirname(HERE), "cluster_results")

SURFACE, TEXT, TEXT2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3df"
M = {  # method -> (legend label, colour); same label, colour and order in every figure
    "alltoallv": ("M1 · Alltoallv + pack", "#2a78d6"),
    "p2p":       ("M2 · Isend/Irecv + pack", "#eb6834"),
    "alltoallw": ("M3 · Alltoallw + datatypes", "#1baf7a"),
    "library":   ("M4 · 2DECOMP&FFT", "#eda100"),
    "costa":     ("M4 · COSTA", "#eda100"),   # used instead of "library" with --costa
}
ORDER = ["alltoallv", "p2p", "alltoallw", "library"]
PHASE = [("pack_us", "pack  (manual copy)", "#e87ba4"), ("exchange_us", "exchange  (MPI call only)", "#6250d6"),
         ("unpack_us", "unpack  (manual copy)", "#008300")]
# M3 and M4 run as one call whose internal packing cannot be timed from outside
SINGLE_CALL = ("one call, packs internally  (cannot be split by timing)",
               "#6250d6", "////")
PLACE = {"together": ("together · 0 of 3 partners on other socket", "#86b6ef"),
         "oneout": ("oneout · groups split 3 + 1", "#2a78d6"),
         "split": ("split · groups split 2 + 2", "#104281"),
         "unbound": ("unbound · not pinned (team default)", MUTED)}
MONO = "DejaVu Sans Mono"
ms = 1e-3

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 9,
    "lines.linewidth": 2, "lines.markersize": 6, "pdf.fonttype": 42,
})
FIGS = []


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    FIGS.append(name)


def style_legend(leg):
    """Bold, left-aligned legend title; used by every legend so they all look the same."""
    if leg.get_title().get_text():
        leg.get_title().set_fontweight("bold")
        leg.get_title().set_fontsize(9)
    leg._legend_box.align = "left"
    return leg


def top_legend(fig, handles, ncol, title, y=1.0):
    """Figure-level legend above the panels, titled, entries filled row by row."""
    leg = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, y), ncol=ncol, title=title,
                     handlelength=2.0, columnspacing=2.0, borderaxespad=0)
    return style_legend(leg)


def header(fig, title, handles=None, ncol=2, legend_title=None):
    """Figure header, top-down: title, then legend, then the plot. Call after fig.tight_layout().
    Positions are measured from the drawn axes, so the order and spacing are the same in every figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    gap = 6 / 72 / fig.get_figheight()                       # 6 pt in figure units
    y = max(ax.get_tightbbox(r).transformed(inv).y1 for ax in fig.axes) + gap
    if handles:
        leg = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, y), ncol=ncol, title=legend_title,
                         handlelength=2.0, columnspacing=2.0, borderaxespad=0)
        style_legend(leg)
        fig.canvas.draw()
    # no figure title: the caption goes in the report / README (title argument kept only to document each figure)


def ax_legend(ax, handles, title, loc="upper left", **kw):
    leg = ax.legend(handles=handles, title=title, loc=loc, handlelength=2.0, **kw)
    style_legend(leg)
    ax.add_artist(leg)
    return leg


def line_label(ax, x, y, text, **kw):
    """Label a reference line directly instead of adding it to a legend."""
    ax.text(x, y, text, fontsize=8, color=TEXT2, **kw)


def method_handles(methods=ORDER, marker="o"):
    return [Line2D([], [], color=M[m][1], marker=marker, mec=SURFACE, mew=1.2, label=M[m][0]) for m in methods]


def log_axis(ax, axis, ticks):
    lab = [f"{t:g}" for t in ticks]
    if axis in "x":
        ax.set_xscale("log"); ax.set_xticks(ticks, lab)
    else:
        ax.set_yscale("log"); ax.set_yticks(ticks, lab)
    ax.minorticks_off()


# ------------------------------------------------------------------ data
NUM = ["N", "P", "iters", "pack_us", "exchange_us", "unpack_us", "total_us", "total_ci_lo_us", "total_ci_hi_us",
       "exchange_ci_lo_us", "exchange_ci_hi_us", "max_bytes_per_rank", "max_msgs_per_rank"]


def load(path, num=NUM):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in num:
            if k in r:
                r[k] = float(r[k])
        for k in ("N", "P", "iters"):
            if k in r:
                r[k] = int(r[k])
    return rows


def attach_raw(rows, raw_path):
    with open(raw_path, newline="") as f:
        raw = [l for l in csv.reader(f) if l]
    pos = 0
    for r in rows:
        blk = raw[pos:pos + r["iters"]]; pos += r["iters"]
        assert all(b[0] == r["id"] and b[2] == r["method"] and int(b[3]) == r["N"] and int(b[4]) == r["P"] for b in blk)
        r["raw"] = np.array([[float(x) for x in b[6:10]] for b in blk])
        med = np.median(r["raw"][:, 3])
        assert abs(med - r["total_us"]) <= 0.002 + 1e-6 * med, (r["id"], r["N"], med, r["total_us"])
    assert pos == len(raw), raw_path
    return rows


def one(rows, **kw):
    m = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(m) == 1, (kw, len(m))
    return m[0]


def pick(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def load_job(d):
    res = attach_raw(load(os.path.join(d, "results.csv")), os.path.join(d, "raw.csv"))
    setup = load(os.path.join(d, "setup.csv"), ["setup_us"])
    copy = load(os.path.join(d, "copy.csv"), ["copy_us", "bytes_per_rank"])
    host = res[0]["host"]
    return res, setup, copy, host


# 2decomp/vary_N: main data at P = 16. archive/together_run1: P = 1 and 4 (all ranks on socket 0) and the
# "together" placement; together_run2: the identical repeat (reproducibility).
TOG = [os.path.join(CLU, "archive", d) for d in ("together_run1", "together_run2")]
RES_T, SETUP_T, COPY_T, HOST = load_job(TOG[0])
_r, _s, _c, HOST = load_job(os.path.join(CLU, "2decomp", "vary_N"))
RES = _r + [r for r in RES_T if r["P"] != 16]
SETUP = _s
COPY = _c + [c for c in COPY_T if c["P"] != 16]
MAIN_JOB = "2decomp/vary_N (job " + _r[0]["job"] + ")"
NS = sorted({r["N"] for r in pick(RES, P=16)})


def copy_us(P, N):
    return one(COPY, P=P, N=N)["copy_us"]


# ------------------------------------------------------------------ E1 method comparison
MID = {"alltoallv": "M1", "p2p": "M2", "alltoallw": "M3", "library": "M4", "costa": "M4"}
SINGLE = ("alltoallw", "library", "costa")   # methods timed as one call


EMIT_HEADER = ("id,case,method,N,P,from_grid,to_grid,placement,nodes,iters,"
               "pack_us,exchange_us,unpack_us,total_us,total_ci_lo_us,total_ci_hi_us,"
               "exchange_ci_lo_us,exchange_ci_hi_us,max_bytes_per_rank,max_msgs_per_rank,"
               "correct,backend,host,job")


def emit_csv(name, rows):
    """The result rows plotted in figure <name>, written exactly like emit_csv() in common.h
    (same header, column order and number format: times in us with 3 decimals)."""
    with open(os.path.join(OUT_DIR, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        f.write(EMIT_HEADER + "\n")
        for r in rows:
            f.write(f"{r['id'] or '?'},{r['case']},{r['method']},{r['N']},{r['P']},{r['from_grid']},{r['to_grid']},"
                    f"{r['placement']},{r['nodes']},{r['iters']},"
                    f"{r['pack_us']:.3f},{r['exchange_us']:.3f},{r['unpack_us']:.3f},{r['total_us']:.3f},"
                    f"{r['total_ci_lo_us']:.3f},{r['total_ci_hi_us']:.3f},"
                    f"{r['exchange_ci_lo_us']:.3f},{r['exchange_ci_hi_us']:.3f},"
                    f"{int(r['max_bytes_per_rank'])},{int(r['max_msgs_per_rank'])},"
                    f"{r['correct']},{r['backend'] or 'cpu'},{r['host']},{r['job']}\n")


def by_method(r):
    return ORDER.index(r["method"])


def e1():
    fig, a = plt.subplots(figsize=(7.5, 4.2))
    for m in ORDER:
        rs = sorted(pick(RES, method=m, P=16), key=lambda r: r["N"])
        N = [r["N"] for r in rs]; v = np.array([r["total_us"] * ms for r in rs])
        lo = np.array([r["total_ci_lo_us"] * ms for r in rs]); hi = np.array([r["total_ci_hi_us"] * ms for r in rs])
        a.errorbar(N, v, yerr=[v - lo, hi - v], color=M[m][1], marker="o", mec=SURFACE, mew=1.2, capsize=2)
    log_axis(a, "x", NS)
    log_axis(a, "y", [0.01, 0.1, 1, 10, 100]); a.set_xlabel("N"); a.set_ylabel("total time (ms)")
    fig.tight_layout()
    header(fig, "Total time, P = 16, ranks 0–7 on socket 0, 8–15 on socket 1", method_handles(), 2, "Method")
    save(fig, "vary_N")
    emit_csv("vary_N", sorted(pick(RES, P=16), key=lambda r: (r["N"], by_method(r))))


# ------------------------------------------------------------------ E2 scaling with P
def e2():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, N in zip(axes, [256, 512]):
        Ps = [1, 4, 16]
        ax.plot(Ps, Ps, color=MUTED, lw=1, ls=(0, (4, 3)))
        for m in ORDER:
            t1 = one(RES, method=m, P=1, N=N)["total_us"]
            s = [t1 / one(RES, method=m, P=p, N=N)["total_us"] for p in Ps]
            ax.plot(Ps, s, color=M[m][1], marker="o", mec=SURFACE, mew=1.2)
        log_axis(ax, "x", Ps); log_axis(ax, "y", [0.5, 1, 2, 4, 8, 16])
        ax.set_xlabel("ranks P"); ax.set_title(f"N = {N}")
        line_label(ax, 9, 10.5, "ideal = P", rotation=33, ha="center")
    axes[0].set_ylabel("T(1) ÷ T(P)")
    fig.tight_layout()
    header(fig, "Speedup over P = 1  (P = 16: ranks 0–7 on socket 0, 8–15 on socket 1)", method_handles(), 4, "Method")
    save(fig, "scaling_from_P1")


# ------------------------------------------------------------------ E3 time breakdown
def e3(N=512):
    fig, ax = plt.subplots(figsize=(8, 3.0))
    for i, m in enumerate(ORDER):
        r = one(RES, method=m, P=16, N=N)
        left = 0
        if m in SINGLE:
            v = r["total_us"] * ms
            ax.barh(i, v, color=SINGLE_CALL[1], hatch=SINGLE_CALL[2], height=0.58, edgecolor=SURFACE, linewidth=1.5)
            left = v
        else:
            for key, _, col in PHASE:
                v = r[key] * ms
                if v > 0:
                    ax.barh(i, v, left=left, color=col, height=0.58, edgecolor=SURFACE, linewidth=1.5)
                    left += v
        ax.text(left + 2, i, f"{r['total_us'] * ms:.0f} ms", va="center", fontsize=9, color=TEXT2)
    ax.set_yticks(range(4), [M[m][0] for m in ORDER]); ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("median time (ms)")
    hs = [Patch(color=c, label=l) for _, l, c in PHASE]
    hs.append(Patch(facecolor=SINGLE_CALL[1], hatch=SINGLE_CALL[2], edgecolor=SURFACE, label=SINGLE_CALL[0]))
    fig.tight_layout()
    header(fig, f"Where the time goes, N = {N}, P = 16, ranks 0–7 on socket 0, 8–15 on socket 1", hs, 2, "Phase")
    save(fig, "breakdown")
    emit_csv("breakdown", [one(RES, method=m, P=16, N=N) for m in ORDER])


# ------------------------------------------------------------------ E4 one-off setup
def e4():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for m in ["alltoallw", "library"]:
        rs = sorted(pick(SETUP, method=m, P=16), key=lambda r: r["N"])
        N = [r["N"] for r in rs]; s = np.array([r["setup_us"] * ms for r in rs])
        call = np.array([one(RES, method=m, P=16, N=n)["total_us"] * ms for n in N])
        a.plot(N, s, color=M[m][1], marker="o", mec=SURFACE, mew=1.2)
        b.plot(N, s / call, color=M[m][1], marker="o", mec=SURFACE, mew=1.2)
    log_axis(a, "y", [0.03, 0.1, 0.3, 1, 3, 10]); log_axis(b, "y", [0.001, 0.01, 0.1, 1, 10, 100, 1000])
    for ax in (a, b):
        log_axis(ax, "x", NS); ax.set_xlabel("N")
    a.set_ylabel("setup time (ms)"); a.set_title("Setup time")
    b.axhline(1, color=MUTED, lw=1)
    line_label(b, NS[-1], 1.25, "setup = one call", ha="right")
    b.set_ylabel("setup ÷ one redistribution"); b.set_title("Setup relative to one redistribution")
    fig.tight_layout()
    header(fig, "One-off setup, P = 16", [Line2D([], [], color=M["alltoallw"][1], marker="o", mec=SURFACE, label="M3 · MPI_Type_create_subarray"),
                                         Line2D([], [], color=M["library"][1], marker="o", mec=SURFACE, label="M4 · decomp_2d_init")],
           2, "Setup routine")
    save(fig, "setup_cost")


# ------------------------------------------------------------------ E5 efficiency
def e5():
    fig, ax = plt.subplots(figsize=(8, 3.6))
    Ns = [n for n in NS if n >= 64]
    w = 0.2
    for k, m in enumerate(ORDER):
        eff = [copy_us(16, n) / one(RES, method=m, P=16, N=n)["total_us"] * 100 for n in Ns]
        x = np.arange(len(Ns)) + (k - 1.5) * w
        ax.bar(x, eff, w * 0.9, color=M[m][1])
    ax.set_xticks(range(len(Ns)), [f"N = {n}" for n in Ns])
    ax.axhline(100, color=MUTED, lw=1)
    line_label(ax, len(Ns) - 0.5, 102, "100% = one plain memcpy", ha="right", va="bottom")
    ax.set_ylim(0, 112)
    ax.set_ylabel("memcpy time ÷ total time (%)")
    fig.tight_layout()
    header(fig, "Fraction of memcpy speed, P = 16", [Patch(color=M[m][1], label=M[m][0]) for m in ORDER], 2, "Method")
    save(fig, "memcpy_efficiency")


# ------------------------------------------------------------------ E6 copy-count model
# Passes over each rank's data L (P = 16, 4 partners: 3/4 leaves the rank, 1/4 stays):
#   manual pack 1 + MPI (off-rank part copied twice via shared memory, own part once) 1.75 + unpack 1
PASSES = {"alltoallv": 3.75, "p2p": 3.75, "alltoallw": 1.75, "library": 3.75}


def e6():
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    allv = []
    for m in ORDER:
        xs, ys = [], []
        for n in [n for n in NS if n >= 64]:
            xs.append(PASSES[m] * copy_us(16, n) * ms)
            ys.append(one(RES, method=m, P=16, N=n)["total_us"] * ms)
        allv += xs + ys
        if m == "alltoallv":   # M1 and M2 coincide: M1 as a ring around M2
            ax.scatter(xs, ys, s=110, facecolors="none", edgecolors=M[m][1], linewidths=1.8, zorder=3)
        else:
            ax.scatter(xs, ys, s=42, color=M[m][1], edgecolors=SURFACE, linewidths=1.2, zorder=4)
    lim = [min(allv) * 0.6, max(allv) * 1.6]
    ax.plot(lim, lim, color=MUTED, lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    t = [v for v in [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000] if lim[0] <= v <= lim[1]]
    log_axis(ax, "x", t); log_axis(ax, "y", t)
    ax.set_xlabel("predicted: passes × memcpy time (ms)"); ax.set_ylabel("measured total (ms)")
    hs = [Line2D([], [], ls="", marker="o", ms=10 if m == "alltoallv" else 6, mfc="none" if m == "alltoallv" else M[m][1],
                 color=M[m][1], mec=M[m][1] if m == "alltoallv" else SURFACE, mew=1.8 if m == "alltoallv" else 1,
                 label=f"{M[m][0]:<36}{PASSES[m]:>9g}") for m in ORDER]
    leg = ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=1, borderaxespad=0,
                    title=f"{'Method':<36}{'assumed copies':>14}", prop={"family": MONO, "size": 8})
    style_legend(leg); leg.get_title().set_family(MONO)
    line_label(ax, 2.2, 2.9, "measured = predicted", rotation=45, ha="center", va="bottom")
    fig.tight_layout()
    header(fig, "Copy-count model, P = 16, N = 64–512")
    save(fig, "copy_model")


# ------------------------------------------------------------------ E7 sockets
def socket_rows():
    d = os.path.join(CLU, "archive", "socket_placement")
    rows = attach_raw(load(os.path.join(d, "results.csv")), os.path.join(d, "raw.csv"))
    for r in rows:
        _, r["pl"], r["rep"] = r["placement"].split("-")
    return rows


def sock_mean(rows, i, P, N, pl):
    return np.mean([r["exchange_us"] for r in pick(rows, id=i, P=P, N=N, pl=pl)])


def e7(rows):
    # (a) extra time vs bytes crossing the socket link
    fig, ax = plt.subplots(figsize=(6, 4.4))
    pts = []
    for i, m in [("P15", "alltoallw"), ("P17", "library")]:
        for N in [128, 256, 512]:
            S = N ** 3 * 16 / 16 / 4
            base = sock_mean(rows, i, 16, N, "together")
            for pl, pairs, mk in [("oneout", 3, "o"), ("split", 4, "s")]:
                V = 4 * pairs * 2 * S; d = sock_mean(rows, i, 16, N, pl) - base
                big = m == "alltoallw"   # P15 drawn larger so the near-identical P17 point stays visible on top
                ax.scatter(V / 1e6, d * ms, marker=mk, s=95 if big else 34, color=M[m][1], edgecolors=SURFACE,
                           linewidths=1.2, zorder=3 if big else 4)
                pts.append((V, d))
            V2 = 2 * N ** 3 * 16 / 4
            d2 = sock_mean(rows, i, 2, N, "pair_cross") - sock_mean(rows, i, 2, N, "pair_same")
            ax.scatter(V2 / 1e6, d2 * ms, marker="D", s=40, facecolors="none", edgecolors=M[m][1], linewidths=1.6, zorder=3)
    V = np.array([p[0] for p in pts]); d = np.array([p[1] for p in pts])
    B = np.median(V / d) / 1e3   # bytes/us -> GB/s
    xx = np.array([8, 2000])
    ax.plot(xx, xx * 1e6 / (B * 1e3) * ms, color=TEXT2, lw=1.2, zorder=2)
    log_axis(ax, "x", [10, 30, 100, 300, 1000]); log_axis(ax, "y", [0.3, 1, 3, 10, 30, 100])
    ax.set_xlabel("data crossing sockets per redistribution (MB)")
    ax.set_ylabel("extra time vs no crossing (ms)")
    line_label(ax, 300, 300 * 1e6 / (B * 1e3) * ms * 1.35, f"fit: {B:.0f} GB/s", rotation=36, ha="center")
    ax_legend(ax, [Patch(color=M["alltoallw"][1], label=M["alltoallw"][0]), Patch(color=M["library"][1], label=M["library"][0])],
              "Colour: method", loc="upper left", fontsize=8)
    ax_legend(ax, [Line2D([], [], ls="", marker="o", color=TEXT2, label="16 ranks, groups split 3 + 1"),
                   Line2D([], [], ls="", marker="s", color=TEXT2, label="16 ranks, groups split 2 + 2"),
                   Line2D([], [], ls="", marker="D", mfc="none", color=TEXT2, label="2 ranks, one per socket")],
              "Marker: placement", loc="lower right", fontsize=8)
    fig.tight_layout()
    header(fig, "Cost of crossing sockets")
    save(fig, "socket_cost")

    # (b) placement at N = 512
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    pls = ["together", "oneout", "split", "unbound"]
    w = 0.2
    for g, (i, m) in enumerate([("P15", "alltoallw"), ("P17", "library")]):
        for k, pl in enumerate(pls):
            v = sock_mean(rows, i, 16, 512, pl) * ms
            x = g + (k - 1.5) * w
            ax.bar(x, v, w * 0.9, color=PLACE[pl][1])
            ax.text(x, v + 2, f"{v:.0f}", ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks([0, 1], [M["alltoallw"][0], M["library"][0]])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("exchange time (ms)")
    fig.tight_layout()
    header(fig, "Socket placement, N = 512, P = 16", [Patch(color=PLACE[p][1], label=PLACE[p][0]) for p in pls], 2, "Rank placement")
    save(fig, "socket_placement")
    return B


# ------------------------------------------------------------------ E8 message size (alpha-beta)
def e8():
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    hs = []
    for m in ["alltoallv", "p2p"]:
        rs = sorted(pick(RES, method=m, P=16), key=lambda r: r["N"])
        S = np.array([r["max_bytes_per_rank"] / r["max_msgs_per_rank"] for r in rs])   # bytes per message
        t = np.array([r["exchange_us"] for r in rs])
        # t = msgs * (alpha + S / beta), fitted in relative error
        k = rs[0]["max_msgs_per_rank"]
        A = np.vstack([np.full_like(S, k), k * S]).T / t[:, None]
        alpha, inv_beta = np.linalg.lstsq(A, np.ones_like(t), rcond=None)[0]
        ax.scatter(S, t * ms, s=42, color=M[m][1], edgecolors=SURFACE, linewidths=1.2, zorder=3)
        xx = np.geomspace(S.min() * 0.7, S.max() * 1.4, 100)
        ax.plot(xx, k * (alpha + xx * inv_beta) * ms, color=M[m][1], lw=1.2)
        hs.append(Line2D([], [], color=M[m][1], marker="o", mec=SURFACE,
                         label=f"{M[m][0]:<25}{alpha:>6.1f}{1 / inv_beta / 1e3:>10.1f}"))
    ax.set_xscale("log"); ax.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7], ["1 KB", "10 KB", "100 KB", "1 MB", "10 MB"])
    log_axis(ax, "y", [0.01, 0.1, 1, 10, 100])
    ax.set_xlabel("bytes per message (3 messages per rank)"); ax.set_ylabel("exchange time (ms)")
    leg = ax.legend(handles=hs, loc="upper left", title=f"{'Method':<25}{'α (µs)':>6}{'β (GB/s)':>10}",
                    prop={"family": MONO, "size": 8})
    style_legend(leg); leg.get_title().set_family(MONO)
    ax.text(0.98, 0.04, "points: measured    lines: fit  3 × (α + bytes / β)", transform=ax.transAxes,
            ha="right", fontsize=8, color=TEXT2)
    fig.tight_layout()
    header(fig, "Exchange only, P = 16, N = 16–512")
    save(fig, "message_size")


# ------------------------------------------------------------------ E9 reproducibility
def e9(srows):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    groups = []
    pinned = [abs(a["exchange_us"] / b["exchange_us"] - 1) * 100
              for a in pick(srows, rep="r1") if a["pl"] != "unbound" and a["N"] >= 128
              for b in [one(srows, id=a["id"], P=a["P"], N=a["N"], pl=a["pl"], rep="r2")]]
    unb = [abs(a["exchange_us"] / b["exchange_us"] - 1) * 100
           for a in pick(srows, rep="r1", pl="unbound")
           for b in [one(srows, id=a["id"], P=a["P"], N=a["N"], pl="unbound", rep="r2")]]
    groups += [("pinned\nsame job, 2 passes", pinned, "#2a78d6"), ("unbound\nsame job, 2 passes", unb, MUTED)]
    if len(TOG) > 1:   # the two identical "together" jobs
        res_b = load_job(TOG[1])[0]
        nodes = [a["total_us"] / one(res_b, method=a["method"], P=a["P"], N=a["N"])["total_us"] for a in RES_T if a["N"] >= 64]
        groups.append(("pinned\ntwo separate jobs", [abs(x - 1) * 100 for x in nodes], "#104281"))
    rng = np.random.default_rng(0)
    for k, (lab, v, col) in enumerate(groups):
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=22, color=col, edgecolors="none", alpha=0.85)
        ax.hlines(np.median(v), k - 0.25, k + 0.25, color=TEXT, lw=1.5)
        ax.text(k + 0.28, np.median(v), f"median {np.median(v):.1f}%", va="center", fontsize=8, color=TEXT2)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("difference between repeats (%)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    header(fig, "Reproducibility, N ≥ 64")
    save(fig, "reproducibility")


# ------------------------------------------------------------------ E10 varying P at N = 512 (half/half partitioning)
GRID_OF = {2: "1 × 2", 4: "2 × 2", 8: "2 × 4", 16: "4 × 4"}


def e10():
    dirs = [PSWEEP_DIR or os.path.join(CLU, "2decomp", "vary_P")]
    if not dirs:
        return
    d = dirs[-1]
    rows = attach_raw(load(os.path.join(d, "results.csv")), os.path.join(d, "raw.csv"))
    Ps = sorted({r["P"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ends = {}
    for m in ORDER:
        rs = sorted(pick(rows, method=m), key=lambda r: r["P"])
        v = [r["total_us"] * ms for r in rs]
        ax.plot([r["P"] for r in rs], v, color=M[m][1], marker="o", ms=7, mec=SURFACE, mew=1.5, lw=2.2, zorder=3)
        ends[m] = (v[0], v[-1])
    # times at both ends, written next to the points; labels pushed apart where lines are close
    for side, x, ha, idx in (("left", Ps[0] / 1.07, "right", 0), ("right", Ps[-1] * 1.07, "left", 1)):
        labs = sorted(((np.log10(ends[m][idx]), m) for m in ORDER))
        for k in range(1, len(labs)):
            if labs[k][0] - labs[k - 1][0] < 0.05:
                labs[k] = (labs[k - 1][0] + 0.05, labs[k][1])
        for ly, m in labs:
            ax.text(x, 10 ** ly, f"{ends[m][idx]:.0f} ms", ha=ha, va="center", fontsize=8.5, color=M[m][1],
                    fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ps, [str(p) for p in Ps])
    ax.set_xlim(Ps[0] / 1.55, Ps[-1] * 1.6)
    ax.minorticks_off()
    log_axis(ax, "y", [100, 200, 500, 1000])
    ax.set_ylim(60, 1400)
    ax.set_xlabel("ranks P"); ax.set_ylabel("total time (ms)")
    fig.tight_layout()
    header(fig, "Total time vs P, N = 512, ranks 0 … P/2−1 on socket 0, P/2 … P−1 on socket 1", method_handles(), 2,
           "Method")
    save(fig, "vary_P")
    emit_csv("vary_P", sorted(rows, key=lambda r: (r["P"], by_method(r))))


# ------------------------------------------------------------------ diagram of the four methods
KEEP, OUT, IN = "#c9cdc6", "#2a78d6", "#eb6834"   # rows rank 0 keeps / sends to rank 1 / receives from rank 1

# Rank 0's rows in the example (2 ranks, N = 4, one x-slice). A = kept, B = sent to rank 1, C = received from rank 1.
ROWS_A = ["z0y0", "z0y1", "z1y0", "z1y1"]
ROWS_B = ["z0y2", "z0y3", "z1y2", "z1y3"]
ROWS_C = ["z2y0", "z2y1", "z3y0", "z3y1"]
CAT = {**{r: KEEP for r in ROWS_A}, **{r: OUT for r in ROWS_B}, **{r: IN for r in ROWS_C}}
# position of each row in each buffer
LAYOUT = {
    "in":   ["z0y0", "z0y1", "z0y2", "z0y3", "z1y0", "z1y1", "z1y2", "z1y3"],   # y-pencil, x fastest then y then z
    "sbuf": ROWS_A + ROWS_B,                                                   # one block per partner
    "shmo": [None] * 4 + ROWS_B,                                               # shared memory, rank 0 -> rank 1
    "shmi": [None] * 4 + ROWS_C,                                               # shared memory, rank 1 -> rank 0
    "rbuf": ROWS_A + ROWS_C,                                                   # one block per partner
    "out":  ROWS_A + ROWS_C,                                                   # z-pencil, x fastest then y then z
}
STAGE_NAME = {"in": "input\n(y-pencil)", "sbuf": "send buffer", "shmo": "shared memory\nrank 0 → rank 1",
              "shmi": "shared memory\nrank 1 → rank 0", "rbuf": "receive buffer", "out": "output\n(z-pencil)"}
STAGE_Y = {"in": 0.0, "sbuf": -1.55, "shmo": -3.1, "shmi": -3.95, "rbuf": -5.5, "out": -7.05}   # relative to panel

# copy-count lines: "<what>  <from → to>  <rows>" in fixed columns
def _cc(what, path, n=4):
    return f"   {what:<13}{path:<24}{n}"


PANELS = [
    ("M1 · Alltoallv + pack", ["in", "sbuf", "rbuf", "out"],
     {"A": ["in", "sbuf", "rbuf", "out"], "B": ["in", "sbuf", "shmo"], "C": ["shmi", "rbuf", "out"]},
     "setup:  scounts = rcounts = {4, 4}   rows for partner 0, 1\n"
     "        sdispls = rdispls = {0, 4}   where each block starts",
     [("sbuf", "Step 1  pack                 8 row copies\n"
               "   for each partner j: copy the rows of its\n"
               "   box from the input to sbuf + sdispls[j]"),
      ("shm",  "Step 2  MPI_Alltoallv(sbuf, scounts, sdispls,\n"
               "                      rbuf, rcounts, rdispls)\n"
               + _cc("own block", "sbuf → rbuf") + "\n"
               + _cc("to rank 1", "sbuf → shared memory") + "\n"
               + _cc("from rank 1", "shared memory → rbuf")),
      ("out",  "Step 3  unpack               8 row copies\n"
               "   copy rbuf + rdispls[j] to the output\n"
               "   (same order here: copy changes nothing)")],
     28),
    ("M2 · Isend/Irecv + pack", ["in", "sbuf", "rbuf", "out"],
     {"A": ["in", "sbuf", "rbuf", "out"], "B": ["in", "sbuf", "shmo"], "C": ["shmi", "rbuf", "out"]},
     "setup:  same counts and displacements as M1;\n"
     "        one message per partner instead of one collective",
     [("sbuf", "Step 1  pack                 8 row copies\n"
               "   same as M1"),
      ("shm",  "Step 2  MPI_Irecv(rbuf+0, 4, from 0)\n"
               "        MPI_Irecv(rbuf+4, 4, from 1)\n"
               "        MPI_Isend(sbuf+0, 4, to 0)\n"
               "        MPI_Isend(sbuf+4, 4, to 1)\n"
               "        MPI_Waitall\n"
               + _cc("own block", "sbuf → rbuf") + "\n"
               + _cc("to rank 1", "sbuf → shared memory") + "\n"
               + _cc("from rank 1", "shared memory → rbuf")),
      ("out",  "Step 3  unpack               8 row copies\n"
               "   same as M1")],
     28),
    ("M3 · Alltoallw + datatypes", ["in", "out"],
     {"A": ["in", "out"], "B": ["in", "shmo"], "C": ["shmi", "out"]},
     "setup (once): one MPI_Type_create_subarray per partner\n"
     "  stype[0] = input  rows z0–1, y0–1   stype[1] = input  rows z0–1, y2–3\n"
     "  rtype[0] = output rows z0–1, y0–1   rtype[1] = output rows z2–3, y0–1",
     [("shm",  "Step 1  MPI_Alltoallw(in,  {1,1}, {0,0}, stype,\n"
               "                      out, {1,1}, {0,0}, rtype)\n"
               "   counts: 1 datatype per partner, displs: 0\n"
               "   MPI follows the datatypes; no buffers\n"
               + _cc("own rows", "input → output") + "\n"
               + _cc("to rank 1", "input → shared memory") + "\n"
               + _cc("from rank 1", "shared memory → output"))],
     12),
    ("M4 · 2DECOMP&FFT  (transpose_y_to_z)", ["in", "sbuf", "out"],
     {"A": ["in", "sbuf", "out"], "B": ["in", "sbuf", "shmo"], "C": ["shmi", "out"]},
     "setup (once): decomp_2d_init → y2cnts = z2cnts = {4, 4}\n"
     "                              y2disp = z2disp = {0, 4}\n"
     "send buffer = the library's work array wk1",
     [("sbuf", "Step 1  mem_split_yz (pack)  8 row copies\n"
               "   each partner's y-range to wk1 + y2disp[m]"),
      ("shm",  "Step 2  MPI_Alltoallv(wk1, y2cnts, y2disp,\n"
               "                      dst, z2cnts, z2disp)\n"
               "   receives straight into the output (dst)\n"
               + _cc("own block", "wk1 → output") + "\n"
               + _cc("to rank 1", "wk1 → shared memory") + "\n"
               + _cc("from rank 1", "shared memory → output"))],
     20),
]


def methods_diagram():
    """Worked example (2 ranks, N = 4, one x-slice): every stage, call and copy of the four methods, for rank 0."""
    from matplotlib.patches import Rectangle
    PH = 9.95
    W, H = 20.0, 5.6 + 2 * PH
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    C = 0.42  # cell size

    def cell(x, y, col, label="", fs=7, dashed=False):
        ax.add_patch(Rectangle((x, y), C, C, facecolor=col, edgecolor=GRID if col == SURFACE else SURFACE,
                               lw=1, ls="--" if dashed else "-"))
        if label:
            ax.text(x + C / 2, y + C / 2, label, ha="center", va="center", fontsize=fs, family=MONO,
                    color="white" if col in (OUT, IN) else TEXT)

    def txt(x, y, s, **kw):
        kw.setdefault("fontsize", 8.5); kw.setdefault("color", TEXT2)
        ax.text(x, y, s, **kw)

    # ---------------- header: the example
    gy = H - 3.15
    for g, (title, x0) in enumerate([("before: y-pencils", 0.9), ("after: z-pencils", 5.0)]):
        txt(x0, gy + 4 * C + 0.35, title, fontsize=9.5, fontweight="bold")
        for z in range(4):
            for y in range(4):
                if g == 0:
                    col = (KEEP if y < 2 else OUT) if z < 2 else (IN if y < 2 else SURFACE)
                else:
                    col = (KEEP if z < 2 else IN) if y < 2 else (OUT if z < 2 else SURFACE)
                cell(x0 + y * C, gy + (3 - z) * C, col, f"z{z}y{y}", fs=6.3)
        txt(x0 + 2 * C, gy - 0.3, "y →", ha="center", fontsize=8)
        txt(x0 - 0.12, gy + 2 * C, "z ↓", ha="right", va="center", fontsize=8)
        if g == 0:
            txt(x0 + 4 * C + 0.1, gy + 3 * C, "rank 0", va="center"); txt(x0 + 4 * C + 0.1, gy + C, "rank 1", va="center")
        else:
            txt(x0 + C, gy + 4 * C + 0.08, "rank 0", ha="center", fontsize=8)
            txt(x0 + 3 * C, gy + 4 * C + 0.08, "rank 1", ha="center", fontsize=8)
    ax.annotate("", xy=(4.4, gy + 2 * C), xytext=(3.5, gy + 2 * C), arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.3))
    lx = 8.6
    for k, (col, lab) in enumerate([(KEEP, "row rank 0 keeps"), (OUT, "row rank 0 sends to rank 1"),
                                    (IN, "row rank 0 receives from rank 1"), (SURFACE, "row that stays on rank 1")]):
        cell(lx, gy + 1.45 - k * 0.5, col)
        txt(lx + 0.6, gy + 1.45 - k * 0.5 + C / 2, lab, va="center", fontsize=9.5, color=TEXT)
    ax.plot([lx, lx + 0.42], [gy - 0.55, gy - 0.55], color=TEXT2, lw=1.2)
    txt(lx + 0.6, gy - 0.55, "one line = one copy of one row in memory", va="center", fontsize=9.5, color=TEXT)
    txt(14.6, gy + 1.9,
        "One cell = one row of x values, contiguous in memory.\n"
        "Memory order: x fastest, then y, then z.\n\n"
        "The rows for rank 1 are scattered in the input\n(positions 2, 3, 6, 7): they must be packed or\n"
        "described by a datatype.\n"
        "The rows from rank 1 form one block in the output\n(positions 4–7): MPI can write them in place.\n\n"
        "Counts and displacements are given in rows;\nin the code they are elements (rows × row length).",
        va="top", fontsize=9, linespacing=1.35)
    ax.plot([0.3, W - 0.3], [gy - 1.05, gy - 1.05], color=GRID, lw=1.2)

    # ---------------- one panel per method
    origins = [(0.3, gy - 1.35), (10.0, gy - 1.35), (0.3, gy - 1.35 - PH), (10.0, gy - 1.35 - PH)]
    for (title, stages, paths, setup, steps, ncopies), (X0, Y0) in zip(PANELS, origins):
        txt(X0, Y0 - 0.35, title, fontsize=12, fontweight="bold", color=TEXT)
        txt(X0 + 9.3, Y0 - 0.35, f"row copies by rank 0: {ncopies}", ha="right", fontsize=10, fontweight="bold",
            color=TEXT)
        txt(X0, Y0 - 0.6, setup, va="top", fontsize=8, family=MONO, color=TEXT, linespacing=1.4)
        top = Y0 - 2.1          # y of the input row
        sx = X0 + 1.55          # strip x
        used = set(stages) | {"shmo", "shmi"}
        pos = {}
        for st, yrel in STAGE_Y.items():
            y = top + yrel
            if st in used:
                txt(sx - 0.15, y + C / 2, STAGE_NAME[st], ha="right", va="center", fontsize=7.8, linespacing=1.15)
                for k, r in enumerate(LAYOUT[st]):
                    if r is None:
                        cell(sx + k * C, y, SURFACE, dashed=True)
                    else:
                        cell(sx + k * C, y, CAT[r], r, fs=6.2)
                        pos[(st, r)] = (sx + k * C + C / 2, y)
            else:
                txt(sx - 0.15, y + C / 2, STAGE_NAME[st].replace("\n", " "), ha="right", va="center", fontsize=7.8,
                    color=MUTED)
                txt(sx + 8 * C + 0.1, y + C / 2, "not used", ha="left", va="center", fontsize=8, color=MUTED,
                    style="italic")
        # copy lines: bottom of a cell -> top of the same row in the next stage
        for cat, rows in (("A", ROWS_A), ("B", ROWS_B), ("C", ROWS_C)):
            path = paths[cat]
            for r in rows:
                for a, b in zip(path, path[1:]):
                    (x0, y0), (x1, y1) = pos[(a, r)], pos[(b, r)]
                    ax.plot([x0, x1], [y0, y1 + C], color=CAT[r] if CAT[r] != KEEP else "#8f958b", lw=1.1, zorder=0)
        ax.text(sx + 8 * C + 0.08, top + STAGE_Y["shmo"] + C / 2, "→ rank 1", va="center", fontsize=8, color=OUT)
        ax.text(sx + 8 * C + 0.08, top + STAGE_Y["shmi"] + C / 2, "← from rank 1", va="center", fontsize=8, color=IN)
        # step text, aligned with the transition it describes
        tx = X0 + 5.95
        where = {"sbuf": (top + STAGE_Y["in"] + top + STAGE_Y["sbuf"] + C) / 2,
                 "shm": (top + STAGE_Y["shmo"] + top + STAGE_Y["shmi"] + C) / 2,
                 "out": (top + STAGE_Y["rbuf"] + top + STAGE_Y["out"] + C) / 2}
        for key, s in steps:
            txt(tx, where[key], s, va="center", fontsize=7.2, family=MONO, color=TEXT, linespacing=1.4)
        if Y0 - PH > 0.5:
            ax.plot([X0, X0 + 9.3], [Y0 - PH + 0.2, Y0 - PH + 0.2], color=GRID, lw=0.8)
    save(fig, "methods_diagram")


# ------------------------------------------------------------------ how the tensor is divided (y -> z, 4 x 4)
def data_division():
    """N = 512, P = 16, grid 4 x 4, drawn in blocks of 128^3. One exchange group (ranks 0, 4, 8, 12) highlighted."""
    from matplotlib.colors import to_rgba
    G = 4                                                    # blocks per axis (512 / 128)
    SHADE = {0: "#86b6ef", 4: "#3987e5", 8: "#1c5cab", 12: "#0d366b"}   # ranks of group x 0-127
    ticks = range(G + 1)
    labels = [str(128 * t) for t in ticks]

    def axis3d(ax, title):
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=2)
        ax.set_xlabel("x", labelpad=-2); ax.set_ylabel("y", labelpad=-2); ax.set_zlabel("z", labelpad=-4)
        for setter in (ax.set_xticks, ax.set_yticks, ax.set_zticks):
            setter(list(ticks))
        ax.set_xticklabels(labels, fontsize=6.5); ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_zticklabels(labels, fontsize=6.5)
        ax.view_init(elev=22, azim=-58)
        ax.set_box_aspect((1, 1, 1))
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor(SURFACE); a.pane.set_edgecolor(GRID)
        ax.grid(False)

    def draw(ax, owner, highlight):
        """owner(x, y, z) -> rank owning block; highlight(rank) -> colour or None. Only highlighted blocks are drawn,
        inside an outline of the whole tensor, with flat colours so they match the legend."""
        filled = np.zeros((G, G, G), bool)
        fc = np.empty((G, G, G), object)
        for x in range(G):
            for y in range(G):
                for z in range(G):
                    col = highlight(owner(x, y, z))
                    if col:
                        filled[x, y, z] = True
                        fc[x, y, z] = to_rgba(col, 1.0)
        ax.voxels(filled, facecolors=fc, edgecolors=SURFACE, linewidth=0.8, shade=False)
        for s, t in [((0, 0, 0), (G, 0, 0)), ((0, 0, 0), (0, G, 0)), ((0, 0, 0), (0, 0, G)),
                     ((G, 0, 0), (G, G, 0)), ((G, 0, 0), (G, 0, G)), ((0, G, 0), (G, G, 0)),
                     ((0, G, 0), (0, G, G)), ((0, 0, G), (G, 0, G)), ((0, 0, G), (0, G, G)),
                     ((G, G, 0), (G, G, G)), ((G, 0, G), (G, G, G)), ((0, G, G), (G, G, G))]:
            ax.plot(*zip(s, t), color=MUTED, lw=0.9)

    ypen = lambda x, y, z: x + 4 * z          # y-pencil: ix = x block, ic = z block
    zpen = lambda x, y, z: x + 4 * y          # z-pencil: ix = x block, ic = y block
    group = lambda r: SHADE.get(r)

    fig = plt.figure(figsize=(13, 10.5))
    a = fig.add_subplot(2, 2, 1, projection="3d"); axis3d(a, "1 · Before: y-pencils (y whole)")
    draw(a, ypen, group)
    b = fig.add_subplot(2, 2, 2, projection="3d"); axis3d(b, "2 · After: z-pencils (z whole)")
    draw(b, zpen, group)
    # rank 0 only: input cut along y (piece for rank 4*y), output stacked along z (piece from rank 4*z)
    c = fig.add_subplot(2, 2, 3, projection="3d"); axis3d(c, "3 · Rank 0's input, cut along y")
    draw(c, lambda x, y, z: 4 * y if (x == 0 and z == 0) else -1, lambda r: SHADE.get(r))
    d = fig.add_subplot(2, 2, 4, projection="3d"); axis3d(d, "4 · Rank 0's output, stacked along z")
    draw(d, lambda x, y, z: 4 * z if (x == 0 and y == 0) else -1, lambda r: SHADE.get(r))

    hs = [Patch(color=SHADE[r], label=f"rank {r}") for r in (0, 4, 8, 12)]
    hs.append(Line2D([], [], color=MUTED, lw=0.9, label="whole tensor, 512³"))
    leg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.05, 0.995), ncol=5, title="Rank")
    style_legend(leg)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.04, wspace=0.0, hspace=0.08)
    save(fig, "data_division")


def _into(folder, exts=("png", "pdf", "csv")):
    """Make plots/<folder> (or plots/ for "") the output folder and clear its old figures and data."""
    global OUT_DIR
    OUT_DIR = os.path.join(HERE, folder) if folder else HERE
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in exts:
        for f in glob.glob(os.path.join(OUT_DIR, f"*.{ext}")):
            os.remove(f)
    FIGS.clear()


def costa_set():
    """M4 = COSTA (same boxes and placement as M1-M3): cluster_results/costa/ -> plots/costa/."""
    global RES, PSWEEP_DIR, MAIN_JOB, HOST
    d = os.path.join(CLU, "costa")
    if not os.path.isdir(os.path.join(d, "vary_N")):
        print("no COSTA data in cluster_results/costa/: skipping plots/costa/")
        return
    RES = attach_raw(load(os.path.join(d, "vary_N", "results.csv")), os.path.join(d, "vary_N", "raw.csv"))
    PSWEEP_DIR = os.path.join(d, "vary_P")
    ORDER[ORDER.index("library")] = "costa"
    MAIN_JOB, HOST = "costa/vary_N (job " + RES[0]["job"] + ")", RES[0]["host"]
    _into("costa")
    e1(); e10(); e3()
    print(f"plots/costa/   ({MAIN_JOB}, {HOST}): {', '.join(FIGS)} + csv")


def main():
    if "--archive" in sys.argv:
        _into("archive", exts=("png", "pdf"))
        methods_diagram(); data_division()
        srows = socket_rows()
        e2(); e4(); e5(); e6()
        B = e7(srows)
        e8(); e9(srows)
        print(f"plots/archive/: {', '.join(FIGS)}  (socket link fit: {B:.1f} GB/s)")
        return
    if "--costa" not in sys.argv:
        _into("2decomp")                                       # M4 = 2DECOMP&FFT
        e1(); e10(); e3()
        print(f"plots/2decomp/ ({MAIN_JOB}, {HOST}): {', '.join(FIGS)} + csv")
    costa_set()                                                # M4 = COSTA (last: it changes ORDER and RES)


if __name__ == "__main__":
    main()
