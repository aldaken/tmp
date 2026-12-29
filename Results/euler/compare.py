#!/usr/bin/env python3
"""Compile the Euler results and compare them with the student cluster's.

    python3 Results/euler/compare.py [--student DIR] [--out DIR]

--student: the Results/ folder with the student cluster's CSVs (default: the parent of this folder).
Prints every comparison as Markdown tables; --out also writes the report's figures there.

Rules (jobs/EULER.md): times are compared only within one Slurm job. Every number is a ratio computed
inside each job; shown are the median over the jobs and the [smallest, largest] job. Times in ms are
never compared across the clusters.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm, median

HERE = Path(__file__).resolve().parent
CASES = ["slab_zy", "slab_zx", "pencil_xy", "ypencil_zpencil", "block_xpencil", "block_zslab", "slab_xpencil"]
ROWS = "S01 S03 S05 S07 S09 S11 P01 P03 P05 P11 P13 P15 B01 B03 B05 B07 B09 B11 X01 X02 X03".split()
M = {"alltoallv": "M1", "p2p": "M2", "alltoallw": "M3"}
FLAG = 1.25   # pair2, pair4: copy_bw before and after a pair may differ by this factor (rule 3 in jobs/EULER.md)


def load(folder, grid=None):
    """{job: {(case, method, N, P, nodes): {part: ms}}}, only correct rows."""
    jobs = defaultdict(dict)
    for row in ROWS:
        f = Path(folder) / f"{row}.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(open(f)):
            assert r["correct"] == "yes", (f, r)
            if grid and (r["case"].startswith("pencil") or r["case"].startswith("ypencil")) and int(r["P"]) == 16 \
                    and (r["pr"], r["pc"]) != grid:
                continue
            k = (r["case"], M[r["method"]], int(r["N"]), int(r["P"]), int(r["nodes"]))
            assert k not in jobs[r["job"]], ("twice in one job", f, k)
            jobs[r["job"]][k] = {p: float(r[p + "_us"]) / 1e3 for p in ("pack", "exchange", "unpack", "total")}
    return jobs


def show(vals):
    return f"{median(vals):.2f} [{min(vals):.2f}, {max(vals):.2f}]" if vals else "–"


def method_ratio(jobs, m, N, P, nodes, case=None):
    """Per job: m / M1, geometric mean over the cases (or one case)."""
    out = []
    for t in jobs.values():
        x = [t[(c, m, N, P, nodes)]["total"] / t[(c, "M1", N, P, nodes)]["total"]
             for c in ([case] if case else CASES) if (c, m, N, P, nodes) in t and (c, "M1", N, P, nodes) in t]
        if len(x) == (1 if case else len(CASES)):
            out.append(gm(x))
    return out


def node_ratio(jobs, m, N, P, a, b, part="total", case=None, skip=()):
    """Per job: b nodes / a nodes, geometric mean over the cases (or one case)."""
    out = {}
    for j, t in jobs.items():
        x = []
        for c in ([case] if case else CASES):
            p, q = t.get((c, m, N, P, a)), t.get((c, m, N, P, b))
            if p and q and (j, c, m) not in skip:
                x.append(q[part] / p[part])
        if x and (skip or len(x) == (1 if case else len(CASES))):
            out[j] = gm(x)
    return out


def flagged(folder, jobs):
    """pair2, pair4: the (job, case, method) whose copy_bw runs directly before and after differ by more than FLAG."""
    probes = defaultdict(list)   # in file order = in time
    for r in csv.DictReader(open(Path(folder) / "copy_bw.csv")):
        probes[r["job"]].append(float(r["total_us"]))
    pairs = [(c, m) for c in CASES for m in ("M1", "M2", "M3")]
    out = set()
    for i, j in enumerate(sorted(jobs, key=int)):
        p = probes[j]
        assert len(p) == len(pairs) + 1, (j, len(p), "probes")
        if i % 2:   # every second job ran the list backwards (jobs/euler_submit.sh)
            p = p[::-1]
        out |= {(j, *q) for k, q in enumerate(pairs) if max(p[k:k + 2]) / min(p[k:k + 2]) > FLAG}
    return out


def verdict(vals, below="2 nodes faster", above="2 nodes slower"):
    if len(vals) < 6:
        return f"only {len(vals)} jobs, the rule needs 6"
    if all(v < 1 for v in vals):
        return below
    return above if all(v > 1 for v in vals) else "no clear difference on shared nodes"


def fft(folder):
    """{(job, case, method, nodes, repetition): ms} for 512^3, slab or 4 x 4 pencils, native input/output."""
    out = defaultdict(list)
    for r in csv.DictReader(open(Path(folder) / "T9.csv")):
        assert r["correct"] == "yes"
        if (r["Nx"], r["Ny"], r["Nz"]) != ("512",) * 3 or r["method"] not in ("ours-alltoallv", "ours-alltoallw"):
            continue
        if r["case"].startswith("fft_pencil") and (r["pr"], r["pc"]) != ("4", "4"):
            continue
        out[(r["job"], r["case"], M[r["method"][5:]], int(r["nodes"]))].append(float(r["total_us"]) / 1e3)
    assert all(len(v) == 1 for v in out.values()), "a configuration twice in one job"
    return {k: v[0] for k, v in out.items()}


def fft_ratio(d, num, den):
    """num, den = (case prefix, method, nodes): per job the geometric mean of forward and backward."""
    out = []
    for j in sorted({k[0] for k in d}):
        try:
            out.append(gm([d[(j, f"{num[0]}_{x}", num[1], num[2])] / d[(j, f"{den[0]}_{x}", den[1], den[2])]
                           for x in ("fwd", "bwd")]))
        except KeyError:
            pass
    return out


def figure(series, path):
    """Time relative to Alltoallv at N = 512, P = 16: one dot per job, a bar at the median."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Candara", "DejaVu Sans"], "font.weight": "bold", "font.size": 7.5,
                         "axes.labelweight": "bold", "pdf.fonttype": 42, "axes.linewidth": 0.7})   # as Saksham's figures
    ink, ink2, grid = "#333333", "#666666", "#dddddd"
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    for m, name, color, dx in (("M2", "Isend/Irecv", "#e07b28", -0.17), ("M3", "Alltoallw", "#2f7f88", 0.17)):
        for i, (_, jobs, n) in enumerate(series):
            v = sorted(method_ratio(jobs, m, 512, 16, n))
            step = min(0.045, 0.26 / max(1, len(v) - 1))
            xs = [i + dx + step * (k - (len(v) - 1) / 2) for k in range(len(v))]
            ax.plot(xs, v, "o", ms=3.6, mfc=color, mec="white", mew=0.4, zorder=3, label=name if i == 0 else None)
            ax.plot([i + dx - 0.15, i + dx + 0.15], [median(v)] * 2, color=ink, lw=1.2, zorder=4)
            y, va = (max(v) + 0.05, "bottom") if m == "M2" else (min(v) - 0.06, "top")   # clear of the line at 1
            ax.text(i + dx, y, f"{median(v):.2f}", ha="center", va=va, fontsize=7, color=ink)
    ax.axhline(1, color=ink2, lw=1, ls=(0, (6, 4)), zorder=1)
    ax.axvline(0.5, color=grid, lw=0.8, zorder=0)
    ax.text(3.47, 1.02, "Alltoallv = 1", ha="right", va="bottom", fontsize=7, color=ink2)
    ax.set_xticks(range(len(series)), [s[0] for s in series])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 2.1)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_ylabel("time relative to Alltoallv")
    ax.grid(axis="y", color=grid, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=ink)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=7, handletextpad=0.2,
              columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=Path, default=HERE.parent)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    st = load(a.student, grid=("4", "4"))
    e = {x: load(HERE / x) for x in ("bridge", "bridge/ob1", "redist2", "redist4", "pair2", "pair4")}
    one = {**e["bridge"], **e["redist2"], **e["pair2"]}   # the one-node runs at P = 16 with ucx

    print("# Method against M1, P = 16 (geometric mean over the 7 cases)\n")
    print("| N | method | student, 1 node | Euler, 1 node, student's MPI setup | Euler, 1 node, UCX | Euler, 2 nodes | Euler, 4 nodes |")
    print("|---|---|---|---|---|---|---|")
    two = {**e["redist2"], **e["redist4"], **e["pair2"], **e["pair4"]}
    four = {**e["redist4"], **e["pair4"]}
    for N in (64, 256, 512):
        for m in ("M2", "M3"):
            print(f"| {N} | {m} | " + " | ".join(show(method_ratio(j, m, N, 16, n)) for j, n in
                  ((st, 1), (e["bridge/ob1"], 1), (one, 1), (two, 2), (four, 4))) + " |")

    print("\n# M3 / M1 by case, N = 512, P = 16\n\n| case | student | Euler, 1 node, UCX | Euler, 2 nodes | Euler, 4 nodes |\n|---|---|---|---|---|")
    for c in CASES:
        print(f"| {c} | " + " | ".join(show(method_ratio(j, "M3", 512, 16, n, c)) for j, n in
              ((st, 1), (one, 1), (two, 2), (four, 4))) + " |")

    print("\n# Strong scaling on one node: speedup from P = 1 (geometric mean over the 7 cases)\n\n| N | method | P | student | Euler |\n|---|---|---|---|---|")
    for N in (256, 512):
        for m in ("M1", "M3"):
            for P in (4, 8, 16):
                cells = []
                for jobs in (st, e["bridge"]):
                    # student: P = 1 ran in other jobs than P > 1, so medians; Euler: within one job
                    if jobs is st:
                        med = lambda p, c: median(t[(c, m, N, p, 1)]["total"] for t in st.values() if (c, m, N, p, 1) in t)
                        cells.append(f"{gm([med(1, c) / med(P, c) for c in CASES]):.1f}")
                    else:
                        v = [gm([t[(c, m, N, 1, 1)]["total"] / t[(c, m, N, P, 1)]["total"] for c in CASES])
                             for t in jobs.values() if (CASES[0], m, N, 1, 1) in t]
                        cells.append(f"{median(v):.1f} [{min(v):.1f}, {max(v):.1f}]")
                print(f"| {N} | {m} | {P} | {cells[0]} | {cells[1]} |")

    print("\n# More nodes, same P: time ratio (geometric mean over the 7 cases)\n")
    print("| jobs | N | P | nodes | method | total | exchange | pack (M3 has none) |\n|---|---|---|---|---|---|---|---|")
    for x, P, lay in (("redist2", 16, [(1, 2)]), ("pair2", 16, [(1, 2)]), ("redist4", 8, [(1, 2), (2, 4), (1, 4)]), ("redist4", 16, [(2, 4)]), ("pair4", 16, [(2, 4)])):
        for N in (64, 256, 512):
            for u, v in lay:
                for m in ("M1", "M2", "M3"):
                    t = node_ratio(e[x], m, N, P, u, v)
                    if t:
                        side = "same side" if len({r > 1 for r in t.values()}) == 1 else "mixed"
                        pk = node_ratio(e[x], m, N, P, u, v, "pack") if m != "M3" else {}
                        print(f"| {x} | {N} | {P} | {u}→{v} | {m} | {show(list(t.values()))} {side}, {len(t)} jobs | "
                              f"{show(list(node_ratio(e[x], m, N, P, u, v, 'exchange').values()))} | {show(list(pk.values()))} |")

    for x, old, u, v in (("pair2", "redist2", 1, 2), ("pair4", "redist4", 2, 4)):
        if not e[x]:
            continue
        bad = flagged(HERE / x, e[x])
        print(f"\n# {x}: {u} against {v} nodes, N = 512, P = 16, by the rules of jobs/EULER.md\n\n{len(bad)} of "
              f"{21 * len(e[x])} pairs flagged (copy_bw before and after differ by more than {FLAG - 1:.0%}).\n")
        print(f"| method | total, {v} nodes / {u} node{'s' * (u > 1)} | every job | result | without flagged pairs | result | {old}, for comparison |\n|---|---|---|---|---|---|---|")
        words = (f"{v} nodes faster", f"{v} nodes slower")
        for m in ("M1", "M2", "M3"):
            y = list(node_ratio(e[x], m, 512, 16, u, v).values())
            w = list(node_ratio(e[x], m, 512, 16, u, v, skip=bad).values()) if bad else y
            print(f"| {m} | {show(y)} | {' '.join(f'{k:.2f}' for k in y)} | {verdict(y, *words)} | {show(w)} | {verdict(w, *words)} | "
                  f"{show(list(node_ratio(e[old], m, 512, 16, u, v).values()))} |")
        print("\n| case | M1 | M2 | M3 |\n|---|---|---|---|")
        for c in CASES:
            print(f"| {c} | " + " | ".join(show(list(node_ratio(e[x], m, 512, 16, u, v, case=c).values())) for m in ("M1", "M2", "M3")) + " |")

    fs = fft(a.student)
    first, new = ((fft(HERE / d / "fft2"), fft(HERE / d / "fft4")) for d in (".", "repeat"))
    S, Q = "fft_slab", "fft_pencil"
    print("\n# FFT 512³, P = 16, by the rules of jobs/EULER.md (geometric mean of forward and backward)\n")
    print("The result counts the 6 new jobs only; the first 3 jobs are shown for comparison.\n")
    print("| FFT | nodes | total, more / fewer nodes | every job | result | first 3 jobs |\n|---|---|---|---|---|---|")
    for i, (u, v) in enumerate(((1, 2), (2, 4))):
        for name, c in (("slab", S), ("pencil 4×4", Q)):
            for m in ("M1", "M3"):
                x, y = (fft_ratio(d[i], (c, m, v), (c, m, u)) for d in (new, first))
                print(f"| {name}, {m} | {u}→{v} | {show(x)} | {' '.join(f'{k:.2f}' for k in x)} | "
                      f"{verdict(x, f'{v} nodes faster', f'{v} nodes slower')} | {show(y)} |")
    for title, pairs, words in (
            ("pencil / slab", [("M1", (Q, "M1"), (S, "M1")), ("M3", (Q, "M3"), (S, "M3"))], ("pencil faster", "slab faster")),
            ("M3 / M1", [("slab", (S, "M3"), (S, "M1")), ("pencil 4×4", (Q, "M3"), (Q, "M1"))], ("M3 faster", "M1 faster"))):
        if title == "M3 / M1":
            print("\nM3 / M1 was not part of the rules written beforehand; same criterion, for context only.")
        print(f"\n| {title} | jobs | nodes | ratio | every job | result | first 3 jobs |\n|---|---|---|---|---|---|---|")
        for name, n, d in pairs:
            print(f"| {name} | student | 1 | {show(fft_ratio(fs, n + (1,), d + (1,)))} | | | |")
            for i, k in ((0, 1), (0, 2), (1, 2), (1, 4)):
                x, y = (fft_ratio(t[i], n + (k,), d + (k,)) for t in (new, first))
                print(f"| {name} | fft{2 * i + 2} | {k} | {show(x)} | {' '.join(f'{z:.2f}' for z in x)} | "
                      f"{verdict(x, *words)} | {show(y)} |")

    if a.out:
        figure([("student cluster\n1 node", st, 1), ("Euler\n1 node", one, 1), ("Euler\n2 nodes", two, 2),
                ("Euler\n4 nodes", four, 4)], a.out / "methods_nodes.pdf")


if __name__ == "__main__":
    main()
