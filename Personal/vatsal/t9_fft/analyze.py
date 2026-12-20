#!/usr/bin/env python3
"""Tables for T9 (our 3D FFT) and T10 (data that starts and ends on rank 0).

    python3 Personal/vatsal/t9_fft/analyze.py              both, from Results/
    python3 Personal/vatsal/t9_fft/analyze.py t9            only T9
    python3 Personal/vatsal/t9_fft/analyze.py t10 --results DIR

Prints markdown tables (for the README and the report) and writes <results>/T10_breakeven.csv, the
break-even N of T10 (read by T15). Figures are left to T13 (analysis/plot.py).

Input, all in common.h's format, rows with correct != yes dropped:
  T9.csv, T9_stages.csv         fft3d, --id T9
  T11.csv                       the libraries at the same shapes and P (best one per decomposition)
  T10.csv, T10_stages.csv       fft3d --io root / root-slab / native, --id T10
  T5.csv                        the FFT on one rank (fft/mkl_fft, method mkl-<T>t)

Statistics as in T13: a configuration measured in several jobs gives the median of the job medians,
with the error sqrt(mean(std_us^2) + variance of the job medians). Shapes are told apart by Nx, Ny, Nz
(the three T9 shapes all have N = 512 in the CSV).
"""
import argparse
import csv
import math
import os
import re
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
METHODS = ("alltoallv", "p2p", "alltoallw")
LABEL = {"alltoallv": "M1", "p2p": "M2", "alltoallw": "M3"}
STAGE_COLS = ("io_in", "io_in2", "fft1", "tr1", "fft2", "tr2", "fft3", "io_out", "io_out2")


# ------------------------------------------------------------------ loading

def num(text, default=math.nan):
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def read(path):
    """Rows of a CSV, only the correct ones; [] if the file does not exist."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("correct", "yes") == "yes"]


OURS = re.compile(r"^ours-(alltoallv|p2p|alltoallw)(?:-(block|root-slab|root))?(?:-io_(\w+))?$")


def parse_ours(method):
    """ours-<m>[-<io>][-io_<iom>] -> (m, io, io_method)"""
    m = OURS.match(method)
    if not m:
        return None
    io = m.group(2) or "native"
    return m.group(1), io, m.group(3) or (m.group(1) if io != "native" else "")


def shape(r):
    return int(num(r["Nx"])), int(num(r["Ny"])), int(num(r["Nz"]))


def combine(rows):
    """Several jobs of one configuration -> (median, error, jobs)."""
    medians = [num(r["total_us"]) for r in rows]
    stds = [num(r.get("std_us")) for r in rows]
    between = statistics.variance(medians) if len(medians) > 1 else 0.0
    stds = [s for s in stds if not math.isnan(s)]
    err = math.sqrt(sum(s * s for s in stds) / len(stds) + between) if stds else math.nan
    return statistics.median(medians), err, len(rows)


def group(rows, key):
    out = defaultdict(list)
    for r in rows:
        k = key(r)
        if k is not None:
            out[k].append(r)
    return out


def stage_medians(rows):
    """Stages CSV rows of one configuration (several jobs) -> median of each stage column."""
    out = {}
    for c in STAGE_COLS + ("total",):
        vals = [num(r.get(c + "_us"), math.nan) for r in rows]
        vals = [v for v in vals if not math.isnan(v)]
        out[c] = statistics.median(vals) if vals else 0.0
    return out


# --------------------------------------------------------------- formatting

def t(us, err=None):
    """Time with 3 significant digits in ms (or µs below 1 ms), optional ± error."""
    if us is None or math.isnan(us):
        return "–"
    if us >= 1000:
        s = f"{us / 1000:.3g} ms" if us < 1e6 else f"{us / 1e6:.3g} s"
    else:
        s = f"{us:.3g} µs"
    if err is not None and not math.isnan(err) and us > 0:
        s += f" ±{100 * err / us:.0f}%"
    return s


def shape_name(s):
    return f"{s[0]}³" if s[0] == s[1] == s[2] else f"{s[0]}×{s[1]}×{s[2]}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def grid_key(pr, pc, decomp):
    """Order: slab first, then pencil grids by pr."""
    return (0, 0) if decomp == "slab" else (1, pr)


# ----------------------------------------------------------------------- T9

def t9(results):
    rows = [r for r in read(os.path.join(results, "T9.csv")) if parse_ours(r["method"])]
    if not rows:
        print("## T9\n\nNo results in T9.csv yet.\n")
        return
    stages = read(os.path.join(results, "T9_stages.csv"))
    libs = [r for r in read(os.path.join(results, "T11.csv")) if not r["method"].startswith("ours")]

    def key(r):
        m, io, _ = parse_ours(r["method"])
        decomp, direction = r["case"].split("_")[1:3]
        return shape(r), int(r["P"]), decomp, direction, int(r["pr"]), int(r["pc"]), m, io

    conf = {k: combine(v) for k, v in group(rows, key).items()}
    jobs = sorted({r.get("job", "") for r in rows})
    print(f"## T9: our 3D FFT\n\nJobs: {', '.join(j or '?' for j in jobs)}. Times: median over the jobs "
          f"(± error as in T13).\n")

    for s, P in sorted({(k[0], k[1]) for k in conf}):
        print(f"### {shape_name(s)}, P = {P}\n")
        layouts = sorted({(k[2], k[4], k[5]) for k in conf if k[0] == s and k[1] == P},
                         key=lambda g: grid_key(g[1], g[2], g[0]))
        for direction in ("fwd", "bwd"):
            blocks = [m for m in METHODS if any(k[0] == s and k[1] == P and k[6] == m and k[7] == "block" for k in conf)]
            header = ["decomposition"] + [LABEL[m] for m in METHODS] + [f"block I/O ({LABEL[m]})" for m in blocks]
            body, best = [], None
            for decomp, pr, pc in layouts:
                name = "slab" if decomp == "slab" else f"pencil {pr}×{pc}"
                row = [name]
                for m in METHODS:
                    c = conf.get((s, P, decomp, direction, pr, pc, m, "native"))
                    row.append(t(c[0], c[1]) if c else "–")
                    if c and (best is None or c[0] < best[0]):
                        best = (c[0], f"{name}, {LABEL[m]}")
                for m in blocks:   # against native input/output with the same method
                    nat = conf.get((s, P, decomp, direction, pr, pc, m, "native"))
                    blk = conf.get((s, P, decomp, direction, pr, pc, m, "block"))
                    row.append(f"{t(blk[0])} (+{100 * (blk[0] / nat[0] - 1):.0f}%)" if blk and nat else "–")
                body.append(row)
            print(f"**{'Forward' if direction == 'fwd' else 'Backward'}.** Fastest: {t(best[0])} ({best[1]}).\n")
            print(table(header, body) + "\n")

            # the best library of T11 for each decomposition, same shape, P and direction
            lib_rows = []
            for decomp in ("slab", "pencil"):
                cand = [r for r in libs if shape(r) == s and int(r["P"]) == P and r["case"] == f"fft_{decomp}_{direction}"]
                ours = [conf[k][0] for k in conf if k[0] == s and k[1] == P and k[2] == decomp and k[3] == direction
                        and k[7] == "native"]
                if not cand or not ours:
                    continue
                libconf = {(r["method"], r["pr"], r["pc"]): None for r in cand}
                for k in libconf:
                    libconf[k] = combine([r for r in cand if (r["method"], r["pr"], r["pc"]) == k])
                (lm, lpr, lpc), lc = min(libconf.items(), key=lambda kv: kv[1][0])
                lib_rows.append([decomp, f"{lm} ({lpr}×{lpc})", t(lc[0]), t(min(ours)),
                                 f"{lc[0] / min(ours):.2f}×"])
            if lib_rows:
                print(table(["decomposition", "best library (T11)", "library", "ours (best)", "library / ours"],
                            lib_rows) + "\n")

        # where the time goes: M1, every layout, native and block
        sg = group(stages, lambda r: (shape(r), int(r["P"]), r["case"], r["method"], int(r["pr"]), int(r["pc"])))
        body = []
        for decomp, pr, pc in layouts:
            for io in ("native", "block"):
                method = "ours-alltoallv" + ("-block" if io == "block" else "")
                for direction in ("fwd", "bwd"):
                    v = sg.get((s, P, f"fft_{decomp}_{direction}", method, pr, pc))
                    if not v:
                        continue
                    st = stage_medians(v)
                    fft = st["fft1"] + st["fft2"] + st["fft3"]
                    tr = st["tr1"] + st["tr2"]
                    io_t = st["io_in"] + st["io_in2"] + st["io_out"] + st["io_out2"]
                    tot = fft + tr + io_t
                    body.append([("slab" if decomp == "slab" else f"pencil {pr}×{pc}") + (" block" if io == "block" else ""),
                                 direction, t(st["total"]), f"{t(fft)} ({100 * fft / tot:.0f}%)",
                                 f"{t(tr)} ({100 * tr / tot:.0f}%)", f"{t(io_t)} ({100 * io_t / tot:.0f}%)" if io_t else "–"])
        if body:
            print("**Where the time goes (M1)**; stage times are medians of the slowest rank, so the percentages are "
                  "of their sum, not of the total.\n")
            print(table(["layout", "dir", "total", "local FFTs", "transposes", "block I/O"], body) + "\n")

    # errors
    eg = group(stages, lambda r: (shape(r), r["case"].split("_")[1]))
    body = []
    for (s, decomp), v in sorted(eg.items()):
        wave = max(num(r["wave_err"], 0) for r in v)
        p1 = [num(r["p1_err_max"]) for r in v]
        l2 = [num(r["p1_err_l2"]) for r in v]
        have = [x for x in p1 if x >= 0]
        body.append([shape_name(s), decomp, len(v), f"{wave:.1e}",
                     f"{max(have):.1e}" if have else "no reference",
                     f"{max(x for x in l2 if x >= 0):.1e}" if have else "–"])
    if body:
        print("### Errors\n\nLargest over all runs and both directions. Plane wave: absolute error of the forward "
              "result and of the round trip (limit 1e-9·N). Against P = 1: relative to the P = 1 run of the same "
              "decomposition (max norm and L2 norm).\n")
        print(table(["shape", "decomposition", "rows", "plane wave", "vs P = 1 (max)", "vs P = 1 (L2)"], body) + "\n")


# ---------------------------------------------------------------------- T10

def t10(results, write):
    rows = [r for r in read(os.path.join(results, "T10.csv")) if parse_ours(r["method"])]
    if not rows:
        print("## T10\n\nNo results in T10.csv yet.\n")
        return
    stages = read(os.path.join(results, "T10_stages.csv"))
    t5 = [r for r in read(os.path.join(results, "T5.csv")) if r["case"].startswith("fft_serial_")]

    def key(r):
        m, io, iom = parse_ours(r["method"])
        s = shape(r)
        if not s[0] == s[1] == s[2]:
            return None
        decomp, direction = r["case"].split("_")[1:3]
        return s[0], int(r["P"]), decomp, direction, io, iom

    conf = {k: combine(v) for k, v in group(rows, key).items()}
    base = {}   # (N, direction, threads) -> time
    for k, v in group(t5, lambda r: (shape(r), r["case"].split("_")[2], r["method"])).items():
        s, direction, method = k
        m = re.match(r"mkl-(\d+)t$", method)
        if m and s[0] == s[1] == s[2]:
            base[(s[0], direction, int(m.group(1)))] = combine(v)[0]
    threads = sorted({k[2] for k in base})
    jobs = sorted({r.get("job", "") for r in rows})
    print(f"## T10: data on rank 0\n\nJobs: {', '.join(j or '?' for j in jobs)}. "
          f"Single-rank FFT (T5): {', '.join(f'{x} thread' + ('s' if x > 1 else '') for x in threads) or 'no results'}.\n")

    Ps = sorted({k[1] for k in conf})
    Ns = sorted({k[0] for k in conf})
    routes = sorted({(k[4], k[5]) for k in conf if k[4] != "native"})
    decomps = sorted({k[2] for k in conf})

    # time against N, per P (forward)
    for direction in ("fwd", "bwd"):
        for P in Ps:
            header = ["N"] + [f"{d} {io}" + (f" ({LABEL.get(iom, iom)})" if iom and len(routes) > len({r[0] for r in routes}) else "")
                              for d in decomps for io, iom in [("native", "")] + routes]
            header += [f"T5 {x}t" for x in threads]
            body = []
            for N in Ns:
                row = [N]
                for d in decomps:
                    for io, iom in [("native", None)] + routes:
                        c = next((v for k, v in conf.items() if k[:5] == (N, P, d, direction, io)
                                  and (iom is None or k[5] == iom)), None)
                        row.append(t(c[0], c[1]) if c else "–")
                row += [t(base.get((N, direction, x))) for x in threads]
                body.append(row)
            print(f"### P = {P}, {'forward' if direction == 'fwd' else 'backward'}\n")
            print(table(header, body) + "\n")

    # break-even
    out = []
    for P in Ps:
        for d in decomps:
            for io, iom in routes:
                for direction in ("fwd", "bwd"):
                    for x in threads:
                        pts = [(N, conf[(N, P, d, direction, io, iom)][0], base[(N, direction, x)]) for N in Ns
                               if (N, P, d, direction, io, iom) in conf and (N, direction, x) in base]
                        if not pts:
                            continue
                        # smallest N from which distributing is faster at every measured N above it
                        be = None
                        for i in range(len(pts)):
                            if all(e < b for _, e, b in pts[i:]):
                                be = pts[i][0]
                                break
                        if be is None:
                            text = f"> {pts[-1][0]}"
                        elif be == pts[0][0]:
                            text = f"≤ {be}"
                        else:
                            text = str(be)
                        out.append(dict(P=P, decomp=d, route=io, io_method=iom, direction=direction, threads=x,
                                        breakeven_N=text, largest_N=pts[-1][0],
                                        speedup_at_largest_N=round(pts[-1][2] / pts[-1][1], 3)))
    if out:
        print("### Break-even\n\nSmallest measured N from which the distributed FFT, with distributing and collecting, "
              "is faster than the FFT on one rank at every larger measured N (\"> N\": never up to N; \"≤ N\": "
              "already at the smallest N). Speedup: T5 time / ours at the largest measured N for that P.\n")
        by = defaultdict(dict)
        for o in out:
            by[(o["P"], o["decomp"], o["route"], o["io_method"], o["direction"])][o["threads"]] = o
        print(table(["P", "decomposition", "route", "dir"] + [f"vs T5 {x}t: N (speedup at largest N)" for x in threads],
                    [[P, d, io + f" ({LABEL.get(iom, iom)})", direction] +
                     [f"{v[x]['breakeven_N']} ({v[x]['speedup_at_largest_N']:.2f}× at {v[x]['largest_N']})" if x in v else "–"
                      for x in threads]
                     for (P, d, io, iom, direction), v in by.items()]) + "\n")
        if write:
            path = os.path.join(results, "T10_breakeven.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(out[0]))
                w.writeheader()
                w.writerows(out)
            print(f"Written: {os.path.relpath(path, REPO)}\n")
    else:
        print("### Break-even\n\nNo T5 results for these N yet: no break-even.\n")

    # where the time goes in the root routes
    sg = group(stages, lambda r: (int(r["Nx"]), int(r["P"]), r["case"], r["method"]))
    body = []
    for (N, P, case, method), v in sorted(sg.items()):
        p = parse_ours(method)
        if not p or p[1] == "native" or not case.endswith("_fwd"):
            continue
        st = stage_medians(v)
        dist = st["io_in"] + st["io_in2"]
        coll = st["io_out"] + st["io_out2"]
        fft = sum(st[c] for c in ("fft1", "tr1", "fft2", "tr2", "fft3"))
        tot = dist + fft + coll
        body.append([N, P, case.split("_")[1], f"{p[1]} ({LABEL.get(p[2], p[2])})", t(st["total"]), f"{100 * dist / tot:.0f}%",
                     f"{100 * fft / tot:.0f}%", f"{100 * coll / tot:.0f}%"])
    if body:
        print("### Where the time goes (forward)\n\nShares of the sum of the stage medians: distributing (rank 0 → "
              "first layout, including the transpose of root-slab), the FFT, and collecting.\n")
        print(table(["N", "P", "decomposition", "route", "total", "distribute", "FFT", "collect"], body) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", metavar="t9|t10", help="what to analyse (default: both)")
    ap.add_argument("--results", default=os.path.join(REPO, "Results"), help="folder with the CSVs")
    ap.add_argument("--no-write", action="store_true", help="do not write T10_breakeven.csv")
    args = ap.parse_args()
    tasks = args.tasks or ["t9", "t10"]
    if any(x not in ("t9", "t10") for x in tasks):
        ap.error("tasks: t9, t10")
    if "t9" in tasks:
        t9(args.results)
    if "t10" in tasks:
        t10(args.results, not args.no_write)


if __name__ == "__main__":
    sys.exit(main())
