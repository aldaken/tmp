#!/usr/bin/env python3
"""Pack / exchange / unpack bars in Prathamesh's style, for Leo's rows (halves runs).

  python3 Personal/leo/plot_breakdown.py [--style PATH_TO_plot.py] [--results DIR] [--out DIR]

Uses the drawing code of Prathamesh's plot.py (fig_breakdown, median_job_parts), which is not on main yet:
get it with
  git show origin/prathamesh/person5:prathamesh/plot.py > /some/folder/prathamesh_plot.py
and pass it with --style (default: Personal/prathamesh/plot.py if that file exists).

Reads <results>/{B01,B03,S07,S09}.csv (placement 1node-halves). Each bar is the job with the median total time;
the number on the right is that job's measured total. Writes
  block_breakdown_N256_halves.png, block_breakdown_N1024_halves.png,
  slab_breakdown_N256_halves.png,  slab_breakdown_N1024_halves.png
M3 (datatypes) is not one of these rows, so only M1 and M2 are drawn.
"""
import argparse
import csv
import importlib.util
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = (("block", ("B01", "B03"), (8, 16), "Block→x-pencil"),
         ("slab", ("S07", "S09", "S11"), (2, 4, 8, 16), "Slab z→x"))


def load_style(path):
    if not os.path.exists(path):
        sys.exit(f"style module not found: {path}\nsee the docstring: git show origin/prathamesh/person5:prathamesh/plot.py > {path}")
    spec = importlib.util.spec_from_file_location("prathamesh_plot", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_halves(placement):
    """Leo's label 1node-halves, or Maximilian's 1node:k+k (k ranks on each socket)."""
    return placement == "1node-halves" or re.fullmatch(r"1node:(\d+)\+\1", placement) is not None


def load(pp, results, rows):
    recs = []
    for row in rows:
        with open(os.path.join(results, f"{row}.csv"), newline="") as f:
            for r in csv.DictReader(f):
                if r["id"] != row or r["correct"] != "yes" or not is_halves(r["placement"]):
                    continue
                recs.append(dict(job=r["job"], pinned=True, P=int(r["P"]), N=int(r["N"]),
                                 method=pp.LEO_METHOD[r["method"]], pack=float(r["pack_us"]),
                                 exchange=float(r["exchange_us"]), unpack=float(r["unpack_us"]),
                                 total=float(r["total_us"])))
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", default=os.path.join(REPO, "Personal", "prathamesh", "plot.py"))
    ap.add_argument("--results", default=os.path.join(REPO, "Results"))
    ap.add_argument("--out", default=os.path.join(REPO, "Results", "plots", "test2"))
    a = ap.parse_args()
    pp = load_style(a.style)
    os.makedirs(a.out, exist_ok=True)
    for name, rows, Ps, title in CASES:
        recs = load(pp, a.results, rows)
        parts = pp.median_job_parts(recs)
        pp.METHODS = [m for m in ("M1", "M2", "M3") if any(r["method"] == m for r in recs)]
        for n in (256, 512, 1024):
            have = {(P, m) for (P, N, m) in parts["total"] if N == n}
            missing = [(P, m) for P in Ps for m in pp.METHODS if (P, m) not in have]
            if missing:
                print(f"{name}, N={n}: skipped, no data for (P, method) = {missing}")
                continue
            pp.fig_breakdown(parts, Ps, n, os.path.join(a.out, f"{name}_breakdown_N{n}_halves.png"),
                             f"{title} (halves, median of 3 jobs): where the time goes")


if __name__ == "__main__":
    main()
