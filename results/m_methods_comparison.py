#!/usr/bin/env python3
"""Compare M1, M2, M3, and M4 breakdown at largest N across experiment cases.

Reads all top-level CSVs in `<results>` (default: same folder as this script),
groups rows by their `case` column, and writes `<out>/m_comparison/<case>.png`.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# match reference palette and styling conventions
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PART_COLOR = {
    "exchange": "#eb6834",  # orange (send)
    "pack": "#1baf7a",      # green
    "unpack": "#2a78d6",    # blue
}
METHODS = ["M1", "M2", "M3", "M4"]
PARTS = [
    ("exchange", "send", None),
    ("pack", "pack", "////"),
    ("unpack", "unpack", "\\\\\\\\"),
]

METHOD_MAP = {
    "alltoallv": "M1",
    "m1": "M1",
    "p2p": "M2",
    "isend_irecv": "M2",
    "m2": "M2",
    "alltoallw": "M3",
    "datatypes": "M3",
    "m3": "M3",
    "heffte_alltoallv": "M4",
    "alltoall": "M4",
    "m4": "M4",
    "library": "M4",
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


def save(fig, path, title, top=0.84):
    # write figure to disk and close matplotlib handle
    fig.suptitle(title, color=INK, fontsize=11, x=0.02, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("saved", path)


def normalize_case(raw_case, exp_id):
    # the csv's case column is the source of truth
    return (raw_case or exp_id).strip().lower().replace("-", "_").replace(" ", "_")


def load_records(results_dir):
    # load valid rows from every top-level csv in results_dir
    recs = []
    for path in sorted(Path(results_dir).glob("*.csv")):
        exp_id = path.stem
        with open(path, newline="") as f:
            lines = (ln for ln in f if ln.strip() and not ln.lstrip().startswith("#"))
            for r in csv.DictReader(lines):
                if r.get("correct", "yes").strip().lower() != "yes":
                    continue
                m_raw = (r.get("method") or "").strip().lower()
                method = METHOD_MAP.get(m_raw)
                if method is None:
                    continue
                row_id = (r.get("id") or exp_id).strip()
                case_name = normalize_case(r.get("case"), row_id)
                recs.append(dict(
                    id=row_id,
                    case=case_name,
                    method=method,
                    P=int(r["P"]),
                    N=int(r["N"]),
                    pack=float(r["pack_us"]),
                    exchange=float(r["exchange_us"]),
                    unpack=float(r["unpack_us"]),
                    total=float(r["total_us"]),
                ))
    return recs


def experiment_label(recs):
    """Format the experiment IDs represented by a case, e.g. ``B01-B03``."""
    ids = sorted({row["id"] for row in recs})
    if not ids:
        return ""
    if len(ids) == 1:
        return ids[0]
    prefixes = {exp_id.rstrip("0123456789") for exp_id in ids}
    if len(prefixes) == 1:
        return f"{ids[0]}-{ids[-1]}"
    return ", ".join(ids)


def plot_case(recs, case_name, out_path):
    # render stacked breakdown (send -> pack -> unpack) at largest n for one case
    largest_P = max((row["P"] for row in recs), default=None)
    recs = [row for row in recs if row["P"] == largest_P]
    present_methods = [m for m in METHODS if any(r["method"] == m for r in recs)]
    if not present_methods:
        return
    grouped = defaultdict(list)
    for row in recs:
        grouped[(row["P"], row["N"], row["method"])].append(row)

    bar_entries = []
    for P in reversed(sorted({key[0] for key in grouped})):
        target_N = 512  # max(key[1] for key in grouped if key[0] == P)
        for m in reversed(present_methods):
            rows = grouped.get((P, target_N, m))
            if not rows:
                continue
            med_parts = {
                k: float(np.median([r[k] for r in rows])) / 1e3
                for k in ("pack", "exchange", "unpack", "total")
            }
            bar_entries.append((f"P={P} N={target_N}\n{m}", m, med_parts))

    fig, ax_bar = plt.subplots(1, 1, figsize=(5.8, max(2.2, 0.65 * len(bar_entries) + 1.1)), facecolor=SURFACE)
    style(ax_bar)
    ax_bar.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax_bar.grid(False, axis="y")

    used_parts = set()
    xmax = 0.0
    for y_idx, (label, _m, med_parts) in enumerate(bar_entries):
        left = 0.0
        part_sum = sum(med_parts[k] for k, _, _ in PARTS)
        for key, _, hatch in PARTS:
            val = med_parts[key]
            if part_sum > 0 and val < 0.01 * part_sum:
                continue
            used_parts.add(key)
            ax_bar.barh(y_idx, val, left=left, height=0.62, color=PART_COLOR[key],
                        edgecolor=SURFACE, linewidth=1.2, hatch=hatch)
            left += val
        xmax = max(xmax, left)
        ax_bar.text(left, y_idx, f"  {med_parts['total']:.2f} ms", va="center",
                    color=INK, fontsize=8)

    if bar_entries:
        ax_bar.set_yticks(range(len(bar_entries)), [b[0] for b in bar_entries])
        ax_bar.tick_params(axis="y", length=0)
        ax_bar.set_xlim(0, xmax * 1.38 if xmax > 0 else 1.0)
    ax_bar.set_xlabel("time per redistribution (ms)", color=INK2, fontsize=9)
    ax_bar.set_title("Breakdown at largest N", color=INK, fontsize=10, loc="left")

    part_handles = [
        matplotlib.patches.Patch(
            facecolor=PART_COLOR[key], hatch=hatch, edgecolor=SURFACE, label=label
        )
        for key, label, hatch in PARTS if key in used_parts
    ]
    if part_handles:
        fig.legend(handles=part_handles, frameon=False, fontsize=8, labelcolor=INK,
                   ncol=len(part_handles), loc="upper left", bbox_to_anchor=(0.015, 0.92))

    save(fig, out_path, f"Method comparison ({experiment_label(recs)}): {case_name.replace('_', ' ')}")


def main():
    # parse cli arguments and generate one plot per case
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=HERE, help="directory containing <ID>.csv files (default: script directory)")
    ap.add_argument("--out", default=HERE, help="base output directory; writes <out>/m_comparison/<case>.png")
    args = ap.parse_args()

    out_dir = Path(args.out) / "m_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = load_records(args.results)
    by_case = defaultdict(list)
    for r in recs:
        by_case[r["case"]].append(r)

    for case_name in sorted(by_case):
        out_path = out_dir / f"{case_name}.png"
        plot_case(by_case.get(case_name, []), case_name, out_path)


if __name__ == "__main__":
    main()
