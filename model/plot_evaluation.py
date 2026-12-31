#!/usr/bin/env python3
"""Plot held-out predictions written by evaluate.py.

Run `python3 model/evaluate.py` first, then `python3 model/plot_evaluation.py`.
"""
import argparse
import csv
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pct_error(observed, predicted):
    observed = float(observed)
    predicted = float(predicted)
    return abs(predicted - observed) / max(abs(observed), 1e-9) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="model/predictions.csv")
    ap.add_argument("--out", default="model/evaluation.png")
    args = ap.parse_args()
    with open(args.predictions, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("No prediction rows found; run model/evaluate.py first.")

    total_err = [pct_error(r["observed_total_us"], r["predicted_total_us"]) for r in rows]
    phase_err = {
        phase: [pct_error(r[f"observed_{phase}"], r[f"predicted_{phase}"]) for r in rows]
        for phase in ("pack_us", "exchange_us", "unpack_us")
    }
    n_groups = {}
    for r, err in zip(rows, total_err):
        n_groups.setdefault(int(r["N"]), []).append(err)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    fig.suptitle("Redistribution model: held-out tensor-size predictions", fontsize=14, weight="bold")

    # A: parity plot. Log axes make small and large runs visible together.
    ax = axes[0, 0]
    observed = [float(r["observed_total_us"]) for r in rows]
    predicted = [float(r["predicted_total_us"]) for r in rows]
    colors = [math.log2(max(1, int(r["P"]))) for r in rows]
    ax.scatter(observed, predicted, c=colors, cmap="viridis", s=12, alpha=.45, edgecolors="none")
    low = min(observed + predicted)
    high = max(observed + predicted)
    ax.plot([low, high], [low, high], color="#333333", linestyle="--", linewidth=1)
    ax.set(xscale="log", yscale="log", xlabel="Measured total (µs)", ylabel="Predicted total (µs)",
           title="Prediction vs measurement")
    ax.grid(True, which="both", alpha=.2)
    cbar = fig.colorbar(ax.collections[0], ax=ax, pad=.02)
    cbar.set_label("log₂(P)")

    # B: total relative-error distribution.
    ax = axes[0, 1]
    shown = [min(e, 150) for e in total_err]
    ax.hist(shown, bins=[0, 5, 10, 15, 20, 30, 40, 60, 80, 100, 150],
            color="#3979b9", edgecolor="white")
    over = sum(e > 150 for e in total_err)
    ax.set(xlabel="Absolute percentage error (clipped at 150%)", ylabel="Held-out rows",
           title=f"Total-time errors: median {statistics.median(total_err):.1f}%, "
                 f"p90 {sorted(total_err)[math.ceil(.9 * len(total_err)) - 1]:.1f}%")
    ax.text(.98, .96, f"{over} rows >150%", transform=ax.transAxes, ha="right", va="top", color="#555555")
    ax.grid(axis="y", alpha=.2)

    # C: phase error comparison.
    ax = axes[1, 0]
    labels = ["Pack", "Exchange", "Unpack", "Total"]
    datasets = [phase_err["pack_us"], phase_err["exchange_us"], phase_err["unpack_us"], total_err]
    ax.boxplot(datasets, tick_labels=labels, showfliers=False, whis=(10, 90), patch_artist=True,
               boxprops={"facecolor": "#dbe9f5", "color": "#3979b9"},
               medianprops={"color": "#bf542e", "linewidth": 1.5})
    ax.set(ylabel="Absolute percentage error", title="Phase error (box = 10th–90th percentile)")
    ax.grid(axis="y", alpha=.2)

    # D: error by held-out tensor size.
    ax = axes[1, 1]
    sizes = sorted(n_groups)
    positions = list(range(len(sizes)))
    medians = [statistics.median(n_groups[n]) for n in sizes]
    p90s = [sorted(n_groups[n])[math.ceil(.9 * len(n_groups[n])) - 1] for n in sizes]
    ax.plot(positions, medians, marker="o", color="#3979b9", label="median")
    ax.plot(positions, p90s, marker="s", color="#bf542e", label="p90")
    ax.set(xticks=positions, xticklabels=[str(n) for n in sizes], xlabel="Held-out tensor size N",
           ylabel="Absolute percentage error", title="Error by held-out size")
    ax.grid(True, alpha=.2)
    ax.legend(frameon=False)

    fig.text(.5, .012,
             "Limits: one Broadwell CPU build and one node. Folds hold out N only; cases, ranks, and hosts recur in training.\n"
             "The fit omits segment counts, per-peer traffic, NUMA placement, and inter-node links.",
             ha="center", va="bottom", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, .055, 1, .95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=180, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
