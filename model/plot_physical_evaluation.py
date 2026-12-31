#!/usr/bin/env python3
"""Plot held-out predictions from the exact-geometry physical model."""
import csv
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PREDICTIONS = "model/physical_predictions.csv"
OUTPUT = "model/physical_model_fit.png"


def ape(observed, predicted):
    return abs(float(predicted) - float(observed)) / max(abs(float(observed)), 1e-9) * 100


with open(PREDICTIONS, newline="") as f:
    rows = list(csv.DictReader(f))
if not rows:
    raise SystemExit("No physical predictions found; run model/evaluate_physical.py first")

observed = [float(r["observed_total_us"]) for r in rows]
predicted = [float(r["predicted_total_us"]) for r in rows]
total_error = [ape(r["observed_total_us"], r["predicted_total_us"]) for r in rows]

phase_error = {}
for phase in ("pack_us", "exchange_us", "unpack_us"):
    phase_error[phase] = [
        ape(r[f"observed_{phase}"], r[f"predicted_{phase}"])
        for r in rows
        if float(r[f"observed_{phase}"]) > 0
        and (phase not in ("pack_us", "unpack_us") or float(r[f"observed_{phase}"]) >= 1.0)
    ]

error_by_n = {}
for r, err in zip(rows, total_error):
    error_by_n.setdefault(int(r["N"]), []).append(err)

error_by_method = {}
for r, err in zip(rows, total_error):
    error_by_method.setdefault(r["method"], []).append(err)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
fig.suptitle("Exact-geometry physical model: leave-N-out fit", fontsize=14, weight="bold")

ax = axes[0, 0]
colors = [math.log2(max(1, int(r["P"]))) for r in rows]
ax.scatter(observed, predicted, c=colors, cmap="viridis", s=11, alpha=0.42, edgecolors="none")
low, high = min(observed + predicted), max(observed + predicted)
ax.plot([low, high], [low, high], "--", color="#444", lw=1)
ax.set(xscale="log", yscale="log", xlabel="Measured total (µs)", ylabel="Predicted total (µs)",
       title="A. Prediction vs measurement")
ax.grid(True, which="both", alpha=0.18)
cb = fig.colorbar(ax.collections[0], ax=ax, pad=0.02)
cb.set_label("log2(P)")

ax = axes[0, 1]
labels = ["Pack", "Exchange", "Unpack", "Total"]
data = [phase_error["pack_us"], phase_error["exchange_us"], phase_error["unpack_us"], total_error]
ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True,
           boxprops={"facecolor": "#dbe9f5", "color": "#3979b9"},
           medianprops={"color": "#bf542e", "linewidth": 1.7})
ax.set(ylabel="Absolute percentage error", title="B. Error by phase")
ax.grid(axis="y", alpha=0.2)

ax = axes[1, 0]
sizes = sorted(error_by_n)
pos = list(range(len(sizes)))
medians = [statistics.median(error_by_n[n]) for n in sizes]
p90 = [sorted(error_by_n[n])[math.ceil(0.90 * len(error_by_n[n])) - 1] for n in sizes]
ax.plot(pos, medians, marker="o", color="#3979b9", label="Median")
ax.plot(pos, p90, marker="s", color="#bf542e", label="p90")
ax.set(xticks=pos, xticklabels=[str(n) for n in sizes], xlabel="Held-out tensor size N",
       ylabel="Absolute percentage error", title="C. Error by tensor size")
ax.grid(alpha=0.2)
ax.legend(frameon=False)

ax = axes[1, 1]
methods = ["alltoallv", "p2p", "alltoallw"]
values = [statistics.median(error_by_method[m]) if m in error_by_method else 0 for m in methods]
ax.bar(methods, values, color=["#3979b9", "#55a868", "#c44e52"])
ax.set(ylabel="Median absolute percentage error", title="D. Error by exchange method")
ax.grid(axis="y", alpha=0.2)

median_total = statistics.median(total_error)
sorted_total = sorted(total_error)
p90_total = sorted_total[math.ceil(0.90 * len(sorted_total)) - 1]
fig.text(0.5, 0.012,
         f"Held-out leave-N-out result: median {median_total:.1f}% APE; p90 {p90_total:.1f}% APE.  Scope: M1-M3, one Broadwell node.",
         ha="center", fontsize=9, color="#444")
fig.tight_layout(rect=(0, 0.055, 1, 0.95))
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
print(f"wrote {OUTPUT}: median={median_total:.1f}% p90={p90_total:.1f}%")
