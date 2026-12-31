#!/usr/bin/env python3
"""Plot the simple geometry-aware redistribution model's held-out fit."""
import csv
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PREDICTIONS = "model/predictions.csv"
OUTPUT = "model/human_model_fit.png"


def ape(observed, predicted):
    observed = float(observed)
    predicted = float(predicted)
    return abs(predicted - observed) / max(abs(observed), 1e-9) * 100


def family(case):
    if case.startswith("fft_"):
        return "FFT"
    if case.startswith("block"):
        return "Block"
    if "slab" in case:
        return "Slab"
    if "pencil" in case:
        return "Pencil"
    if "root" in case:
        return "Root"
    return "Other"


with open(PREDICTIONS, newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit("No predictions found; run python3 model/evaluate.py first")

observed = [float(r["observed_total_us"]) for r in rows]
predicted = [float(r["predicted_total_us"]) for r in rows]
total_error = [ape(r["observed_total_us"], r["predicted_total_us"]) for r in rows]
phase_error = {}
for phase in ("pack_us", "exchange_us", "unpack_us"):
    phase_error[phase] = [ape(r[f"observed_{phase}"], r[f"predicted_{phase}"]) for r in rows]
phase_error["total_us"] = total_error

error_by_n = {}
for r, error in zip(rows, total_error):
    error_by_n.setdefault(int(r["N"]), []).append(error)

error_by_family = {}
for r, error in zip(rows, total_error):
    error_by_family.setdefault(family(r["case"]), []).append(error)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
fig.suptitle("Simple geometry-aware redistribution model: held-out fit", fontsize=14, weight="bold")

# A: predicted vs observed total time.
ax = axes[0, 0]
colors = [math.log2(max(1, int(r["P"]))) for r in rows]
ax.scatter(observed, predicted, c=colors, cmap="viridis", s=11, alpha=0.42, edgecolors="none")
limit_low = min(observed + predicted)
limit_high = max(observed + predicted)
ax.plot([limit_low, limit_high], [limit_low, limit_high], "--", color="#444", lw=1)
ax.set(xscale="log", yscale="log", xlabel="Measured total (µs)", ylabel="Predicted total (µs)",
       title="A. Prediction vs measurement")
ax.grid(True, which="both", alpha=0.18)
colorbar = fig.colorbar(ax.collections[0], ax=ax, pad=0.02)
colorbar.set_label("log2(P)")

# B: phase errors.
ax = axes[0, 1]
labels = ["Pack", "Exchange", "Unpack", "Total"]
data = [phase_error["pack_us"], phase_error["exchange_us"], phase_error["unpack_us"], total_error]
ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True,
           boxprops={"facecolor": "#dbe9f5", "color": "#3979b9"},
           medianprops={"color": "#bf542e", "linewidth": 1.7})
ax.set(ylabel="Absolute percentage error", title="B. Error by phase")
ax.grid(axis="y", alpha=0.2)

# C: error by held-out tensor size.
ax = axes[1, 0]
sizes = sorted(error_by_n)
positions = list(range(len(sizes)))
medians = [statistics.median(error_by_n[n]) for n in sizes]
p90 = [sorted(error_by_n[n])[math.ceil(0.9 * len(error_by_n[n])) - 1] for n in sizes]
ax.plot(positions, medians, marker="o", color="#3979b9", label="Median")
ax.plot(positions, p90, marker="s", color="#bf542e", label="p90")
ax.set(xticks=positions, xticklabels=[str(n) for n in sizes], xlabel="Held-out tensor size N",
       ylabel="Absolute percentage error", title="C. Error by tensor size")
ax.grid(alpha=0.2)
ax.legend(frameon=False)

# D: median error by case family.
ax = axes[1, 1]
families = ["Block", "Slab", "Pencil", "Root", "FFT", "Other"]
values = [statistics.median(error_by_family[f]) if f in error_by_family else 0 for f in families]
colors = ["#3979b9", "#55a868", "#8172b2", "#64b5cd", "#c44e52", "#999999"]
ax.bar(families, values, color=colors)
ax.set(ylabel="Median absolute percentage error", title="D. Error by case family")
ax.tick_params(axis="x", rotation=25)
ax.grid(axis="y", alpha=0.2)

median_total = statistics.median(total_error)
sorted_error = sorted(total_error)
p90_total = sorted_error[math.ceil(0.9 * len(sorted_error)) - 1]
fig.text(0.5, 0.012,
         f"Held-out leave-one-N-out result: median {median_total:.1f}% APE; p90 {p90_total:.1f}% APE.  "
         "Scope: one Broadwell CPU build and one node only.",
         ha="center", fontsize=9, color="#444")
fig.tight_layout(rect=(0, 0.055, 1, 0.95))
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
print(f"wrote {OUTPUT}: median={median_total:.1f}% p90={p90_total:.1f}%")
