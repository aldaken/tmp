#!/usr/bin/env python3
"""Create separate human-readable figures for the physical redistribution model."""
import csv
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "model/final_plots"
os.makedirs(OUT, exist_ok=True)

with open("model/physical_predictions.csv", newline="") as f:
    rows = list(csv.DictReader(f))


def ape(observed, predicted):
    observed = float(observed)
    predicted = float(predicted)
    return abs(predicted - observed) / max(abs(observed), 1e-9) * 100


plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
})

# 1. Total-time parity plot.
observed = [float(r["observed_total_us"]) for r in rows]
predicted = [float(r["predicted_total_us"]) for r in rows]
fig, ax = plt.subplots(figsize=(6.2, 5.8))
colors = [math.log2(max(1, int(r["P"]))) for r in rows]
ax.scatter(observed, predicted, c=colors, cmap="viridis", s=11, alpha=0.45,
           edgecolors="none")
lo = min(observed + predicted)
hi = max(observed + predicted)
ax.plot([lo, hi], [lo, hi], "--", color="#333", lw=1.2, label="perfect prediction")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Measured total time (µs)")
ax.set_ylabel("Predicted total time (µs)")
ax.set_title("Physical model: total-time prediction")
ax.legend(frameon=False)
cb = fig.colorbar(ax.collections[0], ax=ax, pad=0.02)
cb.set_label("log₂(P)")
fig.tight_layout()
fig.savefig(f"{OUT}/01_total_parity.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 2. Separate exchange parity plot.
observed = [float(r["observed_exchange_us"]) for r in rows]
predicted = [float(r["predicted_exchange_us"]) for r in rows]
fig, ax = plt.subplots(figsize=(6.2, 5.8))
colors = [math.log2(max(1, int(r["P"]))) for r in rows]
ax.scatter(observed, predicted, c=colors, cmap="magma", s=11, alpha=0.45,
           edgecolors="none")
lo = min(observed + predicted)
hi = max(observed + predicted)
ax.plot([lo, hi], [lo, hi], "--", color="#333", lw=1.2, label="perfect prediction")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Measured exchange time (µs)")
ax.set_ylabel("Predicted exchange time (µs)")
ax.set_title("Physical model: exchange phase")
ax.legend(frameon=False)
cb = fig.colorbar(ax.collections[0], ax=ax, pad=0.02)
cb.set_label("log₂(P)")
fig.tight_layout()
fig.savefig(f"{OUT}/02_exchange_parity.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 3. Exchange error by tensor size.
by_n = {}
for r in rows:
    err = ape(r["observed_exchange_us"], r["predicted_exchange_us"])
    by_n.setdefault(int(r["N"]), []).append(err)
sizes = sorted(by_n)
medians = [statistics.median(by_n[n]) for n in sizes]
p90 = [sorted(by_n[n])[math.ceil(0.90 * len(by_n[n])) - 1] for n in sizes]
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.plot(sizes, medians, marker="o", lw=2.0, color="#3979b9", label="Median")
ax.plot(sizes, p90, marker="s", lw=1.8, color="#bf542e", label="p90")
ax.set_xscale("log", base=2)
ax.set_xticks(sizes, [str(n) for n in sizes])
ax.set_xlabel("Held-out tensor size N")
ax.set_ylabel("Exchange absolute percentage error")
ax.set_title("Exchange error versus tensor size")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/03_exchange_error_by_N.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 4. Exchange error by rank count.
by_p = {}
for r in rows:
    err = ape(r["observed_exchange_us"], r["predicted_exchange_us"])
    by_p.setdefault(int(r["P"]), []).append(err)
ranks = sorted(by_p)
medians = [statistics.median(by_p[p]) for p in ranks]
p90 = [sorted(by_p[p])[math.ceil(0.90 * len(by_p[p])) - 1] for p in ranks]
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.plot(ranks, medians, marker="o", lw=2.0, color="#3979b9", label="Median")
ax.plot(ranks, p90, marker="s", lw=1.8, color="#bf542e", label="p90")
ax.set_xlabel("Rank count P")
ax.set_ylabel("Exchange absolute percentage error")
ax.set_title("Exchange error versus rank count")
ax.set_xticks(ranks)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/04_exchange_error_by_P.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 5. Empirical-vs-physical total and exchange APE.
physical_total = [ape(r["observed_total_us"], r["predicted_total_us"]) for r in rows]
physical_exchange = [ape(r["observed_exchange_us"], r["predicted_exchange_us"]) for r in rows]

with open("model/predictions.csv", newline="") as f:
    empirical = list(csv.DictReader(f))
empirical_index = {(r["source"], r["case"], r["method"], r["N"], r["P"]): r for r in empirical}
empirical_total = []
empirical_exchange = []
for r in rows:
    key = (r["source"], r["case"], r["method"], r["N"], r["P"])
    e = empirical_index.get(key)
    if not e:
        continue
    empirical_total.append(ape(e["observed_total_us"], e["predicted_total_us"]))
    empirical_exchange.append(ape(e["observed_exchange_us"], e["predicted_exchange_us"]))

labels = ["Empirical", "Physical"]
medians = [statistics.median(empirical_total), statistics.median(physical_total)]
p90_values = [sorted(empirical_total)[math.ceil(0.90 * len(empirical_total)) - 1],
              sorted(physical_total)[math.ceil(0.90 * len(physical_total)) - 1]]
fig, ax = plt.subplots(figsize=(7.0, 4.8))
x = [0, 1]
ax.bar(x, medians, width=0.36, color=["#3979b9", "#c44e52"], label="Median")
ax.set_xticks(x, labels)
ax.set_ylabel("Total absolute percentage error")
ax.set_title("Total fit: empirical versus physical")
ax.legend(frameon=False)
for i, value in enumerate(medians):
    ax.text(i, value + 0.5, f"{value:.1f}%", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/05_total_model_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 6. Exchange APE comparison.
medians = [statistics.median(empirical_exchange), statistics.median(physical_exchange)]
p90_values = [sorted(empirical_exchange)[math.ceil(0.90 * len(empirical_exchange)) - 1],
              sorted(physical_exchange)[math.ceil(0.90 * len(physical_exchange)) - 1]]
fig, ax = plt.subplots(figsize=(7.0, 4.8))
x = [0, 1]
ax.bar(x, medians, width=0.36, color=["#3979b9", "#c44e52"], label="Median")
ax.set_xticks(x, labels)
ax.set_ylabel("Exchange absolute percentage error")
ax.set_title("Exchange fit: empirical versus physical")
ax.legend(frameon=False)
for i, value in enumerate(medians):
    ax.text(i, value + 0.5, f"{value:.1f}%", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/06_exchange_model_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 7. Socket-sensitive raw example at N=512, P=16, alltoallv.
cases = ["pencil_xy", "ypencil_zpencil", "slab_zy", "slab_zx"]
observed_exchange = {}
for fn in ("Results/P01.csv", "Results/P11.csv", "Results/S01.csv", "Results/S07.csv"):
    with open(fn, newline="") as f:
        for r in csv.DictReader(f):
            if r["N"] == "512" and r["P"] == "16" and r["method"] == "alltoallv":
                observed_exchange.setdefault(r["case"], []).append(float(r["exchange_us"]))
# Prefer medians at P=16; the grid shape is still shown by labels.
values = [statistics.median(observed_exchange[c]) / 1e3 for c in cases if c in observed_exchange]
labels = [c for c in cases if c in observed_exchange]
fig, ax = plt.subplots(figsize=(7.4, 4.8))
colors = ["#3979b9", "#c44e52", "#8172b2", "#55a868"]
ax.bar(labels, values, color=colors[:len(labels)])
ax.set_ylabel("Exchange time (ms)")
ax.set_title("Cross-socket effect at N=512, P=16")
ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(f"{OUT}/07_socket_effect.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(f"wrote figures under {OUT}")
