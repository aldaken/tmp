#!/usr/bin/env python3
"""Experiment-style measured/predicted curves for the physical model."""
import csv
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "model/final_plots"
os.makedirs(OUT, exist_ok=True)

with open("model/physical_predictions.csv", newline="") as f:
    predictions = list(csv.DictReader(f))

METHODS = ("alltoallv", "p2p", "alltoallw")
METHOD_COLOURS = {
    "alltoallv": "#3979b9",
    "p2p": "#55a868",
    "alltoallw": "#c44e52",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
})


def median_series(field, case, method, fixed_key, fixed_value):
    """Median measured/predicted values against N or P."""
    values = defaultdict(lambda: {"observed": [], "predicted": []})
    for r in predictions:
        if r["case"] != case or r["method"] != method:
            continue
        if fixed_key == "P" and int(r["P"]) != fixed_value:
            continue
        if fixed_key == "N" and int(r["N"]) != fixed_value:
            continue
        x = int(r[field])
        values[x]["observed"].append(float(r[f"observed_{fixed_key if False else 'total_us'}"]))
        values[x]["predicted"].append(float(r[f"predicted_{fixed_key if False else 'total_us'}"]))
    xs = sorted(values)
    observed = [statistics.median(values[x]["observed"]) for x in xs]
    predicted = [statistics.median(values[x]["predicted"]) for x in xs]
    return xs, observed, predicted


def median_phase_series(phase, case, method, P):
    values = defaultdict(lambda: {"observed": [], "predicted": []})
    for r in predictions:
        if r["case"] != case or r["method"] != method or int(r["P"]) != P:
            continue
        x = int(r["N"])
        values[x]["observed"].append(float(r[f"observed_{phase}"]))
        values[x]["predicted"].append(float(r[f"predicted_{phase}"]))
    xs = sorted(values)
    observed = [statistics.median(values[x]["observed"]) for x in xs]
    predicted = [statistics.median(values[x]["predicted"]) for x in xs]
    return xs, observed, predicted


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=180, bbox_inches="tight")
    plt.close(fig)


# 1. Total time versus N, P=16, for the representative slab_zy case.
case = "slab_zy"
P = 16
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for method in METHODS:
    xs, observed, predicted = median_phase_series("total_us", case, method, P)
    if not xs:
        continue
    ax.plot(xs, [v / 1e3 for v in observed], marker="o", markersize=5,
            lw=1.8, color=METHOD_COLOURS[method], label=f"Measured {method}")
    ax.plot(xs, [v / 1e3 for v in predicted], marker="x", markersize=5,
            lw=1.4, linestyle="--", color=METHOD_COLOURS[method], label=f"Predicted {method}")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Tensor size N")
ax.set_ylabel("Total time (ms)")
ax.set_title(f"{case}: total time versus N (P={P})")
ax.legend(frameon=False, ncol=2, fontsize=8)
save(fig, "08_slab_zy_total_vs_N_P16.png")

# 2. Total time versus P, N=512, for slab_zy.
N = 512
case = "slab_zy"
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for method in METHODS:
    values = defaultdict(lambda: {"observed": [], "predicted": []})
    for r in predictions:
        if r["case"] == case and r["method"] == method and int(r["N"]) == N:
            p = int(r["P"])
            values[p]["observed"].append(float(r["observed_total_us"]))
            values[p]["predicted"].append(float(r["predicted_total_us"]))
    ps = sorted(values)
    if not ps:
        continue
    measured = [statistics.median(values[p]["observed"]) / 1e3 for p in ps]
    predicted = [statistics.median(values[p]["predicted"]) / 1e3 for p in ps]
    ax.plot(ps, measured, marker="o", markersize=5, lw=1.8,
            color=METHOD_COLOURS[method], label=f"Measured {method}")
    ax.plot(ps, predicted, marker="x", markersize=5, lw=1.4, linestyle="--",
            color=METHOD_COLOURS[method], label=f"Predicted {method}")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Rank count P")
ax.set_ylabel("Total time (ms)")
ax.set_title(f"{case}: total time versus P (N={N})")
ax.set_xticks(sorted({int(r["P"]) for r in predictions if r["case"] == case and int(r["N"]) == N}))
ax.legend(frameon=False, ncol=2, fontsize=8)
save(fig, "09_slab_zy_total_vs_P_N512.png")

# 3. Exchange time versus N, P=16, all methods, slab_zy.
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for method in METHODS:
    xs, observed, predicted = median_phase_series("exchange_us", "slab_zy", method, 16)
    if not xs:
        continue
    ax.plot(xs, observed, marker="o", markersize=5, lw=1.8,
            color=METHOD_COLOURS[method], label=f"Measured {method}")
    ax.plot(xs, predicted, marker="x", markersize=5, lw=1.4, linestyle="--",
            color=METHOD_COLOURS[method], label=f"Predicted {method}")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Tensor size N")
ax.set_ylabel("Exchange time (µs)")
ax.set_title("slab_zy: exchange time versus N (P=16)")
ax.legend(frameon=False, ncol=2, fontsize=8)
save(fig, "10_slab_zy_exchange_vs_N_P16.png")

# 4. Pack, exchange, and unpack versus N, P=16, alltoallv.
case = "slab_zy"
method = "alltoallv"
P = 16
phase_styles = {
    "pack_us": ("Pack", "#3979b9"),
    "exchange_us": ("Exchange", "#c44e52"),
    "unpack_us": ("Unpack", "#55a868"),
}
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for phase, (label, color) in phase_styles.items():
    xs, observed, predicted = median_phase_series(phase, case, method, P)
    if not xs:
        continue
    ax.plot(xs, observed, marker="o", markersize=5, lw=1.8,
            color=color, label=f"Measured {label.lower()}")
    ax.plot(xs, predicted, marker="x", markersize=5, lw=1.4, linestyle="--",
            color=color, label=f"Predicted {label.lower()}")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Tensor size N")
ax.set_ylabel("Phase time (µs)")
ax.set_title("slab_zy, alltoallv: phase times versus N (P=16)")
ax.legend(frameon=False, ncol=2, fontsize=8)
save(fig, "11_slab_zy_alltoallv_phases_vs_N_P16.png")

# 5. Socket-sensitive layout comparison at P=16, alltoallv.
cases = ["pencil_xy", "ypencil_zpencil"]
P = 16
method = "alltoallv"
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for case, color in zip(cases, ("#3979b9", "#c44e52")):
    values = defaultdict(lambda: {"observed": [], "predicted": []})
    for r in predictions:
        if r["case"] == case and r["method"] == method and int(r["P"]) == P:
            n = int(r["N"])
            values[n]["observed"].append(float(r["observed_exchange_us"]))
            values[n]["predicted"].append(float(r["predicted_exchange_us"]))
    ns = sorted(values)
    measured = [statistics.median(values[n]["observed"])/1e3 for n in ns]
    predicted = [statistics.median(values[n]["predicted"])/1e3 for n in ns]
    ax.plot(ns, measured, marker="o", markersize=5, lw=1.8,
            color=color, label=f"Measured {case}")
    ax.plot(ns, predicted, marker="x", markersize=5, lw=1.4, linestyle="--",
            color=color, label=f"Predicted {case}")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Tensor size N")
ax.set_ylabel("Exchange time (ms)")
ax.set_title("Socket-sensitive layouts: exchange versus N (P=16, alltoallv)")
ax.legend(frameon=False, fontsize=8)
save(fig, "12_socket_layout_exchange_vs_N_P16.png")

print(f"wrote experiment-style curves under {OUT}")
