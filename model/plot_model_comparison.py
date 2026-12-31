#!/usr/bin/env python3
"""Compare empirical and physical held-out errors on the identical M1-M3 rows."""
import csv
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORE_CASES = {
    "slab_zy", "slab_zx", "pencil_xy", "ypencil_zpencil",
    "block_xpencil", "block_zslab", "slab_xpencil",
}
CORE_METHODS = {"alltoallv", "p2p", "alltoallw"}


def key(row):
    return (row["source"], row["case"], row["method"], row["N"], row["P"])


def ape(observed, predicted):
    observed = float(observed)
    predicted = float(predicted)
    return abs(predicted - observed) / max(abs(observed), 1e-9) * 100


def phase_error(row, model, phase):
    observed = float(row[f"observed_{phase}"])
    if observed <= 0:
        return None
    if phase in ("pack_us", "unpack_us") and observed < 1.0:
        return None
    predicted = float(row[f"predicted_{phase}"])
    return ape(observed, predicted)


with open("model/physical_predictions.csv", newline="") as f:
    physical = [r for r in csv.DictReader(f)
                if r["case"] in CORE_CASES and r["method"] in CORE_METHODS]

with open("model/predictions.csv", newline="") as f:
    empirical = list(csv.DictReader(f))
empirical_by_key = defaultdict(list)
for row in empirical:
    if row["case"] in CORE_CASES and row["method"] in CORE_METHODS:
        empirical_by_key[key(row)].append(row)

pairs = []
used = set()
for physical_row in physical:
    candidates = empirical_by_key.get(key(physical_row), [])
    candidates = [r for r in candidates if id(r) not in used]
    if candidates:
        empirical_row = candidates[0]
        used.add(id(empirical_row))
        pairs.append((empirical_row, physical_row))

print(f"matched rows: {len(pairs)}")

physical_errors = {}
empirical_errors = {}
for phase in ("pack_us", "exchange_us", "unpack_us", "total_us"):
    empirical_errors[phase] = []
    physical_errors[phase] = []
    for empirical_row, physical_row in pairs:
        if phase == "total_us":
            e = ape(empirical_row["observed_total_us"], empirical_row["predicted_total_us"])
            p = ape(physical_row["observed_total_us"], physical_row["predicted_total_us"])
        else:
            e = phase_error(empirical_row, "empirical", phase)
            p = phase_error(physical_row, "physical", phase)
            if e is None or p is None:
                continue
        empirical_errors[phase].append(e)
        physical_errors[phase].append(p)

print("phase empirical median/p90 physical median/p90")
for phase in ("pack_us", "exchange_us", "unpack_us", "total_us"):
    e = empirical_errors[phase]
    p = physical_errors[phase]
    print(phase,
          round(statistics.median(e), 1), round(sorted(e)[int(0.9 * len(e)) - 1], 1),
          round(statistics.median(p), 1), round(sorted(p)[int(0.9 * len(p)) - 1], 1))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
labels = ["Pack", "Exchange", "Unpack", "Total"]
phases = ["pack_us", "exchange_us", "unpack_us", "total_us"]

ax = axes[0, 0]
pos = range(len(labels))
med_e = [statistics.median(empirical_errors[p]) for p in phases]
med_p = [statistics.median(physical_errors[p]) for p in phases]
width = 0.36
ax.bar([x - width / 2 for x in pos], med_e, width, label="Empirical", color="#3979b9")
ax.bar([x + width / 2 for x in pos], med_p, width, label="Physical", color="#c44e52")
ax.set_xticks(list(pos), labels)
ax.set(ylabel="Median absolute percentage error", title="A. Median APE")
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False)

ax = axes[0, 1]
p90_e = [sorted(empirical_errors[p])[int(0.9 * len(empirical_errors[p])) - 1] for p in phases]
p90_p = [sorted(physical_errors[p])[int(0.9 * len(physical_errors[p])) - 1] for p in phases]
ax.bar([x - width / 2 for x in pos], p90_e, width, label="Empirical", color="#3979b9")
ax.bar([x + width / 2 for x in pos], p90_p, width, label="Physical", color="#c44e52")
ax.set_xticks(list(pos), labels)
ax.set(ylabel="90th-percentile absolute percentage error", title="B. p90 APE")
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False)

ax = axes[1, 0]
for name, errors, color in (("Empirical", empirical_errors["exchange_us"], "#3979b9"),
                            ("Physical", physical_errors["exchange_us"], "#c44e52")):
    ax.hist([min(e, 150) for e in errors], bins=20, alpha=0.55, label=name, color=color)
ax.set(xlabel="Exchange APE (clipped at 150%)", ylabel="Held-out rows",
       title="C. Exchange-error distribution")
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False)

ax = axes[1, 1]
for name, errors, color in (("Empirical", empirical_errors["total_us"], "#3979b9"),
                            ("Physical", physical_errors["total_us"], "#c44e52")):
    ax.hist([min(e, 150) for e in errors], bins=20, alpha=0.55, label=name, color=color)
ax.set(xlabel="Total APE (clipped at 150%)", ylabel="Held-out rows",
       title="D. Total-error distribution")
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False)

fig.suptitle("Empirical vs. exact-geometry physical model on identical M1-M3 rows", fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
fig.savefig("model/fig10_empirical_vs_physical.png", dpi=180, bbox_inches="tight")
print("wrote model/fig10_empirical_vs_physical.png")
