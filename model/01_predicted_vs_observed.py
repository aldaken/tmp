import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("model/predictions.csv")))
obs = [float(r["observed_total_us"]) for r in rows]
pred = [float(r["predicted_total_us"]) for r in rows]

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(obs, pred, s=4, alpha=0.25, color="#2b6cb0")
lims = [min(min(obs), min(pred)) * 0.8, max(max(obs), max(pred)) * 1.2]
lims = [max(lims[0], 1e-2), lims[1]]
ax.plot(lims, lims, color="red", lw=1, linestyle="--", label="perfect prediction")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("observed total_us (log scale)")
ax.set_ylabel("predicted total_us (log scale)")
ax.set_title(
    "Baseline log-log power-law model: predicted vs observed\n"
    "(held-out, leave-one-size-out CV, n={})".format(len(rows))
)
ax.legend()
fig.tight_layout()
fig.savefig("fig1_pred_vs_obs.png", dpi=150)