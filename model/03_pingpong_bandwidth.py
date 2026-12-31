import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("Results/T6.csv")))
pp = [r for r in rows if r["case"] == "pingpong_hot"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax_idx, method in enumerate(("same-socket", "cross-socket")):
    rs = [r for r in pp if r["method"] == method]
    pts = sorted((float(r["N"]), float(r["total_us"])) for r in rs)
    sizes = [p[0] for p in pts]
    bw = [s / t for s, t in pts]
    ax = axes[ax_idx]
    ax.plot(sizes, bw, marker="o", color="#c44e52" if method == "cross-socket" else "#4c72b0")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("message size (bytes)")
    ax.set_ylabel("effective bandwidth (bytes/µs)")
    ax.set_title(f"pingpong_hot: {method}")
    ax.grid(alpha=0.3)
    ax.axvspan(1, 2048, color="gray", alpha=0.08)
    ax.axvspan(2048, 4 * 1024 * 1024, color="green", alpha=0.06)
    ax.axvspan(4 * 1024 * 1024, max(sizes) * 2, color="orange", alpha=0.08)

axes[0].text(0.02, 0.95, "latency-\nbound", transform=axes[0].transAxes, fontsize=8, va="top")
axes[0].text(0.35, 0.95, "bandwidth ramp", transform=axes[0].transAxes, fontsize=8, va="top")
axes[0].text(0.75, 0.95, "decline", transform=axes[0].transAxes, fontsize=8, va="top")

fig.suptitle(
    "Effective exchange bandwidth is non-monotonic in message size\n"
    "(rises then falls — a single saturating-bandwidth model cannot capture this)"
)
fig.tight_layout()
fig.savefig("fig3_pingpong_bandwidth.png", dpi=150)
