#!/usr/bin/env python3
"""Messages per rank: how many peers does Alltoallv loop over, and how many messages are non-empty?

  python3 Personal/leo/plot_messages.py [results_dir] [out_dir]

Reads <results_dir>/{S07,S09,B01,B03}.csv (the counts do not depend on the placement).
Figure: messages.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot as base

N = 1024


def main():
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "Results")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(res, "plots")
    os.makedirs(out, exist_ok=True)
    d = pd.concat(pd.read_csv(os.path.join(res, f"{r}.csv")) for r in ("S07", "B01"))
    d = d[(d["N"] == N) & (d["correct"] == "yes")].groupby(["id", "P"]).first().reset_index()
    cfg = [("S07", 2), ("S07", 4), ("S07", 8), ("S07", 16), ("B01", 8), ("B01", 16)]
    rows = [d[(d["id"] == i) & (d["P"] == p)].iloc[0] for i, p in cfg]
    labels = [("Slab z→x" if i == "S07" else "Block→\nx-pencil") + f"\nP = {p}" for i, p in cfg]
    x = np.arange(len(cfg))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    for ax in (a1, a2):
        ax.grid(False, axis="x")
    w = 0.38
    loops = [p - 1 for _, p in cfg]
    real = [int(r["max_msgs_per_rank"]) for r in rows]
    a1.bar(x - w / 2, loops, w, color=base.TEXT2, label="peers that Alltoallv goes through (P − 1)")
    a1.bar(x + w / 2, real, w, color=base.BLUE, label="messages that are not empty (measured; Isend/Irecv posts only these)")
    for xi, v in zip(x - w / 2, loops):
        a1.text(xi, v + 0.2, str(v), ha="center", va="bottom", fontsize=9)
    for xi, v in zip(x + w / 2, real):
        a1.text(xi, v + 0.2, str(v), ha="center", va="bottom", fontsize=9)
    a1.set_xticks(x, labels, fontsize=9)
    a1.set_ylabel("messages per rank (to other ranks)")
    a1.set_ylim(0, 22)
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a1.set_title("How many partners", loc="left")
    mb = [r["max_bytes_per_rank"] / max(r["max_msgs_per_rank"], 1) / 2**20 for r in rows]
    a2.bar(x, mb, 0.55, color=base.ORANGE)
    for xi, v in zip(x, mb):
        a2.text(xi, v * 1.05, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    a2.set_yscale("log"); a2.set_ylim(10, 5000)
    a2.set_xticks(x, labels, fontsize=9)
    a2.set_ylabel("average size of one non-empty message (MiB)")
    a2.set_title("How big each message is", loc="left")
    base.finish(fig, "Messages per rank in one redistribution (N = 1024)",
                "Measured: number and size of the MPI messages one rank sends to other ranks in one redistribution of an N³ cube of complex doubles (16 bytes each).\nMessages counted for the rank with the most; self-copies (data that stays on the rank) are not counted. Same for Alltoallv and Isend/Irecv.",
                os.path.join(out, "messages.png"))


if __name__ == "__main__":
    main()
