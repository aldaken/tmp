#!/usr/bin/env python3
"""Write Open MPI rankfiles that put each exchange group on chosen sockets.

usage: make_rankfiles.py ROW GROUPS_FILE OUTDIR
  GROUPS_FILE: one group per line, rank numbers separated by spaces (4 groups of 4 ranks)
Placements (16 ranks, 8 cores per socket):
  together  every group on one socket               (0 of 3 partners on the other socket)
  oneout    every group split 3 + 1                 (3-side ranks: 1 of 3; lone rank: 3 of 3)
  split     every group split 2 + 2                 (2 of 3 partners on the other socket)
Also writes the 2-rank files pair_same (both on socket 0) and pair_cross (one on each socket).
"""
import sys, os

def write(path, sock_of):
    nxt = [0, 0]
    lines = []
    for r in sorted(sock_of):
        s = sock_of[r]
        lines.append(f"rank {r}=+n0 slot={s}:{nxt[s]}")
        nxt[s] += 1
    assert max(nxt) <= 8, f"{path}: more than 8 ranks on one socket"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(path + ".plan", "w") as f:  # rank socket, for the checker
        f.write("\n".join(f"{r} {sock_of[r]}" for r in sorted(sock_of)) + "\n")

row, gfile, out = sys.argv[1:4]
groups = [list(map(int, l.split())) for l in open(gfile) if l.strip()]
assert len(groups) == 4 and all(len(g) == 4 for g in groups), groups
plans = {
    "together": [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]],
    "oneout":   [[0, 0, 0, 1], [0, 0, 0, 1], [1, 1, 1, 0], [1, 1, 1, 0]],
    "split":    [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]],
}
for name, plan in plans.items():
    sock_of = {r: plan[gi][k] for gi, g in enumerate(groups) for k, r in enumerate(g)}
    write(os.path.join(out, f"{row}_{name}"), sock_of)
write(os.path.join(out, "pair_same"), {0: 0, 1: 0})
write(os.path.join(out, "pair_cross"), {0: 0, 1: 1})
