#!/usr/bin/env python3
"""Compare 'mpirun --report-bindings' output (stdin) with a .plan file (rank socket).
Prints PASS or the mismatching ranks."""
import sys, re
plan = dict(tuple(map(int, l.split())) for l in open(sys.argv[1]) if l.strip())
seen = {}
for line in sys.stdin:
    m = re.search(r"MCW rank (\d+) bound to socket (\d+)\[core (\d+)", line)
    if m:
        seen[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
bad = [r for r in plan if r not in seen or seen[r][0] != plan[r]]
cores = [seen[r] for r in seen]
dup = len(cores) != len(set(cores))
print(("PASS" if not bad and not dup else "FAIL"), sys.argv[1],
      "| ranks seen", len(seen), "of", len(plan),
      "| wrong socket:", bad if bad else "none", "| shared cores:", "yes" if dup else "no")
