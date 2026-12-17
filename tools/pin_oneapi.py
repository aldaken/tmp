#!/usr/bin/env python3
"""Write the pin file for tools/install.sh: every .deb package of Intel's oneAPI APT repository
that the requested packages need, at one exact version, with its SHA-256 checksum.

Only needed when we change the oneAPI version. Everyone else just runs tools/install.sh, which
downloads exactly the packages listed in the pin file and checks every checksum.

    python3 tools/pin_oneapi.py 2026.2 > tools/oneapi-2026.2.lock

Why packages and not Intel's offline installers: the installers need no root either, but Intel
publishes no stable public link to the standalone compiler installer. The APT repository is
public, lists a checksum for every file, and lets us take only the parts we need.
"""
import gzip
import re
import sys
import urllib.request

REPO = "https://apt.repos.intel.com/oneapi"
INDEXES = [REPO + f"/dists/all/main/binary-{arch}/Packages.gz" for arch in ("amd64", "all")]

# Dependencies we do not install: the GPU debugger alone is 450 MB and we never use it.
EXCLUDE = re.compile(r"^intel-oneapi-dpcpp-debugger-|^intel-oneapi-dev-utilities-eclipse-cfg-")


def roots(v):
    return [
        f"intel-oneapi-compiler-dpcpp-cpp-{v}",   # icx, icpx
        f"intel-oneapi-mkl-core-devel-{v}",       # MKL for the CPU (no SYCL/GPU parts: those are several GB)
        f"intel-oneapi-mkl-cluster-devel-{v}",    # Cluster FFT, BLACS, ScaLAPACK (T4)
    ]


def vkey(version):
    """Sort key for Debian versions like 2026.2.1-7 (good enough for Intel's numbering)."""
    return [int(x) if x.isdigit() else x for x in re.split(r"[.\-+~]", version)]


def load_index():
    text = ""
    for url in INDEXES:
        with urllib.request.urlopen(url) as r:
            text += gzip.decompress(r.read()).decode() + "\n\n"
    pkgs = {}
    for block in text.split("\n\n"):
        f = dict(re.findall(r"^([\w-]+): (.*)$", block, re.M))
        if "Package" in f:
            pkgs.setdefault(f["Package"], []).append(f)
    return pkgs


def pick(pkgs, name, constraint):
    """The newest version of `name` that satisfies `constraint` ('', '= 1.2', '>= 1.2', ...)."""
    cands = pkgs.get(name, [])
    if constraint:
        op, want = constraint.split()
        ok = {"=": lambda a: a == want, ">=": lambda a: vkey(a) >= vkey(want),
              "<=": lambda a: vkey(a) <= vkey(want), ">>": lambda a: vkey(a) > vkey(want),
              "<<": lambda a: vkey(a) < vkey(want)}[op]
        cands = [c for c in cands if ok(c["Version"])]
    return max(cands, key=lambda c: vkey(c["Version"])) if cands else None


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    v = sys.argv[1]
    pkgs = load_index()
    chosen, todo, skipped = {}, [(r, "") for r in roots(v)], set()
    while todo:
        name, constraint = todo.pop()
        if name in chosen or EXCLUDE.match(name):
            continue
        p = pick(pkgs, name, constraint)
        if p is None:
            if name in pkgs:
                sys.exit(f"no version of {name} satisfies ({constraint})")
            skipped.add(name)         # a system library (libc, ...), not from Intel: already on the cluster
            continue
        chosen[name] = p
        for dep in filter(None, (d.strip() for d in p.get("Depends", "").split(","))):
            # "a (>= 1) | b": take the first alternative that Intel's repository has
            alts = [re.match(r"([^\s(]+)\s*(?:\(([^)]*)\))?", a.strip()).groups() for a in dep.split("|")]
            n, c = next((a for a in alts if a[0] in pkgs), alts[0])
            todo.append((n, c or ""))

    total = sum(int(p["Size"]) for p in chosen.values())
    print(f"# oneAPI {v}: {len(chosen)} packages, {total / 2**30:.2f} GiB to download. Written by tools/pin_oneapi.py.")
    print(f"# Packages from outside Intel's repository, expected on the system: {' '.join(sorted(skipped)) or 'none'}")
    print(f"# Left out on purpose: {EXCLUDE.pattern}")
    print("# sha256  size  file")
    for name in sorted(chosen):
        p = chosen[name]
        print(f"{p['SHA256']}  {p['Size']}  {p['Filename']}")


if __name__ == "__main__":
    main()
