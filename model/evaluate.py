#!/usr/bin/env python3
"""Leave-one-N-out phase model evaluation for the repository's result CSVs.

Usage: python3 model/evaluate.py [--results Results] [--out model/predictions.csv]

Fits each case/method independently. Each held-out fold removes every row at one
tensor size, including repeats, then predicts pack/exchange/unpack and total.
The log-time size/rank power law is an empirical baseline, not a fitted physical
network model. It avoids relying on incomplete byte/message proxies for ranks.
"""
import argparse
import csv
import glob
import math
import os
import statistics

PHASES = ("pack_us", "exchange_us", "unpack_us")


def read_rows(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        try:
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                if not {"case", "method", "N", "P", "total_us", *PHASES} <= set(reader.fieldnames or []):
                    continue
                for row in reader:
                    if row.get("correct") != "yes":
                        continue
                    try:
                        for key in (*PHASES, "total_us", "N", "P"):
                            float(row[key])
                    except (TypeError, ValueError):
                        continue
                    # Microbenchmark rows (ping-pong, copy, serial FFT, ...) report
                    # total_us but leave pack/exchange/unpack at zero: they measure
                    # a single undivided operation, not a 3-phase redistribution.
                    # This model predicts total as pack+exchange+unpack, so scoring
                    # it against these rows is meaningless (always ~100% APE) and
                    # excludes them from both fitting and held-out evaluation.
                    if sum(float(row[p]) for p in PHASES) <= 0.0:
                        continue
                    row["_source"] = os.path.basename(path)
                    rows.append(row)
        except (OSError, csv.Error):
            continue
    return rows


def features(row):
    """Geometry-aware log-time features.

    The hinge at 1 MiB bytes/rank is a fixed regime split, not a knot selected
    by cross-validation.  It gives the fit separate small-message and streaming
    behavior while keeping the model interpretable and avoiding dataset-fitted
    threshold search.
    """
    ranks = float(row["P"])
    log_n = math.log(max(1.0, float(row["N"])))
    log_p = math.log(max(1.0, ranks))
    log_bytes = math.log(max(1.0, float(row.get("max_bytes_per_rank", 1) or 1)))
    log_messages = math.log(max(1.0, float(row.get("max_msgs_per_rank", 1) or 1)))
    pr = max(1.0, float(row.get("pr", 1) or 1))
    pc = max(1.0, float(row.get("pc", 1) or 1))
    log_aspect = math.log(pr / pc)
    return [
        1.0,
        log_n,
        log_p,
        log_n * log_p,
        log_aspect,
        log_bytes,
        log_messages,
        log_bytes * log_p,
        max(0.0, log_bytes - math.log(1024.0 * 1024.0)),
    ]


def solve(a, b):
    """Standardized ridge regression; pure-Python elimination."""
    n = len(a[0])
    means = [0.0] + [sum(row[j] for row in a) / len(a) for j in range(1, n)]
    scales = [1.0] + [max(1e-8, math.sqrt(sum((row[j] - means[j]) ** 2 for row in a) / len(a)))
                          for j in range(1, n)]
    z = [[(v - means[j]) / scales[j] if j else v for j, v in enumerate(row)] for row in a]
    aug = [[sum(row[i] * row[j] for row in z) + (1e-3 if i == j and i else 0.0)
            for j in range(n)] + [sum(row[i] * y for row, y in zip(z, b))]
           for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-14:
            continue
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            scale = aug[r][col]
            aug[r] = [x - scale * y for x, y in zip(aug[r], aug[col])]
    return [aug[i][-1] for i in range(n)], means, scales


def predict(model, x):
    # Fit log time so the model stays positive and errors are relative.
    beta, means, scales = model
    z = [(v - means[j]) / scales[j] if j else v for j, v in enumerate(x)]
    return math.exp(max(-30.0, min(30.0, sum(a * b for a, b in zip(beta, z)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="Results")
    ap.add_argument("--out", default="model/predictions.csv")
    args = ap.parse_args()
    rows = read_rows(args.results)
    groups = {}
    for row in rows:
        groups.setdefault((row["case"], row["method"]), []).append(row)

    predictions = []
    for (case, method), group in sorted(groups.items()):
        sizes = sorted({int(float(r["N"])) for r in group})
        if len(sizes) < 3:
            continue
        for held_n in sizes:
            train = [r for r in group if int(float(r["N"])) != held_n]
            test = [r for r in group if int(float(r["N"])) == held_n]
            if len(train) < 5:
                continue
            xs = [features(r) for r in train]
            for row in test:
                x = features(row)
                predicted = {}
                for phase in PHASES:
                    model = solve(xs, [math.log(max(float(r[phase]), 1e-12)) for r in train])
                    predicted[phase] = predict(model, x)
                observed_total = float(row["total_us"])
                predicted_total = sum(predicted[p] for p in PHASES)
                predictions.append({
                    "source": row["_source"], "case": case, "method": method,
                    "N": row["N"], "P": row["P"], "host": row.get("host", ""),
                    "nodes": row.get("nodes", ""),
                    **{f"observed_{p}": row[p] for p in PHASES},
                    **{f"predicted_{p}": f"{predicted[p]:.6g}" for p in PHASES},
                    "observed_total_us": row["total_us"],
                    "predicted_total_us": f"{predicted_total:.6g}",
                })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if predictions:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)

    def ape(observed, predicted):
        observed = float(observed)
        return abs(float(predicted) - observed) / max(abs(observed), 1e-9) * 100

    errs = [ape(r["observed_total_us"], r["predicted_total_us"]) for r in predictions]
    print(f"rows={len(rows)}; held-out predictions={len(predictions)}; groups={len(groups)}")
    if errs:
        print(f"total-time absolute percentage error: median={statistics.median(errs):.1f}% "
              f"p90={sorted(errs)[math.ceil(.9 * len(errs)) - 1]:.1f}%")
        for phase in (*PHASES, "total_us"):
            e = [ape(r[f"observed_{phase}" if phase != "total_us" else "observed_total_us"],
                     r[f"predicted_{phase}" if phase != "total_us" else "predicted_total_us"])
                 for r in predictions]
            print(f"{phase}: median APE={statistics.median(e):.1f}%")
    hosts = sorted({r.get("host", "") for r in rows if r.get("host")})
    builds = sorted({r.get("build", "") for r in rows if r.get("build")})
    nodes = sorted({r.get("nodes", "") for r in rows if r.get("nodes")})
    print(f"scope: nodes={','.join(nodes) or 'not recorded'}; hosts={','.join(hosts) or 'not recorded'}")
    print(f"builds: {'; '.join(builds) or 'not recorded'}")
    if len(nodes) == 1 and nodes[0] == "1":
        print("validation: single-node only; no cross-CPU or multi-node validation")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
