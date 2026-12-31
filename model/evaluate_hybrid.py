#!/usr/bin/env python3
"""Hybrid model: exact-geometry exchange plus empirical pack/unpack fits.

This uses the same 2,106 M1-M3 rows and same leave-one-N/case/P protocol as
model/evaluate_physical.py.  It preserves physical exchange terms while avoiding
small-size pack/unpack extrapolation from an additive physical fit.
"""
import csv
import math
import os
import statistics

from evaluate_physical import (
    load_rows,
    fit_relative_nnls,
    exchange_features,
    predict_dot,
    ape,
)


def empirical_features(row):
    ranks = float(row["P"])
    log_n = math.log(max(1.0, float(row["N"])))
    log_p = math.log(max(1.0, ranks))
    pr = max(1.0, float(row.get("pr", 1) or 1))
    pc = max(1.0, float(row.get("pc", 1) or 1))
    log_aspect = math.log(pr / pc)
    log_bytes = math.log(max(1.0, float(row["max_bytes_per_rank"])))
    log_messages = math.log(max(1.0, float(row["max_msgs_per_rank"])))
    return [1.0, log_n, log_p, log_n * log_p, log_aspect,
            log_bytes, log_messages, log_bytes * log_p,
            max(0.0, log_bytes - math.log(1024.0 * 1024.0))]


def ridge_solve(features, targets):
    n = len(features[0])
    means = [0.0] + [sum(row[j] for row in features) / len(features)
                     for j in range(1, n)]
    scales = [1.0] + [max(1e-8, math.sqrt(sum((row[j] - means[j]) ** 2
                                                 for row in features) / len(features)))
                      for j in range(1, n)]
    z = [[(value - means[j]) / scales[j] if j else value
          for j, value in enumerate(row)] for row in features]
    aug = [[sum(row[i] * row[j] for row in z) + (1e-3 if i == j and i else 0.0)
            for j in range(n)] + [sum(row[i] * y for row, y in zip(z, targets))]
           for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-14:
            continue
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            scale = aug[row][col]
            aug[row] = [x - scale * y for x, y in zip(aug[row], aug[col])]
    beta = [aug[i][-1] for i in range(n)]
    return beta, means, scales


def empirical_predict(model, row):
    beta, means, scales = model
    x = empirical_features(row)
    z = [(value - means[j]) / scales[j] if j else value
         for j, value in enumerate(x)]
    log_prediction = sum(a * b for a, b in zip(beta, z))
    return math.exp(max(-30.0, min(30.0, log_prediction)))


def quantile(values, q):
    values = sorted(values)
    return values[math.ceil(q * len(values)) - 1]


def cross_validation(rows, split, pool_kind="case-method"):
    groups = sorted({split(r) for r in rows})
    totals_observed = []
    totals_predicted = []
    phases = {p: [] for p in ("pack_us", "exchange_us", "unpack_us")}
    predictions = []

    for held in groups:
        train = [r for r in rows if split(r) != held]
        test = [r for r in rows if split(r) == held]
        if not train or not test:
            continue

        # Exact-geometry exchange coefficients, separate by method.
        exchange_beta = {}
        for method in ("alltoallv", "p2p", "alltoallw"):
            method_train = [r for r in train if r["method"] == method]
            if not method_train:
                continue
            x = [exchange_features(r) for r in method_train]
            y = [float(r["exchange_us"]) for r in method_train]
            exchange_beta[method] = fit_relative_nnls(x, y)

        # Empirical pack/unpack coefficients. Leave-N-out keeps case/method
        # locality. Leave-case-out and leave-P-out pool by method/P.
        pack_models = {}
        unpack_models = {}
        if pool_kind == "case-method":
            key_for = lambda r: (r["case"], r["method"])
        elif pool_kind == "method-P":
            key_for = lambda r: (r["method"], int(r["P"]))
        else:
            key_for = lambda r: r["method"]

        keys = {key_for(r) for r in train}
        for key in keys:
            if pool_kind == "case-method":
                group = [r for r in train if (r["case"], r["method"]) == key]
            elif pool_kind == "method-P":
                group = [r for r in train if (r["method"], int(r["P"])) == key]
            else:
                group = [r for r in train if r["method"] == key]
            if len(group) < 5:
                continue
            xs = [empirical_features(r) for r in group]
            pack_models[key] = ridge_solve(xs, [math.log(max(float(r["pack_us"]), 1e-12)) for r in group])
            unpack_models[key] = ridge_solve(xs, [math.log(max(float(r["unpack_us"]), 1e-12)) for r in group])

        for row in test:
            key = key_for(row)
            if row["method"] == "alltoallw":
                pack = 0.0
                unpack = 0.0
            else:
                pack = empirical_predict(pack_models[key], row) if key in pack_models else 0.0
                unpack = empirical_predict(unpack_models[key], row) if key in unpack_models else 0.0
            exchange = predict_dot(exchange_beta[row["method"]], exchange_features(row))
            total = pack + exchange + unpack

            totals_observed.append(float(row["total_us"]))
            totals_predicted.append(total)
            for phase, observed, predicted in (
                ("pack_us", float(row["pack_us"]), pack),
                ("exchange_us", float(row["exchange_us"]), exchange),
                ("unpack_us", float(row["unpack_us"]), unpack),
            ):
                if observed > 0:
                    phases[phase].append((observed, predicted))

            predictions.append({
                "source": row["_source"], "case": row["case"], "method": row["method"],
                "N": row["N"], "P": row["P"],
                "observed_pack_us": row["pack_us"],
                "observed_exchange_us": row["exchange_us"],
                "observed_unpack_us": row["unpack_us"],
                "observed_total_us": row["total_us"],
                "predicted_pack_us": f"{pack:.6g}",
                "predicted_exchange_us": f"{exchange:.6g}",
                "predicted_unpack_us": f"{unpack:.6g}",
                "predicted_total_us": f"{total:.6g}",
            })

    return totals_observed, totals_predicted, phases, predictions


def print_summary(name, observed, predicted):
    errors = [ape(o, p) for o, p in zip(observed, predicted)]
    absolute = [abs(p - o) for o, p in zip(observed, predicted)]
    print(f"{name:18s} n={len(errors):4d} APE median={statistics.median(errors):6.1f}% "
          f"p90={quantile(errors, .90):6.1f}% abs median={statistics.median(absolute):9.1f} us")


def main():
    from evaluate_physical import load_rows
    rows = load_rows("Results")

    for label, split, pool_kind in (("leave-N-out", lambda r: int(r["N"]), "case-method"),
                                     ("leave-case-out", lambda r: r["case"], "method"),
                                     ("leave-P-out", lambda r: int(r["P"]), "method")):
        observed_total, predicted_total, phases, predictions = cross_validation(rows, split, pool_kind)
        print(label)
        print_summary("total_us", observed_total, predicted_total)
        for phase in ("pack_us", "exchange_us", "unpack_us"):
            vals = phases[phase]
            print_summary(phase,
                          [o for o, p in vals],
                          [p for o, p in vals])

        if label == "leave-N-out":
            os.makedirs("model", exist_ok=True)
            with open("model/hybrid_predictions.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
                writer.writeheader()
                writer.writerows(predictions)
            print("wrote model/hybrid_predictions.csv")


if __name__ == "__main__":
    main()
