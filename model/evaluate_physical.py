#!/usr/bin/env python3
"""Physical-model evaluator for M1-M3 redistribution measurements.

Reconstructs per-rank send/receive boxes from layout geometry, then fits
non-negative additive terms for run overhead, same-socket, cross-socket,
node-memory, and QPI traffic.  No NumPy or SciPy is required.
"""
import csv
import glob
import math
import os
import statistics

ELEMENT_BYTES = 16
PHASES = ("pack_us", "exchange_us", "unpack_us")
CORE_CASES = {
    "slab_zy", "slab_zx", "pencil_xy", "ypencil_zpencil",
    "block_xpencil", "block_zslab", "slab_xpencil",
}


def parse_grid(value):
    if not value or value == "root":
        return None
    return tuple(int(x) for x in value.split("x"))


def slab_box(dims, ranks, rank, axis):
    box = [0, dims[0], 0, dims[1], 0, dims[2]]
    extent = dims[axis] // ranks
    box[2 * axis] = rank * extent
    box[2 * axis + 1] = (rank + 1) * extent
    return tuple(box)


def block_box(dims, grid, rank):
    gx, gy, gz = grid
    rx = rank % gx
    ry = (rank // gx) % gy
    rz = rank // (gx * gy)
    nx, ny, nz = dims[0] // gx, dims[1] // gy, dims[2] // gz
    return (rx * nx, (rx + 1) * nx, ry * ny, (ry + 1) * ny,
            rz * nz, (rz + 1) * nz)


def pencil_box(dims, grid, rank, layout):
    p0, p1 = grid
    a = rank % p0
    b = rank // p0
    na = dims[0] // p0
    ny_first = dims[1] // p0
    ny_second = dims[1] // p1
    nc = dims[2] // p1
    if layout == 0:
        return (0, dims[0], a * ny_first, (a + 1) * ny_first,
                b * nc, (b + 1) * nc)
    if layout == 1:
        return (a * na, (a + 1) * na, 0, dims[1], b * nc, (b + 1) * nc)
    return (a * na, (a + 1) * na, b * ny_second, (b + 1) * ny_second,
            0, dims[2])


def intersect(a, b):
    return (max(a[0], b[0]), min(a[1], b[1]),
            max(a[2], b[2]), min(a[3], b[3]),
            max(a[4], b[4]), min(a[5], b[5]))


def box_elements(box):
    return max(0, box[1] - box[0]) * max(0, box[3] - box[2]) * max(0, box[5] - box[4])


def socket(rank, ranks):
    return 0 if ranks == 1 or rank < ranks // 2 else 1


def reconstruct(row):
    P = int(row["P"])
    dims = (int(row["Nx"]), int(row["Ny"]), int(row["Nz"]))
    case = row["case"]
    from_grid = parse_grid(row["from_grid"])
    to_grid = parse_grid(row["to_grid"])
    src = [None] * P
    dst = [None] * P

    for rank in range(P):
        if case == "slab_zy":
            src[rank], dst[rank] = slab_box(dims, P, rank, 2), slab_box(dims, P, rank, 1)
        elif case == "slab_zx":
            src[rank], dst[rank] = slab_box(dims, P, rank, 2), slab_box(dims, P, rank, 0)
        elif case == "pencil_xy":
            src[rank], dst[rank] = pencil_box(dims, from_grid, rank, 0), pencil_box(dims, to_grid, rank, 1)
        elif case == "ypencil_zpencil":
            src[rank], dst[rank] = pencil_box(dims, from_grid, rank, 1), pencil_box(dims, to_grid, rank, 2)
        elif case == "block_xpencil":
            src[rank], dst[rank] = block_box(dims, from_grid, rank), pencil_box(dims, to_grid, rank, 0)
        elif case == "block_zslab":
            src[rank], dst[rank] = block_box(dims, from_grid, rank), slab_box(dims, P, rank, 2)
        elif case == "slab_xpencil":
            src[rank], dst[rank] = slab_box(dims, P, rank, 2), pencil_box(dims, to_grid, rank, 0)
        else:
            return None

    rank_stats = []
    cross_01 = cross_10 = 0
    for rank in range(P):
        if case == "pencil_xy":
            peers = [p for p in range(P) if p // from_grid[0] == rank // from_grid[0]]
        elif case == "ypencil_zpencil":
            peers = [p for p in range(P) if p % from_grid[0] == rank % from_grid[0]]
        else:
            peers = list(range(P))

        send_boxes = [intersect(src[rank], dst[p]) for p in peers]
        receive_boxes = [intersect(src[p], dst[rank]) for p in peers]
        send_counts = [box_elements(b) for b in send_boxes]
        receive_counts = [box_elements(b) for b in receive_boxes]

        own_send = src[rank]
        own_receive = dst[rank]
        strided_send_runs = 0
        strided_receive_runs = 0
        strided_send_bytes = 0
        strided_receive_bytes = 0
        for box, count in zip(send_boxes, send_counts):
            if count and box[1] - box[0] < own_send[1] - own_send[0]:
                strided_send_runs += (box[3] - box[2]) * (box[5] - box[4])
                strided_send_bytes += count * ELEMENT_BYTES
        for box, count in zip(receive_boxes, receive_counts):
            if count and box[1] - box[0] < own_receive[1] - own_receive[0]:
                strided_receive_runs += (box[3] - box[2]) * (box[5] - box[4])
                strided_receive_bytes += count * ELEMENT_BYTES

        self_bytes = same_bytes = cross_bytes = 0
        same_messages = cross_messages = self_messages = 0
        local_socket = socket(rank, P)
        for peer, send_count in zip(peers, send_counts):
            if send_count == 0:
                continue
            bytes_sent = send_count * ELEMENT_BYTES
            if peer == rank:
                self_bytes += bytes_sent
                self_messages += 1
            elif socket(peer, P) == local_socket:
                same_bytes += bytes_sent
                same_messages += 1
            else:
                cross_bytes += bytes_sent
                cross_messages += 1
                if local_socket == 0:
                    cross_01 += bytes_sent
                else:
                    cross_10 += bytes_sent

        pack_bytes = sum(send_counts) * ELEMENT_BYTES
        unpack_bytes = sum(receive_counts) * ELEMENT_BYTES
        rank_stats.append({
            "pack_bytes": pack_bytes,
            "unpack_bytes": unpack_bytes,
            "strided_send_runs": strided_send_runs,
            "strided_receive_runs": strided_receive_runs,
            "strided_send_bytes": strided_send_bytes,
            "strided_receive_bytes": strided_receive_bytes,
            "self_bytes": self_bytes,
            "same_bytes": same_bytes,
            "cross_bytes": cross_bytes,
            "same_messages": same_messages,
            "cross_messages": cross_messages,
            "self_messages": self_messages,
            "remote_send_bytes": same_bytes + cross_bytes,
            "remote_messages": same_messages + cross_messages,
            "total_send_bytes": pack_bytes,
            "total_receive_bytes": unpack_bytes,
        })

    qpi = max(cross_01, cross_10)
    return rank_stats, qpi


def load_rows(results_dir="Results"):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "[SPBX]*.csv"))):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if not {"case", "method", "N", "P", "pack_us", "exchange_us", "unpack_us", "total_us"} <= set(reader.fieldnames or []):
                continue
            for row in reader:
                if row.get("correct") != "yes" or row["case"] not in CORE_CASES:
                    continue
                if row["method"] not in ("alltoallv", "p2p", "alltoallw"):
                    continue
                try:
                    for key in ("N", "P", "pack_us", "exchange_us", "unpack_us", "total_us"):
                        float(row[key])
                except (KeyError, TypeError, ValueError):
                    continue
                geometry = reconstruct(row)
                if geometry is None:
                    continue
                row["_geometry"] = geometry
                row["_source"] = os.path.basename(path)
                rows.append(row)
    return rows


def fit_relative_nnls(features, targets, iterations=500):
    """Coordinate-descent non-negative least squares in relative-error mode."""
    n_features = len(features[0])
    scales = []
    for j in range(n_features):
        scale = math.sqrt(sum((row[j] / max(target, 1e-9)) ** 2
                              for row, target in zip(features, targets)))
        scales.append(scale if scale > 1e-12 else 1.0)

    gram = [[0.0] * n_features for _ in range(n_features)]
    rhs = [0.0] * n_features
    for row, target in zip(features, targets):
        z = [row[j] / scales[j] / max(target, 1e-9) for j in range(n_features)]
        for i in range(n_features):
            if z[i] == 0:
                continue
            rhs[i] += z[i]
            for j in range(i, n_features):
                gram[i][j] += z[i] * z[j]
    for i in range(n_features):
        for j in range(i):
            gram[i][j] = gram[j][i]

    beta_scaled = [0.0] * n_features
    for _ in range(iterations):
        for i in range(n_features):
            if gram[i][i] <= 1e-30:
                beta_scaled[i] = 0.0
                continue
            residual_rhs = rhs[i] - sum(gram[i][j] * beta_scaled[j]
                                        for j in range(n_features) if j != i)
            beta_scaled[i] = max(0.0, residual_rhs / gram[i][i])
    return [beta_scaled[j] / scales[j] for j in range(n_features)]


def pack_features(row, phase):
    P = int(row["P"])
    stats, _ = row["_geometry"]
    bottleneck = max(stats, key=lambda s: s["pack_bytes"] if phase == "pack_us" else s["unpack_bytes"])
    if phase == "pack_us":
        bytes_moved = bottleneck["pack_bytes"]
        runs = bottleneck["strided_send_runs"]
    else:
        bytes_moved = bottleneck["unpack_bytes"]
        runs = bottleneck["strided_receive_runs"]
    return [1.0, float(runs), float(bytes_moved), float(P * bytes_moved)]


def exchange_features(row):
    P = int(row["P"])
    stats, qpi = row["_geometry"]
    bottleneck = max(stats, key=lambda s: s["same_bytes"] + s["cross_bytes"] + s["self_bytes"])
    total_bytes = bottleneck["self_bytes"] + bottleneck["same_bytes"] + bottleneck["cross_bytes"]
    if row["method"] == "alltoallw":
        return [1.0,
                float(bottleneck["same_messages"]),
                float(bottleneck["cross_messages"]),
                float(bottleneck["strided_send_runs"] + bottleneck["strided_receive_runs"]),
                float(bottleneck["self_bytes"]),
                float(bottleneck["same_bytes"]),
                float(bottleneck["cross_bytes"]),
                float(P * total_bytes),
                float(qpi)]
    return [1.0,
            float(bottleneck["same_messages"]),
            float(bottleneck["cross_messages"]),
            float(bottleneck["self_bytes"]),
            float(bottleneck["same_bytes"]),
            float(bottleneck["cross_bytes"]),
            float(P * total_bytes),
            float(qpi)]


def predict_dot(beta, features):
    return sum(a * b for a, b in zip(beta, features))


def ape(observed, predicted):
    observed = float(observed)
    return abs(predicted - observed) / max(abs(observed), 1e-9) * 100


def summary(name, observed, predicted, floor_us=0.0):
    pairs = [(float(o), float(p)) for o, p in zip(observed, predicted)
             if float(o) >= floor_us]
    excluded = len(observed) - len(pairs)
    errors = sorted(ape(o, p) for o, p in pairs)
    absolute_errors = sorted(abs(p - o) for o, p in pairs)
    med = statistics.median(errors)
    p90 = errors[math.ceil(0.90 * len(errors)) - 1]
    p95 = errors[math.ceil(0.95 * len(errors)) - 1]
    abs_med = statistics.median(absolute_errors)
    abs_p90 = absolute_errors[math.ceil(0.90 * len(absolute_errors)) - 1]
    floor_text = f" floor={floor_us:g}us excl={excluded}" if floor_us else ""
    print(f"{name:28s} n={len(errors):4d}{floor_text} "
          f"median={med:6.1f}% p90={p90:6.1f}% p95={p95:6.1f}% "
          f"abs_median={abs_med:8.1f}us abs_p90={abs_p90:8.1f}us")


def fit_phase(rows, phase):
    if phase in ("pack_us", "unpack_us"):
        x = [pack_features(r, phase) for r in rows]
    else:
        x = [exchange_features(r) for r in rows]
    y = [float(r[phase]) for r in rows]
    return fit_relative_nnls(x, y)


def predict_row(row, beta_pack, beta_exchange, beta_unpack):
    method = row["method"]
    if method == "alltoallw":
        exchange = predict_dot(beta_exchange[method], exchange_features(row))
        return exchange, 0.0, exchange, 0.0
    pack = predict_dot(beta_pack, pack_features(row, "pack_us"))
    exchange = predict_dot(beta_exchange[method], exchange_features(row))
    unpack = predict_dot(beta_unpack, pack_features(row, "unpack_us"))
    return pack + exchange + unpack, pack, exchange, unpack


def cross_validation(rows, split):
    groups = sorted({split(r) for r in rows})
    phase_observed = {p: [] for p in PHASES}
    phase_predicted = {p: [] for p in PHASES}
    total_observed = []
    total_predicted = []
    prediction_rows = []

    for held in groups:
        train = [r for r in rows if split(r) != held]
        test = [r for r in rows if split(r) == held]
        if not train or not test:
            continue

        beta_pack = fit_phase([r for r in train if r["method"] != "alltoallw"], "pack_us")
        beta_unpack = fit_phase([r for r in train if r["method"] != "alltoallw"], "unpack_us")
        beta_exchange = {
            method: fit_phase([r for r in train if r["method"] == method], "exchange_us")
            for method in ("alltoallv", "p2p", "alltoallw")
        }

        for row in test:
            total, pack, exchange, unpack = predict_row(row, beta_pack, beta_exchange, beta_unpack)
            for phase, predicted in (("pack_us", pack), ("exchange_us", exchange), ("unpack_us", unpack)):
                if float(row[phase]) <= 0.0:
                    continue
                phase_observed[phase].append(float(row[phase]))
                phase_predicted[phase].append(predicted)
            total_observed.append(float(row["total_us"]))
            total_predicted.append(total)
            prediction_rows.append({
                "source": row["_source"], "case": row["case"], "method": row["method"],
                "N": row["N"], "P": row["P"], "host": row.get("host", ""),
                "observed_pack_us": row["pack_us"], "observed_exchange_us": row["exchange_us"],
                "observed_unpack_us": row["unpack_us"], "observed_total_us": row["total_us"],
                "predicted_pack_us": f"{pack:.6g}", "predicted_exchange_us": f"{exchange:.6g}",
                "predicted_unpack_us": f"{unpack:.6g}", "predicted_total_us": f"{total:.6g}",
            })

    print("held-out split:", getattr(split, "__name__", "custom"))
    summary("total_us", total_observed, total_predicted)
    for phase in PHASES:
        floor_us = 1.0 if phase in ("pack_us", "unpack_us") else 0.0
        summary(phase, phase_observed[phase], phase_predicted[phase], floor_us)
    return total_observed, total_predicted, prediction_rows


def fit_full(rows):
    beta_pack = fit_phase([r for r in rows if r["method"] != "alltoallw"], "pack_us")
    beta_unpack = fit_phase([r for r in rows if r["method"] != "alltoallw"], "unpack_us")
    beta_exchange = {
        method: fit_phase([r for r in rows if r["method"] == method], "exchange_us")
        for method in ("alltoallv", "p2p", "alltoallw")
    }
    return beta_pack, beta_exchange, beta_unpack


def verify_geometry(rows):
    mismatches = []
    checked = 0
    for row in rows:
        stats, _ = row["_geometry"]
        max_bytes = max(s["remote_send_bytes"] for s in stats)
        max_messages = max(s["remote_messages"] for s in stats)
        checked += 1
        if max_bytes != int(row["max_bytes_per_rank"]):
            mismatches.append((row["_source"], row["case"], row["P"], row["N"], max_bytes, row["max_bytes_per_rank"]))
        if max_messages != int(row["max_msgs_per_rank"]):
            mismatches.append((row["_source"], row["case"], row["P"], row["N"], max_messages, row["max_msgs_per_rank"]))
    print(f"geometry verification: checked={checked} mismatches={len(mismatches)}")
    for mismatch in mismatches[:5]:
        print("  mismatch:", mismatch)


def main():
    rows = load_rows("Results")
    print(f"physical-model rows={len(rows)}")
    verify_geometry(rows)

    _, _, leave_n_predictions = cross_validation(rows, lambda r: int(r["N"]))
    cross_validation(rows, lambda r: r["case"])
    cross_validation(rows, lambda r: int(r["P"]))

    if leave_n_predictions:
        os.makedirs("model", exist_ok=True)
        with open("model/physical_predictions.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(leave_n_predictions[0]))
            writer.writeheader()
            writer.writerows(leave_n_predictions)
        print("wrote model/physical_predictions.csv")

    beta_pack, beta_exchange, beta_unpack = fit_full(rows)
    print("fitted coefficients")
    print("  pack:", [f"{v:.6g}" for v in beta_pack])
    for method, beta in beta_exchange.items():
        print(f"  exchange {method}:", [f"{v:.6g}" for v in beta])
    print("  unpack:", [f"{v:.6g}" for v in beta_unpack])


if __name__ == "__main__":
    main()
