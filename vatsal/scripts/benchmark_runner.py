#!/usr/bin/env python3
"""
benchmark_runner.py - Automated Runner, Sweeper & Plotter for DPHPC Tensor Redistribution Benchmarks.

Runs benchmarks (S01, S02, S03, S04), sweeps over grid dimensions N and process counts P,
parses standard output, computes/extracts median timing metrics, exports results to CSV,
and generates publication-quality plots (N-sweeps, P-sweeps / strong scaling, speedup, bandwidth).

Usage Examples:
    # Basic run with defaults (N=[128, 256], P=16):
    python scripts/benchmark_runner.py

    # Sweep both N and P:
    python scripts/benchmark_runner.py --cases S01 S03 --n-list 64 128 256 --p 2 4 8 16

    # Generate plots from an existing CSV without rerunning benchmarks:
    python scripts/benchmark_runner.py --plot-only results/benchmark_results.csv
"""

import argparse
import subprocess
import re
import csv
import sys
import os
from collections import defaultdict

# Project layout: vatsal/{src,bin,scripts,results}; this file lives in scripts/
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(ROOT_DIR, "bin")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

BENCHMARK_BINARIES = {
    "S01": {"bin": os.path.join(BIN_DIR, "s01_slab_z_to_y"), "method": "M1 Alltoall(v) + manual pack", "placement": "1 node"},
    "S02": {"bin": os.path.join(BIN_DIR, "s02_slab_z_to_y"), "method": "M1 Alltoall(v) + manual pack", "placement": "Several nodes"},
    "S03": {"bin": os.path.join(BIN_DIR, "s03_slab_z_to_y"), "method": "M2 Isend/Irecv + manual pack", "placement": "1 node"},
    "S04": {"bin": os.path.join(BIN_DIR, "s04_slab_z_to_y"), "method": "M2 Isend/Irecv + manual pack", "placement": "Several nodes"},
    "G01": {"bin": os.path.join(BIN_DIR, "g01_slab_z_to_y"), "method": "M1 Alltoall + GPU pack/unpack", "placement": "1 node (GPU)"},
    "G02": {"bin": os.path.join(BIN_DIR, "g02_slab_z_to_y"), "method": "M1 Alltoall + GPU pack/unpack", "placement": "Several nodes (GPU)"},
    "G03": {"bin": os.path.join(BIN_DIR, "g03_slab_z_to_y"), "method": "M2 Isend/Irecv + GPU pack/unpack", "placement": "1 node (GPU)"},
    "G04": {"bin": os.path.join(BIN_DIR, "g04_slab_z_to_y"), "method": "M2 Isend/Irecv + GPU pack/unpack", "placement": "Several nodes (GPU)"},
}

CASE_COLORS = {
    "S01": "#1f77b4",  # Blue
    "S02": "#ff7f0e",  # Orange
    "S03": "#2ca02c",  # Green
    "S04": "#d62728",  # Red
    "G01": "#9467bd",  # Purple
    "G02": "#8c564b",  # Brown
    "G03": "#e377c2",  # Pink
    "G04": "#7f7f7f",  # Gray
}

CASE_MARKERS = {
    "S01": "o",
    "S02": "s",
    "S03": "^",
    "S04": "D",
    "G01": "v",
    "G02": "P",
    "G03": "X",
    "G04": "*",
}


def parse_benchmark_output(output_text):
    """Extract metrics from the benchmark executable stdout."""
    res = {}
    patterns = {
        "p": r"Processes \(P\)\s*:\s*(\d+)",
        "n": r"Grid Dimension \(N\)\s*:\s*(\d+)",
        "total_mb": r"Total Tensor Size\s*:\s*([\d\.]+)\s*MB",
        "pack_us": r"Median Pack Time\s*:\s*([\d\.]+)\s*µs",
        "comm_us": r"Median Exchange Time\s*:\s*([\d\.]+)\s*µs",
        "unpack_us": r"Median Unpack Time\s*:\s*([\d\.]+)\s*µs",
        "total_us": r"Median Total Time\s*:\s*([\d\.]+)\s*µs",
        "bw_gbps": r"Effective Exchange BW\s*:\s*([\d\.]+)\s*GB/s",
        "verified": r"\[Verification\]\s*(PASSED|FAILED)",
    }

    for key, pat in patterns.items():
        match = re.search(pat, output_text)
        if match:
            res[key] = match.group(1)
        else:
            res[key] = "N/A"

    return res


def run_single(case_id, n, p, iter_count=30, warmup=10):
    case_info = BENCHMARK_BINARIES[case_id]
    binary = case_info["bin"]

    if not os.path.isfile(binary):
        print(f"[WARN] Binary {binary} not found. Trying to compile via make...")
        subprocess.run(["make", "-C", ROOT_DIR, os.path.relpath(binary, ROOT_DIR)], check=False)

    # --oversubscribe: Open MPI miscounts Slurm slots and refuses to launch without it
    # btl_vader_single_copy_mechanism none: CMA is blocked on the cluster (ptrace_scope=2)
    cmd = ["mpirun", "--oversubscribe", "--mca", "btl_vader_single_copy_mechanism", "none",
           "-np", str(p), binary, "-N", str(n), "-iter", str(iter_count), "-warmup", str(warmup), "-check"]
    print(f"[RUN] {' '.join(cmd)}")

    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        metrics = parse_benchmark_output(proc.stdout)
        metrics["case_id"] = case_id
        metrics["method"] = case_info["method"]
        metrics["placement"] = case_info["placement"]
        metrics["status"] = "Success" if metrics.get("verified") == "PASSED" else "Failed/Unverified"
        return metrics
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Execution failed for {case_id} (N={n}, P={p}):\n{e.output}")
        return {
            "case_id": case_id,
            "method": case_info["method"],
            "placement": case_info["placement"],
            "n": str(n),
            "p": str(p),
            "comm_us": "ERROR",
            "pack_us": "ERROR",
            "unpack_us": "ERROR",
            "total_us": "ERROR",
            "bw_gbps": "ERROR",
            "status": "Crashed",
        }


def load_results_from_csv(csv_path):
    """Load and parse CSV data into numerical dictionaries."""
    data = []
    if not os.path.isfile(csv_path):
        print(f"[WARN] CSV file {csv_path} does not exist.")
        return data

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                row["n"] = int(row["n"])
                row["p"] = int(row["p"])
                row["comm_us"] = float(row["comm_us"])
                row["pack_us"] = float(row["pack_us"])
                row["unpack_us"] = float(row["unpack_us"])
                row["total_us"] = float(row["total_us"])
                row["bw_gbps"] = float(row["bw_gbps"])
                data.append(row)
            except (ValueError, KeyError):
                # Skip invalid or incomplete rows (e.g. Crashed/ERROR)
                continue
    return data


def generate_plots(csv_path, plot_dir="plots"):
    """Generate comprehensive plots for N sweeps, P sweeps, speedup, bandwidth, and breakdowns."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"\n[WARN] matplotlib is not installed in this Python environment: {e}")
        print("[INFO] To enable plot generation here, install matplotlib:")
        print("         pip install matplotlib")
        print("       (or on clusters without root: pip install --user matplotlib)")
        print(f"\n[TIP] Alternatively, run the plotting step on your local machine using the generated CSV:")
        print(f"         python scripts/benchmark_runner.py --plot-only {csv_path} --plot-dir {plot_dir}\n")
        return

    data = load_results_from_csv(csv_path)
    if not data:
        print(f"[WARN] No valid numeric benchmark data found in {csv_path} to plot.")
        return

    os.makedirs(plot_dir, exist_ok=True)

    # Collect distinct dimensions and cases
    all_n = sorted(list({r["n"] for r in data}))
    all_p = sorted(list({r["p"] for r in data}))
    all_cases = sorted(list({r["case_id"] for r in data}))

    print(f"[PLOT] Generating graphs in '{plot_dir}/' for N={all_n}, P={all_p}, Cases={all_cases}...")

    # Organize data: dict[(case, n, p)] -> row
    lookup = {}
    for r in data:
        lookup[(r["case_id"], r["n"], r["p"])] = r

    # -------------------------------------------------------------
    # 1. N-SWEEP PLOTS: Time vs N & Bandwidth vs N (for each P)
    # -------------------------------------------------------------
    if len(all_n) >= 2:
        # Plot 1A: Total Time vs N
        fig, axes = plt.subplots(1, len(all_p), figsize=(6 * len(all_p), 5), squeeze=False)
        for idx, p in enumerate(all_p):
            ax = axes[0][idx]
            for case in all_cases:
                x_vals = [n for n in all_n if (case, n, p) in lookup]
                y_vals = [lookup[(case, n, p)]["total_us"] / 1000.0 for n in x_vals]  # convert to ms
                if x_vals:
                    ax.plot(
                        x_vals, y_vals,
                        marker=CASE_MARKERS.get(case, "o"),
                        color=CASE_COLORS.get(case, None),
                        linewidth=2,
                        markersize=7,
                        label=f"{case} ({lookup[(case, x_vals[0], p)]['method']})"
                    )
            ax.set_title(f"Total Time vs N (P = {p} processes)", fontsize=12, fontweight="bold")
            ax.set_xlabel("Grid Dimension N", fontsize=11)
            ax.set_ylabel("Total Median Time (ms)", fontsize=11)
            ax.set_xticks(all_n)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(fontsize=9)
        plt.tight_layout()
        out_path = os.path.join(plot_dir, "n_sweep_total_time.png")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"  -> Saved: {out_path}")

        # Plot 1B: Effective Bandwidth vs N
        fig, axes = plt.subplots(1, len(all_p), figsize=(6 * len(all_p), 5), squeeze=False)
        for idx, p in enumerate(all_p):
            ax = axes[0][idx]
            for case in all_cases:
                x_vals = [n for n in all_n if (case, n, p) in lookup]
                y_vals = [lookup[(case, n, p)]["bw_gbps"] for n in x_vals]
                if x_vals:
                    ax.plot(
                        x_vals, y_vals,
                        marker=CASE_MARKERS.get(case, "o"),
                        color=CASE_COLORS.get(case, None),
                        linewidth=2,
                        markersize=7,
                        label=f"{case} ({lookup[(case, x_vals[0], p)]['method']})"
                    )
            ax.set_title(f"Bandwidth vs N (P = {p} processes)", fontsize=12, fontweight="bold")
            ax.set_xlabel("Grid Dimension N", fontsize=11)
            ax.set_ylabel("Effective Exchange BW (GB/s)", fontsize=11)
            ax.set_xticks(all_n)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(fontsize=9)
        plt.tight_layout()
        out_path = os.path.join(plot_dir, "n_sweep_bandwidth.png")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"  -> Saved: {out_path}")

        # Plot 1C: Time Breakdown (Pack, Comm, Unpack) vs N (for max P or each P)
        for p in all_p:
            fig, ax = plt.subplots(figsize=(8, 5))
            bar_width = 0.8 / len(all_cases)
            x_indices = list(range(len(all_n)))

            for c_idx, case in enumerate(all_cases):
                pack_vals = []
                comm_vals = []
                unpack_vals = []
                valid_n_idx = []
                for n_idx, n in enumerate(all_n):
                    if (case, n, p) in lookup:
                        entry = lookup[(case, n, p)]
                        pack_vals.append(entry["pack_us"] / 1000.0)
                        comm_vals.append(entry["comm_us"] / 1000.0)
                        unpack_vals.append(entry["unpack_us"] / 1000.0)
                        valid_n_idx.append(n_idx)

                if pack_vals:
                    c_offset = (c_idx - len(all_cases) / 2.0 + 0.5) * bar_width
                    offsets = [idx + c_offset for idx in valid_n_idx]
                    pack_plus_comm = [pv + cv for pv, cv in zip(pack_vals, comm_vals)]

                    ax.bar(offsets, pack_vals, width=bar_width, label=f"{case} Pack", alpha=0.85)
                    ax.bar(offsets, comm_vals, width=bar_width, bottom=pack_vals, label=f"{case} Comm", alpha=0.85)
                    ax.bar(offsets, unpack_vals, width=bar_width, bottom=pack_plus_comm, label=f"{case} Unpack", alpha=0.85)

            ax.set_title(f"Time Breakdown vs N (P = {p})", fontsize=12, fontweight="bold")
            ax.set_xlabel("Grid Dimension N", fontsize=11)
            ax.set_ylabel("Time (ms)", fontsize=11)
            ax.set_xticks(x_indices)
            ax.set_xticklabels([f"N={n}" for n in all_n])
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")
            ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            out_path = os.path.join(plot_dir, f"time_breakdown_vs_n_p{p}.png")
            fig.savefig(out_path, dpi=300)
            plt.close(fig)
            print(f"  -> Saved: {out_path}")
    else:
        print("[INFO] N-sweep line plots skipped (need >= 2 distinct N values).")

    # -------------------------------------------------------------
    # 2. P-SWEEP PLOTS: Strong Scaling, Speedup, Bandwidth vs P
    # -------------------------------------------------------------
    if len(all_p) >= 2:
        # Plot 2A: Strong Scaling (Total Time vs P for each N)
        fig, axes = plt.subplots(1, len(all_n), figsize=(6 * len(all_n), 5), squeeze=False)
        for idx, n in enumerate(all_n):
            ax = axes[0][idx]
            for case in all_cases:
                x_vals = [p for p in all_p if (case, n, p) in lookup]
                y_vals = [lookup[(case, n, p)]["total_us"] / 1000.0 for p in x_vals]
                if x_vals:
                    ax.plot(
                        x_vals, y_vals,
                        marker=CASE_MARKERS.get(case, "o"),
                        color=CASE_COLORS.get(case, None),
                        linewidth=2,
                        markersize=7,
                        label=f"{case}"
                    )
            ax.set_title(f"Strong Scaling (N = {n})", fontsize=12, fontweight="bold")
            ax.set_xlabel("Number of Processes (P)", fontsize=11)
            ax.set_ylabel("Total Median Time (ms)", fontsize=11)
            ax.set_xticks(all_p)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(fontsize=9)
        plt.tight_layout()
        out_path = os.path.join(plot_dir, "p_sweep_strong_scaling.png")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"  -> Saved: {out_path}")

        # Plot 2B: Speedup vs P compared to Ideal Linear Speedup
        fig, axes = plt.subplots(1, len(all_n), figsize=(6 * len(all_n), 5), squeeze=False)
        for idx, n in enumerate(all_n):
            ax = axes[0][idx]
            p_min = min(all_p)
            for case in all_cases:
                x_vals = [p for p in all_p if (case, n, p) in lookup]
                if len(x_vals) >= 2 and (case, n, p_min) in lookup:
                    t_base = lookup[(case, n, p_min)]["total_us"]
                    speedup = [t_base / lookup[(case, n, p)]["total_us"] for p in x_vals]
                    ax.plot(
                        x_vals, speedup,
                        marker=CASE_MARKERS.get(case, "o"),
                        color=CASE_COLORS.get(case, None),
                        linewidth=2,
                        markersize=7,
                        label=f"{case} (Speedup)"
                    )
            # Ideal linear speedup reference line
            ideal_p = [p for p in all_p]
            ideal_speedup = [p / p_min for p in ideal_p]
            ax.plot(ideal_p, ideal_speedup, "k--", alpha=0.7, label=f"Ideal Linear (P / {p_min})")

            ax.set_title(f"Speedup vs P (N = {n}, Baseline P = {p_min})", fontsize=12, fontweight="bold")
            ax.set_xlabel("Number of Processes (P)", fontsize=11)
            ax.set_ylabel(f"Speedup relative to P={p_min}", fontsize=11)
            ax.set_xticks(all_p)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(fontsize=9)
        plt.tight_layout()
        out_path = os.path.join(plot_dir, "p_sweep_speedup.png")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"  -> Saved: {out_path}")

        # Plot 2C: Bandwidth vs P
        fig, axes = plt.subplots(1, len(all_n), figsize=(6 * len(all_n), 5), squeeze=False)
        for idx, n in enumerate(all_n):
            ax = axes[0][idx]
            for case in all_cases:
                x_vals = [p for p in all_p if (case, n, p) in lookup]
                y_vals = [lookup[(case, n, p)]["bw_gbps"] for p in x_vals]
                if x_vals:
                    ax.plot(
                        x_vals, y_vals,
                        marker=CASE_MARKERS.get(case, "o"),
                        color=CASE_COLORS.get(case, None),
                        linewidth=2,
                        markersize=7,
                        label=f"{case}"
                    )
            ax.set_title(f"Bandwidth vs P (N = {n})", fontsize=12, fontweight="bold")
            ax.set_xlabel("Number of Processes (P)", fontsize=11)
            ax.set_ylabel("Effective Exchange BW (GB/s)", fontsize=11)
            ax.set_xticks(all_p)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(fontsize=9)
        plt.tight_layout()
        out_path = os.path.join(plot_dir, "p_sweep_bandwidth.png")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"  -> Saved: {out_path}")

        # Plot 2D: Time Breakdown vs P (for each N)
        for n in all_n:
            fig, ax = plt.subplots(figsize=(8, 5))
            bar_width = 0.8 / len(all_cases)
            x_indices = list(range(len(all_p)))

            for c_idx, case in enumerate(all_cases):
                pack_vals = []
                comm_vals = []
                unpack_vals = []
                valid_p_idx = []
                for p_idx, p in enumerate(all_p):
                    if (case, n, p) in lookup:
                        entry = lookup[(case, n, p)]
                        pack_vals.append(entry["pack_us"] / 1000.0)
                        comm_vals.append(entry["comm_us"] / 1000.0)
                        unpack_vals.append(entry["unpack_us"] / 1000.0)
                        valid_p_idx.append(p_idx)

                if pack_vals:
                    c_offset = (c_idx - len(all_cases) / 2.0 + 0.5) * bar_width
                    offsets = [idx + c_offset for idx in valid_p_idx]
                    pack_plus_comm = [pv + cv for pv, cv in zip(pack_vals, comm_vals)]

                    ax.bar(offsets, pack_vals, width=bar_width, label=f"{case} Pack", alpha=0.85)
                    ax.bar(offsets, comm_vals, width=bar_width, bottom=pack_vals, label=f"{case} Comm", alpha=0.85)
                    ax.bar(offsets, unpack_vals, width=bar_width, bottom=pack_plus_comm, label=f"{case} Unpack", alpha=0.85)

            ax.set_title(f"Time Breakdown vs P (N = {n})", fontsize=12, fontweight="bold")
            ax.set_xlabel("Number of Processes (P)", fontsize=11)
            ax.set_ylabel("Time (ms)", fontsize=11)
            ax.set_xticks(x_indices)
            ax.set_xticklabels([f"P={p}" for p in all_p])
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")
            ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            out_path = os.path.join(plot_dir, f"time_breakdown_vs_p_n{n}.png")
            fig.savefig(out_path, dpi=300)
            plt.close(fig)
            print(f"  -> Saved: {out_path}")
    else:
        print("[INFO] P-sweep scaling plots skipped (need >= 2 distinct P values). Sweep --p to generate.")

    print(f"[INFO] Plot generation completed! Files saved in: {os.path.abspath(plot_dir)}")


def main():
    parser = argparse.ArgumentParser(description="DPHPC Tensor Redistribution Benchmark Runner & Plotter")
    parser.add_argument("--cases", nargs="+", default=["S01", "S03"],
                        choices=["S01", "S02", "S03", "S04", "G01", "G02", "G03", "G04"],
                        help="Benchmark cases to run (default: S01 S03)")
    parser.add_argument("--n-list", nargs="+", type=int, default=[128, 256],
                        help="List of N grid dimensions (default: 128 256)")
    parser.add_argument("--p-list", "--p", dest="p_list", nargs="+", type=int, default=[16],
                        help="List of MPI process counts P to sweep (default: 16)")
    parser.add_argument("--iter", type=int, default=30,
                        help="Number of timed iterations (default: 30)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="Number of warmup iterations (default: 10)")
    parser.add_argument("--output", default=os.path.join(RESULTS_DIR, "benchmark_results.csv"),
                        help="CSV output path (default: results/benchmark_results.csv)")
    parser.add_argument("--append", action="store_true",
                        help="Append results to existing CSV file instead of overwriting")
    parser.add_argument("--plot", action="store_true", default=True,
                        help="Generate benchmark plots automatically (default: True)")
    parser.add_argument("--no-plot", dest="plot", action="store_false",
                        help="Disable plot generation")
    parser.add_argument("--plot-dir", default=os.path.join(RESULTS_DIR, "plots"),
                        help="Directory to save generated plots (default: results/plots)")
    parser.add_argument("--plot-only", type=str, default=None,
                        help="Skip benchmark runs and only generate plots from a CSV file")

    args = parser.parse_args()

    # Fast path: plot only
    if args.plot_only:
        print(f"[INFO] Running in plot-only mode using data from '{args.plot_only}'...")
        generate_plots(args.plot_only, args.plot_dir)
        return

    results = []
    print(f"[START] Sweeping P={args.p_list}, Cases={args.cases}, N={args.n_list}")

    for p in args.p_list:
        for case_id in args.cases:
            for n in args.n_list:
                if n % p != 0:
                    print(f"[SKIP] N={n} is not divisible by P={p}")
                    continue
                res = run_single(case_id, n, p, args.iter, args.warmup)
                results.append(res)

    # Print formatted markdown table
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    header = "| ID | Method | Placement | N | P | Median Comm (µs) | Pack (µs) | Unpack (µs) | Total (µs) | BW (GB/s) | Status |"
    sep    = "|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|"
    print(header)
    print(sep)
    for r in results:
        print(f"| {r.get('case_id')} | {r.get('method')} | {r.get('placement')} | {r.get('n')} | {r.get('p')} | {r.get('comm_us')} | {r.get('pack_us')} | {r.get('unpack_us')} | {r.get('total_us')} | {r.get('bw_gbps')} | {r.get('status')} |")
    print("="*80 + "\n")

    # Save CSV
    fieldnames = ["case_id", "method", "placement", "n", "p", "comm_us", "pack_us", "unpack_us", "total_us", "bw_gbps", "status"]
    file_exists = os.path.isfile(args.output)
    write_header = not (args.append and file_exists)
    mode = "a" if args.append else "w"

    with open(args.output, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"[INFO] Results exported to {args.output}")

    # Generate plots automatically if enabled
    if args.plot:
        generate_plots(args.output, args.plot_dir)


if __name__ == "__main__":
    main()
