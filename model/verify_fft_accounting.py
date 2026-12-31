#!/usr/bin/env python3
"""Check that FFT summary and stage CSV files describe the same operations."""
import csv


def find_summary(path, case, method, p, n):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r.get("correct") == "yes"
                and r["case"] == case
                and r["method"] == method
                and r["P"] == str(p)
                and r["N"] == str(n)]
    return rows


print("FFT summary vs stage checks")

# T9: summary and stage files for one slab FFT configuration.
summary = find_summary("Results/T9.csv", "fft_slab_fwd", "ours-alltoallv", 16, 512)
with open("Results/T9_stages.csv", newline="") as f:
    stages = [r for r in csv.DictReader(f)
              if r["case"] == "fft_slab_fwd"
              and r["method"] == "ours-alltoallv"
              and r["P"] == "16"
              and r["Nx"] == "512"]
print("T9 slab P=16 N=512:")
for r in summary[:3]:
    phase_sum = float(r["pack_us"])+float(r["exchange_us"])+float(r["unpack_us"])
    print(f"  summary row: pack+exchange+unpack={phase_sum:.1f} us, total={float(r['total_us']):.1f} us")
for r in stages:
    fft1 = float(r["fft1_us"] or 0)
    tr1 = float(r["tr1_us"] or 0)
    fft2 = float(r["fft2_us"] or 0)
    print(f"  stage row: fft1={fft1:.1f} us, tr1={tr1:.1f} us, fft2={fft2:.1f} us, total={float(r['total_us']):.1f} us")

# T10: stage tr1 exactly identifies the transpose exchange stage.
summary = find_summary("Results/T10.csv", "fft_slab_fwd", "ours-alltoallw", 16, 512)
with open("Results/T10_stages.csv", newline="") as f:
    stages = [r for r in csv.DictReader(f)
              if r["case"] == "fft_slab_fwd"
              and r["method"] == "ours-alltoallw"
              and r["P"] == "16"
              and r["Nx"] == "512"]
print("T10 slab P=16 N=512:")
for r in summary:
    print(f"  summary: exchange={float(r['exchange_us']):.1f} us, pack+exchange+unpack={float(r['pack_us'])+float(r['exchange_us'])+float(r['unpack_us']):.1f} us, total={float(r['total_us']):.1f} us")
for r in stages:
    print(f"  stage: fft1={float(r['fft1_us'] or 0):.1f} us, tr1={float(r['tr1_us'] or 0):.1f} us, fft2={float(r['fft2_us'] or 0):.1f} us, total={float(r['total_us']):.1f} us")

# T12: the stage CSV explicitly separates copy, FFT, transpose, and full FFT total.
with open("Results/T12_fft_stages.csv", newline="") as f:
    stages = [r for r in csv.DictReader(f)
              if r["P"] == "16" and r["Nx"] == "512"]
print("T12 FFT P=16 N=512:")
for r in stages:
    if r["method"] == "alltoallv" and r["version"] == "partitioned":
        print(f"  split={r['split']}: copy={r['copy_us']} us, before={r['first_stage_us']} us, transpose={r['transpose_us']} us, after={r['second_stage_us']} us, total={r['total_us']} us")
