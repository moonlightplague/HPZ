"""Benchmark complete XYZ packages from original device columns to device bytes."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from collect import BUILD, DATASETS, SUITE_CODECS, TARGETS, records

INPUTS = {"HACC": "data/EXASKY-HACC-data-medium-size",
          "EXAALT": "data/SDRBENCH-EXAALT-2869440", "HM1": "build/xyz/HM1"}


def measure(dataset, codec, path):
    source = os.getenv(dataset + "_DIR", INPUTS[dataset])
    print(f"Measuring {dataset} {codec}", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                    "--format=csv"], check=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as log:
        subprocess.run([BUILD / "measure", source, codec, "--device"], stdout=log, check=True)


def summarize(row, dataset, codec, target):
    n = DATASETS[dataset]
    if (row["points"] != n or row["codec"] != codec or row["target"] != target or row["bytes"] <= 0):
        raise ValueError(f"Unexpected result for {dataset} {codec} {target}")
    if row.get("range_scan_timed") is not False:
        raise ValueError("Expected a measurement starting after the XYZ range scan. Rerun --device.")
    times = ["event_ms", "wall_ms"]
    if codec == "HPZ-FAST":
        times.extend(["baseline_ms", "baseline_wall_ms"])
    for key in times + ["ranges", "max_error", "sse"]:
        values = row[key]
        if len(values) != (5 if key in times else 3) or not all(
                math.isfinite(x) and (x >= 0 if key in ("max_error", "sse") else x > 0) for x in values):
            raise ValueError(f"Invalid {key} for {dataset} {codec}")
    row["dataset"] = dataset
    row["device_gb_s"] = 12 * n / (1e6 * median(row["event_ms"]))
    if codec == "HPZ-FAST":
        row["baseline_gb_s"] = 12 * n / (1e6 * median(row["baseline_ms"]))
    row["ratio"] = 12 * n / row["bytes"]
    row["psnr_db"] = 10 * math.log10(n * sum(r*r for r in row["ranges"]) / sum(row["sse"]))
    row["over_target"] = [a for a, err, span in zip("xyz", row["max_error"], row["ranges"])
                          if err > target * span]
    return row


def report(rows):
    (BUILD / "device.json").write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    with (BUILD / "device.csv").open("w", newline="") as output:
        w = csv.writer(output, lineterminator="\n")
        w.writerow(["dataset", "relative_target", "codec", "points", "cuda_event_ms", "wall_ms",
                    "GB_s", "first_ms", "package_bytes", "compression_ratio", "psnr_db",
                    "axes_over_target", "baseline_GB_s", "range_scan_timed"])
        for r in rows:
            w.writerow([r["dataset"], r["target"], r["codec"], r["points"],
                        round(median(r["event_ms"]), 6), round(median(r["wall_ms"]), 6),
                        round(r["device_gb_s"], 2), round(r["first_ms"], 6), r["bytes"],
                        round(r["ratio"], 3), round(r["psnr_db"], 2), "".join(r["over_target"]) or "none",
                        round(r["baseline_gb_s"], 2) if "baseline_gb_s" in r else "",
                        r["range_scan_timed"]])
    lines = ["# Device input to complete device archive", "",
             "Timing starts after the XYZ range scan and includes scaling and archive assembly.",
             "Rates in decimal GB/s use the median of five CUDA event intervals after one warm-up.",
             "Baseline HPZ includes uploading the host archive. Each CR includes all package bytes.",
             "See device.csv for the per-codec error checks and synchronized wall times.", "",
             "| Dataset | Target | Baseline HPZ | HPZ FAST | XnYGZip | GPZ | HPZ CR | XnYGZip CR | GPZ CR | Over bound |",
             "|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|"]
    for i in range(0, len(rows), 3):
        hp, xny, gp = group = rows[i:i+3]
        flags = ", ".join(r["codec"] for r in group if r["over_target"]) or "None"
        lines.append(f'| {hp["dataset"]} | {hp["target"]:.0e} | {hp["baseline_gb_s"]:.2f} | '
                     f'{hp["device_gb_s"]:.2f} | {xny["device_gb_s"]:.2f} | {gp["device_gb_s"]:.2f} | '
                     f'{hp["ratio"]:.2f} | {xny["ratio"]:.2f} | {gp["ratio"]:.2f} | {flags} |')
    result = "\n".join(lines) + "\n"
    (BUILD / "device.md").write_text(result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    results = []
    for dataset in args.datasets:
        samples = []
        for codec in SUITE_CODECS:
            path = BUILD / "device-runs" / dataset / f"{codec}.jsonl"
            if not args.collect_only:
                measure(dataset, codec, path)
            rows = records(path)
            if len(rows) != len(TARGETS):
                raise ValueError(f"Incomplete measurements in {path}")
            samples.extend(summarize(r, dataset, codec, t) for r, t in zip(rows, TARGETS))
        if len({tuple(r["ranges"]) for r in samples}) != 1:
            raise ValueError(f"Input mismatch for {dataset}")
        results.extend(sorted(samples, key=lambda r: -r["target"]))
    report(results)


if __name__ == "__main__":
    main()
