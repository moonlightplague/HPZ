"""Combine XYZ quality data and unprofiled times with Nsight kernels."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import median

BUILD = Path(os.environ.get("XYZ_BUILD_DIR", "build/xyz"))
RESULT = Path("benchmarks/results/hacc-xyz.json")
CODECS = ("XnYGZip", "GPZ", "HPZ")
SUITE_CODECS = ("HPZ-FAST", "XnYGZip", "GPZ")
DATASETS = {"HACC": 280953867, "HM1": 531441000, "EXAALT": 2869440}
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)


def kernel_times(path):
    """Union of kernel intervals per measured encode, including all streams."""
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT value, start, end
            FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON StringIds.id = shortName
            ORDER BY start
        """)
        samples = []
        transfers = []
        elapsed = None
        for name, start, end in rows:
            if name.startswith("xyz_begin"):
                if elapsed is not None:
                    raise ValueError("Unpaired begin marker")
                elapsed, last, begin = 0, end, end
            elif name.startswith("xyz_end"):
                if not elapsed or last > start:
                    raise ValueError("Empty or incomplete sample")
                samples.append(elapsed)
                # CUPTI copy kinds 1 and 2 are host-to-device and device-to-host.
                copies = db.execute("""
                    SELECT copyKind, SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE start >= ? AND end <= ? AND copyKind IN (1, 2)
                    GROUP BY copyKind
                """, (begin, start))
                summary = dict(copies)
                # Long gaps can explain why a smaller file still takes longer.
                downloads = db.execute("""
                    SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE start >= ? AND end <= ? AND copyKind = 2 ORDER BY start
                """, (begin, start))
                previous, longest = None, 0
                for copy_start, copy_end in downloads:
                    if previous is not None:
                        longest = max(longest, copy_start - previous)
                    previous = max(previous or 0, copy_end)
                summary["gap"] = longest
                transfers.append(summary)
                elapsed = None
            elif elapsed is not None:
                elapsed += max(0, end - max(start, last))
                last = max(last, end)
        if elapsed is not None or len(samples) != 5 * len(TARGETS):
            raise ValueError(f"Unexpected number of kernel samples in {path}")
        return samples, transfers


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith('{"codec":')]


def collect(codec, dataset=None):
    directory = BUILD / "suite" / dataset if dataset else BUILD
    runs = records(directory / f"{codec}.jsonl")
    traced = records(directory / f"{codec}.log")
    samples, transfers = kernel_times(directory / f"{codec}.sqlite")
    if len(runs) != len(TARGETS) or len(traced) != len(TARGETS):
        raise ValueError(f"Missing runs for {codec}")
    for i, row in enumerate(runs):
        if (row["target"] != TARGETS[i] or row["codec"] != codec or
                any(row[k] != value for k, value in traced[i].items()) or len(row["wall_ms"]) != 5):
            raise ValueError(f"Profile disagrees with the unprofiled run for {codec}")
        row["kernel_ns"] = samples[5*i:5*i+5]
        for kind, key in ((1, "h2d_bytes"), (2, "d2h_bytes")):
            row[key] = median(sample[kind] for sample in transfers[5*i:5*i+5])
        n = row["points"]
        raw = 12 * n
        ranges = row["ranges"]
        if dataset:
            row["max_d2h_gap_ns"] = [t["gap"] for t in transfers[5*i:5*i+5]]
        if n != DATASETS[dataset or "HACC"] or row["bytes"] <= 0:
            raise ValueError(f"Unexpected {dataset} point count or encoded size")
        for key in ("ranges", "sse", "max_error", "wall_ms", "kernel_ns"):
            data = row[key]
            count = 5 if key in ("wall_ms", "kernel_ns") else 3
            zero_ok = key in ("sse", "max_error")
            if len(data) != count or not all(math.isfinite(v) and (v >= 0 if zero_ok else v > 0) for v in data):
                raise ValueError(f"Invalid {key} for {dataset} {codec}")
        row["ratio"] = raw / row["bytes"]
        row["bits_per_point"] = 8 * row["bytes"] / n
        row["psnr_db"] = 10 * math.log10(n * sum(r*r for r in ranges) / sum(row["sse"]))
        row["gpu_gb_s"] = raw / median(row["kernel_ns"])
        row["total_gb_s"] = raw / (median(row["wall_ms"]) * 1e6)
        row["over_target"] = [name for name, error, span in zip("xyz", row["max_error"], ranges)
                              if error > row["target"] * span]
    return runs


def write_throughput_csv(path, results):
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["dataset", "relative_target", "codec", "points", "kernel_ms",
                         "host_to_host_ms", "kernel_GB_s", "host_to_host_GB_s", "compressed_bytes",
                         "compression_ratio", "psnr_db", "axes_over_target"])
        for row in results:
            writer.writerow([row["dataset"], row["target"], row["codec"], row["points"],
                             median(row["kernel_ns"]) / 1e6, median(row["wall_ms"]),
                             round(row["gpu_gb_s"], 2), round(row["total_gb_s"], 2), row["bytes"],
                             round(row["ratio"], 3), round(row["psnr_db"], 2),
                             "".join(row["over_target"]) or "none"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="compare HPZ HIGH and FAST with XnYGZip")
    mode.add_argument("--suite", action="store_true", help="collect the HACC, HM1 and EXAALT comparison")
    mode.add_argument("--datasets", nargs="+", choices=DATASETS,
                      help="write FAST vs XnYGZip and GPZ results to the build directory")
    args = parser.parse_args()
    if args.suite or args.datasets:
        destination = BUILD / "throughput.json" if args.datasets else RESULT.with_name("xyz-suite.json")
        results = []
        for name in args.datasets or DATASETS:
            rows = [dict(dataset=name, **r) for codec in SUITE_CODECS
                    for r in collect(codec, name)]
            if len({tuple(r["ranges"]) for r in rows}) != 1:
                raise ValueError(f"Input range mismatch for {name}")
            results.extend(sorted(rows, key=lambda r: -r["target"]))
    else:
        codecs = ("XnYGZip", "HPZ", "HPZ-FAST") if args.fast else CODECS
        destination = RESULT.with_name("hacc-xyz-fast.json") if args.fast else RESULT
        results = [row for codec in codecs for row in collect(codec)]
        results.sort(key=lambda row: -row["target"])
    destination.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if args.datasets:
        write_throughput_csv(destination.with_suffix(".csv"), results)
    for row in results:
        if (args.suite or args.datasets) and row["target"] == TARGETS[0] and row["codec"] == SUITE_CODECS[0]:
            print("\n##", row["dataset"], "\n")
            print("| Relative target | Codec | Compressed bytes | Total CR (×) | Bitrate (bits/point) "
                  "| PSNR (dB) | Active kernels (GB/s) | Host-to-host (GB/s) | Fields over target |")
            print("|---:|:---|---:|---:|---:|---:|---:|---:|:---|")
        print(f'| {row["target"]:.0e} | {row["codec"]} | {row["bytes"]:,} | {row["ratio"]:,.2f} '
              f'| {row["bits_per_point"]:.4f} | {row["psnr_db"]:.2f} | {row["gpu_gb_s"]:.1f} '
              f'| {row["total_gb_s"]:.2f} | {", ".join(row["over_target"]) or "None"} |'
              .replace("e-0", "e-"))
