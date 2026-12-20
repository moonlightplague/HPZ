"""Combine HACC XYZ quality data and unprofiled times with Nsight kernels."""

import argparse
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

BUILD = Path("build/xyz")
RESULT = Path("benchmarks/results/hacc-xyz.json")
CODECS = ("XnYGZip", "GPZ", "HPZ")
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
                transfers.append(dict(copies))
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


def collect(codec):
    runs = records(BUILD / f"{codec}.jsonl")
    traced = records(BUILD / f"{codec}.log")
    samples, transfers = kernel_times(BUILD / f"{codec}.sqlite")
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
        if n != 280953867 or not all(math.isfinite(s) and s >= 0 for s in row["sse"]):
            raise ValueError("Invalid point count or squared error")
        row["ratio"] = raw / row["bytes"]
        row["bits_per_point"] = 8 * row["bytes"] / n
        row["psnr_db"] = 10 * math.log10(n * sum(r*r for r in ranges) / sum(row["sse"]))
        row["gpu_gb_s"] = raw / median(row["kernel_ns"])
        row["total_gb_s"] = raw / (median(row["wall_ms"]) * 1e6)
        row["over_target"] = [name for name, error, span in zip("xyz", row["max_error"], ranges)
                              if error > row["target"] * span]
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="compare HPZ HIGH and FAST with XnYGZip")
    args = parser.parse_args()
    codecs = ("XnYGZip", "HPZ", "HPZ-FAST") if args.fast else CODECS
    destination = RESULT.with_name("hacc-xyz-fast.json") if args.fast else RESULT
    results = [row for codec in codecs for row in collect(codec)]
    results.sort(key=lambda row: -row["target"])
    destination.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for row in results:
        print(f'| {row["target"]:.0e} | {row["codec"]} | {row["bytes"]:,} | {row["ratio"]:,.2f} '
              f'| {row["bits_per_point"]:.4f} | {row["psnr_db"]:.2f} | {row["gpu_gb_s"]:.1f} '
              f'| {row["total_gb_s"]:.2f} | {", ".join(row["over_target"]) or "None"} |'
              .replace("e-0", "e-"))
