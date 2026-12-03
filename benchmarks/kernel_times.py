#!/usr/bin/env python3
"""Summarize HPZ device benchmark CUDA kernels from an Nsight Systems export."""

import argparse
import json
from pathlib import Path
import sqlite3
from statistics import median


def summarize(db_path, raw_bytes):
    with sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True) as database:
        rows = database.execute("""
            SELECT StringIds.value, end - start
            FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON StringIds.id = shortName
            ORDER BY start
        """).fetchall()
    result = {"compress": [], "decompress": []}
    phase = None
    for name, elapsed in rows:
        if name.startswith("benchmark_"):
            phase = name.removeprefix("benchmark_").split("(")[0]
            result[phase].append(0)
        elif phase is not None:
            result[phase][-1] += elapsed
    if not result["compress"] or len(result["compress"]) != len(result["decompress"]):
        raise ValueError("The trace must contain matched HPZ benchmark markers")
    if any(sample <= 0 for samples in result.values() for sample in samples):
        raise ValueError("Every benchmark phase must contain GPU kernels")
    return {
        phase: {"kernel_ns": samples, "median_kernel_gb_s": raw_bytes / median(samples)}
        for phase, samples in result.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--raw-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.raw_bytes <= 0:
        parser.error("--raw-bytes must be positive")
    print(json.dumps(summarize(args.trace, args.raw_bytes), indent=2))
