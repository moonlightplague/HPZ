#!/usr/bin/env python3
"""Compare the cuSZp V2.0.1 CLI against HPZ's HACC benchmark bounds."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from hacc import CASES, FIELDS, prepare


MODES = ("plain", "outlier")
SPEED = re.compile(r"cuSZp (compression|decompression)\s+end-to-end speed: ([\d.]+) GB/s")


def read_field(path):
    return np.memmap(path, dtype="<f4", mode="r")


def round_bound(bound):
    rounded = np.float32(bound)
    if float(rounded) > bound:
        rounded = np.nextafter(rounded, np.float32(0))
    if not np.isfinite(rounded) or rounded <= 0:
        raise ValueError("cuSZp requires a positive, finite float32 error bound")
    return float(rounded)


def verify(original, decoded, bound, span):
    if len(decoded) != len(original):
        raise RuntimeError("Decoded field has the wrong float32 length")
    maximum = 0.0
    over_bound = 0
    squared = 0.0
    for start in range(0, len(original), 1 << 20):
        block = slice(start, start + (1 << 20))
        difference = np.abs(np.subtract(original[block], decoded[block], dtype=np.float64))
        if not np.isfinite(difference).all():
            raise RuntimeError("Decoded field contains non-finite values")
        maximum = max(maximum, float(difference.max()))
        over_bound += int(np.count_nonzero(difference > bound))
        squared += float(np.square(difference).sum())
    mse = squared / len(original)
    return {
        "max_error": maximum, "over_bound": over_bound, "mse": mse,
        "psnr_db": 20 * math.log10(span) - 10 * math.log10(mse) if span > 0 and mse > 0 else None,
    }


def measure_field(args, source, field, original, mode, bound, span, work):
    encoded, decoded = work / "field.cuszp", work / "field.f32"
    codec_bound = round_bound(bound)
    run = subprocess.run([
        args.cuszp, "-i", source / f"{field}.f32", "-t", "f32", "-m", mode,
        "-eb", "abs", str(codec_bound), "-x", encoded, "-o", decoded,
    ], check=True, capture_output=True, text=True, timeout=args.timeout)
    timings = {phase: float(rate) for phase, rate in SPEED.findall(run.stdout)}
    if timings.keys() != {"compression", "decompression"} or min(timings.values()) <= 0:
        raise RuntimeError(f"cuSZp did not report valid timings for {field}\n{run.stdout}\n{run.stderr}")
    size = encoded.stat().st_size
    stats = verify(original, read_field(decoded), bound, span)
    encoded.unlink()
    decoded.unlink()
    # The upstream CLI divides MiB by CUDA event milliseconds and labels it GB/s.
    return {
        "bound": bound, "codec_bound": codec_bound, "compressed_bytes": size,
        "cuda_event_seconds": {phase: original.nbytes / (rate * (1 << 20) * 1000)
                               for phase, rate in timings.items()},
        **stats,
    }


def measure(args, source, n, case, mode, originals, spans, work):
    name, bound_mode, eps, channels = case
    epsilon = float(eps)
    fields = {}
    for index, field in enumerate(FIELDS[:channels]):
        span = spans[index]
        scale = span
        if bound_mode == "rel-min":
            first = index // 3 * 3
            scale = min(spans[first:first + 3])
        bound = epsilon if bound_mode == "abs" else epsilon * scale
        fields[field] = measure_field(args, source, field, originals[index], mode, bound, span, work)
    position_bytes = sum(fields[field]["compressed_bytes"] for field in FIELDS[:3])
    velocity_bytes = sum(fields[field]["compressed_bytes"] for field in FIELDS[3:channels])
    raw = n * channels * 4
    size = position_bytes + velocity_bytes
    over_bound = sum(field["over_bound"] for field in fields.values())
    print(f"{name} {mode} {raw / size:.4f}x, {over_bound:,} values over bound", flush=True)
    return {
        "case": name, "mode": mode, "bound": bound_mode, "epsilon": epsilon,
        "raw_bytes": raw, "compressed_bytes": size, "compression_ratio": raw / size,
        "positions_ratio": n * 12 / position_bytes,
        "velocities_ratio": n * 12 / velocity_bytes if channels == 6 else None,
        "over_bound": over_bound, "fields": fields,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuszp", type=Path, help="path to the cuSZp V2.0.1 example CLI")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES])
    parser.add_argument("--mode", action="append", choices=MODES)
    parser.add_argument("--prefix", type=int)
    parser.add_argument("--scratch", type=Path, help="directory for benchmark inputs and outputs")
    parser.add_argument("--timeout", type=float, default=120, help="seconds allowed per field")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    args.cuszp = args.cuszp.resolve()
    cases = [case for case in CASES if args.case is None or case[0] in args.case]
    modes = args.mode or MODES
    with tempfile.TemporaryDirectory(prefix="hpz-cuszp2-", dir=args.scratch) as directory:
        work = Path(directory)
        channels = max(case[3] for case in cases)
        source, n = prepare(args.dataset, channels, args.prefix, work)
        originals = [read_field(source / f"{field}.f32") for field in FIELDS[:channels]]
        spans = [float(values.max()) - float(values.min()) for values in originals]
        if not all(math.isfinite(span) for span in spans):
            raise ValueError("HACC fields must contain finite values")
        samples = [measure(args, source, n, case, mode, originals, spans, work)
                   for case in cases for mode in modes]
    report = {
        "codec": "cuSZp V2.0.1", "dataset": args.dataset.name, "particles": n,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "samples": samples,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
