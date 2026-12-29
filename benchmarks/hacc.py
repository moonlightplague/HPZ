#!/usr/bin/env python3
"""Run HPZ's HACC benchmark matrix and write a machine-readable report."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter


FIELDS = ("xx", "yy", "zz", "vx", "vy", "vz")
CASES = (
    ("abs-025", "abs", "0.25", 3),
    ("abs-0025", "abs", "0.025", 3),
    ("rel-1e-2", "rel", "1e-2", 6),
    ("rel-1e-3", "rel", "1e-3", 6),
    ("rel-1e-4", "rel", "1e-4", 6),
    ("rel-min-1e-3", "rel-min", "1e-3", 6),
    ("rel-min-1e-4", "rel-min", "1e-4", 6),
    ("rel-min-1e-5", "rel-min", "1e-5", 6),
)


def prepare(path, channels, prefix, work):
    sizes = {(path / f"{name}.f32").stat().st_size for name in FIELDS[:channels]}
    if len(sizes) != 1 or next(iter(sizes)) % 4:
        raise ValueError("HACC fields must have the same float32 length")
    n = sizes.pop() // 4
    if prefix is None:
        return path, n
    if not 0 < prefix <= n:
        raise ValueError(f"Prefix must contain between 1 and {n} rows")

    target = work / "prefix"
    target.mkdir()
    for name in FIELDS[:channels]:
        with (path / f"{name}.f32").open("rb") as source, (target / f"{name}.f32").open("wb") as dest:
            remaining = prefix * 4
            while remaining:
                block = source.read(min(remaining, 1 << 20))
                if not block:
                    raise ValueError(f"Short input field {name}")
                dest.write(block)
                remaining -= len(block)
    return target, prefix


def run(command):
    start = perf_counter()
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return perf_counter() - start


def measure(args, source, n, case, mode, entropy, work):
    name, bound_mode, eps, channels = case
    encoded = work / "particles.hpz"
    decoded = work / "decoded"
    stats_file = work / "verify.json"
    common = ["--device", str(args.device), "--streams", str(args.streams)]
    compress = [
        args.hpz, "-x", "-i", source, "-o", encoded, "-m", bound_mode, "-e", eps,
        "--entropy", entropy, "--chunk", str(args.chunk), *common,
    ]
    if channels == 3:
        compress.append("--pos-only")
    if mode == "fast":
        compress += ["--fast", "--tile", str(args.tile)]
    else:
        compress.append("--high")
    decompress = [args.hpz, "-d", "-i", encoded, "-o", decoded, *common]

    compression, decompression = [], []
    for _ in range(args.repeats):
        compression.append(run(compress))
        decompression.append(run(decompress))
    run([*decompress, "-v", source, "--stats", stats_file])
    stats = json.loads(stats_file.read_text())
    size = encoded.stat().st_size
    if stats["particles"] != n or sum(stats[key] for key in
                                     ("position_bytes", "velocity_bytes", "metadata_bytes")) != size:
        raise RuntimeError("Verification counts or compressed byte totals disagree")
    if any(field["over_bound"] for field in stats["fields"].values()):
        raise RuntimeError("Decoded particles violated the requested error bound")

    raw = n * channels * 4
    print(f"{name} {mode} {entropy} {raw / size:.4f}x", flush=True)
    return {
        "case": name, "mode": mode, "entropy": entropy, "bound": bound_mode, "epsilon": float(eps),
        "fields": channels, "raw_bytes": raw, "compressed_bytes": size,
        "compression_ratio": raw / size,
        "positions_ratio": n * 12 / stats["position_bytes"],
        "velocities_ratio": n * 12 / stats["velocity_bytes"] if channels == 6 else None,
        "file_end_to_end": {
            "compress_seconds": compression, "decompress_seconds": decompression,
            "compress_gb_s": raw / median(compression) / 1e9,
            "decompress_gb_s": raw / median(decompression) / 1e9,
        },
        "verification": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hpz", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--streams", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=1 << 25)
    parser.add_argument("--tile", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prefix", type=int)
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES])
    parser.add_argument("--mode", action="append", choices=["high", "fast"])
    parser.add_argument("--entropy", action="append", choices=["golomb", "token"])
    parser.add_argument("--reference", type=Path, action="append", default=[],
                        help="record an existing baseline JSON report with its source filename")
    parser.add_argument("--scratch", type=Path, help="directory for benchmark inputs and outputs")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.hpz = args.hpz.resolve()
    cases = [case for case in CASES if args.case is None or case[0] in args.case]
    modes = args.mode or ["high", "fast"]
    entropies = args.entropy or ["golomb", "token"]
    channels = max(case[3] for case in cases)
    with tempfile.TemporaryDirectory(prefix="hpz-bench-", dir=args.scratch) as directory:
        work = Path(directory)
        source, n = prepare(args.dataset, channels, args.prefix, work)
        samples = [
            measure(args, source, n, case, mode, entropy, work)
            for case in cases for mode in modes for entropy in entropies
        ]
    report = {
        "dataset": args.dataset.name, "particles": n, "device": args.device, "streams": 1, "requested_streams": args.streams,
        "chunk": args.chunk, "tile": args.tile, "repeats": args.repeats, "samples": samples,
        "references": [{"source": path.name, "report": json.loads(path.read_text())} for path in args.reference],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
