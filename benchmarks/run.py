#!/usr/bin/env python3
"""Benchmark HPZ FAST, XnYGZip and GPZ on full XYZ snapshots."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from xyz.collect import CODECS, DATASETS, collect, report

ROOT = Path(__file__).resolve().parents[1]


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def environment():
    repos = {"HPZ": ".", "GPZ": os.environ["GPZ_DIR"], "XnYGZip": os.environ["XNYGZIP_DIR"]}
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commits": {name: command("git", "-C", path, "rev-parse", "HEAD")
                    for name, path in repos.items()},
        "hpz_trees": {path: command("git", "rev-parse", "HEAD:" + path)
                      for path in ("src", "include")},
        "gpu": command("nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                       "--query-gpu=index,name,driver_version,utilization.gpu,memory.used",
                       "--format=csv"),
        "nvcc": command(os.environ["NVCC"], "--version"),
        "nsys": command("nsys", "--version"),
        "omp_threads": int(os.environ["OMP_NUM_THREADS"]),
    }


def measure(build, datasets):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("GPZ_DIR", "research/GPZ")
    os.environ.setdefault("XNYGZIP_DIR", "research/XnYGZip")
    os.environ.setdefault("NVCC", "/usr/local/cuda-12.8/bin/nvcc")
    os.environ.update(XYZ_BUILD_DIR=str(build), OMP_NUM_THREADS="16")
    sources = {"HACC": "data/EXASKY-HACC-data-medium-size", "HM1": build / "HM1",
               "EXAALT": "data/SDRBENCH-EXAALT-2869440"}
    inputs = {ds: Path(os.getenv(ds + "_DIR", sources[ds])) for ds in datasets}
    build.mkdir(parents=True, exist_ok=True)
    for ds, path in inputs.items():
        if ds == "HM1" and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "benchmarks/hypermillennium.py",
                            "data/new_data/snapshot_7/cfg_7.0", path, "--box-int", "2131203619"],
                           check=True)
        for axis in ("xx", "yy", "zz"):
            column = path / (axis + ".f32")
            if column.stat().st_size != 4 * DATASETS[ds]:
                raise ValueError(f"Expected {DATASETS[ds]} float32 values in {column}")

    subprocess.run(["bash", "benchmarks/xyz/build.sh"], check=True)
    info = environment()
    for ds, path in inputs.items():
        for codec in CODECS:
            print(f"Measuring {ds} {codec}", flush=True)
            args = [build / "measure", path, codec]
            for mode in ("device", "host"):
                prefix = build / mode / ds / codec
                prefix.parent.mkdir(parents=True, exist_ok=True)
                with prefix.with_suffix(".jsonl").open("w") as log:
                    subprocess.run(args + (["--device"] if mode == "device" else []),
                                   stdout=log, check=True)
            trace = build / "host" / ds / codec
            with trace.with_suffix(".log").open("w") as log:
                subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none",
                                "--cpuctxsw=none", "--export=sqlite", "--force-overwrite=true",
                                "--output", trace, *args, "--profile"],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
    return {"datasets": datasets, "environment": {"host_and_device": info},
            "samples": collect(build, datasets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--datasets", choices=DATASETS, nargs="+", help="default: all three")
    mode.add_argument("--report-only", type=Path, metavar="JSON",
                      help="regenerate CSV and plots from a saved run without CUDA")
    parser.add_argument("--build", type=Path, default=ROOT / "build/benchmark")
    args = parser.parse_args()
    from xyz.plot import plot

    build = args.build.resolve()
    output = build / "results"
    if args.report_only:
        data = json.loads(args.report_only.read_text())
    else:
        os.chdir(ROOT)
        datasets = args.datasets or list(DATASETS)
        if len(datasets) != len(set(datasets)):
            parser.error("Provide each dataset once")
        data = measure(build, datasets)
    rows = report(data, output)
    (output / "xyz.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot(rows, data["datasets"], output)
    print(f"Results in {output}")


if __name__ == "__main__":
    main()
