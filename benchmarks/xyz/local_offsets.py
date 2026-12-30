"""Compare 4096-row FAST XYZ variants. See benchmarks/local-offsets.md."""

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from collect import DATASETS, TARGETS, kernel_times, records
from device_suite import INPUTS, summarize

OUTPUT = Path("benchmarks/results/local-offsets.csv")
VARIANTS = {
    "Global": ("local-ref", "HPZ-FAST"),
    "Local": ("local-new", "HPZ-FAST"),
    "Control": ("local-control", "HPZ-FAST"),
    "XnYGZip": ("local-ref", "XnYGZip"),
    "GPZ": ("local-ref", "GPZ"),
}


def measure(name, dataset, quality_only=False):
    folder, codec = VARIANTS[name]
    root = Path("build") / folder
    base = root / f"{dataset}-{codec}"
    command = [root / "measure", os.getenv(dataset + "_DIR", INPUTS[dataset]), codec]
    env = dict(os.environ, XYZ_TILE_4096="1", OMP_NUM_THREADS="16")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.pop("XYZ_LOCAL_OFFSETS", None)
    if name in ("Local", "Control"):
        env["XYZ_LOCAL_OFFSETS"] = "1"

    def run(args, suffix):
        with base.with_suffix(suffix).open("w") as out:
            subprocess.run(args, env=env, stdout=out, check=True)

    print(dataset, name, flush=True)
    if name != "Control":
        run(command, ".jsonl")
    if quality_only:
        return
    run(command + ["--device"], ".device")
    if name != "Control":
        run(["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
             "--export=sqlite", "--force-overwrite=true", f"--output={base}",
             *command, "--profile"], ".log")


def results(name, dataset, quality_only=False):
    folder, codec = VARIANTS[name]
    base = Path("build") / folder / f"{dataset}-{codec}"
    device = [] if quality_only else records(base.with_suffix(".device"))
    if name != "Control":
        host = records(base.with_suffix(".jsonl"))
        if not quality_only:
            profile = records(base.with_suffix(".log"))
            active, _ = kernel_times(base.with_suffix(".sqlite"))
    for i, target in enumerate(TARGETS):
        d = None if quality_only else summarize(device[i], dataset, codec, target)
        n = DATASETS[dataset]
        h = d if name == "Control" else host[i]
        if h["target"] != target or h["points"] != n or h["codec"] != codec:
            raise ValueError(f"Wrong host sample for {base}")
        if d and codec == "HPZ-FAST" and h["bytes"] != d["bytes"]:
            raise ValueError(f"Host/device size mismatch for {base}")
        bad = "".join(a for a, e, r in zip("xyz", h["max_error"], h["ranges"]) if e > target * r)
        if codec == "HPZ-FAST" and (bad or (d and d["over_target"])):
            raise ValueError(f"Bound exceeded for {base}")
        psnr = 10 * math.log10(n * sum(r*r for r in h["ranges"]) / sum(h["sse"]))
        row = dict(dataset=dataset, target=target, variant=name, points=n,
                   bytes=h["bytes"], ratio=round(12*n/h["bytes"], 4),
                   bits_per_point=round(8*h["bytes"]/n, 6), psnr_db=round(psnr, 6),
                   over_bound=bad or "none", device_GB_s=round(d["device_gb_s"], 3) if d else "",
                   kernel_GB_s="", host_GB_s="", decode_GB_s="")
        if name != "Control" and not quality_only:
            if any(h[k] != value for k, value in profile[i].items()):
                raise ValueError(f"Profile mismatch for {base}")
            row["host_GB_s"] = round(12*n / (1e6*median(h["wall_ms"])), 3)
            row["kernel_GB_s"] = round(12*n / median(active[5*i:5*i+5]), 3)
            if codec == "HPZ-FAST":
                row["decode_GB_s"] = round(12*n / (1e6*median(h["decode_ms"])), 3)
        yield row


def estimate_narrow_tiles(dataset):
    """Estimate first-candidate Morton widths from tile extrema, before bound repair."""
    import numpy as np
    path = Path(os.getenv(dataset + "_DIR", INPUTS[dataset]))
    fits = {}
    for axis, limit in zip("xyz", [2048, 2048, 1024]):
        data = np.memmap(path / f"{axis}{axis}.f32", mode="r", dtype="f4")
        starts = np.arange(0, len(data), 4096)
        low, high = np.minimum.reduceat(data, starts), np.maximum.reduceat(data, starts)
        lo, hi = float(low.min()), float(high.max())
        ulp = 2 ** (math.floor(math.log2(max(abs(lo), abs(hi)))) - 23)
        for target in TARGETS:
            bound = (hi - lo) * target
            step = np.float32(2 * bound * (1 - max(2**-16, 2 * ulp / bound)))
            inv = np.float32(1 / float(step))
            span = np.floor((high - np.float32(lo)) * inv) - np.floor((low - np.float32(lo)) * inv)
            fits[target] = fits.get(target, True) & (span < limit)
    return {target: round(100 * mask.mean(), 3) for target, mask in fits.items()}


def plot(rows):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        for name, style in zip(["Global", "Local", "XnYGZip", "GPZ"], ["o-", ".--", "s-", "x:"]):
            series = [r for r in rows if r["dataset"] == dataset and r["variant"] == name]
            ax.plot([r["bits_per_point"] for r in series], [r["psnr_db"] for r in series],
                    style, label=name, markerfacecolor="none" if name == "Global" else "auto")
        ax.set(title=dataset, xlabel="Bits per point", xlim=(0, None))
        ax.grid(alpha=.25)
    axes[0].set_ylabel("XYZ PSNR (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig("benchmarks/figures/local-offsets.png", dpi=160)
    plt.close(fig)

    datasets = [r["dataset"] for r in rows if r["variant"] == "Local"
                and r["device_GB_s"] and r["target"] == TARGETS[0]]
    names = [name for name in ("Global", "Local", "Control")
             if any(r["variant"] == name for r in rows)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4*len(datasets), 4), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, dataset in zip(axes, datasets):
        for i, name in enumerate(names):
            rates = [r["device_GB_s"] for r in rows
                     if r["dataset"] == dataset and r["variant"] == name]
            offset = (i - (len(names)-1)/2) * .25
            ax.bar([j + offset for j in range(len(rates))], rates, width=.24, label=name)
        ax.set(title=dataset, xlabel="Relative error bound")
        ax.set_xticks(range(len(TARGETS)), [f"{target:.0e}" for target in TARGETS])
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Device compression (GB/s)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig("benchmarks/figures/local-offsets-device.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Measure before summarizing")
    parser.add_argument("--no-control", action="store_true", help="Omit the optional sorter control")
    parser.add_argument("--quality-only", choices=DATASETS, help="Skip local timings on one dataset")
    args = parser.parse_args()
    if args.no_control:
        del VARIANTS["Control"]
    if args.run:
        for variant in VARIANTS:
            for dataset in DATASETS:
                measure(variant, dataset, variant == "Local" and dataset == args.quality_only)
    rows = [r for dataset in DATASETS for name in VARIANTS for r in results(
        name, dataset, name == "Local" and dataset == args.quality_only)]
    widths = {dataset: estimate_narrow_tiles(dataset) for dataset in DATASETS}
    for row in rows:
        row["estimated_narrow_pct"] = (widths[row["dataset"]][row["target"]]
                                       if row["variant"] == "Local" else "")
    with OUTPUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)
