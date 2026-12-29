"""Render the cross-dataset XYZ report from checked-in or local measurements."""

import argparse
import json
import math
from pathlib import Path

from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from collect import DATASETS, SUITE_CODECS, TARGETS
from plot import INK, OUTPUT, ROOT, SERIES, SUB, plt


STYLES = {c: SERIES["HPZ" if c == "HPZ-FAST" else c] for c in SUITE_CODECS}
LABELS = {"HPZ-FAST": "HPZ FAST", "XnYGZip": "XnYGZip", "GPZ": "GPZ"}


def series(dataset, codec):
    rows = [r for r in DATA if r["dataset"] == dataset and r["codec"] == codec]
    if tuple(r["target"] for r in rows) != TARGETS:
        raise ValueError(f"Incomplete {dataset} {codec} series")
    return rows


def layout(title, subtitle, rows=1):
    fig, axes = plt.subplots(rows, len(DATASETS), figsize=(15, 5.7 if rows == 1 else 9),
                             squeeze=False, sharey="row")
    fig.subplots_adjust(left=.068, right=.982, top=.744 if rows == 1 else .837,
                        bottom=.168 if rows == 1 else .095, wspace=.12, hspace=.46)
    heading_y = .914 if rows == 1 else .945
    fig.text(.035, heading_y, title, size=19, weight="bold", va="center")
    fig.text(.035, heading_y - (.077 if rows == 1 else .051), subtitle, color=SUB, size=12)
    for ax, dataset in zip(axes[0], DATASETS):
        ax.set_title(dataset, loc="left", pad=11, weight="bold", size=13)
        ax.text(1, 1.045, f"{DATASETS[dataset]:,} points", transform=ax.transAxes,
                ha="right", color=SUB, size=10)
    return fig, axes, heading_y


def save(fig, ax, heading_y, name):
    fig.legend(*ax.get_legend_handles_labels(), loc="center right",
               bbox_to_anchor=(.985, heading_y), ncol=3, columnspacing=1.5, fontsize=12)
    fig.savefig(OUTPUT / f"xyz-suite-{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def quality():
    fig, axes, y = layout("Bitrate and reconstruction quality",
        "Lower bitrate and higher PSNR are better. Open markers indicate a coordinate over its bound. "
        "The lower row expands the two tightest targets.", 2)
    for col, dataset in enumerate(DATASETS):
        for index, first in enumerate((0, 2)):
            ax = axes[index, col]
            ax.grid()
            for codec, (color, marker) in STYLES.items():
                rows = series(dataset, codec)[first:]
                x = [r["bits_per_point"] for r in rows]
                psnr = [r["psnr_db"] for r in rows]
                face = "white" if all(r["over_target"] for r in rows) else color
                ax.plot(x, psnr, color=color, lw=2.3, marker=marker, ms=7,
                        mfc=face, mew=1.6, label=LABELS[codec])
                for a, b, row in zip(x, psnr, rows):
                    ax.plot(a, b, marker=marker, ms=7, mew=1.6, mec=color,
                            mfc="white" if row["over_target"] else color, zorder=3)
            if index == 0:
                ax.set_xscale("log")
                ax.minorticks_off()
                lo, hi = ax.get_xlim()
                ticks = [v for v in (.1, .2, .5, 1, 2, 5, 10, 20, 40) if lo < v < hi]
                ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
                ax.set_xlabel("Bits per point  ·  log scale")
                ax.set_ylim(39, 113)
            else:
                ax.set_xlabel("Bits per point  ·  linear scale")
                ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
                ax.set_ylim(82, 111)
            if col == 0:
                ax.set_ylabel("XYZ PSNR (dB)")
    save(fig, axes[0, 0], y, "quality")


def throughput(mode):
    title, timing, metric, time_key = {
        "gpu": ("GPU compression throughput", "Active CUDA kernels", "gpu_gb_s", "kernel_ns"),
        "total": ("Host-to-host compression throughput", "CPU work, GPU work and transfers, excluding file I/O",
                  "total_gb_s", "wall_ms"),
        "device": ("Device-to-device compression throughput", "After the XYZ range scan through device packaging",
                   "device_gb_s", "event_ms"),
    }[mode]
    fig, axes, y = layout(title, timing + ". Bars show medians and whiskers span five runs. "
                           "Striped bars indicate a coordinate over its bound.")
    maximum = 0
    for col, dataset in enumerate(DATASETS):
        ax = axes[0, col]
        ax.grid(axis="y")
        for j, (codec, (color, _)) in enumerate(STYLES.items()):
            rows = series(dataset, codec)
            x = [i + .25 * (j - 1) for i in range(4)]
            values = [r[metric] for r in rows]
            bars = ax.bar(x, values, color=color, width=.225, label=LABELS[codec])
            for pos, bar, row in zip(x, bars, rows):
                if row["over_target"]:
                    bar.set_hatch("///")
                    bar.set_edgecolor("white")
                    bar.set_linewidth(0)
                times = row[time_key] if mode == "gpu" else [t * 1e6 for t in row[time_key]]
                low, high = (12 * row["points"] / t for t in (max(times), min(times)))
                maximum = max(maximum, high)
                ax.vlines(pos, low, high, color=INK, lw=1)
                ax.hlines([low, high], pos - .044, pos + .044, color=INK, lw=1)
                value = row[metric]
                label = f"{value:.0f}" if mode != "total" else f"{value:.1f}"
                ax.annotate(label, (pos, high), xytext=(0, 5), textcoords="offset points",
                            ha="center", fontsize=8)
        ax.set_xticks(range(4), ["1e−2", "1e−3", "1e−4", "1e−5"])
        ax.set_xlim(-.49, 3.49)
        ax.set_xlabel("Relative target per coordinate")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if not col:
            ax.set_ylabel("Compression throughput (GB/s)")
    step = 100 if mode != "total" else 1
    ax.set_ylim(0, step * math.ceil(maximum * 1.13 / step))
    save(fig, axes[0, 0], y, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    dirs = parser.add_mutually_exclusive_group()
    dirs.add_argument("--device-dir", type=Path,
                      help="plot the three-dataset device.json in this directory")
    dirs.add_argument("--throughput-dir", type=Path,
                        help="read throughput.json for all three datasets and save plots beside it")
    args = parser.parse_args()
    source = ROOT / "results/xyz-suite.json"
    if args.device_dir:
        OUTPUT = args.device_dir
        source = OUTPUT / "device.json"
    elif args.throughput_dir:
        OUTPUT = args.throughput_dir
        source = OUTPUT / "throughput.json"
    DATA = json.loads(source.read_text())
    if {row["dataset"] for row in DATA} != set(DATASETS):
        parser.error("The comparison plots require HACC, EXAALT and HM1 in a single run.")
    OUTPUT.mkdir(exist_ok=True)
    if args.device_dir:
        if any(row.get("range_scan_timed") is not False for row in DATA):
            parser.error("Expected device results recorded after the range scan. Rerun --device.")
        throughput("device")
    else:
        quality()
        throughput("gpu")
        throughput("total")
