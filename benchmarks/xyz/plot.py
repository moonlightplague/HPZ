"""Regenerate the three HACC XYZ graphs from the checked-in samples."""

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures"
ROWS = json.loads((ROOT / "results/hacc-xyz.json").read_text())
SERIES = {"XnYGZip": ("#007F79", "o"), "GPZ": ("#CC561C", "s"), "HPZ": ("#3855B5", "D")}
TARGETS = [1e-2, 1e-3, 1e-4, 1e-5]
INK = "#162740"
SUB = "#495E73"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "axes.labelpad": 9, "axes.edgecolor": "#9BACBF",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "grid.color": "#DFE6ED", "grid.linewidth": 0.9,
    "xtick.color": SUB, "ytick.color": SUB, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 8, "ytick.major.pad": 7, "legend.frameon": False,
})


def series(name):
    return [next(r for r in ROWS if r["codec"] == name and r["target"] == t) for t in TARGETS]


def canvas(title, subtitle):
    fig = plt.figure(figsize=(12, 5.8))
    fig.text(.045, .916, title, fontsize=18, weight="bold")
    fig.text(.045, .852, subtitle, color=SUB, fontsize=11)
    return fig


def save(fig, ax, filename):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.97, .978),
               ncol=3, columnspacing=1.35, handlelength=1.6, handletextpad=.55)
    fig.savefig(OUTPUT / f"hacc-xyz-{filename}.png", dpi=180, facecolor="white")
    plt.close(fig)


def distortion():
    fig = canvas("HACC XYZ  /  Bitrate and reconstruction quality",
                 "Each curve follows four relative targets from 1e−2 to 1e−5. Higher PSNR means less error.")
    left = fig.add_axes([.087, .16, .487, .56])
    right = fig.add_axes([.655, .16, .31, .56])
    for ax, first in [(left, 0), (right, 2)]:
        ax.grid()
        for codec, (color, marker) in SERIES.items():
            rows = series(codec)[first:]
            ax.plot([r["bits_per_point"] for r in rows], [r["psnr_db"] for r in rows],
                    marker=marker, color=color, linewidth=2.5, markersize=9,
                    markeredgewidth=1.25, markeredgecolor="white", label=codec)
        ax.set_xlabel("Bitrate (bits per XYZ point)")
    left.set_title("All four targets  ·  log scale", loc="left", fontsize=12, pad=12, weight="bold")
    left.set_ylabel("PSNR (dB)")
    left.set_xscale("log")
    left.minorticks_off()
    left.set_xticks([.01, .03, .1, .3, 1, 3, 10, 30], ["0.01", "0.03", "0.1", "0.3", "1", "3", "10", "30"])
    left.set_xlim(.0048, 35)
    left.set_ylim(39, 113)
    right.set_title("1e−4 and 1e−5  ·  linear scale", loc="left", fontsize=12, pad=12, weight="bold")
    right.set_xlim(5, 25)
    right.set_xticks([5, 10, 15, 20, 25])
    right.set_ylim(82, 111)
    right.set_yticks([85, 90, 95, 100, 105, 110])
    save(fig, left, "quality")


def throughput(gpu):
    title = "GPU compression throughput" if gpu else "Total compression throughput"
    scope = "CUDA kernels only, counting concurrent work once." if gpu else "Host to host, including CPU work and transfers, excluding file I/O."
    fig = canvas("HACC XYZ  /  " + title, scope + "  Bars show medians and whiskers span five runs.")
    ax = fig.add_axes([.095, .165, .88, .61])
    ax.grid(axis="y")
    for j, (codec, (color, _)) in enumerate(SERIES.items()):
        rows = series(codec)
        x = [i + .245 * (j-1) for i in range(4)]
        y = [r["gpu_gb_s" if gpu else "total_gb_s"] for r in rows]
        low, high = [], []
        for row, value in zip(rows, y):
            times = row["kernel_ns"] if gpu else [ms * 1e6 for ms in row["wall_ms"]]
            rate = [12 * row["points"] / t for t in times]
            low.append(value - min(rate))
            high.append(max(rate) - value)
        ax.bar(x, y, width=.215, color=color, label=codec)
        ax.errorbar(x, y, yerr=[low, high], fmt="none", ecolor=INK, capsize=3, linewidth=1)
        for pos, value, up in zip(x, y, high):
            ax.annotate(f"{value:,.0f}" if gpu else f"{value:.2f}", (pos, value + up),
                        xytext=(0, 7), textcoords="offset points", ha="center", weight="bold", fontsize=10)
    ax.set_xticks(range(4), ["1e−2", "1e−3", "1e−4", "1e−5"])
    ax.set_xlim(-.51, 3.51)
    ax.set_ylim(0, 1700 if gpu else 20)
    ax.set_yticks(range(0, 1601, 400) if gpu else range(0, 21, 5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("Compression throughput (GB/s)")
    ax.set_xlabel("Relative error target per coordinate")
    save(fig, ax, "gpu" if gpu else "total")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    distortion()
    throughput(True)
    throughput(False)
