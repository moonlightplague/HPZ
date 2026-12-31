"""Draw the comparison directly from the rows used for the CSV."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .collect import CODECS, TARGETS

COLORS = ("#3556AC", "#008172", "#BF500D")
MARKERS = ("D", "o", "s")
INK = "#172C47"


def panels(datasets, labels, title, note, six=False):
    width = max(6, 4.5 * len(datasets))
    height = 1.45 + 3.2 * len(labels)
    fig, axes = plt.subplots(len(labels), len(datasets), squeeze=False, sharey="row",
                             figsize=(width, height))
    fig.subplots_adjust(left=.87/width, right=1-.22/width, bottom=.66/height,
                        top=1-1.55/height, wspace=.10, hspace=.32)
    fig.text(.035, 1-.33/height, title, weight="bold", fontsize=15, color=INK)
    fig.text(.035, 1-.63/height, note, fontsize=9, color="#495E73")
    labels_for_codecs = ("HPZ FAST", "XnYGZip + velocity", "GPZ + velocity") if six else CODECS
    legend = [Line2D([], [], marker=marker, color=color, label=codec)
              for codec, color, marker in zip(labels_for_codecs, COLORS, MARKERS)]
    fig.legend(handles=legend, ncol=3, loc="center left",
               bbox_to_anchor=(.02, 1-.92/height), frameon=False)
    for ax, ds in zip(axes[0], datasets):
        ax.set_title(ds, loc="left", weight="bold", color=INK)
    for group, label in zip(axes, labels):
        group[0].set_ylabel(label, color=INK, labelpad=9)
        for ax in group:
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#A4B3C4")
            ax.tick_params(length=0, pad=6, colors=INK)
            ax.grid(axis="y", color="#DEE6EE")
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(5))
    return fig, axes


def draw_series(ax, series, xs, metric, color, marker):
    ys = [r[metric] for r in series]
    ax.plot(xs, ys, lw=2, color=color)
    for x, y, r in zip(xs, ys, series):
        exceeded = r["axes_over_target"] != "none"
        ax.plot(x, y, marker=marker, color=color, ms=6, mew=1.5,
                mfc="white" if exceeded else color)


def plot(rows, datasets, output):
    by_key = {(r["dataset"], r["codec"], r["target"]): r for r in rows}
    metrics = [
        ("gpu_encode", "GPU compression"),
        ("host_encode", "Host compression"),
        ("host_decode", "Host decompression"),
        ("kernel_encode", "Kernel compression"),
        ("kernel_decode", "Kernel decompression"),
    ]
    six = "velocity_psnr_db" in rows[0]
    quality_metrics = [("psnr_db", "Normalized PSNR (dB)"), ("position_psnr_db", "XYZ PSNR (dB)"),
                       ("velocity_psnr_db", "Velocity PSNR (dB)")] if six else [("psnr_db", "XYZ PSNR (dB)")]
    flags = any(row["axes_over_target"] != "none" for row in rows)
    note = "Open markers indicate a field over its bound." if flags else "All fields met their error bounds."
    quality, qa = panels(datasets, [name for _, name in quality_metrics],
                         "Six-field bitrate and reconstruction quality" if six else "Bitrate and reconstruction quality",
                         note if six else "Open markers indicate a coordinate over its bound.", six)
    rates, ra = panels(datasets, [label + " (GB/s)" for _, label in metrics],
                       "Median throughput over five runs",
                       (note + " Each row has its own scale.") if six else
                       "Open markers indicate a bound violation. Each row has its own scale.", six)
    for col, ds in enumerate(datasets):
        qa[-1, col].set_xlabel("Bits per particle" if six else "Bits per XYZ point", labelpad=8)
        for panel in qa[:, col]:
            panel.xaxis.set_major_locator(MaxNLocator(6))
        for codec, color, marker in zip(CODECS, COLORS, MARKERS):
            series = [by_key[ds, codec, t] for t in TARGETS]
            bits = [r["bits_per_point"] for r in series]
            for (key, _), panel in zip(quality_metrics, qa[:, col]):
                draw_series(panel, series, bits, key, color, marker)
            for (key, _), panel in zip(metrics, ra[:, col]):
                draw_series(panel, series, range(len(TARGETS)), key + "_GB_s", color, marker)
        for panel in ra[:, col]:
            panel.set_xticks(range(len(TARGETS)), [f"{t:.0e}".replace("e-0", "e-") for t in TARGETS])
        ra[-1, col].set_xlabel("Relative target per axis", labelpad=8)
    for (key, _), group in zip(metrics, ra):
        # All dataset panels in a row share this scale.
        group[0].set_ylim(0, 1.08 * max(row[key + "_GB_s"] for row in rows))
    for fig, name in ((quality, "quality"), (rates, "throughput")):
        fig.savefig(output / (name + ".png"), dpi=150, bbox_inches="tight", pad_inches=.2)
        plt.close(fig)
