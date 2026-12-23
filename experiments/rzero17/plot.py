"""Render the per-round math gains at single-column paper size."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(data, out):
    assert data["stages"] == ["base", "s1", "s2", "s3"]
    reported = np.diff(data["published_figure3_qwen3_1_7b"])
    steps = data["paper_decoding"]["mathruler"]["deltas"]
    pairs = [steps[key] for key in ("base_to_s1", "s1_to_s2", "s2_to_s3")]
    gains = np.array([p["points"] for p in pairs])
    intervals = np.array([p["paired_ci95"] for p in pairs])
    err = np.abs(intervals.T - gains)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#77818A",
            "axes.linewidth": 0.6,
            "xtick.color": "#213041",
            "ytick.color": "#213041",
            "axes.labelcolor": "#182532",
            "xtick.major.size": 0,
            "ytick.major.size": 2.4,
            "legend.fontsize": 8,
        }
    )
    fig, ax = plt.subplots(figsize=(3.48, 2.32))
    fig.subplots_adjust(left=0.139, bottom=0.166, right=0.988, top=0.977)
    x = np.arange(1, 4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE2EA", linewidth=0.5)
    ax.axhline(0, color="#647481", linewidth=0.85)
    ax.errorbar(
        x - 0.09,
        gains,
        yerr=err,
        fmt="o",
        color="#05689D",
        capsize=3.3,
        markersize=4.8,
        elinewidth=1.4,
        capthick=1.2,
        label="Local, 95% CI",
        zorder=5,
    )
    ax.plot(
        x + 0.09,
        reported,
        marker="D",
        linestyle="none",
        mec="#B74A15",
        mfc="white",
        markersize=4.7,
        mew=1.25,
        label="R-Zero, Fig. 3",
        zorder=4,
    )
    ax.set_xlim(0.52, 3.48)
    ax.set_ylim(min(-3.05, intervals.min() - 0.5), max(9, intervals.max() + 0.5))
    ax.set_xticks(x)
    ax.set_yticks(np.arange(-2, 9, 2))
    ax.set_xlabel("Training round", labelpad=2.5)
    ax.set_ylabel("Score change (points)", labelpad=2.5)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
        borderaxespad=0.35,
        handletextpad=0.3,
        labelspacing=0.55,
        handlelength=1.55,
    )
    fig.canvas.draw()
    for item in (
        ax.xaxis.label,
        ax.yaxis.label,
        *ax.get_xticklabels(),
        *ax.get_yticklabels(),
        ax.get_legend(),
    ):
        bounds = item.get_window_extent(fig.canvas.get_renderer())
        assert (
            bounds.x0 >= 0
            and bounds.y0 >= 0
            and bounds.x1 <= fig.bbox.width
            and bounds.y1 <= fig.bbox.height
        )
    out.mkdir(exist_ok=True, parents=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(out / ("round_gains" + suffix), dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render(
        json.loads((Path(sys.argv[1]) / "comparison.json").read_text()),
        Path(sys.argv[2]),
    )
