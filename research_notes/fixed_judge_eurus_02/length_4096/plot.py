"""Render the paired cap comparison from audited rollout summaries."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = {
    "baseline-175": "Unmodified, step 175",
    "fp5-175": "FP 5%, step 175",
    "fp10-175": "FP 10%, step 175",
    "fn5-175": "FN 5%, step 175",
    "fn10-175": "FN 10%, step 175",
    "fn10-125": "FN 10%, step 125",
}


def draw(here=HERE):
    with (here / "totals.csv").open() as f:
        data = {r["case"]: r for r in csv.DictReader(f)}
    assert set(data) == set(NAMES)
    assert all(int(r["n"]) == 500 for r in data.values())
    plt.rcParams.update(
        {
            "font.size": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.67))
    fig.subplots_adjust(left=0.2, right=0.985, top=0.84, bottom=0.18, wspace=0.09)
    y = np.arange(len(NAMES))[::-1]
    axes[0].set_yticks(y, list(NAMES.values()))
    for ax, short, long, label in zip(
        axes,
        ["same_run_1536", "same_run_cut"],
        ["new_4096", "new_cut"],
        ["MATH-500 accuracy (%)", "Truncated responses (%)"],
        strict=True,
    ):
        short_pct = np.array([int(data[k][short]) for k in NAMES]) / 5
        long_pct = np.array([int(data[k][long]) for k in NAMES]) / 5
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DAE1E6", lw=0.6)
        ax.set_ylim(-0.45, len(NAMES) - 0.55)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.hlines(y, short_pct, long_pct, color="#AAB8C4", lw=1.7)
        ax.scatter(
            short_pct,
            y,
            marker="o",
            s=31,
            facecolors="white",
            edgecolors="#B14D24",
            lw=1.45,
            zorder=3,
            label="1,536 generated tokens",
        )
        ax.scatter(
            long_pct,
            y,
            marker="s",
            s=26,
            color="#116797",
            lw=0.6,
            zorder=4,
            label="4,096 generated tokens",
        )
        ax.set_xlabel(label)
        ax.margins(x=0.05)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        columnspacing=1.65,
        handletextpad=0.35,
        bbox_to_anchor=(0.58, 1.01),
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            here / f"length_limits.{ext}",
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.035,
        )
    plt.close(fig)


if __name__ == "__main__":
    draw()
