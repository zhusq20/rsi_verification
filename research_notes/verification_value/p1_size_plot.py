"""Make the two-panel development sensitivity plot from p1_panel.py output."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(folder):
    with (folder / "sizes.csv").open() as f:
        table = list(csv.DictReader(f))
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#152934",
            "xtick.color": "#334655",
            "ytick.color": "#334655",
            "axes.edgecolor": "#728493",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.94))
    for mode, name, color, symbol, style in [
        ("prefix", "Fixed nested panels", "#A1451C", "o", "-"),
        ("resampled", "Random nested panels", "#006D84", "s", "--"),
    ]:
        rows = [r for r in table if r["mode"] == mode]
        x = np.array([int(r["n"]) for r in rows])
        for ax, key, scale in zip(axes, ["sign", "gain"], [100, 1e6], strict=True):
            y = np.array([float(r[key]) * scale for r in rows])
            ax.plot(
                x,
                y,
                color=color,
                marker=symbol,
                linestyle=style,
                lw=1.6,
                markersize=5.4 if mode == "prefix" else 4,
                markerfacecolor="white" if mode == "prefix" else color,
                label=name,
            )
    axes[0].set_ylabel("Sign agreement (%)")
    axes[1].set_ylabel(r"Gain vs. random ($10^{-6}$ nats/token)")
    axes[1].axhline(0, color="#566A75", lw=1.0, zorder=1)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, color="#D8E0E4")
        ax.set_xlabel("Development questions")
        ax.margins(x=0.07, y=0.12)
        ax.tick_params(length=3, width=0.7)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.525, 1.012),
    )
    fig.subplots_adjust(left=0.083, bottom=0.20, right=0.985, top=0.824, wspace=0.35)
    for ext in ("pdf", "png"):
        fig.savefig(
            folder / f"panel_size.{ext}", bbox_inches="tight", pad_inches=0.04, dpi=240
        )
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "p1_expanded")
