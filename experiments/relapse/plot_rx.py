"""Render the two trajectory panels at full paper width."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
data = list(csv.DictReader((ROOT / "p1_rates.csv").open()))
styles = [
    ("SS", "#087563", "s", "--"),
    ("Skip-S", "#2A5DB0", "^", ":"),
    ("WS", "#BB4820", "o", "-"),
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#56626b",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
    }
)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.85))
for ax, (group, label) in zip(
    axs,
    [
        ("all", "Event rate, all prompts (%)"),
        ("joint_clean_tasks", "Event rate, zero-start tasks (%)"),
    ],
):
    highest = 0.0
    for a, c, m, ls in styles:
        xy = [
            (int(r["step"]), float(r["percent"]))
            for r in data
            if r["group"] == group and r["metric"] == "event" and r["arm"] == a
        ]
        x, y = zip(*sorted(xy))
        assert list(x) == [0, 5, 10, 20, 50, 100]
        highest = max(highest, max(y))
        ax.plot(
            x,
            y,
            marker=m,
            color=c,
            markersize=4.1,
            markeredgewidth=0.9,
            markerfacecolor="white",
            lw=1.55,
            ls=ls,
            label=a,
        )
    inc = 10 if highest > 34 else 5
    upper = inc * np.ceil((highest + 1.2) / inc)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.025 * upper, upper)
    ax.set_yticks(np.arange(0, upper + 0.01, inc))
    ax.set_xticks([0, 10, 20, 50, 100])
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.55, color="#dae0e5")
    ax.set_ylabel(label)
    ax.set_xlabel("Weak-reward updates")
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="upper center",
    frameon=False,
    ncol=3,
    bbox_to_anchor=(0.51, 1.015),
    handlelength=2.8,
    columnspacing=2.6,
    fontsize=8.8,
)
fig.subplots_adjust(left=0.077, right=0.974, bottom=0.174, top=0.849, wspace=0.29)
fig.savefig(ROOT / "trajectories.pdf")
fig.savefig(ROOT / "trajectories.png", dpi=185)
