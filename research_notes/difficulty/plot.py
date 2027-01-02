"""Draw the two stages from the exploratory hidden-test replay."""

import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "windows.csv").open() as f:
    rows = [
        r
        for r in csv.DictReader(f)
        if r["calibration"] == "eight" and r["tests"] == "8"
    ]
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b7c5ce",
        "pdf.fonttype": 42,
        "text.color": "#142f49",
        "axes.labelcolor": "#34516b",
        "xtick.color": "#34516b",
        "ytick.color": "#34516b",
    }
)
fig, (a, b) = plt.subplots(ncols=2, figsize=(9.4, 3.7))
fig.subplots_adjust(left=0.065, right=0.976, bottom=0.22, top=0.78, wspace=0.19)
for ax, title, sub in [
    (
        a,
        "A    Same early solve rate, different outcomes",
        "Wrong programs that earned reward (% of all programs)",
    ),
    (
        b,
        "B    The warning signal can fade",
        "101 tasks with early weak passes but no eight-test success",
    ),
]:
    ax.text(0, 1.23, title, weight="bold", fontsize=10, transform=ax.transAxes)
    ax.text(0, 1.12, sub, fontsize=8.3, transform=ax.transAxes, color="#43566b")
    ax.grid(axis="y", color="#e1e9ef")
    ax.set(
        xticks=[160, 320, 480, 640, 800],
        yticks=[0, 20, 40, 60, 80],
        yticklabels=["0%", "20%", "40%", "60%", "80%"],
        xlim=(145, 940),
        ylim=(0, 80),
    )
    ax.tick_params(length=0, pad=5)
    ax.set_xlabel("Last step of each 80-step window", labelpad=6)


def curve(ax, g, key, denom, label, color, yoff=0, style="-"):
    group = [r for r in rows if r["group"] == g]
    x = np.array([int(r["end"]) for r in group])
    y = np.array([100 * int(r[key]) / int(r[denom]) for r in group])
    ax.plot(x, y, lw=2.1, marker="o", ms=3.6, color=color, ls=style, label=label)
    ax.text(823, y[-1] + yoff, f"{y[-1]:.1f}%", va="center", weight="bold", color=color)


curve(
    a,
    "zero_with_pass",
    "wrong_paid",
    "n",
    "0/20 strong, some weak passes (101)",
    "#b14920",
)
curve(
    a,
    "zero_no_pass",
    "wrong_paid",
    "n",
    "0/20 strong, no weak passes (197)",
    "#026b82",
    1.7,
)
curve(
    a, "10-20", "wrong_paid", "n", "10–20/20 strong passes (144)", "#63598b", -1.7, "--"
)
curve(
    b,
    "zero_with_pass",
    "four_wrong_paid",
    "groups",
    "All four wrong and rewarded (% of groups)",
    "#b14920",
)
curve(
    b,
    "zero_with_pass",
    "positive_wrong",
    "n",
    "Wrong with positive advantage (% of programs)",
    "#026b82",
)
a.legend(
    loc="center left",
    bbox_to_anchor=(0, 0.408),
    frameon=True,
    facecolor="white",
    framealpha=0.97,
    edgecolor="none",
    fontsize=8.1,
    handlelength=1.8,
)
b.legend(loc="upper left", frameon=False, fontsize=8.1, handlelength=1.8)
fig.text(
    0.5,
    0.018,
    "Groups defined on the eight-test run at steps 1–80. Outcomes measured on the single-test run. Qwen3-1.7B, one seed.",
    ha="center",
    fontsize=8,
)
for ext in ["png", "pdf"]:
    fig.savefig(root / f"difficulty.{ext}", dpi=155)
