"""Render the paper figure from the archived primary comparison only."""

from pathlib import Path
import csv

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#758095",
        "xtick.color": "#243044",
        "ytick.color": "#243044",
        "axes.labelcolor": "#17263D",
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)
fig, (left, right) = plt.subplots(
    1, 2, figsize=(7.1, 2.85), gridspec_kw={"width_ratios": [1.14, 1]}
)
fig.subplots_adjust(left=0.079, right=0.985, bottom=0.20, top=0.748, wspace=0.30)
for ax in [left, right]:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce1e8", linewidth=0.65)
    ax.tick_params(length=2.5, pad=3)
train = read("training.csv")
for a, label, color, mark, style in [
    ("A", "A   Shown example only", "#42577B", "o", "-"),
    ("E", "E   Recheck full-credit groups", "#038374", "s", "--"),
]:
    w = [r for r in train if r["arm"] == a]
    assert len(w) == 8
    left.plot(
        [int(r["end"]) for r in w],
        [100 * int(r["direct"]) / int(r["programs"]) for r in w],
        linestyle=style,
        marker=mark,
        color=color,
        linewidth=1.75,
        markersize=4,
        label=label,
    )
left.set(
    xlim=(218, 407),
    ylim=(0, 52),
    xticks=[225, 250, 275, 300, 325, 350, 375, 400],
    yticks=range(0, 51, 10),
    xlabel="Training step at end of 25-step window",
    ylabel="Direct prints (% of programs)",
)
left.legend(
    loc="lower left",
    bbox_to_anchor=(-0.01, 1.037),
    frameon=False,
    borderaxespad=0,
    labelspacing=0.55,
)
forms = read("forms.csv")
x = np.arange(3)
assert [r["model"] for r in forms] == ["start-200", "A-400", "E-400"]
total = np.zeros(3)
for field, label, color in [
    ("terminal", "Both directly print constants", "#42577B"),
    ("branch", "At least one sample-specific branch", "#E69749"),
    ("other_fixed", "Other fixed outputs", "#A2D6C6"),
]:
    v = np.array([int(r[field]) for r in forms])
    right.bar(x, v, width=0.61, bottom=total, color=color, label=label)
    total += v
right.set(
    ylim=(0, 40),
    yticks=range(0, 41, 10),
    ylabel="Confirmed tasks (out of 77)",
    xlabel="Policy and training step",
)
right.set_xticks(x, ["Start · 200", "A · 400", "E · 400"])
right.legend(
    loc="lower left",
    bbox_to_anchor=(-0.04, 1.02),
    frameon=False,
    borderaxespad=0,
    labelspacing=0.3,
    handlelength=1.4,
)
for ext in ["pdf", "png"]:
    fig.savefig(ROOT / ("primary." + ext), dpi=225)
