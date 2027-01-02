"""Show what fraction of the entire training batch passes the displayed example."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE / "rescore_both.csv").open() as f:
    data = list(csv.DictReader(f))

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#768291",
        "axes.labelcolor": "#233241",
        "text.color": "#233241",
        "xtick.color": "#354653",
        "ytick.color": "#354653",
    }
)
fig, axes = plt.subplots(ncols=2, sharey=True, figsize=(6.75, 2.70))
fig.subplots_adjust(left=0.093, right=0.99, bottom=0.19, top=0.83, wspace=0.09)
for ax, (arm, label) in zip(
    axes, [("matched", "shown example scored"), ("independent", "independent scoring")]
):
    rows = [r for r in data if r["arm"] == arm]
    assert [int(r["end"]) for r in rows] == list(range(50, 401, 50))
    bottom = np.zeros(len(rows))
    for field, desc, color in (
        ("all_both", "All 4 pass both tests", "#166577"),
        ("groups_zero_to_neg", "1–3 pass both tests", "#F3C55B"),
        ("groups_zero_to_zero", "None pass both tests", "#BC4937"),
    ):
        height = np.array([100 * int(r[field]) / int(r["groups"]) for r in rows])
        ax.bar(range(8), height, 0.78, bottom, color=color, label=desc)
        bottom += height
    assert np.allclose(
        bottom, [100 * int(r["all_pass"]) / int(r["groups"]) for r in rows]
    )
    ax.set(
        xlabel=f"Training step ({label})",
        xlim=(-0.65, 7.65),
        ylim=(0, 100),
        yticks=range(0, 101, 20),
    )
    ax.set_xticks(range(8), [r["end"] for r in rows])
    ax.tick_params(length=2.5, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5EA", lw=0.6)
axes[0].set_ylabel("All pass shown test (% of groups)")
legend = fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.53, 1.01),
    frameon=False,
    ncol=3,
    handlelength=1.35,
    handletextpad=0.45,
    columnspacing=1.55,
)
fig.canvas.draw()
for artist in [legend, *axes]:
    bounds = artist.get_tightbbox(fig.canvas.get_renderer())
    assert all(fig.bbox.contains(x, y) for x, y in bounds.get_points())
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"rescore_both.{ext}", dpi=200)
