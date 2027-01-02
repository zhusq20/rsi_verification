"""Render the descriptive pilot, with no smoothing or model-based extrapolation."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE / "pilot.csv").open() as f:
    rows = list(csv.DictReader(f))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 10,
        "text.color": "#142C3A",
        "ytick.color": "#476270",
        "xtick.color": "#476270",
    }
)
fig, axs = plt.subplots(1, 3, figsize=(12.1, 4.6))
fig.subplots_adjust(left=0.055, right=0.943, top=0.70, bottom=0.25, wspace=0.37)
fig.text(
    0.02,
    0.92,
    "Which hidden test accepts an incorrect program?",
    fontsize=17,
    weight="bold",
)
fig.text(
    0.02,
    0.852,
    "Qwen3-1.7B   /   CodeContests   /   512 training tasks   /   one seed   /   non-overlapping 80-step windows",
    color="#476270",
)
params = [
    ("strict", "A    All ten tests pass", (20, 47), [20, 30, 40], 100),
    (
        "alignment",
        "B    First test wins a disagreement",
        (39, 88),
        [40, 50, 60, 70, 80],
        100,
    ),
    ("R", "C    Excess errors on the first test", (-1.6, 7.6), [-1, 0, 2, 4, 6], 100),
]
for a, (key, title, lim, ticks, scale) in zip(axs, params):
    a.set_title(title, loc="left", size=11, pad=12, weight="bold")
    a.set(xlim=(55, 830), ylim=lim, xticks=[80, 240, 400, 560, 720], yticks=ticks)
    a.set_yticklabels([str(t) + ("%" if key != "R" else "") for t in ticks])
    a.tick_params(length=0, pad=5, labelsize=9)
    a.spines[:].set_visible(False)
    a.yaxis.grid(True, color="#DDE4E8", lw=0.7)
    if key != "strict":
        a.axhline(50 if key == "alignment" else 0, color="#91A3AB", lw=1.1, ls="--")
    for arm, c, label, m in [
        ("single", "#BA451E", "One test sets the reward", "o"),
        ("eight", "#096681", "All eight tests set the reward", "s"),
    ]:
        subset = [r for r in rows if r["arm"] == arm]
        ys = (
            np.array(
                [
                    float(r[key]) / (float(r["programs"]) if key == "strict" else 1)
                    for r in subset
                ]
            )
            * scale
        )
        xs = [int(r["end"]) for r in subset]
        a.plot(xs, ys, color=c, lw=2.1, marker=m, ms=4, label=label)
        a.text(
            838,
            ys[-1],
            f"{ys[-1]:.1f}" + ("%" if key != "R" else " pp"),
            va="center",
            color=c,
            fontsize=9.8,
            weight="bold",
        )
    a.set_xlabel("Training step at window end", size=9, color="#476270", labelpad=7)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="center left",
    bbox_to_anchor=(0.011, 0.798),
    frameon=False,
    ncol=2,
    fontsize=9,
)
fig.text(
    0.02,
    0.078,
    "B   Among programs failing the separate audit, compare test 1 with each of tests 2–8. Count only comparisons where exactly one test accepts.",
    fontsize=9,
    color="#455D6B",
)
fig.text(
    0.02,
    0.033,
    "C   Subtract reverse wins from first-test wins, then divide by all program–test comparisons. Incomplete executions contribute zero net wins.",
    fontsize=9,
    color="#455D6B",
)
fig.savefig(HERE / "pilot.png", dpi=160)
fig.savefig(HERE / "pilot.pdf")
