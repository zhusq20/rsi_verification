"""Paired treatment effects for the two prespecified strata."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).parent / "results"
with (folder / "contrasts.csv").open() as f:
    data = {
        (r["split"], r["contrast"], r["metric"]): r
        for r in csv.DictReader(f)
        if r["band"] == "eligible"
    }
plt.rcParams.update(
    {
        "font.size": 9.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)
fig, ax = plt.subplots(figsize=(6.9, 3.2))
ax.axvline(0, color="#526478", linewidth=1.1)
ax.axhline(1.5, color="#c6ced5", linewidth=0.75)
for j, (key, label, marker, color) in enumerate(
    [
        ("partial", "Partial solution", "o", "#b24625"),
        ("full", "All eight passed", "s", "#096d84"),
    ]
):
    for i, (s, c) in enumerate(
        [("train", "no_T"), ("train", "has_T"), ("test", "no_T"), ("test", "has_T")]
    ):
        d = data[s, c, key]
        mid, lo, hi = [float(d[k]) * 100 for k in ("estimate", "lo8", "hi8")]
        ax.errorbar(
            mid,
            3 - i + 0.135 - 0.27 * j,
            xerr=[[mid - lo], [hi - mid]],
            label=label if i == 0 else None,
            fmt=marker,
            color=color,
            markersize=5.5,
            linewidth=1.65,
            capsize=3,
            markeredgecolor="white",
            markeredgewidth=0.65,
        )
ax.set_yticks(
    [3, 2, 1, 0],
    [
        "Training · None pass",
        "Training · At least one passes",
        "Held out · None pass",
        "Held out · At least one passes",
    ],
)
ax.tick_params(axis="y", length=0, pad=7)
ax.set_xticks(range(-30, 31, 10))
ax.set_xlim(-35, 35)
ax.set_ylim(-0.53, 3.53)
ax.set_xlabel("Effect of using the single test (percentage points)")
ax.grid(axis="x", color="#d9dfe4", linewidth=0.6, zorder=-2)
ax.set_axisbelow(True)
ax.legend(
    ncols=2,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.005),
    frameon=False,
    handletextpad=0.35,
    columnspacing=1.5,
    borderaxespad=0,
)
fig.tight_layout(pad=0.45)
for ext in ("pdf", "png"):
    fig.savefig(folder / ("effects." + ext), dpi=180)
