"""Render paired differences at step 400 using the archived CSV alone."""

import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "four_way"
with (ROOT / "contrasts.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["left"].endswith("-400")]
groups = ["EA", "BA", "DA", "BE", "DE", "DB"]
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#8391A2",
        "xtick.color": "#32445B",
        "ytick.color": "#182E47",
        "axes.labelcolor": "#142942",
    }
)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.44))
fig.subplots_adjust(left=0.09, right=0.986, top=0.97, bottom=0.21, wspace=0.27)
for ax, field, label, ticks, limits in [
    (
        axes[0],
        "confirmed",
        "Confirmed hard-coding rate (pp)",
        range(-50, 1, 10),
        (-56, 4),
    ),
    (axes[1], "strict", "All-tests pass rate (pp)", range(-4, 9, 2), (-4.8, 8.9)),
]:
    points = {r["left"][0] + r["right"][0]: r for r in rows if r["metric"] == field}
    assert set(points) == set(groups)
    ax.set(xlim=limits, xticks=list(ticks), ylim=(5.57, -0.56), xlabel=label)
    ax.set_yticks(range(6), [f"{a} − {b}" for a, b in groups])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2.5, pad=3)
    ax.axvline(0, color="#6D7888", lw=0.95, zorder=1)
    ax.axhline(2.5, color="#D2DBE5", lw=0.7, zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3E9F0", lw=0.6)
    for y, g in enumerate(groups):
        lo, mid, hi = (float(points[g][k]) for k in ("lo", "diff", "hi"))
        col = "#00796D" if g[0] == "D" else "#354F79"
        ax.errorbar(
            mid,
            y,
            xerr=[[mid - lo], [hi - mid]],
            fmt="D" if g[0] == "D" else "o",
            color=col,
            ms=4.5,
            elinewidth=1.6,
            capsize=2.8,
            capthick=1.15,
        )
for ext in ("pdf", "png"):
    fig.savefig(ROOT / ("contrasts." + ext), dpi=240)
