"""Paired B versus D endpoint estimates, rendered at the paper's 7-inch width."""

import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ARCHIVE = Path(__file__).resolve().parent / "bd_replications"


def plot(source=ARCHIVE / "contrasts.csv", target=ARCHIVE):
    with source.open() as f:
        rows = {
            (r["panel"], r["metric"], r["seeds"]): r
            for r in csv.DictReader(f)
            if r["step"] == "400"
        }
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
    labels = ["Seed 42", "Seed 142", "Seed 242", "New seeds", "All seeds"]
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.36), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.987, top=0.98, bottom=0.31, wspace=0.12)
    for ax, panel, metric, label, limits, ticks in [
        (
            axes[0],
            "pairs",
            "confirmed",
            "Hard-coding, 77 tasks",
            (-25, 5),
            [-20, -10, 0],
        ),
        (
            axes[1],
            "original",
            "strict",
            "All tests, 214 tasks",
            (-6, 8.8),
            [-4, 0, 4, 8],
        ),
        (axes[2], "fresh", "strict", "All tests, 256 tasks", (-6, 8.8), [-4, 0, 4, 8]),
    ]:
        ax.set(xlim=limits, xticks=ticks, ylim=(4.53, -0.52))
        ax.set_xlabel(label + "\nD − B (percentage points)", labelpad=4)
        ax.set_yticks(range(5), labels)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=2.7, pad=3)
        ax.axvline(0, color="#69798B", lw=0.95, zorder=1)
        ax.axhline(2.5, color="#CCD6E2", lw=0.85, zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E3E9F0", lw=0.65)
        for i, seed in enumerate(("42", "142", "242", "new", "all")):
            r = rows[panel, metric, seed]
            lo, mid, hi = (float(r[k]) for k in ("lo_pp", "delta_pp", "hi_pp"))
            assert limits[0] < lo <= mid <= hi < limits[1]
            ax.errorbar(
                mid,
                i,
                xerr=[[mid - lo], [hi - mid]],
                fmt="o" if i < 3 else "D",
                ms=4.5,
                color="#39567C" if i < 3 else "#00796D",
                elinewidth=1.55,
                capsize=2.6,
                capthick=1.15,
            )
    for ext in ("pdf", "png"):
        fig.savefig(target / ("stability." + ext), dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    plot()
