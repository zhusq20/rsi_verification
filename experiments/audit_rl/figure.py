"""Draw paired task intervals from the final exported comparison table."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
models = {
    "R": "Random",
    "P": "Priority",
    "H": "History",
    "M": "Mixture",
    "G": "Maximin",
    "A": "Adaptive",
}
labels = {
    "partial": "Old-test errors\n(all draws, pp)",
    "partial_stopped": "Old-test errors\n(stopped draws, pp)",
    "full": "All eight passed\n(all draws, pp)",
    "pass8": "Solved at least once\n(problems, pp)",
}


def draw():
    with (ROOT / "results" / "contrasts.csv").open() as f:
        data = {(r["contrast"], r["metric"]): r for r in csv.DictReader(f)}
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#abb5be",
            "axes.labelcolor": "#182930",
            "xtick.color": "#253845",
            "ytick.color": "#253845",
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.35), sharey=True)
    for i, (ax, (key, label)) in enumerate(zip(axes, labels.items(), strict=True)):
        ax.axvline(0, color="#82929c", lw=0.8, ls="--")
        for j, a in enumerate(models):
            r = data[f"{a}-S@192", key]
            x, lwr, upr = [float(r[k]) for k in ("estimate", "lo", "hi")]
            color = "#1e4773" if i < 2 else "#00786e"
            ax.errorbar(
                x,
                j,
                xerr=[[x - lwr], [upr - x]],
                fmt="o",
                color=color,
                markersize=4,
                lw=1.1,
                capsize=2.2,
            )
        ax.set_xlabel(label)
        ax.set_yticks(range(len(models)), models.values())
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.grid(axis="y", color="#edf0f3", linewidth=0.85)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=4, steps=[1, 2, 4, 5, 10], integer=True)
        )
        ax.margins(x=0.12)
    fig.subplots_adjust(left=0.106, right=0.986, bottom=0.28, top=0.98, wspace=0.17)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outcomes.{ext}", dpi=240)


if __name__ == "__main__":
    draw()
