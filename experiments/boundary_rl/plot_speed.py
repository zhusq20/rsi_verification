"""Plot the complete, pre-update trajectory for each replication."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/full_rl/boundary-cf-v1/400"
BANDS = [
    ("0", "Hard (257)", "#496394", "s", "--"),
    ("1-7", "Frontier (77)", "#B74724", "o", "-"),
    ("8-16", "Easier (49)", "#08796F", "^", ":"),
]


def plot(result, dest):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.labelcolor": "#253c4a",
            "text.color": "#253c4a",
            "xtick.color": "#354f61",
            "ytick.color": "#354f61",
        }
    )
    n = result["visits"]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.9), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.207, top=0.82, wspace=0.115)
    x = np.arange(1, n + 1)
    for ax, seed in zip(axes, ("42", "137")):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dfe6ec", lw=0.7)
        ax.axhline(0, color="#8b9ba8", lw=0.9)
        ax.tick_params(length=0, pad=4)
        ax.set_xlim(0.7, n + 0.3)
        ax.set_xticks(x)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        for band, label, color, symbol, ls in BANDS:
            stats = result[seed]["primary"][band]
            ys = np.asarray(stats["series"]["specific"]) * 100
            assert len(ys) == n
            ax.plot(
                x,
                ys,
                label=label,
                color=color,
                ls=ls,
                marker=symbol,
                ms=5,
                mec="white",
                mew=0.65,
                lw=1.75,
                zorder=4 if band == "1-7" else 3,
            )
        ax.set_xlabel(f"Visit number (seed {seed})", labelpad=6)
        ax.margins(y=0.08)
    axes[0].set_ylabel("Excess false rewards (pp)", labelpad=4)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.53, 1.002),
    )
    for ext in ("pdf", "png"):
        fig.savefig(dest.with_suffix("." + ext), dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads((ROOT / "speed/results.json").read_text())
    assert data["visits"] == 12
    plot(data, HERE / "speed")
