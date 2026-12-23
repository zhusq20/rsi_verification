"""Paper figure for MATH-500 paired differences and a reference-blind judge audit."""

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def draw(path):
    test = {(r["arm"], int(r["step"])): r for r in read_csv(path / "eval.csv")}
    judge = [r for r in read_csv(path / "distinct.csv") if r["step"] != "all"]
    colors = ["#126190", "#b54618"]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#787878",
            "legend.fontsize": 8.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.solid_capstyle": "round",
        }
    )
    fig = plt.figure(figsize=(7.12, 3.57), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.12, 1), wspace=0.06, hspace=0.075)
    effect = fig.add_subplot(grid[:, 0])
    errors = fig.add_subplot(grid[0, 1])
    missing = fig.add_subplot(grid[1, 1])
    y = np.arange(4)[::-1]
    arms = ["fp5", "fp10", "fn5", "fn10"]
    effect.set_yticks(y, ["FP 5%", "FP 10%", "FN 5%", "FN 10%"])
    effect.axvline(0, color="#6b7279", lw=1, ls=(0, (3, 2)))
    lim = 0
    for i, t in enumerate([4, 8]):
        rows = [test[(a, t)] for a in arms]
        delta, lo, hi = [
            np.array([float(r[k]) for r in rows])
            for k in ["delta_pp", "low_pp", "high_pp"]
        ]
        lim = max(lim, max(abs(lo)), max(abs(hi)))
        effect.errorbar(
            delta,
            y + (0.14 if not i else -0.14),
            xerr=[delta - lo, hi - delta],
            fmt="o" if not i else "s",
            ms=4.6,
            elinewidth=1.5,
            capsize=2.5,
            capthick=1.1,
            color=colors[i],
            label=f"Step {t}",
        )
    bound = int(np.ceil(lim + 0.35))
    effect.set_xlim(-bound, bound)
    effect.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    effect.grid(axis="x", color="#e4e7e8", lw=0.55)
    effect.set_axisbelow(True)
    effect.set_ylim(-0.52, 3.52)
    effect.set_xlabel(
        "MATH-500 accuracy vs. unmodified judge\n(percentage points, paired 95% CI)"
    )

    def legend(ax):
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            borderaxespad=0,
            handlelength=1.8,
            columnspacing=1.35,
            handletextpad=0.5,
        )

    legend(effect)
    steps = [int(r["step"]) for r in judge]
    for ax, labels in [
        (errors, ["False positive", "False negative"]),
        (missing, ["Wrong answer", "Correct answer"]),
    ]:
        for i, label in enumerate(labels):
            values = []
            for r in judge:
                if ax == errors:
                    v = float(r["review_fnr" if i else "review_fpr"])
                else:
                    abstain = int(
                        r["review_missing_right" if i else "review_missing_wrong"]
                    )
                    decided = sum(
                        int(r["review_" + k])
                        for k in (("tp", "fn") if i else ("tn", "fp"))
                    )
                    v = abstain / (abstain + decided)
                values.append(v * 100)
            ax.plot(
                steps,
                values,
                "o-" if not i else "s--",
                lw=1.45,
                ms=(6.35 if not i else 3.6) if ax == errors else 4.3,
                markerfacecolor=colors[i] if not i else "white",
                mew=1.2,
                color=colors[i],
                label=label,
            )
        legend(ax)
        ax.set_xticks(steps)
        ax.set_xlim(0.7, steps[-1] + 0.3)
        ax.grid(axis="y", lw=0.55, color="#dce1e4")
        ax.set_ylim(bottom=-ax.get_ylim()[1] * 0.09, top=ax.get_ylim()[1] * 1.06)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_ylabel("Judge error (%)" if ax == errors else "No verdict (%)")
    missing.set_xlabel("Training step")
    errors.tick_params(labelbottom=False)
    fig.align_ylabels([errors, missing])
    for ext, dpi in [("pdf", 300), ("png", 200)]:
        fig.savefig(
            path / f"fixed_judge.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.04
        )
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
