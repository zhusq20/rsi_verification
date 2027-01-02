"""One-column plot from the checked summary tables, with no model dependency."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from corpus import HERE


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def main():
    data = read("diagnostic.csv")
    intervals = read("intervals.csv")
    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig, ax = plt.subplots(figsize=(3.25, 2.14))
    labels = ["Base", "Step 400", "800 stay", "800 switch"]
    for i, state in enumerate(["base", "trunk", "stay", "switch"]):
        rows = [r for r in data if r["state"] == state]
        assert len(rows) == 2
        ci = next(
            r
            for r in intervals
            if r["condition"] == "normal" and r["fit"] == r["test"] == state
        )
        x = float(ci["probe"])
        lo, hi = float(ci["probe_lo"]), float(ci["probe_hi"])
        pooled, control = [
            np.mean([float(r[k]) for r in rows])
            for k in ["pooled", "pooled_question_mean"]
        ]

        def label(s):
            return s if i == 0 else None

        ax.errorbar(
            x,
            i,
            xerr=[[x - lo], [hi - x]],
            color="#006d77",
            fmt="o",
            ms=4,
            capsize=2,
            lw=1,
            label=label("Within question"),
        )
        ax.plot(pooled, i - 0.12, "s", ms=4, color="#ba4800", label=label("Pooled"))
        ax.plot(
            control,
            i + 0.12,
            "^",
            mfc="white",
            mec="#3e4165",
            ms=4.5,
            label=label("Pooled, question mean"),
        )
    ax.set(
        xlim=(0.29, 0.96),
        xticks=np.arange(0.3, 0.96, 0.1),
        yticks=range(4),
        yticklabels=labels,
        ylim=(3.5, -0.5),
        xlabel="Pairwise ranking accuracy",
    )
    ax.tick_params(axis="y", length=0)
    ax.axvline(0.5, ls="--", lw=0.85, c="#747474", zorder=0)
    ax.grid(axis="x", alpha=0.16)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(
        [handles[i] for i in [2, 0, 1]],
        [names[i] for i in [2, 0, 1]],
        ncol=2,
        frameon=False,
        fontsize=7.1,
        loc="upper center",
        columnspacing=1,
        handletextpad=0.25,
        handlelength=1.35,
    )
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.225, top=0.75)
    fig.savefig(HERE / "ranking.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / "ranking.png", dpi=230)
    plt.close(fig)


if __name__ == "__main__":
    main()
