"""Recompute the held-out trajectories and paired comparisons through step 175."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from fixed_analysis import evaluation, paired, table
from fixed_design import ARMS, read, design

OUT = Path(__file__).resolve().parent
RUN = OUT.parents[1] / "runs/tango/fixed-judge-eurus-02/seed-42"
END = 175


def compare(a, t, b, u):
    x, y = [read(RUN / arm / f"eval-{step}.jsonl") for arm, step in [(a, t), (b, u)]]
    pairs = list(zip(x, y, strict=True))
    assert len(pairs) == 500 and all(i["id"] == j["id"] for i, j in pairs)
    results = paired([v["correct"] for v in x], [v["correct"] for v in y])
    both = [(i, j) for i, j in pairs if i["status"] == j["status"] == "stop"]
    assert all(not v["correct"] for v in x + y if v["status"] == "length")
    return dict(
        arm=a,
        step=t,
        reference=b,
        reference_step=u,
        **results,
        arm_cut_only_losses=sum(
            i["status"] == "length" and j["correct"] for i, j in pairs
        ),
        reference_cut_only_wins=sum(
            j["status"] == "length" and i["correct"] for i, j in pairs
        ),
        both_finished=len(both),
        correct_both_finished_arm=sum(i["correct"] for i, j in both),
        correct_both_finished_reference=sum(j["correct"] for i, j in both),
    )


def plot(stats, steps):
    styles = [
        ("baseline", "Unmodified judge", "#323947", "o", "-"),
        ("fp5", "FP 5%", "#008881", "s", (0, (4, 2))),
        ("fp10", "FP 10%", "#1D5EB0", "^", "-"),
        ("fn5", "FN 5%", "#B06502", "D", (0, (4, 2))),
        ("fn10", "FN 10%", "#B32553", "o", "-"),
    ]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.86))
    fig.subplots_adjust(left=0.074, right=0.985, top=0.83, bottom=0.17, wspace=0.24)
    for key, label, color, marker, ls in styles:
        rows = [r for r in stats if r["arm"] == key]
        assert [r["step"] for r in rows] == steps and all(r["n"] == 500 for r in rows)
        for ax, values in zip(
            axes,
            [[100 * r["accuracy"] for r in rows], [r["truncated"] / 5 for r in rows]],
            strict=True,
        ):
            ax.plot(
                steps,
                values,
                label=label,
                marker=marker,
                ms=4.0 if key != "baseline" else 5,
                linestyle=ls,
                lw=1.55,
                color=color,
                markerfacecolor="white"
                if key.endswith("5") or key == "baseline"
                else color,
                markeredgewidth=1.05,
            )
    for ax in axes:
        ax.set_xlabel("Training step")
        ax.set_xticks(range(0, END + 1, 25))
        ax.tick_params(length=3, pad=3)
        ax.set_xlim(-4, END + 4)
        ax.grid(axis="y", color="#d6dde2", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("MATH-500 accuracy (%)")
    axes[0].set_yticks(range(66, 74, 2))
    axes[0].set_ylim(65, 73.25)
    axes[1].set_ylabel("Truncated responses (%)")
    axes[1].set_yticks(range(8, 25, 4))
    axes[1].set_ylim(7.5, 24.8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=5,
        frameon=False,
        handlelength=2.3,
        columnspacing=1.35,
        handletextpad=0.55,
        bbox_to_anchor=(0.53, 1.01),
    )
    for fmt in ("pdf", "png"):
        fig.savefig(
            OUT / f"math500_175.{fmt}", dpi=200, bbox_inches="tight", pad_inches=0.035
        )
    plt.close(fig)


if __name__ == "__main__":
    steps = [s for s in design(RUN)["eval_steps"] if s <= END]
    stats = [r for r in evaluation(RUN, False, {}, archived=True) if r["step"] <= END]
    assert steps[-1] == END and len(stats) == len(steps) * len(ARMS)
    table(OUT / "eval.csv", stats)
    table(
        OUT / "paired_175.csv",
        [compare(a, END, "baseline", END) for a in ARMS if a != "baseline"]
        + [compare(a, END, a, 125) for a in ARMS],
    )
    plot(stats, steps)
