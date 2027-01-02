"""Two paired contrasts at the recorded checkpoints. Labels are in percentage points."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/full_rl/boundary-400"
STEPS = json.loads((RUN / "plan.json").read_text())["checkpoints"]
X = np.array(STEPS)
data = json.loads((RUN / "trajectory.json").read_text())
assert len(data) == 2 * len(X)
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.labelcolor": "#213748",
        "text.color": "#213748",
        "xtick.color": "#354f61",
        "ytick.color": "#354f61",
    }
)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55))
fig.subplots_adjust(left=0.096, right=0.978, top=0.805, bottom=0.235, wspace=0.36)
for ax, split, label in zip(
    axes, ["train", "eval"], ["Training tasks (pp)", "Held-out tasks (pp)"]
):
    ax.set_xscale("log")
    ax.set_xlim(24, 495)
    ax.set_xticks(X, labels=[str(i) for i in X])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.tick_params(length=0, pad=4)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", lw=0.65, color="#e1e7eb")
    ax.set_axisbelow(True)
    ax.axhline(0, c="#738490", lw=0.9)
    for seed, offset, c, m, ls in [
        (42, 0.97, "#006D81", "o", "-"),
        (137, 1 / 0.97, "#B64621", "s", "--"),
    ]:
        points = [data[f"{seed}/{s}"][split]["effect"] for s in STEPS]
        y, lo, hi = [
            100 * np.array([p[k] for p in points]) for k in ("mean", "lo", "hi")
        ]
        ax.errorbar(
            X * offset,
            y,
            yerr=[y - lo, hi - y],
            fmt="none",
            ecolor=c,
            lw=1,
            capsize=2.2,
            alpha=0.78,
        )
        ax.plot(
            X * offset,
            y,
            lw=1.55,
            ls=ls,
            marker=m,
            ms=4.7,
            color=c,
            label=f"Seed {seed}",
            mec="white",
            mew=0.6,
        )
    ax.set_xlabel("Training step", labelpad=4)
    ax.set_ylabel(label, labelpad=4)
    ax.margins(y=0.1)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.52, 1.005),
)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"preference.{ext}", dpi=210, facecolor="white")
