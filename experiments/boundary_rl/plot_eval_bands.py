"""Paired question intervals for the three difficulty groups."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "runs/full_rl/boundary-cf-v1/400/eval-difficulty/results.json"


def plot(data=DATA, group="eight", filename="eval_bands"):
    d = json.loads(data.read_text())[group]
    bands = ["0", "1-7", "8-16"]
    y = np.array([2, 1, 0])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.labelcolor": "#22384a",
            "text.color": "#22384a",
            "xtick.color": "#354f61",
            "ytick.color": "#354f61",
        }
    )
    fig, ax = plt.subplots(figsize=(6.6, 2.95))
    fig.subplots_adjust(
        left=0.23 if group == "new" else 0.207, right=0.965, top=0.81, bottom=0.215
    )
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", lw=0.7, color="#dee6eb")
    ax.axvline(0, color="#52667c", lw=1.2)
    for yy in (0.5, 1.5):
        ax.axhline(yy, color="#d8e0e4", lw=0.65)
    for j, (name, color, marker) in enumerate(
        [
            ("Seed 42", "#007984", "o"),
            ("Seed 137", "#BC5127", "s"),
            ("Mean", "#172b49", "D"),
        ]
    ):
        m, lo, hi = (100 * np.array([d[b]["preference"][j] for b in bands])).T
        ax.errorbar(
            m,
            y + 0.235 * (1 - j),
            xerr=[m - lo, hi - m],
            fmt=marker,
            ms=5,
            color=color,
            elinewidth=1.8 if j == 2 else 1.1,
            capsize=2.6,
            mec="white",
            mew=0.7,
            label=name,
        )
    ax.set_ylim(-0.45, 2.45)
    bound = max(abs(v) for b in bands for row in d[b]["preference"] for v in row) * 100
    step = next(s for s in (1, 2, 2.5, 3, 4, 5, 10, 20, 50) if bound <= s * 5)
    ax.set_xlim(-5.2 * step, 5.2 * step)
    ax.set_xticks(np.arange(-5, 6) * step)
    ax.set_yticks(
        y,
        [
            f"{label} (n = {d[b]['n']})"
            for label, b in zip(("Hard", "Frontier", "Easier"), bands)
        ],
    )
    ax.tick_params(length=0, pad=4)
    ax.set_xlabel("Preference difference on held-out problems (pp)", labelpad=6)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.56, 1.0))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{filename}.{ext}", facecolor="white", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--expanded"]:
        plot(DATA.parents[1] / "expanded/results.json", "new", "expanded_bands")
    else:
        plot()
