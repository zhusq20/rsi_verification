"""Draw the prespecified interaction from frozen estimates without fitting models."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "experiments/repair_replication/results"

with (DATA / "rates.csv").open() as f:
    rates = {
        (r["arm"], r["metric"]): float(r["percent"])
        for r in csv.DictReader(f)
        if r["panel"] == "p0" and r["seeds"] == "new"
    }
with (DATA / "contrasts.csv").open() as f:
    estimates = {
        r["seeds"]: [float(r[k]) for k in ("delta_pp", "low", "high")]
        for r in csv.DictReader(f)
        if (r["panel"], r["a"], r["b"], r["metric"])
        == ("p0", "WS", "Skip-S", "premium")
    }


def change(arm):
    return rates[arm, "both_error"] - rates[arm, "cross_error"]


assert abs(change("WS") - change("Skip-S") - estimates["new"][0]) < 2e-6

ink, faint, blue, orange = "#1a2d43", "#dbe2e8", "#176391", "#c14b21"
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9.3,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#a8b6c5",
        "axes.axisbelow": True,
        "grid.color": faint,
        "grid.linewidth": 0.65,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)
fig, (left, right) = plt.subplots(
    1, 2, figsize=(6.8, 2.48), gridspec_kw={"width_ratios": [1, 1.12]}
)
fig.subplots_adjust(left=0.087, right=0.977, top=0.945, bottom=0.24, wspace=0.46)

for arm, offset, color in (("Skip-S", -0.17, blue), ("WS", 0.17, orange)):
    values = [rates[arm, m] for m in ("cross_error", "both_error")]
    left.bar([offset, 1 + offset], values, width=0.31, color=color, label=arm)
left.set(
    ylim=(0, 25),
    xlim=(-0.48, 1.48),
    ylabel="False reward rate (%)",
    xlabel="Scored tests shown in prompt",
    yticks=range(0, 26, 5),
)
left.set_xticks([0, 1], ["One of two", "Both"])
left.grid(axis="y")
left.legend(
    loc="upper left",
    frameon=False,
    handlelength=1.25,
    handletextpad=0.52,
    borderaxespad=0.3,
)

right.set(
    xlim=(-1, 41),
    ylim=(-0.55, 3.55),
    xticks=range(0, 41, 10),
    xlabel="Extra increase for WS vs. Skip-S (pp)",
)
right.set_yticks([3, 2, 1, 0], ["Seed 42", "Seed 142", "Seed 242", "142 & 242"])
right.grid(axis="x")
right.axvline(0, color="#728099", linewidth=0.85)
right.axhline(0.5, color=faint, linewidth=0.9)
for y, seed in zip((3, 2, 1, 0), ("42", "142", "242", "new")):
    mid, lo, hi = estimates[seed]
    c = "#67798b" if seed == "42" else ink
    right.errorbar(
        mid,
        y,
        xerr=[[mid - lo], [hi - mid]],
        color=c,
        marker="D" if y == 0 else "o",
        markersize=5.9 if y == 0 else 5.1,
        capsize=3.1,
        capthick=1.1,
        linewidth=1.35,
    )
for ext, dpi in (("pdf", 300), ("png", 180)):
    fig.savefig(HERE / ("visibility." + ext), dpi=dpi)
