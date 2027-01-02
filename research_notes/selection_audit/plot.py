"""Draw the exploratory selection results from the saved summaries."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
with (HERE / "scores.csv").open() as f:
    rates = {
        (r["policy"], r["metric"]): float(r["percent"])
        for r in csv.DictReader(f)
        if r["panel"] == "original"
    }
with (HERE / "contrasts.csv").open() as f:
    gaps = {
        r["metric"]: [float(r[k]) for k in ("diff_pp", "lo", "hi")]
        for r in csv.DictReader(f)
        if r["panel"] == "paired"
        and r["left"] == "matched-400"
        and r["right"] == "independent-400"
    }

ink, muted, red, blue = "#152e40", "#465f72", "#ac4320", "#036686"
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b1c2cb",
        "pdf.fonttype": 42,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
    }
)
fig, (a, b) = plt.subplots(1, 2, figsize=(8.65, 3.2))
fig.subplots_adjust(left=0.064, right=0.975, top=0.78, bottom=0.19, wspace=0.52)
for ax, title, sub in [
    (
        a,
        "A    Progress on original prompts",
        "214 held-out tasks   /   Matched training",
    ),
    (
        b,
        "B    Which model scores higher?",
        "77 held-out pairs   /   Matched minus independent",
    ),
]:
    ax.text(0, 1.22, title, transform=ax.transAxes, weight="bold", fontsize=10.5)
    ax.text(0, 1.105, sub, transform=ax.transAxes, color=muted, fontsize=8.6)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
a.grid(axis="y", color="#e4ebef")
steps = [0, 100, 200, 300, 400]
for metric, color, label, marker in [
    ("public_all", red, "Public", "o"),
    ("all_tests", blue, "All tests", "s"),
]:
    y = [rates["initial-0" if not s else f"matched-{s}", metric] for s in steps]
    a.plot(steps, y, marker=marker, color=color, ms=4.5, lw=2)
    a.text(
        423, y[-1], f"{label}\n{y[-1]:.1f}%", color=color, va="center", weight="bold"
    )
a.set(
    xlim=(-9, 557),
    ylim=(0, 60),
    xticks=steps,
    yticks=[0, 20, 40, 60],
    yticklabels=["0%", "20%", "40%", "60%"],
    xlabel="Training step",
)
b.axvline(0, color="#8ba1af", lw=1)
b.axhline(0.5, color="#d3dfe6", lw=0.9, ls="--")
labels = ["Shown", "Random A/B", "Unshown", "Extra tests"]
for i, metric in enumerate(["shown", "uniform_ab", "other", "extra_all"]):
    d, lo, hi = gaps[metric]
    c = red if d > 0 else blue
    b.errorbar(
        d, 3 - i, xerr=[[d - lo], [hi - d]], fmt="o", color=c, lw=1.7, capsize=3, ms=5
    )
    b.text(
        hi + 2.2 if d > 0 else 2.2,
        3 - i,
        f"{d:+.1f}",
        color=c,
        va="center",
        weight="bold",
    )
b.set(
    xlim=(-33, 65),
    ylim=(-0.54, 3.52),
    yticks=[3, 2, 1, 0],
    yticklabels=labels,
    xticks=[-20, 0, 20, 40, 60],
    xlabel="Pass rate difference at step 400 (percentage points)",
)
for ext in ("png", "pdf"):
    fig.savefig(HERE / ("selection." + ext), dpi=230)
