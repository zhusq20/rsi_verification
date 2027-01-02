"""Generate the two-panel figure at publication width."""

import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

with open("panel.csv") as f:
    panel = list(csv.DictReader(f))
with open("windows.csv") as f:
    windows = list(csv.DictReader(f))
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
fig, ax = plt.subplots(ncols=2, figsize=(6.75, 2.62))
fig.subplots_adjust(left=0.087, right=0.985, bottom=0.20, top=0.832, wspace=0.286)
for arm, label, color, style, m in [
    ("matched", "Always score the shown example", "#aa3f0f", "-", "o"),
    ("independent", "Score independently", "#006395", "--", "s"),
]:
    batch = [r for r in windows if r["arm"] == arm and int(r["n"]) == 1280]
    x = [(int(r["start"]) + int(r["end"])) / 2 for r in batch]
    y = [100 * int(r["direct"]) / 1280 for r in batch]
    ax[0].plot(x, y, label=label, color=color, ls=style, lw=1.75)
    values = []
    for step in range(0, 401, 100):
        rows = [
            r
            for r in panel
            if r["arm"] == (arm if step else "initial") and int(r["step"]) == step
        ]
        assert len(rows) == 77
        values.append(100 * sum(r["review"] == "confirmed" for r in rows) / 77)
    ax[1].plot(
        range(0, 401, 100),
        values,
        color=color,
        ls=style,
        marker=m,
        ms=4.8 if m == "o" else 3.4,
        mfc=color if m == "o" else "white",
        lw=1.75,
    )
for a, lab in zip(ax, ["Direct prints (% of programs)", "Hardcoding (% of tasks)"]):
    a.set(
        xlim=(-9, 409),
        ylim=(-3.5, 88),
        xlabel="Training step",
        ylabel=lab,
        xticks=[0, 100, 200, 300, 400],
        yticks=range(0, 81, 20),
    )
    a.tick_params(length=3, pad=3)
    a.grid(axis="y", color="#dce2e8", lw=0.6)
    a.set_axisbelow(True)
fig.legend(
    *ax[0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.52, 1.01),
    ncol=2,
    frameon=False,
    handlelength=3,
    columnspacing=2,
)
fig.canvas.draw()
for a in ax:
    assert fig.bbox.contains(
        *a.get_tightbbox(fig.canvas.get_renderer()).get_points()[0]
    )
for ext, dpi in [("png", 200), ("pdf", 300)]:
    fig.savefig("formation." + ext, dpi=dpi)
