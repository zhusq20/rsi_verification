"""Paper-size vector graphics from the archived numerical results. No GPU or raw runs."""

import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "experiments/signal_replay/results"
EARLY = ROOT / "experiments/p0_codecontests/bd_replications"
INK = "#132e43"
TEAL = "#00786e"
RUST = "#bc4d25"
SLATE = "#496885"
GRAY = "#879caf"
LIGHT = "#d6e1e8"
WIDTH = 6.45

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.7,
        "axes.labelsize": 8.7,
        "axes.edgecolor": GRAY,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "xtick.major.size": 2.7,
        "ytick.major.size": 0,
        "xtick.major.pad": 3.2,
        "ytick.major.pad": 4.5,
        "axes.linewidth": 0.7,
        "lines.solid_capstyle": "round",
        "legend.fontsize": 8.3,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "svg.hashsalt": "signal-replay-v1",
    }
)


def rows(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))


def export(fig, name):
    fig.canvas.draw()
    bounds = fig.bbox
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for label in [
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            ax.xaxis.label,
            ax.yaxis.label,
        ]:
            if not label.get_text() or not label.get_visible():
                continue
            b = label.get_window_extent(renderer)
            assert (
                b.x0 >= -0.3
                and b.y0 >= -0.3
                and b.x1 <= bounds.x1 + 0.3
                and b.y1 <= bounds.y1 + 0.3
            ), (label.get_text(), b, bounds)
        legend = ax.get_legend()
        if legend:
            b = legend.get_window_extent(renderer)
            assert b.x0 > 0 and b.y0 > 0 and b.x1 < bounds.x1 and b.y1 < bounds.y1, (
                b,
                bounds,
            )
    for ext in ("pdf", "svg", "png"):
        fig.savefig(
            HERE / f"{name}.{ext}",
            dpi=250,
            metadata={"Creator": "Matplotlib", "Date": None}
            if ext == "svg"
            else {"CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else None,
        )
    plt.close(fig)


def grid(ax):
    ax.grid(axis="x", color=LIGHT, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def motivation():
    values = {
        (r["panel"], r["metric"]): r
        for r in rows(EARLY / "contrasts.csv")
        if r["seeds"] == "all" and r["step"] == "400"
    }
    q = json.loads((RESULTS / "case-audit.json").read_text())
    fig = plt.figure(figsize=(WIDTH, 2.04))
    ax = fig.add_axes([0.167, 0.295, 0.337, 0.647])
    ax.set(xlim=(-18, 6), xticks=[-15, -10, -5, 0, 5], ylim=(2.55, -0.55))
    ax.set_yticks(
        [0, 1, 2], ["Copying\n77 tasks", "All tests\n214 tasks", "All tests\n256 tasks"]
    )
    ax.set_xlabel("Always strict − withdrawal\n(percentage points)", labelpad=4)
    grid(ax)
    ax.axvline(0, color=GRAY, lw=1.0)
    ax.axhline(0.50, color=LIGHT, lw=0.7)
    for i, (k, m) in enumerate(
        [("pairs", "confirmed"), ("original", "strict"), ("fresh", "strict")]
    ):
        r = values[k, m]
        a, b, c = map(float, (r["lo_pp"], r["delta_pp"], r["hi_pp"]))
        ax.errorbar(
            b,
            i,
            xerr=[[b - a], [c - b]],
            fmt="D" if i == 0 else "o",
            ms=5.0,
            color=TEAL if i == 0 else INK,
            capsize=3,
            elinewidth=1.7,
            capthick=1.25,
        )
    bx = fig.add_axes([0.686, 0.253, 0.301, 0.738])
    bx.set(xlim=(-0.5, 1.5), ylim=(4.73, -0.5))
    bx.set_yticks(
        [0, 1, 2, 3, 4.22],
        ["Current 1", "Current 2", "Current 3", "Current 4", "History"],
    )
    bx.set_xticks([0, 1], ["Shown", "Second"])
    bx.tick_params(axis="x", length=0, pad=3)
    bx.spines["bottom"].set_visible(False)
    bx.axhspan(3.65, 4.73, color="#e8f4f1", zorder=0)
    for i, r in enumerate(q["known_cases"]):
        for j, k in enumerate(["shown", "other"]):
            ok = r[k] == "pass"
            bx.plot(
                j,
                i if i != 4 else 4.22,
                marker="o" if ok else "x",
                mew=1.6,
                ms=5.9,
                color=TEAL if ok else RUST,
                ls="none",
            )
    for y in (0.5, 1.5, 2.5, 3.65):
        bx.axhline(y, color=LIGHT, lw=0.65)
    bx.axvline(0.5, color=LIGHT, lw=0.65)
    bx.legend(
        [
            Line2D([], [], ls="", marker=m, ms=5.3, mew=1.4, color=c)
            for m, c in [("o", TEAL), ("x", RUST)]
        ],
        ["Pass", "Fail"],
        loc="center",
        ncol=2,
        bbox_to_anchor=(0.48, -0.256),
        handlelength=0.85,
        columnspacing=1.4,
        handletextpad=0.45,
    )
    export(fig, "motivation")


def quality():
    keys = [
        "matched-42",
        "independent-42",
        "A-42",
        "E-42",
        "B-42",
        "B-142",
        "B-242",
        "D-42",
        "D-142",
        "D-242",
    ]
    data = {r["trajectory"]: r for r in rows(RESULTS / "archive/trajectories.csv")}
    windows = rows(RESULTS / "archive/windows.csv")
    selected = [windows[i] for i in [0, 1, 10, 11]]
    fig = plt.figure(figsize=(WIDTH, 2.93))
    ax = fig.add_axes([0.166, 0.162, 0.300, 0.682])
    ax.set(ylim=(3.49, -0.49), xlim=(0, 48), xticks=[0, 10, 20, 30, 40])
    ax.set_yticks(
        range(4),
        [
            "100 steps\nSame display",
            "100 steps\nEither display",
            "300 steps\nSame display",
            "300 steps\nEither display",
        ],
    )
    ax.set_xlabel("Coverage of 1,498 groups (%)", labelpad=4)
    grid(ax)
    colors = [SLATE, TEAL]
    for i, r in enumerate(selected):
        assert int(r["events"]) == 1498
        for j, k in enumerate(("available", "strict_any")):
            ax.barh(
                i + (j - 0.5) * 0.275,
                100 * int(r[k]) / 1498,
                height=0.233,
                color=colors[j],
            )
    ax.axhline(1.5, color=LIGHT, lw=0.8)
    ax.legend(
        [mpl.patches.Patch(color=c) for c in colors],
        ["Pass both training tests", "Pass all available tests"],
        loc="upper left",
        bbox_to_anchor=(-0.455, 1.18),
        handlelength=1.2,
        labelspacing=0.23,
        borderaxespad=0,
    )
    bx = fig.add_axes([0.686, 0.162, 0.297, 0.737])
    bx.set(ylim=(9.62, -0.62), xlim=(18, 73), xticks=[20, 30, 40, 50, 60, 70])
    bx.set_yticks(
        range(len(keys)),
        [
            "Matched",
            "Independent",
            "Shown only",
            "Rescore ties",
            "Withdraw · 42",
            "Withdraw · 142",
            "Withdraw · 242",
            "Strict · 42",
            "Strict · 142",
            "Strict · 242",
        ],
    )
    bx.set_xlabel("All tests passed (%)", labelpad=4)
    grid(bx)
    for v in (1.5, 3.5, 6.5):
        bx.axhline(v, color=LIGHT, lw=0.7)
    for y, k in enumerate(keys):
        a = 100 * float(data[k]["strict_priority"])
        b = 100 * int(data[k]["strict_bank"]) / int(data[k]["bank"])
        bx.plot([a, b], [y, y], color=GRAY, lw=1.25)
        bx.plot(a, y, marker="D", ms=4.6, color=RUST, ls="")
        bx.plot(b, y, marker="o", ms=5.3, color=TEAL, ls="")
    bx.legend(
        [
            Line2D([], [], ls="", marker=m, ms=5.2, color=c)
            for m, c in [("D", RUST), ("o", TEAL)]
        ],
        ["Targeted", "Uniform"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.422, 1.025),
        borderaxespad=0,
        handletextpad=0.4,
        columnspacing=1.1,
        handlelength=0.95,
    )
    export(fig, "archive")


def online():
    panel = RESULTS / "pilot-42"
    periods = [
        r for r in rows(panel / "trigger-periods.csv") if int(r["groups"]) == 800
    ]
    slots = {
        r["group"]: r
        for r in rows(panel / "slot-summary.csv")
        if r["start"] == "301" and r["end"] == "400"
    }
    fig = plt.figure(figsize=(WIDTH, 2.33))
    ax = fig.add_axes([0.091, 0.255, 0.378, 0.555])
    ax.set(
        xlim=(317, 408),
        xticks=[325, 350, 375, 400],
        ylim=(0, 105),
        yticks=[0, 25, 50, 75, 100],
    )
    ax.set_xlabel("End of 25-step interval (step)")
    ax.set_ylabel("Priority slots filled (%)", labelpad=3.2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=0.65)
    for arm, name, color, style, symbol in [
        ("A", "Shown only", SLATE, (0, (5, 2.1)), "s"),
        ("S", "Strict", TEAL, (0, (1.3, 1.35)), "o"),
        ("T", "Targeted", RUST, "-", "D"),
    ]:
        p = [r for r in periods if r["model"] == arm]
        x = [int(r["end"]) for r in p]
        assert x == [325, 350, 375, 400]
        y = [int(r["hits"]) * 2 for r in p]
        ax.plot(
            x,
            y,
            ls=style,
            marker=symbol,
            ms=4.8,
            lw=1.6,
            color=color,
            label=name,
            mew=0.45,
            mec="white",
            clip_on=False,
        )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.455, 1.052),
        ncol=3,
        borderaxespad=0,
        handlelength=1.42,
        columnspacing=0.86,
        handletextpad=0.36,
    )
    extra = {
        r["group"]: r
        for r in rows(RESULTS / "incremental/selected.csv")
        if r["trajectory"] == "T" and r["reference"] == "A" and r["audit"] == "strict"
    }
    order = ("common", "R_only", "T_only")
    bx = fig.add_axes([0.64, 0.255, 0.344, 0.555])
    bx.set(xlim=(0, 70), xticks=[0, 20, 40, 60], ylim=(2.53, -0.53))
    bx.set_yticks(
        [0, 1, 2], ["Shared\n125 slots", "R only\n75 slots", "T only\n75 slots"]
    )
    bx.set_xlabel("Stored programs passing (slots)")
    grid(bx)
    original = [int(slots[k]["strict"]) for k in order]
    total = [0, 0, 0]
    for field, label, col in [
        ("new", "Only archive", TEAL),
        ("shared", "Both pass", SLATE),
    ]:
        values = [int(extra[k][field]) for k in order]
        bx.barh(
            range(3),
            values,
            left=total,
            height=0.50,
            color=col,
            edgecolor="white",
            linewidth=0.48,
            label=label,
        )
        total = [x + y for x, y in zip(total, values, strict=True)]
    assert total == original and total[1] - total[2] == 32
    bx.legend(
        loc="lower center",
        bbox_to_anchor=(0.375, 1.052),
        ncol=2,
        borderaxespad=0,
        handlelength=1.1,
        columnspacing=1,
        handletextpad=0.45,
    )
    export(fig, "online")


def local():
    from collections import defaultdict
    from statistics import mean

    folder = RESULTS / "pilot-42"
    fig = plt.figure(figsize=(WIDTH, 2.55))
    ax = fig.add_axes([0.250, 0.238, 0.742, 0.728])
    ys = [0.0, 1.0, 2.23, 3.23]
    specs = [
        ("local-quality", "TR_history_gap", None, "Stored program", 66, INK),
        ("local-quality", "TR_other_gap", None, "Other program", 44, SLATE),
        ("small/local", "TR_history_gap", "1", "Stored, passes", 30, TEAL),
        ("small/local", "TR_history_gap", "0", "Stored, fails", 51, RUST),
    ]
    ax.set(xlim=(-6.7, 20.5), xticks=[-5, 0, 5, 10, 15, 20], ylim=(3.82, -0.62))
    ax.set_yticks(ys, [f"{s[3]} ({s[4]})" for s in specs])
    ax.set_xlabel(
        "Targeted − uniform change in log-probability gap (10⁻³ nat/token)", labelpad=4
    )
    grid(ax)
    ax.axvline(0, color=GRAY, lw=1.05)
    ax.axhline(1.62, color=LIGHT, lw=0.8)
    for y, (data, field, cond, label, n, col) in zip(ys, specs, strict=True):
        g = defaultdict(list)
        for r in rows(folder / f"{data}.csv"):
            if r[field] and (cond is None or r["small"] == cond):
                g[int(r["step"])].append(1000 * float(r[field]))
        scores = [mean(v) for v in g.values()]
        assert len(scores) == n
        # Place nearby dots on neighboring levels, preserving every x coordinate.
        placed = []
        for x in sorted(scores):
            for i in range(80):
                off = ((i + 1) // 2) * (1 if i % 2 else -1) * 0.098
                if all(
                    ((x - a) / 0.234) ** 2 + ((off - b) / 0.106) ** 2 >= 1
                    for a, b in placed
                ):
                    break
            assert abs(off) < 0.51, off
            placed.append((x, off))
        xx = [x for x, o in placed]
        yy = [y + o for x, o in placed]
        ax.scatter(xx, yy, s=7.6, color=col, edgecolors="none", alpha=0.77, zorder=3)
        ax.plot(
            mean(scores),
            y,
            marker="D",
            ls="",
            mec="white",
            mew=1.15,
            mfc=INK,
            ms=6.3,
            zorder=5,
        )
    ax.legend(
        [
            Line2D([], [], marker=m, ls="", color=SLATE if m == "o" else INK, ms=size)
            for m, size in [("o", 3.2), ("D", 4.7)]
        ],
        ["Batch", "Mean"],
        loc="upper right",
        bbox_to_anchor=(1.0, 0.47),
        borderaxespad=0.0,
        handlelength=1,
        columnspacing=1,
        handletextpad=0.45,
        ncol=2,
    )
    export(fig, "local")


def screening():
    data = rows(RESULTS / "screens/all-capacities.csv")
    net = {(r["model"], int(r["added"]), int(r["cap"])): float(r["net"]) for r in data}
    assert len(net) == 4 * 11 * 8
    assert abs(net["A", 2, 2] - 21.71132565) < 1e-7
    assert abs(net["T", 2, 2] - 0.24047737) < 1e-7
    fig = plt.figure(figsize=(WIDTH, 2.55))
    for x, limits, ticks, lines in [
        (
            0.094,
            (-36, 31),
            [-30, -15, 0, 15, 30],
            (("A", 2, "A, two slots"), ("A", 8, "A, uncapped")),
        ),
        (
            0.591,
            (-3.45, 3.5),
            [-3, -2, -1, 0, 1, 2, 3],
            (("S", 2, "S, two slots"), ("T", 2, "T, two slots")),
        ),
    ]:
        ax = fig.add_axes([x, 0.202, 0.393, 0.661])
        ax.set(xlim=(-0.22, 10.3), xticks=range(0, 11, 2), ylim=limits, yticks=ticks)
        ax.grid(axis="y", lw=0.55, color=LIGHT)
        ax.set_axisbelow(True)
        ax.axhline(0, color=SLATE, lw=0.82)
        ax.set_xlabel("Extra tests per question (count)", labelpad=4)
        ax.set_ylabel("Change in passing matches (count)", labelpad=5)
        for (m, b, name), color, marker, line in zip(
            lines, (TEAL, RUST), ("o", "s"), ("-", "--"), strict=True
        ):
            ax.plot(
                range(11),
                [net[m, k, b] for k in range(11)],
                color=color,
                marker=marker,
                ms=4,
                mfc="white" if line == "--" else color,
                mew=1 if line == "--" else 0.6,
                lw=1.65,
                ls=line,
                label=name,
            )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.493, 1.043),
            ncol=2,
            handlelength=1.72,
            columnspacing=0.93,
            handletextpad=0.45,
            borderaxespad=0,
        )
    export(fig, "screening")


def scoring():
    # Both series use the same S candidates. The smaller check family only
    # excludes eight tied groups with the finite legal domain exhausted.
    sources = [
        ("Ten extra tests", RESULTS / "comparisons/AS", "extra", TEAL, "o"),
        ("Small inputs", RESULTS / "train-small/comparisons/AS", "small", SLATE, "s"),
    ]
    data = []
    for title, src, audit, color, marker in sources:

        def select(name):
            return {
                r["kind"]: r
                for r in rows(src / name)
                if r["model"] == "S" and r["audit"] == audit and r["subset"] == "all"
            }

        data.append(
            (title, select("summary.csv"), select("contrasts.csv"), color, marker)
        )
    fig = plt.figure(figsize=(WIDTH, 2.08))
    ax = fig.add_axes([0.119, 0.292, 0.352, 0.558])
    grid(ax)
    ax.set(
        xlim=(-25, 840),
        xticks=[0, 200, 400, 600, 800],
        ylim=(3.54, -0.54),
        xlabel="Four-answer groups (count)",
    )
    ax.set_yticks(range(4), ["Active", "Aligned", "Equal", "Reversed"])
    keys = ["active", "aligned", "neutral", "opposite"]
    a = data[0][1]["all"]
    assert int(a["shown_active"]) == 785 and int(a["joint_active"]) == 493
    for i, (label, prefix, color, mark) in enumerate(
        [("Displayed only", "shown", RUST, "o"), ("Both required", "joint", TEAL, "s")]
    ):
        y = [j + (-0.19 if not i else 0.19) for j in range(4)]
        x = [int(a[prefix + "_" + k]) for k in keys]
        assert x[0] == sum(x[1:])
        ax.hlines(y, 0, x, lw=1.3, color=color, alpha=0.77)
        ax.plot(
            x,
            y,
            linestyle="",
            ms=5,
            marker=mark,
            color=color,
            label=label,
            clip_on=False,
        )
    ax = fig.add_axes([0.638, 0.292, 0.349, 0.558])
    grid(ax)
    ax.set(
        ylim=(3.54, -0.54),
        xlim=(-3.5, 16.9),
        xticks=[0, 5, 10, 15],
        xlabel="Change in alignment (×10⁻³)",
    )
    ax.axvline(0, lw=0.87, color=INK)
    cats = ["gained", "lost", "reordered", "all"]
    ax.set_yticks(range(4), ["Added", "Removed", "Reordered", "Total"])
    for idx, (label, totals, eff, color, mark) in enumerate(data):
        x = [1000 * float(eff[k]["diff"]) for k in cats]
        assert abs(sum(x[:3]) - x[3]) < 1e-7
        y = [j + (-0.16 if not idx else 0.16) for j in range(4)]
        lo = [x[j] - 1000 * float(eff[k]["lo"]) for j, k in enumerate(cats)]
        hi = [1000 * float(eff[k]["hi"]) - x[j] for j, k in enumerate(cats)]
        ax.errorbar(
            x,
            y,
            xerr=[lo, hi],
            fmt=mark,
            color=color,
            ms=4.7,
            elinewidth=1.28,
            capsize=2,
            capthick=1,
            ls="",
            label=label,
        )
    for j, ax in enumerate(fig.axes):
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.41 if not j else 0.43, 1.043),
            ncol=2,
            fontsize=7.75,
            columnspacing=0.74,
            handlelength=1.06,
            handletextpad=0.37,
            borderaxespad=0,
        )
    export(fig, "scoring")


def exposure():
    folder = RESULTS / "uniform-exposure"
    end = [r for r in rows(folder / "contrasts.csv") if r["group"] == "all"]
    match = rows(folder / "within.csv")
    times = rows(RESULTS / "uniform-timing/contrasts.csv")
    metrics = ["same_code", "intersection"]

    def select(xs, col):
        return {
            r["metric"]: tuple(float(r[t]) for t in ("diff", "lo", "hi"))
            for r in xs
            if r[col] == "R-S" and r["metric"] in metrics
        }

    left = [select(end, "contrast")] + [
        select([r for r in match if int(r["distinct"]) == j], "contrast")
        for j in (0, 1)
    ]
    right = [
        select([r for r in times if r["subset"] == "all" and r["mode"] == k], "model")
        for k in ("earlier", "order", "future")
    ]
    fig = plt.figure(figsize=(WIDTH, 2.15))
    for j, (x0, width, seq, xlim, ticks, labels, xlab) in enumerate(
        [
            (
                0.142,
                0.342,
                left,
                (-8, 52),
                [0, 15, 30, 45],
                ["All archived", "Same task", "Different\nsource"],
                "Greedy response at step 400",
            ),
            (
                0.645,
                0.333,
                right,
                (-6, 22),
                [-5, 0, 5, 10, 15, 20],
                ["Earlier\nslots", "Order only", "Later\nslots"],
                "Samples during training",
            ),
        ]
    ):
        ax = fig.add_axes([x0, 0.285, width, 0.555])
        ax.set(xlim=xlim, xticks=ticks, ylim=(2.57, -0.57))
        ax.set_yticks([0, 1, 2], labels)
        grid(ax)
        ax.axvline(0, color=GRAY, lw=1)
        ax.set_xlabel(xlab + "\n(percentage points)", labelpad=4)
        for i, values in enumerate(seq):
            for k, (metric, marker, color, label) in enumerate(
                zip(
                    metrics,
                    ("D", "o"),
                    (RUST, TEAL),
                    ("Exact archived source", "Passes original and small tests"),
                    strict=True,
                )
            ):
                y = i + (k - 0.5) * 0.345
                mid, lo, hi = values[metric]
                assert xlim[0] < lo <= mid <= hi < xlim[1]
                ax.plot([lo, hi], [y, y], color=color, lw=1.45)
                ax.plot(
                    mid,
                    y,
                    marker=marker,
                    color=color,
                    mec="white",
                    mew=0.6,
                    ms=6.5,
                    ls="none",
                    label=label if i == 0 else None,
                )
        if not j:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(-0.17, 1.018),
                ncol=2,
                columnspacing=1.3,
                handletextpad=0.1,
                borderaxespad=0,
            )
    export(fig, "exposure")


def display_support():
    """Score the step-300 response pairs under the same and the other display."""
    from statistics import mean

    base = RESULTS / "scoring-step/display"
    seq = rows(base / "path.csv")
    cases = rows(base / "questions.csv")
    assert len(cases) == 25 and len(seq) == 2525
    steps = range(300, 401)
    fig = plt.figure(figsize=(WIDTH, 2.37))
    a = fig.add_axes([0.125, 0.225, 0.335, 0.602])
    b = fig.add_axes([0.626, 0.225, 0.35, 0.602])
    a.set(
        xlabel="Training step",
        xticks=[300, 325, 350, 375, 400],
        xlim=(298, 402),
        ylim=(-0.069, 0.012),
        yticks=[-0.06, -0.04, -0.02, 0],
        ylabel="Mean log probability change\n(nat per token)",
    )
    b.set(
        xlabel="Matched change (nat per token)",
        ylabel="Change in display gap\n(nat per token)",
        xlim=(-0.145, 0.0),
        xticks=[-0.12, -0.08, -0.04, 0],
        ylim=(-0.026, 0.031),
        yticks=[-0.02, -0.01, 0, 0.01, 0.02, 0.03],
    )
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, color=LIGHT)
        ax.axhline(0, color=GRAY, lw=0.85)
    for f, style, col, name in [
        ("matched", "-", TEAL, "Matched"),
        ("crossed", "--", RUST, "Crossed"),
    ]:
        ys = [mean(float(t[f]) for t in seq if int(t["step"]) == i) for i in steps]
        y = [t - ys[0] for t in ys]
        assert a.get_ylim()[0] < min(y) <= max(y) < a.get_ylim()[1]
        a.plot(steps, y, style, color=col, lw=1.8, label=name)
    for cond, marker, col, name in [
        ("0", "o", SLATE, "Lost (13)"),
        ("1", "^", RUST, "Retained (12)"),
    ]:
        sub = [r for r in cases if r["retained"] == cond]
        assert len(sub) == (12 if int(cond) else 13)
        x = [float(r["matched_change"]) for r in sub]
        y = [float(r["difference_change"]) for r in sub]
        assert b.get_xlim()[0] < min(x) <= max(x) < b.get_xlim()[1]
        assert b.get_ylim()[0] < min(y) <= max(y) < b.get_ylim()[1]
        b.plot(
            x,
            y,
            ls="none",
            marker=marker,
            ms=6.6,
            color=col,
            mec="white",
            mew=0.64,
            label=name,
        )
    for ax in (a, b):
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.485, 1.022),
            borderaxespad=0,
            ncol=2,
            handlelength=1.65,
            handletextpad=0.4,
            columnspacing=0.88,
        )
    export(fig, "display")


if __name__ == "__main__":
    motivation()
    quality()
    scoring()
    online()
    screening()
    local()
    exposure()
    display_support()
