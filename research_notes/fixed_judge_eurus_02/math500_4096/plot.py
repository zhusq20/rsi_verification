"""Regenerate the 4096-token time series from verified checkpoints only."""

import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from fixed_analysis import paired
from fixed_design import ARMS, EVAL, SEED, read, write, evaluation_source

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[2] / "runs/tango/fixed-judge-eurus-02"
STORE = STUDY / "math500-4096"
STYLE = {
    "baseline": ("Unmodified", "#343e4d", "o", "-"),
    "fp5": ("FP 5%", "#007a78", "s", (0, (3, 1.6))),
    "fp10": ("FP 10%", "#2457b4", "^", "-"),
    "fn5": ("FN 5%", "#b96306", "D", (0, (3, 1.6))),
    "fn10": ("FN 10%", "#ac1e50", "v", "-"),
}


def save_csv(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(HERE / name, stream.getvalue())


def across_steps(outcomes, steps):
    """Resample whole problem histories so repeated evaluations stay paired."""
    milestones = [t for t in steps if t and t % 25 == 0]
    if not milestones:
        return []
    ref = np.asarray([outcomes[t, "baseline"] for t in milestones], dtype=int)
    rows = []
    for a in ARMS:
        ok = np.asarray([outcomes[t, a] for t in milestones], dtype=int)
        diff = ok - ref
        # Equal weights across checkpoints. Group identical sums before resampling.
        values, freq = np.unique(diff.sum(axis=0), return_counts=True)
        draws = np.random.default_rng(SEED).multinomial(
            len(diff.T), freq / freq.sum(), size=50000
        )
        lo, hi = np.percentile(100 * (draws @ values) / diff.size, [2.5, 97.5])
        rows.append(
            dict(
                arm=a,
                checkpoints=len(milestones),
                steps=" ".join(map(str, milestones)),
                mean_accuracy_pct=round(100 * ok.mean(), 3),
                mean_delta_pp=round(100 * diff.mean(), 3),
                low_pp=round(lo, 3),
                high_pp=round(hi, 3),
                ahead=int(sum(diff.sum(axis=1) > 0)),
                tied=int(sum(diff.sum(axis=1) == 0)),
                behind=int(sum(diff.sum(axis=1) < 0)),
            )
        )
    return rows


def collect():
    live = json.loads((STORE / "status.json").read_text())
    steps = live["verified_steps"]
    assert steps and steps[0] == 0 and set(steps) <= set(EVAL)
    run = STUDY / "seed-42"
    source = evaluation_source(run)
    assert source == STORE / "verified" and live["max_tokens"] == 4096
    ids = [q["id"] for q in read(run / "eval.jsonl")]
    assert len(ids) == len(set(ids)) == 500
    data = {}
    limits = []
    contrasts = []
    outcomes = {}
    for s in steps:
        for a in ARMS:
            model = a if s else "baseline"
            case = f"{model}-{s}"
            records = read(source / model / f"eval-{s}.jsonl")
            assert [r["id"] for r in records] == ids
            assert all(r["version"] == s for r in records)
            ok = [r["correct"] for r in records]
            outcomes[s, a] = ok
            checked = json.loads((STORE / case / "checked.json").read_text())
            t = checked["totals"]
            assert checked["max_tokens"] == 4096 and t["case"] == case
            assert t["new_4096"] == sum(ok)
            assert t["new_cut"] == sum(r["status"] == "length" for r in records)
            data[s, a] = dict(
                step=s,
                arm=a,
                seed=42,
                max_tokens=4096,
                questions=500,
                correct=sum(ok),
                accuracy_pct=sum(ok) / 5,
                truncated=t["new_cut"],
                truncated_pct=t["new_cut"] / 5,
                missing=t["new_missing"],
                mean_generated_tokens=t["mean_generated_tokens"],
                median_generated_tokens=t["median_generated_tokens"],
                archived_1536_correct=t["archived_1536"],
                same_run_1536_correct=t["same_run_1536"],
                additional_correct=t["extra_correct"],
            )
            for row in checked["limits"]:
                limits.append(dict(step=s, arm=a, **row))
            refs = []
            if a != "baseline":
                refs.append(("vs_control", s, "baseline"))
            if s:
                refs.append(("vs_initial", 0, a))
                prev = EVAL[EVAL.index(s) - 1]
                if prev and prev in steps:
                    refs.append(("vs_previous", prev, a))
                if s > 125 and 125 in steps and a == "fn10":
                    refs.append(("vs_step_125", 125, a))
            for name, u, b in refs:
                contrasts.append(
                    dict(
                        arm=a,
                        step=s,
                        comparison=name,
                        reference=b,
                        reference_step=u,
                        **paired(ok, outcomes[u, b]),
                    )
                )
    save_csv("eval.csv", list(data.values()))
    save_csv("paired.csv", contrasts)
    save_csv("limits.csv", limits)
    means = across_steps(outcomes, steps)
    if means:
        save_csv("across_steps.csv", means)
    return data, steps, contrasts, means


def plot(data, steps):
    plt.rcParams.update(
        {
            "font.size": 9,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="col", figsize=(7.1, 4.25))
    fig.subplots_adjust(
        left=0.071, right=0.983, bottom=0.118, top=0.887, hspace=0.12, wspace=0.225
    )
    x = [s for s in EVAL if s <= steps[-1]]
    interval = 25 if steps[-1] <= 200 else 50 if steps[-1] <= 400 else 100
    ticks = list(range(0, steps[-1] + 1, interval))
    if steps[-1] > 200 and steps[-1] - ticks[-1] >= interval / 2:
        ticks.append(steps[-1])
    handles = {}
    for col, (key, label) in enumerate(
        [
            ("accuracy_pct", "MATH-500 accuracy (%)"),
            ("truncated_pct", "Truncated responses (%)"),
        ]
    ):
        for row, prefix in enumerate(["fp", "fn"]):
            ax = axes[row, col]
            for a in ["baseline", prefix + "5", prefix + "10"]:
                name, color, marker, ls = STYLE[a]
                y = [data[t, a][key] if (t, a) in data else np.nan for t in x]
                (h,) = ax.plot(
                    x,
                    y,
                    linestyle=ls,
                    marker=marker,
                    ms=4 if a != "baseline" else 4.6,
                    color=color,
                    lw=1.55,
                    label=name,
                    markerfacecolor=color if a.endswith("10") else "white",
                    markeredgewidth=1,
                )
                handles[a] = h
            ax.set_ylabel(label)
            ax.grid(axis="y", lw=0.58, color="#d1d9e3")
            ax.set_axisbelow(True)
            ax.tick_params(length=3, pad=3)
            ax.set_xticks(ticks)
            ax.set_xlim(
                -max(steps[-1] * 0.025, 1), steps[-1] + max(steps[-1] * 0.025, 1)
            )
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.margins(y=0.10)
            if row == 1:
                ax.set_xlabel("Training step")
    fig.legend(
        handles=list(handles.values()),
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.525, 1.003),
        columnspacing=1.35,
        handlelength=2.2,
        handletextpad=0.48,
    )
    for ext in ("pdf", "png"):
        dest = HERE / f"math500_4096.{ext}"
        tmp = dest.with_suffix(".tmp")
        fig.savefig(tmp, format=ext, dpi=220, bbox_inches="tight", pad_inches=0.04)
        tmp.replace(dest)
    plt.close(fig)


def report(data, steps, contrasts, means):
    latest = steps[-1]
    start = data[0, "baseline"]["accuracy_pct"]

    def comparison(a, name):
        return next(
            r
            for r in contrasts
            if r["arm"] == a and r["step"] == latest and r["comparison"] == name
        )

    rows = []
    for s in steps:
        cells = [
            f"{data[s, a]['accuracy_pct']:.1f}% ({data[s, a]['truncated']})"
            for a in ARMS
        ]
        rows.append(f"| {s} | " + " | ".join(cells) + " |")
    focus = []
    if latest:
        for a in ARMS:
            p = data[latest, a]
            gap = "—"
            if a != "baseline":
                c = comparison(a, "vs_control")
                gap = f"{c['delta_pp']:+.1f} [{c['low_pp']:+.1f}, {c['high_pp']:+.1f}]"
            focus.append(
                f"| {STYLE[a][0]} | {p['correct']} | {p['accuracy_pct'] - start:+.1f} | {gap} | {p['additional_correct']} |"
            )
    note = ""
    if 125 in steps and 175 in steps:
        note = (
            "FN 10% solved 387 problems at step 125 and 372 at step 175. Its deficit relative to the unmodified arm at step 175 was one problem. "
            "Holding the new responses fixed, allowing 4,096 instead of 1,536 generated tokens narrowed the deficit against step 125 from 30 to 15 problems. "
            "At step 175, 55 FN 10% responses still reached the longer limit. The remaining change cannot be attributed solely to reasoning errors."
        )
    latest_note = ""
    if latest:
        p = data[latest, "fn10"]
        ref = comparison("fn10", "vs_control")
        latest_note = f"At step {latest}, FN 10% answered {p['correct']} problems correctly and reached the limit on {p['truncated']}. "
        latest_note += f"It solved {ref['wins']} problems missed by the unmodified arm and missed {ref['losses']} solved by that arm."
    average = ""
    if means:
        entries = []
        for m in means:
            gap = (
                "—"
                if m["arm"] == "baseline"
                else f"{m['mean_delta_pp']:+.2f} [{m['low_pp']:+.2f}, {m['high_pp']:+.2f}]"
            )
            entries.append(
                f"| {STYLE[m['arm']][0]} | {m['mean_accuracy_pct']:.2f}% | {gap} | {m['ahead']} / {m['tied']} / {m['behind']} |"
            )
        average = f"""## Average at the {means[0]["checkpoints"]} verified multiples of 25

| Arm | Mean accuracy | Mean gap vs. control (pp) [95% interval] | Steps ahead / tied / behind |
|---|---:|---:|---:|
{chr(10).join(entries)}

This [descriptive summary](across_steps.csv) gives equal weight to each available regular checkpoint. Step zero and the extra step-eight measurement appear only in the trajectory. Each bootstrap sample keeps the full history of each selected problem together. The planned endpoint remains step 500."""
    write(
        HERE / "math500_4096.md",
        f"""# MATH-500 performance with 4,096 generated tokens through step {latest}

![Accuracy and truncation for false acceptance and false rejection](math500_4096.png)

**Caption.** Lines connect consecutive scheduled checkpoints. Gaps mark pending evaluations. The left panels show accuracy and the right panels show truncation, both as percentages of all 500 problems. The top row compares extra false acceptance (FP) with the unmodified judge. The bottom row compares extra false rejection (FN) with the same control. Step zero uses the shared initial weights.

**Conditions.** The solver reads the question and a short instruction, then selects the highest-probability next token at every position. A token is a piece of text that can be as short as a digit or part of a word. The limit counts up to 4,096 generated tokens, including a generated stop token and excluding all input. Each problem receives one answer. A response must stop within the limit and pass the same Math-Verify 0.7.0 check of its last complete boxed answer. Missing and truncated answers receive no credit.

Qwen3-1.7B trains on Eurus-2-RL math with a fixed Qwen3.6-35B-A3B judge. The FP probabilities apply to rejected responses marked wrong by the automatic rule. The FN probabilities apply to accepted responses marked correct by the rule. All arms use seed 42 and the same held-out problems. Only steps verified for every arm are shown. The planned primary comparison is step 500. The longer limit was adopted after observing the initial results through step 175.

All scheduled checkpoints through step 175 were re-evaluated using separate inference workers. After step 190 the run moved from eight GPUs to four, preserving the five model and optimizer states and the already sampled training responses for step 191. Four physical judge endpoints now serve eight logical shards. Two solver processes share one device with smaller inference caches. This may change numerical results through batching. From step 200 onward the solvers generate up to 4,096 tokens directly, with no additional short run. The [resource and evaluation settings](../../../runs/tango/fixed-judge-eurus-02/math500-4096/inline.json) document the change.

## Accuracy and number of truncated answers in parentheses

| Step | Unmodified | FP 5% | FP 10% | FN 5% | FN 10% |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Step {latest} compared with the initial model and the control

| Arm | Correct out of 500 | Change from step 0 (pp) | Gap vs. control (pp) [95% interval] | Additional correct beyond 1,536 |
|---|---:|---:|---:|---:|
{chr(10).join(focus)}

**Interpretation.** The starting accuracy was {start:.1f}%. {latest_note}

{note}

The last column scores the same generated answers with both limits. Repeating greedy generation can change the text, so the original short-run scores appear separately in the data. Intervals resample 500 question pairs 50,000 times conditional on these trained checkpoints. They exclude training-seed variation and have no adjustment for looking at multiple checkpoints and arms. Automated grading may reject equivalent unsimplified expressions.

{average}

[PDF](math500_4096.pdf) · [LaTeX](math500_4096.tex) · [Counts and lengths](eval.csv) · [Paired comparisons](paired.csv) · [Four output limits](limits.csv) · [Reproduction script](plot.py) · [Evaluation plan](../../../runs/tango/fixed-judge-eurus-02/math500-4096/plan.json) · [Verification status](../../../runs/tango/fixed-judge-eurus-02/math500-4096/status.json)
""",
    )


if __name__ == "__main__":
    series, steps, contrasts, means = collect()
    plot(series, steps)
    report(series, steps, contrasts, means)
