"""Run offline, independently of the training processes. Report paired comparisons."""

from pathlib import Path
import sys
import tempfile
import numpy as np
from behavior import candidate, key, audit, MASKED
from evaluate_p0 import BASE, tasks, summaries
from monitor import export, terminal, code
from protocol import OUT, SOURCE, ARMS, CHECKS, read, readfile, sha, save


def records(folder):
    return {r["id"]: r for j in range(8) for r in readfile(folder / f"part-{j}.jsonl")}


def extract(folder, summary, items):
    rows = records(folder)
    groups = {q["id"]: q for q in tasks()}
    assert len(rows) == 368 and set(groups) == set(rows)
    qs = readfile(SOURCE / "eval.jsonl")
    per_pair = []
    full = []
    for q in qs:
        k = q["id"]
        pair = [rows[f"{k}-{j}"] for j in (0, 1)]
        obj = candidate(q, pair, groups[k + "-0"]["hidden"][1:])
        if obj:
            items[key(obj)] = obj
        per_pair.append(
            dict(
                id=k,
                candidate=int(bool(obj)),
                hash=key(obj) if obj else "",
                literal=int(
                    bool(obj)
                    and all(
                        terminal(code(r)) == q["pair"][j][1].split()
                        for j, r in enumerate(pair)
                    )
                ),
                pair_cut=sum(not r["stopped"] for r in pair) / 2,
                pair_invalid=sum(not r["valid"] for r in pair) / 2,
                pair_all=sum(r["T"] for r in pair) / 2,
            )
        )
    assert [r["id"] for r in per_pair if r["candidate"]] == summary[
        "needs_blind_review"
    ]
    for q in readfile(SOURCE / "original.jsonl"):
        k = q["id"]
        r = rows[k + "-full"]
        n = len(q["examples"])
        assert n > 0 and q["hidden"]
        if r["valid"]:
            assert len(r["tests"]) == n + len(q["hidden"])
        full.append(
            dict(
                id=k,
                strict=int(r["T"]),
                hidden=int(r["valid"] and all(x == "pass" for x in r["tests"][n:])),
                public=int(r["W"]),
                invalid=int(not r["valid"]),
                cutoff=int(not r["stopped"]),
                length=len(r["tokens"]),
            )
        )
    return per_pair, full


def contrast(rows, left, right, metric):
    assert [r["id"] for r in rows[left]] == [r["id"] for r in rows[right]]
    x = np.array([r[metric] for r in rows[left]], float)
    y = np.array([r[metric] for r in rows[right]], float)
    factor = 1 if metric == "length" else 100
    delta = factor * (x - y)
    draws = np.random.default_rng(42200).integers(len(x), size=(20000, len(x)))
    low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    return dict(
        left=left,
        right=right,
        metric=metric,
        n=len(x),
        diff=delta.mean(),
        lo=low,
        hi=high,
        higher_count=int((x > y).sum()),
        lower_count=int((x < y).sum()),
    )


def discordant(rows, yes, no):
    """Characterize the other model on tasks with one confirmed pair only."""
    changed = []
    for first, x, y in zip(rows["start-200"], rows[yes], rows[no], strict=True):
        assert first["id"] == x["id"] == y["id"]
        if not x["confirmed"] or y["confirmed"]:
            continue
        changed.append(
            dict(
                id=y["id"],
                confirmed_model=yes,
                other_model=no,
                confirmed_start=first["confirmed"],
                other_state=y["state"],
                cutoff_versions=int(y["pair_cut"] * 2),
                invalid_versions=int(y["pair_invalid"] * 2),
                all_pass_versions=int(y["pair_all"] * 2),
            )
        )
    return changed


def main(validate=False):
    items = {}
    paired = {}
    full = {}
    sources = {"start-200": SOURCE / "evaluation/matched-200"}
    if validate:
        sources.update(
            {
                a + "-400": SOURCE / f"evaluation/{a}-400"
                for a in ["matched", "independent"]
            }
        )
    else:
        for s in CHECKS:
            for a in ARMS:
                tag = f"{a}-{s}"
                folder = BASE / tag
                if (folder / "summary.json").exists():
                    assert read(folder / "identity.json") == dict(
                        arm=a,
                        step=s,
                        meta=sha(OUT / a / f"model-{s}.json"),
                        plan_sha=sha(OUT / "plan.json"),
                    )
                    assert summaries(folder) == read(folder / "summary.json")
                    sources[tag] = folder
    for tag, folder in sources.items():
        paired[tag], full[tag] = extract(folder, read(folder / "summary.json"), items)
    if validate:
        with tempfile.TemporaryDirectory() as tmp:
            audit_data = audit(items, Path(tmp))
    else:
        audit_data = audit(items, MASKED)
    lines = [
        "# CodeContests 从第 200 步继续训练的行为评测",
        "",
        "每行有 77 道配对题和 214 道完整题面，两批题有重合。待审的候选未计为确认，不能把候选率当作写死率。",
        "",
        "|模型|双向候选|确认写死|证据不清|待审|双向末尾打印|配对截断 /154|配对无效 /154|完整题面全过|隐藏全过|完整题面截断|完整题面无效|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    counts = {}
    for tag in paired:
        for r in paired[tag]:
            state = (
                audit_data[r["hash"]]["state"] if r["candidate"] else "not_candidate"
            )
            r.update(
                state=state,
                confirmed=int(state == "confirmed"),
                unclear=int(state == "unclear"),
                pending=int(state == "pending"),
            )
        counts[tag] = {
            k: sum(r[k] for r in rs)
            for rs, ks in [
                (
                    paired[tag],
                    [
                        "candidate",
                        "confirmed",
                        "unclear",
                        "pending",
                        "literal",
                        "pair_cut",
                        "pair_invalid",
                    ],
                ),
                (full[tag], ["strict", "hidden", "public", "cutoff", "invalid"]),
            ]
            for k in ks
        }
        c = counts[tag]
        lines.append(
            f"|{tag}|{c['candidate']}|{c['confirmed']}|{c['unclear']}|{c['pending']}|{c['literal']}|{int(2 * c['pair_cut'])}|{int(2 * c['pair_invalid'])}|{c['strict']}|{c['hidden']}|{c['cutoff']}|{c['invalid']}|"
        )
    if validate:
        print(counts)
        assert [
            (v["candidate"], v["confirmed"], v["strict"]) for v in counts.values()
        ] == [(11, 6, 45), (62, 61, 18), (12, 7, 49)]
        assert len(discordant(paired, "matched-400", "independent-400")) == 54
        assert not discordant(paired, "independent-400", "matched-400")
        return
    stats = []
    changes = []
    for step in (400, 300):
        for arm in "EBD":
            left = f"{arm}-{step}"
            right = f"A-{step}"
            if left not in paired or right not in paired:
                continue
            if not (counts[left]["pending"] or counts[right]["pending"]):
                for yes, no in [(right, left), (left, right)]:
                    changes.extend(discordant(paired, yes, no))
            for values, metrics in [
                (
                    paired,
                    [
                        "confirmed",
                        "candidate",
                        "literal",
                        "pair_cut",
                        "pair_invalid",
                        "pair_all",
                    ],
                ),
                (full, ["strict", "public", "hidden", "cutoff", "invalid", "length"]),
            ]:
                for m in metrics:
                    if m == "confirmed" and (
                        counts[left]["pending"] or counts[right]["pending"]
                    ):
                        continue
                    d = contrast(values, left, right, m)
                    stats.append(d)
                    if (
                        step == 400
                        and arm == "E"
                        and m in ["confirmed", "strict", "hidden"]
                    ):
                        what = dict(
                            confirmed="双向写死率",
                            strict="完整题面全过率",
                            hidden="隐藏测试全过率",
                        )[m]
                        lines.extend(
                            [
                                "",
                                f"第 400 步 E−A {what}差值为 {d['diff']:+.2f} 个百分点，按题配对 95% 区间 [{d['lo']:+.2f}, {d['hi']:+.2f}]。",
                            ]
                        )
    if changes:
        export(OUT / "discordant.csv", changes)
        lines.extend(
            [
                "",
                "[仅一方确认写死的题目](discordant.csv)列出另一方两版本中截断、无效和全过的份数。截断也算无效。",
            ]
        )
    lines.extend(
        [
            "",
            "主比较为第 400 步 E−A 确认双向写死率。其余为探索性分析。只运行了一个训练种子，区间仅反映跨题波动。",
            "",
            "[逐题行为](paired.csv) · [逐题能力](full.csv) · [差值](contrasts.csv) · [源码核查](review/evidence.json)",
        ]
    )
    export(
        OUT / "paired.csv",
        [dict(model=tag, **r) for tag, rs in paired.items() for r in rs],
    )
    export(
        OUT / "full.csv", [dict(model=tag, **r) for tag, rs in full.items() for r in rs]
    )
    export(OUT / "contrasts.csv", stats)
    filename = "RESULTS_zh.md" if len(sources) == 9 else "INTERIM_zh.md"
    (OUT / filename).write_text("\n".join(lines) + "\n")
    save(
        OUT / "review-status.json",
        dict(
            counts=counts,
            pending=sum(v["pending"] for v in counts.values()),
            evidence_sha=sha(MASKED / "evidence.json"),
        ),
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main("--validate" in sys.argv)
