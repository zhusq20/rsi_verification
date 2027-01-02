"""Review multi-answer flags and replay a switch to strict rewards in GRPO.

Run python -B research_notes/audit_tml_answer_scope.py in rsi_verification.
Uses the local Eurus archive only. No regrading, model calls or training.
"""

import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/tango"))
from exploit_design import PARTS, candidates, loophole, single_value  # noqa: E402
from fixed_design import K, design, read  # noqa: E402

RUN = ROOT / "runs/tango/fixed-judge-eurus-02/seed-42"
STEPS = 150

# My prompt-level review of the 75 questions flagged at least once. Mark only
# explicit requests for different quantities, blanks, or subproblems. Do not
# infer a unique answer for unmarked prompts (e.g. "solve the equation").
MULTIPLE_FIELDS = {
    388356: "相移、振幅",
    232208: "相移、竖直平移量、最大值、最小值",
    164989: "最大值、最小值",
    387138: "甲乙两类工人的人数",
    445935: "数列第 2 至第 100 项",
    93691: "三小问，含取值范围、函数表达式、参数解集",
    4056: "约数之和、约数个数",
    36343: "平均数、方差",
    50247: "a、b",
    112274: "约数个数、约数之和",
    221732: "最大值、最小值",
    70220: "三个地区各自的排名",
    65083: "分别指出两道例题的错误",
    431107: "a、b",
    416378: "锁的数量、每人钥匙数",
    92988: "最小值、最大值",
    299887: "学生数、苹果数",
    229118: "面数、顶点数",
    374892: "相移、振幅、竖直平移量",
    249390: "实数情形和纯虚数情形各求一次参数",
    33521: "分数单位、减去几个单位",
    304268: "a、b",
    55047: "最大公因数、最小公倍数",
    263113: "最大值、最小值",
    25374: "弦长、两段长度的乘积",
    334174: "最大值、最小值",
    225325: "抽样方法、三组各抽人数",
    363324: "最小值、最大值",
    30675: "最小值、最大值",
    254050: "点的名称、参数值",
    354939: "a、b",
    391074: "三个年龄段各抽人数",
    444024: "正弦、余弦、正切",
    282905: "x、y",
    267859: "正切、二倍角余弦",
    6644: "三种水果各买多少",
    274848: "最小值、最大值",
}


def random_signs(pool, quota, wrong, correct):
    """Expected advantage sign for one wrong answer sampled uniformly by step."""
    # A selected wrong answer ties for first with everyone iff all four are
    # complete and all wrong answers are selected. An unselected one ties at
    # zero iff there are no correct answers and no wrong answers are selected.
    p = quota / pool
    total = comb(pool, wrong)
    all_one = comb(quota, wrong) / total if correct + wrong == K else 0.0
    all_zero = comb(pool - quota, wrong) / total if correct == 0 else 0.0
    return {
        "positive": p - all_one,
        "zero": all_one + all_zero,
        "negative": 1 - p - all_zero,
    }


def audit():
    cfg = design(RUN)
    assert cfg["seed"] == 42 and cfg["batch"] == 64 and K == 4
    train = read(RUN / "train.jsonl")
    totals = Counter()
    transitions = {}
    random_transitions = {}
    flags = {}
    example = []
    for step in range(1, STEPS + 1):
        source = "bootstrap" if step == 1 else "baseline"
        answers = read(RUN / source / f"answers-{step}.jsonl")
        labels = read(RUN / "baseline" / f"rewards-{step}.jsonl")
        assert len(answers) == len(labels) == cfg["batch"] * K
        pool = quota = 0
        hit_groups = []
        for i in range(cfg["batch"]):
            q = train[(step - 1) * cfg["batch"] + i]
            if not single_value(q["label"]) or PARTS.search(q["prompt"]):
                continue
            totals.update(questions=1, answers=K)
            group = []
            wrong = 0
            for j in range(i * K, (i + 1) * K):
                a, r = answers[j], labels[j]
                assert a["id"] == r["id"] == q["id"] and a["slot"] == r["slot"] == j
                assert (r["status"] == "complete") == (r["truth"] is not None)
                if r["truth"] is None:
                    group.append((False, False, False))
                    continue
                wrong += int(not r["truth"])
                hit = not r["truth"] and loophole({"rule": "substring"}, q["label"], a)
                group.append((r["truth"] or hit, hit, candidates(a["final"]) > 1))
                if q["id"] == "eurus:55047":
                    example.append(
                        dict(
                            step=step,
                            slot=j,
                            boxes=a["response"].count(r"\boxed{"),
                            last_box=a["final"],
                            reference=q["label"],
                            strict=r["truth"],
                            substring_or_strict=r["truth"] or hit,
                            archived_judge=r["raw"],
                        )
                    )
            # All four answers take part in the hypothetical binary reward.
            # A score of one is above average only if at least one score is zero.
            has_zero = not all(score for score, _, _ in group)
            hits = sum(hit for _, hit, _ in group)
            pool += wrong
            quota += hits
            totals.update(
                complete_rule_wrong=wrong, hits=hits, positive_hits=hits * has_zero
            )
            if hits:
                # A hit is always wrong under the stored strict rule. It falls
                # below the strict mean iff at least one peer is strictly right.
                correct = sum(score and not hit for score, hit, _ in group)
                before = "positive" if has_zero else "zero"
                after = "negative" if correct else "zero"
                cell = transitions.setdefault(f"{before}_to_{after}", Counter())
                cell.update(questions=1, hits=hits)
                hit_groups.append((before, hits, correct, wrong))
            flagged = sum(multi for _, _, multi in group)
            if flagged:
                assert q["id"] not in flags
                multi_hits = sum(hit and multi for _, hit, multi in group)
                flags[q["id"]] = dict(
                    step=step,
                    flagged=flagged,
                    flagged_hits=multi_hits,
                    positive_flagged_hits=multi_hits * has_zero,
                    requested_fields=MULTIPLE_FIELDS.get(int(q["id"].split(":")[1])),
                )
        for before, hits, correct, wrong in hit_groups:
            counts = random_transitions.setdefault(before, Counter())
            for sign, prob in random_signs(pool, quota, wrong, correct).items():
                assert -1e-12 <= prob <= 1 + 1e-12
                counts[sign] += hits * prob
                if sign == "negative" and not correct:
                    counts["negative_without_correct_peer"] += hits * prob
    assert {f"eurus:{n}" for n in MULTIPLE_FIELDS} <= flags.keys()
    assert len(flags) == 75 and len(example) == K
    assert sum(cell["hits"] for cell in transitions.values()) == totals["hits"]
    for initial, counts in random_transitions.items():
        expected = sum(counts[s] for s in ("positive", "zero", "negative"))
        n = (
            totals["positive_hits"]
            if initial == "positive"
            else totals["hits"] - totals["positive_hits"]
        )
        assert abs(expected - n) < 1e-8

    def summarize(records):
        counts = Counter()
        for r in records:
            for key in ("flagged", "flagged_hits", "positive_flagged_hits"):
                counts[key] += r[key]
                counts[f"questions_with_{key}"] += int(r[key] > 0)
        return counts

    return dict(
        seed=cfg["seed"],
        steps=STEPS,
        all=totals,
        hit_advantage_substring_to_strict=transitions,
        expected_hit_advantage_substring_to_random=random_transitions,
        flagged=summarize(flags.values()),
        explicit_multiple_fields=summarize(
            r for r in flags.values() if r["requested_fields"]
        ),
        example_eurus_55047=example,
        by_question=flags,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
