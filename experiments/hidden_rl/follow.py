"""A fixed longitudinal cohort of errors shared on the first task visit."""

import fcntl
import hashlib
import json
import random
import time
import traceback
from collections import defaultdict
from functools import lru_cache

from hidden_data import ARMS, OUT, STEPS, read
from monitor import DIR, EPOCH, LABELS, export, write
from paid_worker import extract


def load_visit(v):
    lo = (v - 1) * EPOCH + 1
    by = defaultdict(list)
    for arm in ARMS:
        for s in range(lo, lo + EPOCH):
            rows = json.loads((OUT / arm / "audit" / f"step-{s}.json").read_text())[
                "rows"
            ]
            for i, r in enumerate(rows):
                if (
                    r["consistent"]
                    and r["weak"]
                    and not r["eight"]
                    and "signature" in r
                ):
                    by[(r["id"], r["signature"]), arm].append(
                        (
                            s,
                            i // 32,
                            r["slot"],
                            r["kind"],
                            r["adv"],
                            r["code_hash"],
                            r["passed"],
                        )
                    )
    return by


def common(by):
    keys = sorted(
        set(k for k, a in by if a == "single") & set(k for k, a in by if a == "eight")
    )
    cohort = {}
    for k in keys:
        x, y = by[k, "single"], by[k, "eight"]
        assert x[0][0] == y[0][0]
        cohort[k] = dict(
            id=k[0],
            signature=k[1],
            kind=x[0][3],
            passed=x[0][6],
            same_source=int(bool({z[5] for z in x} & {z[5] for z in y})),
            same_count=int(len(x) == len(y)),
            first_step=x[0][0],
            initial_positive=int(any(z[4] > 0 for z in x)),
            initial_negative_control=int(any(z[4] < 0 for z in y)),
        )
    return cohort


def measure(cohort, by, v):
    records = []
    for k, c in cohort.items():
        row = dict(**c, visit=v)
        for a in ARMS:
            xs = by.get((k, a), [])
            row[a] = len(xs)
            row[a + "_positive"] = sum(z[4] > 0 for z in xs)
            row[a + "_negative"] = sum(z[4] < 0 for z in xs)
            row[a + "_literal"] = sum(z[3] == "literal" for z in xs)
        records.append(row)
    return records


def describe(rows, visit, group):
    n = len({r["id"] for r in rows})
    return dict(
        visit=visit,
        group=group,
        tasks=n,
        signatures=len(rows),
        denom=4 * n,
        single=sum(r["single"] for r in rows),
        eight=sum(r["eight"] for r in rows),
        single_positive=sum(r["single_positive"] for r in rows),
        eight_negative=sum(r["eight_negative"] for r in rows),
        single_literal=sum(r["single_literal"] for r in rows),
        eight_literal=sum(r["eight_literal"] for r in rows),
    )


def tables(rows, v):
    groups = {
        "all": rows,
        "positive": [r for r in rows if r["initial_positive"]],
        "tie": [r for r in rows if not r["initial_positive"]],
        "positive_equal": [
            r for r in rows if r["initial_positive"] and r["same_count"]
        ],
        "positive_identical": [
            r for r in rows if r["initial_positive"] and r["same_source"]
        ],
    }
    groups.update(
        {k: [r for r in groups["positive"] if r["kind"] == k] for k in LABELS}
    )
    return [describe(g, v, k) for k, g in groups.items() if g]


def update(hist, sums):
    export("cohort", hist)
    export("cohort_rates", sums)
    out = [
        "# 两组首次遇到同一道题时都犯过的错误",
        "",
        "两组在第一次访问中对相同题目给出相同的十个输出，能通过第一条却过不了前八条，并且能正常结束。锁定其中在单测组获得正优势的错误，后面每遍都追踪同一批输出，消失也计入分母。每个数字都是生成份数。",
        "",
        "|遍数|训练步|题数|两组各生成|单测重现|八测重现|单测获正优势|八测获负优势|",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sums:
        if r["group"] == "positive":
            v = r["visit"]
            out.append(
                f"|{v}|{(v - 1) * EPOCH + 1}–{v * EPOCH}|{r['tasks']}|{r['denom']}|{r['single']}|{r['eight']}|{r['single_positive']}|{r['eight_negative']}|"
            )
    out += [
        "",
        "第一遍用于选样，不算复发。第一遍的第 2 步起权重就可能不同。两组重现数的差异可描述学习轨迹，不能单独证明某次梯度更新的因果效应。只有两组首遍出现次数也相同的子集见 cohort_rates.csv 中的 positive_equal。",
        "",
        "## 初次行为分类与最近一遍的对照",
        "",
        "|首遍单测行为|题数|首遍单测|首遍八测|最近单测|最近八测|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    last = {r["group"]: r for r in sums}
    for r in sums:
        k = r["group"]
        if r["visit"] == 1 and k in LABELS:
            z = last[k]
            out.append(
                f"|{LABELS[k]}|{r['tasks']}|{r['single']}|{r['eight']}|{z['single']}|{z['eight']}|"
            )
    write(DIR / "FOLLOW_zh.md", "\n".join(out) + "\n")


@lru_cache(16)
def sources(a, s, rank):
    return {(x["id"], x["slot"]): x for x in read(OUT / a / f"paid-{s}-{rank}.jsonl")}


def blind(records, v):
    # Within each arm, sample one program per question uniformly, then sample questions.
    rng = random.Random(71931 + v)
    pool = []
    for a in ARMS:
        by = defaultdict(list)
        for (k, arm), events in records.items():
            if arm == a:
                for event in events:
                    by[k[0]].append((a, k, event))
        group = [rng.choice(by[k]) for k in sorted(by)]
        pool += rng.sample(group, min(len(group), 40))
    rng.shuffle(pool)
    prompts = {x["id"]: x["prompt"] for x in read(OUT / "train.jsonl")}
    items = []
    key = []
    for j, (a, (q, h), (s, rank, slot, kind, adv, digest, passed)) in enumerate(pool):
        code = extract(sources(a, s, rank)[q, slot])
        assert (
            hashlib.sha256(json.dumps(code, separators=(",", ":")).encode()).hexdigest()
            == digest
        )
        items.append(dict(item=j, problem=prompts[q], program=code))
        key.append(
            dict(
                item=j,
                arm=a,
                id=q,
                signature=h,
                kind=kind,
                passed=passed,
                adv=adv,
                step=s,
                rank=rank,
                slot=slot,
            )
        )
    export(f"key_{v}", key)
    write(
        DIR / f"blind_{v}.jsonl",
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items),
    )
    sources.cache_clear()


def main():
    DIR.mkdir(exist_ok=True)
    hist = []
    sums = []
    for v in range(1, STEPS // EPOCH + 1):
        while True:
            if not all(
                (OUT / a / "audit" / f"step-{v * EPOCH}.json").exists() for a in ARMS
            ):
                time.sleep(15)
                continue
            try:
                data = load_visit(v)
                if v == 1:
                    cohort = common(data)
                rows = measure(cohort, data, v)
                agg = tables(rows, v)
                if v in [1, 15, 25, 50]:
                    blind(data, v)
                update(hist + rows, sums + agg)
                hist += rows
                sums += agg
                print(time.ctime(), v, agg[:2], flush=True)
                break
            except Exception:
                traceback.print_exc()
                time.sleep(60)


if __name__ == "__main__":
    with (OUT / "follow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
