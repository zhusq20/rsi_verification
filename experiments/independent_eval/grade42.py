"""Score each answer in the existing isolated judge. Count all generations."""

import math
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from batch_judge import private_runner
from paid_worker import extract
from target import ARMS, DEST, DRAWS, PLAN, SEED, frozen, sha, write, read
from generate42 import blocks, path, verified, BLOCK


def grade(check, tests, row):
    code = extract(row)
    if code is None:
        status = "invalid"
        n = 0
    else:
        for n, test in enumerate(tests[row["id"]], 1):
            status = check(code, test)
            if status != "pass":
                break
    return dict(
        id=row["id"],
        seed=row["seed"],
        slot=row["slot"],
        tokens=len(row["tokens"]),
        truncated=not row["stopped"],
        checked=n,
        status=status,
    )


def per_question(rows):
    assert len(rows) == DRAWS and len({r["id"] for r in rows}) == 1
    count = sum(r["status"] == "pass" for r in rows)
    assert all(r["checked"] == 10 for r in rows if r["status"] == "pass")
    return dict(
        **{
            f"pass@{k}": 1 - math.comb(DRAWS - count, k) / math.comb(DRAWS, k)
            for k in (1, 4, 8, 16)
        },
        truncated=sum(r["truncated"] for r in rows) / DRAWS,
        invalid=sum(r["status"] == "invalid" for r in rows) / DRAWS,
        tokens=sum(r["tokens"] for r in rows) / DRAWS,
    )


def report(records, meta, complete):
    paired = []
    for i in blocks():
        if not all((i, a) in records for a in ARMS):
            continue
        pair = [records[i, a] for a in ARMS]
        assert pair[0]["device"] == pair[1]["device"]
        for j in range(min(BLOCK, len(meta) - i)):
            q = meta[i + j]
            row = dict(id=q["id"], source=q["source"], device=pair[0]["device"])
            for a, rec in zip(ARMS, pair, strict=True):
                rs = rec["scores"][DRAWS * j : DRAWS * (j + 1)]
                assert rs[0]["id"] == q["id"]
                row[a] = per_question(rs)
            paired.append(row)
    n = len(paired)
    progress = {
        a: sum(len(r["scores"]) // DRAWS for (i, x), r in records.items() if a == x)
        for a in ARMS
    }
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Seed 42 独立评测",
        "",
        f"北京时间 {now} 更新。每题 16 答，每答须通过全部 10 条隐藏测试。无效和截断均计失败。",
        "",
        f"动态四测已判 {progress[ARMS[0]]}/{len(meta)} 题，轮换单测 GRPO 已判 {progress[ARMS[1]]}/{len(meta)} 题，配对完成 {n}/{len(meta)} 题。",
        "",
    ]
    if complete:
        assert n == len(meta)
        lines += ["[查看完整结果](RESULTS_zh.md)"]
    else:
        lines += [
            "全部题目判完后计算分数。已冻结的题号、来源与评测口径见 [配置](plan.json) 和 [来源清单](provenance.json)。"
        ]
    write(
        DEST / "status.json",
        dict(
            scored=progress, paired=n, total=len(meta), updated=now, complete=complete
        ),
    )
    (DEST / "PROGRESS_zh.md").write_text("\n".join(lines) + "\n")
    if not complete:
        return
    lines = lines[:-1] + [
        "差值为动态四测减轮换单测 GRPO。按题等权，配对重抽 5,000 次取 95% 百分位区间，未计入重训波动。Pass@k 表示从 16 份回答中不放回抽取 k 份，至少一份全过的概率。token 为模型一次处理的文字片段，计数含实际生成的停止符，不含题目。",
        "",
    ]
    summary = {}
    for tag, rows in [("all", paired)] + [
        (x, [q for q in paired if q[f] == x])
        for f in ["source", "device"]
        for x in sorted({q[f] for q in paired})
    ]:
        vals = {}
        ids = np.random.default_rng(SEED).integers(len(rows), size=(5000, len(rows)))
        lines += [
            f"## {tag} · {len(rows)} 题",
            "",
            "| 指标 | 动态四测 | 轮换单测 GRPO | 差值与 95% 区间 |",
            "|---|---:|---:|---:|",
        ]
        for k in rows[0][ARMS[0]]:
            x, y = np.array([[q[a][k] for q in rows] for a in ARMS])
            d = x - y
            lo, hi = np.percentile(d[ids].mean(axis=1), [2.5, 97.5])
            vals[k] = dict(
                confirm4=float(x.mean()),
                rotate=float(y.mean()),
                delta=float(d.mean()),
                ci=[float(lo), float(hi)],
            )
            fmt = ".1f" if k == "tokens" else ".2%"
            lines.append(
                f"| {k} | {x.mean():{fmt}} | {y.mean():{fmt}} | {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}] |"
            )
        vals["n"] = len(rows)
        summary[tag] = vals
        lines.append("")
    write(DEST / "questions.json", paired)
    write(DEST / "summary.json", dict(plan=sha(PLAN), metrics=summary))
    (DEST / "RESULTS_zh.md").write_text("\n".join(lines) + "\n")


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    qs = frozen("prompts.json")
    tests = frozen("tests.json")
    meta = frozen("provenance.json")
    assert [q["id"] for q in qs] == list(tests) == [q["id"] for q in meta]
    assert all(len(t) == 10 for t in tests.values())
    records = {}
    todo = {(i, a) for i in blocks() for a in ARMS}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as ex:
        check = private_runner(tmp)
        assert check("print(3)", ("", "4")) == "wrong"
        report(records, meta, False)
        while todo:
            pending = {p.name for p in DEST.glob("[0-9]*-*.json")}
            work = [(i, a) for i, a in sorted(todo) if path(i, a).name in pending]
            if not work:
                time.sleep(12)
                continue
            for i, a in work:
                data = verified(i, a, qs[i : i + BLOCK])
                digest = sha(path(i, a))
                dst = DEST / f"score-{i:04d}-{a}.json"
                if not dst.exists():
                    scores = list(
                        ex.map(lambda row: grade(check, tests, row), data["rows"])
                    )
                    write(
                        dst,
                        dict(digest=digest, device=data["device"], scores=scores),
                        frozen=True,
                    )
                r = read(dst)
                assert r["digest"] == digest and r["device"] == data["device"]
                assert [s["seed"] for s in r["scores"]] == [
                    s["seed"] for s in data["rows"]
                ]
                records[i, a] = r
                todo.remove((i, a))
                print(time.ctime(), "scored", a, i, "remaining", len(todo), flush=True)
                report(records, meta, not todo)


if __name__ == "__main__":
    main()
