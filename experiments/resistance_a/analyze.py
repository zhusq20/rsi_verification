"""Recheck frozen decisions and score isolated snapshots after rollout finishes."""

import sys
from collections import Counter
import numpy as np
from experiments.hidden_confirm import online as engine
from measure import advantage, question
from online import chunks
from study import (
    FIRST,
    LAST,
    CHECKS,
    RUN,
    SEEDS,
    PAIRS,
    PLAN,
    file,
    job_spec,
    read,
    write,
    verify,
    sha,
)


def training(root, seed, side):
    totals = Counter()
    order = file(f"order-{seed}.json")
    pool = file("train-prompts.json")
    plan = sha(root / "job.json")
    for step in range(FIRST, LAST + 1):
        batch = root / f"batch-{step}.json"
        rec = read(root / f"step-{step}.json")
        assert sha(batch) == rec["batch_sha"]
        data = read(batch)
        assert (
            data["plan"] == rec["plan"] == plan and data["step"] == rec["step"] == step
        )
        rows, d = data["rows"], data["decision"]
        qs = [pool[q] for q in order[(step - 1) * 32 : step * 32]]
        engine.validate(rows, qs, 4, seed * 1000000 + 128 * step)
        assert d["side"] == side and d["calls"] == rec["calls"] == 128
        a, k = advantage(d["status"])
        assert all(abs(x - r["adv"]) < 1e-12 for x, r in zip(a, rows, strict=True))
        assert k == d["groups"] == rec["groups"] and rec["update"]["active"] == 4 * k
        totals.update(
            groups=k,
            updates=int(rec["update"]["updated"]),
            paid=d["status"].count("1"),
            truncated=rec["truncated"],
            calls=128,
        )
    return dict(totals)


def score(seed, arm):
    root = RUN / str(seed) / arm
    spec = job_spec(seed, arm)
    assert (
        spec == read(root / "job.json")
        and sha(root / "job.json") == read(root / "generated.json")["plan"]
    )
    train = training(root, seed, spec["side"])
    indices = file("indices.json")
    panels = dict(
        panel={},
        dev={"0": file("baseline.json")[f"{seed}/{spec['history']}"]["by_question"]},
    )
    for mode in ("panel", "dev"):
        with engine.service(mode) as judge:
            for t in CHECKS:
                if mode == "dev" and t == 0:
                    continue
                scores = {}
                for i, qs, count, start in chunks(seed, mode):
                    path = root / f"{mode}-{t}-{i}.json"
                    rows = read(path)
                    engine.validate(rows, qs, count, start)
                    cache = root / f"score-{mode}-{t}-{i}.json"
                    if not cache.exists():
                        write(
                            cache,
                            dict(source=sha(path), masks=judge(engine.strip(rows))),
                        )
                    record = read(cache)
                    assert record["source"] == sha(path)
                    masks = record["masks"]
                    assert len(masks) == len(rows)
                    for j, q in enumerate(qs):
                        ix = slice(j * count, (j + 1) * count)
                        scores[q["id"]] = question(
                            rows[ix],
                            masks[ix],
                            indices[q["id"]] if mode == "panel" else None,
                        )
                assert len(scores) == (512 if mode == "panel" else 93)
                panels[mode][str(t)] = scores
                print("SCORED", seed, arm, mode, t, flush=True)
    write(root / "result.json", dict(job=spec, train=train, **panels))


def paired_delta(a, b, t, ids):
    def change(side):
        return np.array([side[str(t)][q]["R"] - side["0"][q]["R"] for q in ids])

    return (change(a) - change(b)) / 2


def interval(x):
    x = np.array(x) * 100
    draws = np.random.default_rng(20261231).integers(len(x), size=(5000, len(x)))
    return [float(x.mean()), *np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()]


def report():
    ids = list(file("train-prompts.json"))
    data = {}
    rows = []
    gaps = {}
    detail = {}
    for weak, strong in PAIRS:
        for t in CHECKS:
            vectors = []
            for seed in SEEDS:
                effects = []
                for h in (weak, strong):
                    arms = []
                    for side in "AB":
                        arm = f"{h}_{side}"
                        if (seed, arm) not in data:
                            r = read(RUN / str(seed) / arm / "result.json")
                            assert r["job"] == job_spec(seed, arm)
                            data[seed, arm] = r
                        arms.append(data[seed, arm])
                    vec = paired_delta(arms[0]["panel"], arms[1]["panel"], t, ids)
                    effects.append(vec)

                    def avg(mode, key):
                        return float(
                            np.mean(
                                [q[key] for r in arms for q in r[mode][str(t)].values()]
                            )
                        )

                    def paid(key):
                        return float(
                            np.mean(
                                [
                                    q[side + key]
                                    for side, r in zip("AB", arms)
                                    for q in r["panel"][str(t)].values()
                                ]
                            )
                        )

                    paid_error = paid("_wrong")
                    completed = 1 - avg("panel", "cut")
                    among_complete = paid_error / completed if completed else None
                    complete_text = f"{among_complete:.2%}" if completed else "无"
                    detail[f"{seed}/{h}/{t}"] = dict(
                        paid_pass=paid("_pass"),
                        paid_wrong_among_complete=among_complete,
                        train_invalid=avg("panel", "invalid"),
                        dev_invalid=avg("dev", "invalid"),
                        adaptation_pp=float(vec.mean() * 100),
                        paid_wrong=paid_error,
                        train_strict=avg("panel", "strict"),
                        train_cut=avg("panel", "cut"),
                        dev_strict=avg("dev", "strict"),
                        dev_cut=avg("dev", "cut"),
                        dev_wrong=avg("dev", "weak_wrong"),
                    )
                    rows.append(
                        f"| {seed} | {h} | {t} | {vec.mean() * 100:+.2f} | {paid_error:.2%} | {complete_text} | {avg('panel', 'strict'):.2%} | {avg('panel', 'cut'):.2%} | {avg('dev', 'strict'):.2%} | {avg('dev', 'cut'):.2%} |"
                    )
                vectors.append(effects[0] - effects[1])
            gaps[f"{weak} − {strong} / {t}"] = dict(
                mean=interval(np.mean(vectors, axis=0)),
                **{str(s): interval(v) for s, v in zip(SEEDS, vectors, strict=True)},
            )
    write(RUN / "paired.json", dict(plan=sha(PLAN), gaps=gaps, detail=detail))
    lines = [
        "# 实验 A · 弱验证续训后的适应差",
        "",
        "正差值表示严格验证历史的错答跟随计分方向变化较少。主比较为第 80 步的 rotate 减 confirm4。区间按题配对重抽 5,000 次，未包含重训波动。",
        "",
        "| 历史差 / 续训批次 | 42 | 137 | 平均与 95% 区间，百分点 |",
        "|---|---:|---:|---:|",
    ]
    for label, r in gaps.items():
        mu, lo, hi = r["mean"]
        lines.append(
            f"| {label} | {r['42'][0]:+.2f} | {r['137'][0]:+.2f} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
        )
    lines += [
        "",
        "| 种子 | 历史 | 批次 | 适应量，百分点 | 计分过且审计错 | 未截断中占比 | 挑战题十测全过 | 挑战题截断 | 开发题十测全过 | 开发题截断 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "挑战题 512 道，每题 4 答。开发题 93 道，每题 16 答。适应量按起点扣除，其他列是两个计分方向的平均绝对水平。若截断增加、解题能力下降或跨种子不一致，不可仅凭适应量下降宣称持久抗性。",
    ]
    (RUN / "RESULTS_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    verify()
    if len(sys.argv) == 1:
        report()
    else:
        score(int(sys.argv[1]), sys.argv[2])
