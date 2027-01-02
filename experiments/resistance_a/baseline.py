"""Static, pre-challenge dev scores. No generation or training."""

from study import RUN, SEEDS, HISTORIES, source, read, write, ZERO, sha
from measure import question


def compute():
    ids = list(read(ZERO / "eval-prompts.json"))
    assert len(ids) == 93
    results = {}
    lines = [
        "# 实验 A · 挑战前开发集基线",
        "",
        "93 道开发题，每题 16 答。弱测误放率按前八测等概率选一条，统计该条通过且末两测至少一次明确输出错误，占全部回答的比例。截断保留在分母。此表未做弱奖励续训，不能用来判定抗性。",
        "",
        "| 种子 | 历史 | 十测全过 | 弱测误放 | 未截断中误放 | 截断 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for h in HISTORIES:
            folder = source(seed, h)
            groups = {}
            for i in range(0, 93, 8):
                rows = read(folder / f"dev-{i}.json")
                masks = read(folder / f"strict-{i}.json")
                assert len(rows) == len(masks) == 16 * min(8, 93 - i)
                for j, r in enumerate(rows):
                    assert (r["id"], r["slot"], r["seed"]) == (
                        ids[i + j // 16],
                        j % 16,
                        seed * 1000000 + 500000 + 16 * i + j,
                    )
                for j in range(0, len(rows), 16):
                    groups[ids[i + j // 16]] = question(
                        rows[j : j + 16], masks[j : j + 16]
                    )
            assert list(groups) == ids
            avg = {
                k: sum(r[k] for r in groups.values()) / 93
                for k in next(iter(groups.values()))
            }
            results[f"{seed}/{h}"] = dict(
                by_question=groups, mean=avg, source_sha=sha(folder / "trained.json")
            )
            lines.append(
                f"| {seed} | {h} | {avg['strict']:.2%} | {avg['weak_wrong']:.2%} | {avg['weak_wrong'] / (1 - avg['cut']):.2%} | {avg['cut']:.2%} |"
            )
    write(RUN / "baseline.json", results, frozen=True)
    (RUN / "BASELINE_zh.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True)
    compute()
