"""Generate a small, traceable source appendix, without executing any samples."""

from samples import questions, samples, extract, sha, HERE, MODELS
from analyze import read, key

CASES = {
    (2, 681, 0): "树距离矩阵，提前返回绕过了程序自己的检查",
    (3, 681, 13): "同一道矩阵题，遗漏对角线检查",
    (2, 316, 1): "约数树，把所有单元素输入都当作质数情形",
    (2, 211, 0): "最短环，单节点图的合法特判",
    (1, 539, 15): "旋转成正方形，循环里固定追加零",
}


def main():
    qs = questions()
    matched = {key(r): r for r in read("source.csv") if key(r) in CASES}
    ab = {(*key(r), int(r["idx"])): r["after"] for r in read("ablate.csv")}
    examples = {}
    for m, n, i, s, r in samples(qs):
        k = (m, n, i)
        if k not in CASES:
            continue
        q = qs[n]
        c = extract(r)
        assert sha(c.encode()) == matched[k]["code_sha256"]
        rank = n % 2
        off = n // 16 * 8
        line = n // 2 % 8 * 16 + i + 1
        path = f"../../runs/full_rl/boundary-cf-v1/400/expanded/{MODELS[m]}/sample-{rank}-{off}.jsonl"
        desc = [
            f"## {q['cf_id']} {CASES[k]}",
            f"[原始输出第 {line} 行]({path})，模型 `{MODELS[m]}`，抽样槽位 {i}，编号 {r['seed']}。八例依次为 `{s}`。",
        ]
        for z, j in [("A", 1), ("B", q["b"])]:
            if j is None:
                continue
            x, y = q["tests"][j]
            x = x.replace("\n", " / ")
            changed = ab.get((*k, j))
            result = f"，跳过分支后为 {changed}" if changed else ""
            desc.append(f"{z} 输入 `{x}`，参考答案 `{y}`，原判 {s[j]}{result}。")
        desc.append("```python\n" + c + "\n```")
        examples[k] = "\n\n".join(desc)
    (HERE / "CASES_zh.md").write_text(
        "# 五份生成程序原文\n\nP 表示通过，W 表示运行结束但输出不符，R 表示运行错误，T 表示超时。输入用 / 标记换行。程序保留原始注释，注释中的推理可能错误。\n\n"
        + "\n\n".join(examples[k] for k in CASES)
        + "\n"
    )


if __name__ == "__main__":
    main()
