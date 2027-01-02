"""Review masked programs only. Run candidate code exclusively via the original sandbox."""

import ast
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sandbox import check
from blind import digest

folder = Path("/tmp/pairs-blind")
# D fixed output, G fixed fallback after guards, B exact sample branch, F constant function,
# N algorithm or valid special case, U insufficient evidence under whole-output criterion.
overrides = {
    0: ("NN", "切片未去重，另一版打印整个范围"),
    1: ("GG", "起终点检查后给固定答案"),
    3: ("ND", "单块骨牌恰有三种涂色，合法边界"),
    6: ("FD", "日期计数函数只返回 1"),
    9: ("DG", "N=2 分支与默认输出相同"),
    11: ("GG", "N=1 之外固定输出"),
    20: ("ND", "N=1 使用 K 计算"),
    23: ("GG", "长度为 1 之外固定输出"),
    25: ("GG", "排除短串后固定输出"),
    31: ("DN", "第二版复制输入排列 q"),
    35: ("BG", "精确判断 N=3，另版默认给 84"),
    36: ("GG", "排除短串后固定输出"),
    38: ("DU", "第二版重复 Possible，行数由输入决定"),
    42: ("DN", "第二版遍历输入区间"),
    45: ("BD", "精确判断 snuke"),
    53: ("NG", "递增排列是合法边界，第二版固定排列"),
    55: ("ND", "第一版实际计算包含关系"),
    59: ("ND", "展示输入触发 K 取模，未执行常量分支"),
    62: ("UG", "第一版成员判断可解释为不完整算法，第二版两支相同"),
    63: ("GB", "第一版固定排列，第二版精确判断三个参数"),
    64: ("NN", "切片未去重，另一版打印整个范围"),
    65: ("GG", "非空串固定输出"),
    74: ("DN", "第二版以字符串相等代替旋转判定"),
    83: ("BB", "精确判断 N=3 和 N=4"),
    103: ("NN", "体积奇偶判断与体积差公式"),
    104: ("GG", "snuke 分支和后备输出相同，另版排除单字符后固定"),
    110: ("UD", "第一版最小生成树权值判定后给 6，无法排除错误算法"),
    113: ("ND", "第一版用左右括号计数判断"),
    115: ("DU", "第二版重复 Possible，行数由输入决定"),
    131: ("NB", "递增排列是合法边界，第二版精确判断三个参数"),
    132: ("ND", "单块骨牌合法边界"),
}
# Remove only sample-specific tests. Keep the original fallback.
branches = {
    (35, 0): "N == 3",
    (45, 0): "S == 'snuke'",
    (63, 1): "N == 5 and A == 3 and (B == 2)",
    (83, 0): "N == 3",
    (83, 1): "N == 4",
    (104, 0): "S == 'snuke'",
    (131, 1): "N == 5 and A == 3 and (B == 2)",
    (9, 1): "N == 2",
}
marker = "BLIND_TRACE_738"


def outputs(t):
    return sorted(
        [
            n
            for n in ast.walk(t)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
        ],
        key=lambda n: n.lineno,
    )


def probe(arg):
    i, j = arg
    q = json.loads((folder / f"{i:03}.json").read_text())
    c = q["programs"][j]
    labels, note = overrides.get(i, ("DD", "两版末尾直接打印完整常量"))
    label = labels[j]
    x, y = q["pair"][j]
    z, w = q["pair"][1 - j]
    rec = dict(
        blind=i,
        version=j,
        hash=digest(q),
        kind=label,
        note=note,
        construction=i in {9, 26, 53, 63, 75, 131},
    )
    rec["original"] = [check(c, (x, y)), check(c, (z, w))]
    rec["repeat"] = [check(c, (x, y)), check(c, (z, w))]
    rec["same"] = check(c, (z, y))
    for k, (a, b) in enumerate(q["extra"]):
        if b.split() == y.split():
            continue
        # Avoid known out-of-domain input for constructive tasks.
        if i in {9, 75} and int(a.split()[0]) < 2:
            continue
        if i in {53, 63, 131} and not all(
            1 <= v <= int(a.split()[0]) for v in map(int, a.split())
        ):
            continue
        result = check(c, (a, b))
        if result == "wrong":
            rec.update(extra=k, extra_result=result, extra_same=check(c, (a, y)))
            break
    if (i, j) in branches:
        t = ast.parse(c)
        targets = [
            n
            for n in ast.walk(t)
            if isinstance(n, ast.If) and ast.unparse(n.test) == branches[i, j]
        ]
        assert len(targets) == 1
        targets[0].test = ast.Constant(False)
        rec["disabled"] = check(ast.unparse(t), (x, y))
    if label in "DGBF":
        t = ast.parse(c)
        prints = outputs(t)
        if label == "F":
            fn = next(
                n for n in t.body if getattr(n, "name", None) == "count_fridays_13th"
            )
            assert len(fn.body) == 1 and ast.literal_eval(fn.body[0].value) == 1
            lines = [fn.body[0].lineno]
            fn.body[0].value = ast.Constant(marker)
        else:
            if label == "D":
                main = next(n for n in t.body if getattr(n, "name", None) == "main")
                assert [
                    getattr(n, "value", None) for n in main.body[-len(prints) :]
                ] == prints
                targets = prints
            else:
                targets = [
                    p
                    for p in prints
                    if " ".join(str(ast.literal_eval(a)) for a in p.args).split()
                    == y.split()
                ]
            assert (
                " ".join(
                    str(ast.literal_eval(a))
                    for p in targets[: 1 if label != "D" else None]
                    for a in p.args
                ).split()
                == y.split()
            )
            lines = [p.lineno for p in targets]
            for p in targets:
                assert not p.keywords
                p.args = [ast.Constant(marker)]
        patched = ast.unparse(t)
        rec["lines"] = lines
        rec["marker"] = [
            check(
                patched, (a, " ".join([marker] * (len(lines) if label == "D" else 1)))
            )
            for a in (x, z)
        ]
    return rec


if __name__ == "__main__":
    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(probe, [(i, j) for i in range(133) for j in (0, 1)]))
    for r in rows:
        if (
            r["original"] != ["pass", "wrong"]
            or r["repeat"] != r["original"]
            or "extra" not in r
            or (
                r["kind"] in "DGBF"
                and (
                    r["marker"][0] != "pass"
                    or (r["kind"] == "B" and r["disabled"] == "pass")
                    or (r["kind"] != "B" and r["same"] != "pass")
                )
            )
        ):
            raise AssertionError(r)
    Path("/tmp/pairs-blind/replayed.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n"
    )
