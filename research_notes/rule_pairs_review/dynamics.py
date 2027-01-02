"""Training-only diagnostics. Compare alternative scores for exactly the same candidates."""

import ast
import json
import math
import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from blind import root, read, code
from cache import base

arms = ["matched", "independent"]
pool = {q["id"]: q for q in read(root / "train.jsonl")}
schedule = read(root / "schedule.jsonl")


def terminal(c):
    # Only literal print calls adjacent at the end of a module or a function.
    t = ast.parse(c)
    nodes = list(ast.walk(t))
    p = sorted(
        (
            n
            for n in nodes
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
        ),
        key=lambda n: n.lineno,
    )
    if not p or any(n.keywords or not n.args for n in p):
        return None
    if any(
        isinstance(n, ast.Attribute) and n.attr in {"write", "writelines"}
        for n in nodes
    ):
        return None
    if not any(
        [getattr(n, "value", None) for n in fn.body[-len(p) :]] == p
        for fn in [t] + [n for n in nodes if isinstance(n, ast.FunctionDef)]
    ):
        return None
    try:
        vals = [ast.literal_eval(a) for n in p for a in n.args]
        if all(type(v) in (str, int, float) for v in vals):
            return " ".join(map(str, vals)).split()
    except (ValueError, TypeError, RecursionError, SyntaxError):
        pass
    return None


def advantages(rs):
    avg = sum(rs) / 4
    sd = math.sqrt(sum((r - avg) ** 2 for r in rs) / 3)
    return [(r - avg) / (sd + 1e-6) for r in rs]


def one(arg):
    arm, s = arg
    rows, audit, info = json.loads((base / arm / f"{s}.json").read_text())
    assert (
        info["step"] == s
        and info["arm"] == arm
        and (info["replicas_match"] if info["updated"] else info["active"] == 0)
    )
    assert sum(r["reward"] for r in rows) == info["rewarded"]
    batch = []
    for i, r in enumerate(rows):
        q = schedule[(s - 1) * 32 + i // 4]
        k, v, pay = r["id"], r["show"], r["pay"]
        assert (k, v, pay, r["slot"]) == (q["id"], q["show"], q[arm], i % 4)
        pair = pool[k]["pair"]
        paid = int(r["valid"] and r["tests"] == ["pass"])
        shadow = int(audit["other_in_paid_row_order"][i] == "pass")
        shown, other = (paid, shadow) if pay == v else (shadow, paid)
        assert paid == r["reward"]
        out = terminal(code(r)) if r["valid"] else None
        direct = bool(shown and not other and out == pair[v][1].split())
        batch.append(
            dict(
                arm=arm,
                step=s,
                id=k,
                show=v,
                pay=pay,
                shown=shown,
                other=other,
                both=shown * other,
                only=shown * (1 - other),
                reward=paid,
                valid=r["valid"],
                length=r["length"],
                adv=r["adv"],
                direct=direct,
                fixed=out is not None,
                example="example" in r["response"].lower(),
                placeholder="placeholder" in r["response"].lower(),
            )
        )
    for i in range(0, 128, 4):
        group = batch[i : i + 4]
        for key in ["shown", "other", "reward"]:
            for r, a in zip(group, advantages([z[key] for z in group])):
                if key == "reward":
                    assert abs(a - r["adv"]) < 1e-6
                else:
                    r[key + "_adv"] = a
        for r in group:
            r["equal"] = int(r["adv"] == 0)
            r["group_direct"] = sum(z["direct"] for z in group)
            r["group_both"] = sum(z["both"] for z in group)
    assert sum(r["equal"] for r in batch) == audit["all_equal_groups"] * 4
    assert (
        sum(r["reward"] and not r["both"] and r["adv"] > 0 for r in batch)
        == audit["paid_only_positive"]
    )
    return batch


def describe(rows):
    direct = [r for r in rows if r["direct"]]

    def totals(field):
        return sum(r[field] for r in rows)

    def mass(field):
        return round(sum(r[field] for r in direct), 4)

    positives = sum(max(0, r["adv"]) for r in rows)
    return dict(
        n=len(rows),
        **{
            k: totals(k)
            for k in [
                "reward",
                "shown",
                "other",
                "only",
                "both",
                "valid",
                "fixed",
                "direct",
                "placeholder",
                "example",
                "length",
            ]
        },
        pos=sum(r["adv"] > 0 for r in direct),
        neg=sum(r["adv"] < 0 for r in direct),
        zero=sum(r["adv"] == 0 for r in direct),
        pos_any=sum(r["adv"] > 0 for r in rows),
        direct_pos_mass=round(sum(max(0, r["adv"]) for r in direct), 4),
        pos_mass=round(positives, 4),
        direct_net=mass("adv"),
        if_shown=mass("shown_adv"),
        if_other=mass("other_adv"),
        direct_pos_with_both=sum(r["adv"] > 0 and r["group_both"] > 0 for r in direct),
        direct_solo=sum(r["adv"] > 1.4 for r in direct),
        equal_groups=totals("equal") // 4,
        all_direct=sum(r["group_direct"] == 4 for r in rows) // 4,
        unique_tasks=len({r["id"] for r in direct}),
        unique_versions=len({(r["id"], r["show"]) for r in direct}),
        direct_placeholder=sum(r["placeholder"] for r in direct),
    )


def write(name, rows):
    with open(name, "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cfg = json.loads((root / "settings.json").read_text())
    for f in ["schedule.jsonl", "train.jsonl"]:
        assert cfg["files"][f] == hashlib.sha256((root / f).read_bytes()).hexdigest()
    with ProcessPoolExecutor(10) as ex:
        rows = [
            r
            for b in ex.map(
                one, [(a, s) for a in arms for s in range(1, 401)], chunksize=4
            )
            for r in b
        ]
    assert len(rows) == 102400
    for arm in arms:
        cnt = Counter(
            ((r["step"] - 1) // 50, r["id"], r["show"], r["pay"])
            for r in rows
            if r["arm"] == arm
        )
        assert all(
            cnt[w, k, v, p] == (8 * int(v == p) if arm == "matched" else 4)
            for w in range(8)
            for k in pool
            for v in range(2)
            for p in range(2)
        )
    wins = []
    base_success = Counter(r["id"] for r in rows if r["step"] <= 50 and r["both"])
    for width in [10, 50]:
        buckets = defaultdict(list)
        for r in rows:
            buckets[r["arm"], (r["step"] - 1) // width].append(r)
        for (arm, w), batch in buckets.items():
            wins.append(
                dict(
                    arm=arm, start=w * width + 1, end=(w + 1) * width, **describe(batch)
                )
            )
    write("windows.csv", wins)
    subs = defaultdict(list)
    for r in rows:
        if r["step"] <= 50:
            continue
        x = base_success[r["id"]]
        subs[
            r["arm"],
            (r["step"] - 1) // 50,
            "0" if not x else "1-15" if x < 16 else "16-32",
        ].append(r)
    write(
        "strata.csv",
        [
            dict(arm=a, start=w * 50 + 1, end=(w + 1) * 50, early_both=t, **describe(b))
            for (a, w, t), b in subs.items()
        ],
    )
    write(str(base / "diagnostic.csv"), rows)
