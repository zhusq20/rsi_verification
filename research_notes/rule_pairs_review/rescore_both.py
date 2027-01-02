"""Score fixed CodeContests groups under shown-only and both-test rewards.

The independent arm is also scored on the shown example first, even when the
actual training reward used the other example. No generated code is executed.
"""

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dynamics import advantages, arms, code, pool, read, root, schedule, terminal


HERE = Path(__file__).resolve().parent
STATES = ("pos_to_zero", "pos_to_neg", "zero_to_neg", "zero_to_zero")


def replay(arm_step):
    arm, step = arm_step
    folder = root / arm
    rows = [r for rank in range(4) for r in read(folder / f"paid-{step}-{rank}.jsonl")]
    audit = json.loads((folder / "audit" / f"step-{step}.json").read_text())
    other = audit["other_in_paid_row_order"]
    assert audit["step"] == step and audit["arm"] == arm
    assert len(rows) == len(other) == 128
    counts = Counter()
    for j in range(0, 128, 4):
        group = rows[j : j + 4]
        q = schedule[(step - 1) * 32 + j // 4]
        assert all(
            (r["id"], r["slot"], r["show"], r["pay"]) == (q["id"], i, q["show"], q[arm])
            for i, r in enumerate(group)
        )
        paid = [int(r["valid"] and r["tests"] == ["pass"]) for r in group]
        shadow = [int(t == "pass") for t in other[j : j + 4]]
        shown = paid if q[arm] == q["show"] else shadow
        both = [p * t for p, t in zip(paid, shadow)]
        before, after = advantages(shown), advantages(both)
        assert paid == [r["reward"] for r in group]
        actual = advantages(paid)
        assert all(abs(r["adv"] - a) < 1e-6 for r, a in zip(group, actual))
        counts["shown"] += sum(shown)
        counts["both"] += sum(both)
        counts["groups"] += 1
        counts["equal_groups"] += int(not any(actual))
        counts["all_pass"] += int(all(shown))
        counts["all_both"] += int(all(both))
        counts["both_in_group"] += int(any(both))
        if shown == both:
            continue
        # Every shown-only pass in this group makes the same sign transition.
        state = ("zero" if all(shown) else "pos") + (
            "_to_neg" if any(both) else "_to_zero"
        )
        counts["groups_" + state] += 1
        answer = pool[q["id"]]["pair"][q["show"]][1].split()
        n = 0
        for i, r in enumerate(group):
            if shown[i] and not both[i] and terminal(code(r)) == answer:
                assert (before[i] > 0, after[i] < 0) == (not all(shown), any(both))
                counts["pos"] += int(actual[i] > 0)
                counts["direct_pos_with_both"] += int(actual[i] > 0 and any(both))
                n += 1
        counts["direct_groups_" + state] += int(n > 0)
        counts["direct_" + state] += n
        counts["all_direct"] += int(n == 4)
    assert counts["equal_groups"] == audit["all_equal_groups"]
    return counts


def summarize(arm, steps):
    with (HERE / "windows.csv").open() as f:
        reference = {
            int(r["start"]): r
            for r in csv.DictReader(f)
            if r["arm"] == arm and int(r["end"]) - int(r["start"]) == 49
        }
    with (HERE / "history.csv").open() as f:
        history = {int(r["start"]): r for r in csv.DictReader(f) if r["arm"] == arm}
    for start in range(1, 401, 50):
        counts = sum(steps[start - 1 : start + 49], Counter())
        ref = reference[start]
        for key in (
            "shown",
            "both",
            "equal_groups",
            "all_direct",
            "pos",
            "direct_pos_with_both",
        ):
            assert counts[key] == int(ref[key])
        assert counts["groups"] == 1600
        hist = history[start]
        assert counts["both_in_group"] == int(hist["both_in_group"])
        assert sum(counts["direct_groups_" + s] for s in STATES) == int(hist["groups"])
        assert counts["direct_pos_to_zero"] + counts["direct_pos_to_neg"] == int(
            hist["shown_positive"]
        )
        assert sum(counts["direct_" + s] for s in STATES) == int(ref["direct"])
        assert (
            counts["all_pass"]
            == counts["all_both"]
            + counts["groups_zero_to_neg"]
            + counts["groups_zero_to_zero"]
        )
        row = dict(arm=arm, start=start, end=start + 49, direct=int(ref["direct"]))
        for key in ("groups", "all_pass", "all_both", "both_in_group"):
            row[key] = counts[key]
        for prefix in ("groups_", "direct_groups_", "direct_"):
            for s in STATES:
                row[prefix + s] = counts[prefix + s]
        yield row


def main():
    rows = []
    with ThreadPoolExecutor(8) as workers:
        for arm in arms:
            steps = list(workers.map(replay, [(arm, s) for s in range(1, 401)]))
            rows.extend(summarize(arm, steps))
    with (HERE / "rescore_both.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
