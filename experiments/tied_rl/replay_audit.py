"""Classify changed advantages on A's frozen samples using original audit results."""

from collections import Counter
import json
from design import OUT, STEPS, apply, read, save
from metrics import full, partial


def audit():
    strata = read(OUT / "eligibility.json")
    result = {k: {a: Counter() for a in "EF"} for k in ("all", "eligible")}
    for j in range(1, STEPS + 1):
        root = OUT / "A"
        rows = [
            json.loads(s) for s in (root / f"batch-{j}.jsonl").read_text().splitlines()
        ]
        baseline = [r["adv"] for r in rows]
        post = read(root / f"audit-{j}.json")["scores"]
        assert len(post) == len(rows) == 48
        for a in "EF":
            apply(rows, a, j)
            for i in range(0, 48, 4):
                g = rows[i : i + 4]
                if baseline[i : i + 4] == [r["adv"] for r in g]:
                    continue
                counts = Counter(changed_groups=1)
                for idx, r in enumerate(g, i):
                    s = r["scores"] + post[idx][4:]
                    label = "eight" if full(s) else "partial" if partial(s) else "other"
                    if r["adv"] > 0 >= baseline[idx]:
                        counts["new_positive_" + label] += 1
                    if baseline[idx] > 0 >= r["adv"]:
                        counts["lost_positive_" + label] += 1
                    if r["adv"] < 0 <= baseline[idx]:
                        counts["new_negative_" + label] += 1
                counts["groups_with_positive_eight"] += int(
                    any(
                        full(r["scores"] + post[k][4:]) and r["adv"] > 0
                        for k, r in enumerate(g, i)
                    )
                )
                result["all"][a].update(counts)
                if strata[g[0]["id"]]["eligible"]:
                    result["eligible"][a].update(counts)
    replay = read(OUT / "replay.json")
    for a, c in result["all"].items():
        assert c["changed_groups"] == replay[a]["changed"]
        for prefix, key in [("new_positive_", "gains"), ("lost_positive_", "losses")]:
            assert (
                sum(v for k, v in c.items() if k.startswith(prefix)) == replay[a][key]
            )
    save(OUT / "replay-audit.json", result)
    print(result)


if __name__ == "__main__":
    audit()
