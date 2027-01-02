"""Hold programs, the first round, and second round eligibility fixed."""

from collections import Counter
from game import OUT, ARMS, Allocation, read, schedule, requests
from report import write


def compare(source, batches):
    rules = {a: Allocation(a) for a in ARMS}
    table = []
    for step, batch in enumerate(batches, 1):
        ids = [q["id"] for q in batch]
        scores = read(OUT / source / f"audit-{step}.json")
        paths = {}
        for arm, rule in rules.items():
            order, rank = rule.decide(step, ids)
            rounds = []

            def ask(jobs):
                rounds.append(jobs)
                return [scores[j][t] for j, t in jobs]

            requests(arm, order, rank, ask)
            paths[arm] = rounds + [[]] * (4 - len(rounds))
        c, h = paths["C"], paths["H"]
        assert c[0] == h[0] and [j for j, t in c[1]] == [j for j, t in h[1]]
        for i, q in enumerate(ids):
            counter = Counter(
                groups=1,
                second_group=0,
                second_calls=0,
                changed_group=0,
                changed_calls=0,
                only_c_W=0,
                only_h_W=0,
                only_c_fail=0,
                only_h_fail=0,
                only_c_caught_audit_W=0,
                only_h_caught_audit_W=0,
                both_W=0,
            )
            for (j, tc), (_, th) in zip(c[1], h[1], strict=True):
                if j // 4 != i:
                    continue
                counter["second_group"] = 1
                counter["second_calls"] += 1
                if tc == th:
                    continue
                counter["changed_group"] = 1
                sc, sh = scores[j][tc], scores[j][th]
                wrong = "W" in scores[j][4:]
                counter.update(
                    changed_calls=1,
                    only_c_W=int(sc == "W" and sh != "W"),
                    only_h_W=int(sh == "W" and sc != "W"),
                    both_W=int(sc == sh == "W"),
                    only_c_fail=int(sc != "P" and sh == "P"),
                    only_h_fail=int(sh != "P" and sc == "P"),
                    only_c_caught_audit_W=int(wrong and sc != "P" and sh == "P"),
                    only_h_caught_audit_W=int(wrong and sh != "P" and sc == "P"),
                )
            table.append(dict(source=source, step=step, id=q, **counter))
    return table


def summarize(rows):
    total = Counter()
    for r in rows:
        total.update({k: v for k, v in r.items() if k not in ("source", "step", "id")})
    return dict(total)


def main():
    data = []
    totals = []
    batches = schedule()
    for a in ARMS:
        rows = compare(a, batches)
        data.extend(rows)
        totals.append(dict(source=a, **summarize(rows)))
    totals.append(dict(source="pooled", **summarize(data)))
    print(totals)
    write("second.csv", totals)
    write("second_groups.csv", data)


if __name__ == "__main__":
    main()
