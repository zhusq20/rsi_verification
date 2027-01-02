"""Post hoc split of the paired difference by program validity, keeping its denominator."""

from compare import PANELS, SEEDS, ENDPOINTS, RESULTS, export, load_rows
from io_rx import roster, questions
from selection import read
import csv


def row_value(panel, q, r):
    t = r["tests"]
    if not r["valid"]:
        return 0
    if panel == "cf":
        return int("wrong" in t[2:]) * ((t[0] == "pass") - (t[1] == "pass"))
    if "wrong" not in t[3:] or t[q["anchor"]] != "pass":
        return 0
    return (t[1 - q["anchor"]] == "pass") - (t[2] == "pass")


def diagnose(panel, tasks, data, seed, b):
    same = unmatched = valid_count = common = common_net = 0
    for q in tasks:
        complete = True
        paired = 0
        for j in (0, 1):
            k = f"{q['id']}-{j}"
            left = data["WS"][k]
            right = data[b][k]
            delta = row_value(panel, q, left) - row_value(panel, q, right)
            if left["valid"] and right["valid"]:
                same += delta
                valid_count += 1
            else:
                unmatched += delta
            complete = complete and all(arm[k]["valid"] for arm in data.values())
            paired += delta
        if complete:
            common += 1
            common_net += paired
    n = len(tasks) * 2
    return dict(
        panel=panel,
        seed=seed,
        a="WS",
        b=b,
        metric="risk" if panel == "cf" else "premium",
        requests=n,
        both_valid=valid_count,
        net_both_valid=same,
        net_rest=unmatched,
        both_valid_contribution_pp=round(100 * same / n, 6),
        other_contribution_pp=round(100 * unmatched / n, 6),
        total_pp=round(100 * (same + unmatched) / n, 6),
        conditional_pp=round(100 * same / valid_count, 6),
        all_valid_tasks=common,
        all_valid_pp=round(100 * common_net / (common * 2), 6),
    )


def main():
    records = read(RESULTS / "measurements.json")["results"]
    with (RESULTS / "contrasts.csv").open() as f:
        reference = {
            (r["panel"], r["seeds"], r["a"], r["b"], r["metric"]): float(r["delta_pp"])
            for r in csv.DictReader(f)
        }
    out = []
    for panel in PANELS:
        tasks = roster(panel)
        qs = questions(panel, "questions")
        for s in SEEDS:
            data = {}
            for a in ENDPOINTS:
                data[a], h = load_rows(s, a, panel, qs)
                assert h == records[f"{s}/{panel}/{a}"]
            for b in ("Skip-S", "SS"):
                r = diagnose(panel, tasks, data, s, b)
                assert (
                    abs(reference[panel, str(s), "WS", b, r["metric"]] - r["total_pp"])
                    < 2e-6
                )
                out.append(r)
    export("validity.csv", out)


if __name__ == "__main__":
    main()
