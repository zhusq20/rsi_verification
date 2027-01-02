"""What was actually delivered under each criterion on the copied training cohort?"""

from collections import Counter
from . import PILOT, ROOT, rows, prompt
from .recovery import DIR


def audit():
    cohort = {
        r["id"] for r in rows(ROOT / "tracked/pilot/paths.csv") if r["confirmed"] == "1"
    }
    assert len(cohort) == 138
    bank = {
        prompt(r): r for r in rows(ROOT / "full-bank/first.csv") if r["id"] in cohort
    }
    events = [r for r in rows(PILOT / "replays.csv") if r["id"] in cohort]
    grades = {r["program"]: r for r in rows(DIR / "grades.csv")}
    selected = rows(DIR / "selected.csv")
    assert {prompt(r): r["program"] for r in selected if r["period"] == "first"} == {
        k: v["program"] for k, v in bank.items() if v["intersection"] == "1"
    }
    for e in events:
        info = bank[prompt(e)]
        assert (info["step"], info["slot"]) == (e["source_step"], e["slot"])
    arms = {
        "R": [v for v in events if v["model"] == "R"],
        "T": [v for v in events if v["model"] == "T"],
        "priority": [v for v in events if v["hit"] == "True"],
    }
    assert [len(v) for v in arms.values()] == [39, 77, 47]
    assert all(v["model"] == "T" for v in arms["priority"])
    failures = Counter(
        "".join(sorted(set(v["first"]) - {"P"})) for v in grades.values()
    )
    assert failures == {"": 278, "RT": 62, "T": 211, "R": 207, "W": 3}
    out = {"failures": dict(failures)}
    for metric in ["prior", "passed", "both", "full", "narrow"]:

        def eligible(r):
            return metric == "prior" or grades[r["program"]][metric] == "1"

        retained = [r for r in selected if eligible(r)]
        first = [r for r in retained if r["period"] == "first"]
        stored = {prompt(r) for r in first}
        observed = {r["id"] for r in first}
        successful = {
            m: [r for r in retained if r["period"] == "greedy_" + m] for m in "SRT"
        }
        union = {prompt(r) for g in successful.values() for r in g}
        assert all(q in observed for q, _ in union)
        result = {}
        for name, g in arms.items():
            slots = [r for r in g if prompt(r) in stored]
            subjects = {r["id"] for r in slots}
            m = "T" if name == "priority" else name
            later = {r["id"] for r in successful[m]}
            shared = {bank[prompt(r)]["program"] for r in slots} & {
                r["program"] for r in successful[m]
            }
            result[name] = [
                len(slots),
                len(subjects),
                len(subjects & later),
                len(shared),
            ]
        if metric == "passed":
            assert {r["id"] for r in arms["priority"] if prompt(r) in stored} == {
                "train2189"
            }
            assert {k for k, x in union - stored} == {"train1527", "train3989"}
            assert not any(
                "W" in grades[r["program"]]["first"]
                for r in selected
                if r["period"] in ("greedy_S", "greedy_R", "greedy_T")
            )
            assert not any(
                r["program"] in {q["program"] for q in first}
                for g in successful.values()
                for r in g
            )
        result["reach"] = [len(stored), len(observed), len(union), len(union - stored)]
        out[metric] = result
    return out
