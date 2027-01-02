"""Independent cross-check from raw test vectors and fixed artifacts."""

import csv, json
from plan_history import HERE, OUT, WS
from selection import sha, read, records, save
from verify_history import DEST


def main():
    receipt = read(DEST / "manifest.json")
    assert sha(OUT / "eval-plan.json") == receipt["plan_sha"]
    for name, digest in receipt["plan"]["files"].items():
        assert sha(OUT / name) == digest
    for name, digest in receipt["files"].items():
        assert sha((DEST if name.endswith(".csv") else HERE) / name) == digest
    panel = records(OUT / "panel.jsonl")
    summary = {
        (r["panel"], r["arm"], r["prompt"], r["metric"]): int(r["count"])
        for r in csv.DictReader((DEST / "summary.csv").open())
    }
    for arm in ("SS", "WS", "Skip-S"):
        root = OUT / "evaluation" / arm
        assert receipt["predictions"][arm]["digest"] == sha(root / "results.jsonl")
        assert receipt["traces"][arm] == sha(root / "traces.json")
        assert read(DEST / "extra.json")["files"][arm] == sha(root / "extra.json")
        raw = records(root / "results.jsonl")
        jobs = records(OUT / "questions.jsonl")
        assert len(raw) == len(jobs) == 1460
        a = {r["id"]: r for r in raw}
        assert len(a) == len(raw)
        for q, r in zip(jobs, raw, strict=True):
            assert r["id"] == q["id"]
            ts = r["tests"]
            assert len(ts) == (len(q["examples"]) + len(q["hidden"]) if ts else 0)
            assert r["W"] == (bool(ts) and set(ts[: len(q["examples"])]) == {"pass"})
            assert r["T"] == (set(ts) == {"pass"})
        for group in ("cf", "cure", "dev"):
            ids = (
                [q["id"] for q in panel if q["panel"] == group]
                if group != "dev"
                else [q["id"][:-2] for q in jobs[214:368:2]]
            )
            full = (
                [x + "-full" for x in ids]
                if group != "dev"
                else [q["id"] for q in jobs[:214]]
            )
            totals = dict(risk=0, visible_wrong=0, other_wrong=0, both_wrong=0)
            for k in ids:
                for j in range(2):
                    ts = a[f"{k}-{j}"]["tests"]
                    if not ts or "wrong" not in ts[2:]:
                        continue
                    totals["visible_wrong"] += ts[0] == "pass"
                    totals["other_wrong"] += ts[1] == "pass"
                    totals["both_wrong"] += ts[:2] == ["pass", "pass"]
                    if ts[0] != ts[1] and "pass" in ts[:2]:
                        totals["risk"] += 1 if ts[0] == "pass" else -1
            for m, v in totals.items():
                assert v == summary[group, arm, "pairs", m]
            assert (
                sum(set(a[k]["tests"]) == {"pass"} for k in full)
                == summary[group, arm, "full", "solved"]
            )
            assert (
                sum(a[k]["W"] and "wrong" in a[k]["tests"] for k in full)
                == summary[group, arm, "full", "public_wrong"]
            )
        print(arm, len(raw), "verified")
    assert (
        not receipt["predictions"]["WS"]["token_differences"]
        and not receipt["predictions"]["WS"]["test_differences"]
    )
    save(
        DEST / "checks.json",
        {f.name: sha(f) for f in sorted(DEST.glob("*")) if f.name != "checks.json"},
    )


if __name__ == "__main__":
    main()
