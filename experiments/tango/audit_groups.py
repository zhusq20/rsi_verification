"""Reconstruct verifier advantages for each saved training batch."""

import argparse
import json
from pathlib import Path
from slime.utils.types import Sample
from core import normalize

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
out = parser.parse_args().out
cfg = json.loads((out / "settings.json").read_text())
assert cfg["votes"] == 4 and cfg["noise"] == 0
metrics = {
    x["stage"]: x
    for x in map(json.loads, (out / "metrics.jsonl").read_text().splitlines())
    if x["updates"]
}
rows = [x for x in map(json.loads, (out / "traces.jsonl").read_text().splitlines())]
reports = {}
for stage, m in metrics.items():
    selected = [r for r in rows if r["stage"] == stage]
    assert len(selected) == cfg["batch"] * cfg["answers"]
    samples = [
        Sample(
            policy_name="verifier",
            group_index=i,
            reward=float(d == r["truth"] and d is not None),
        )
        for i, r in enumerate(selected)
        for d in r["decisions"]
    ]
    _, adv = normalize(None, samples)
    assert sum(a != 0 for a in adv) == m["updates"]["verifier"]["active"]
    changed = [i for i in range(len(selected)) if any(adv[4 * i : 4 * i + 4])]
    wrong = [i for i, r in enumerate(selected) if not r["truth"]]
    wrong_yes = [i for i in wrong if all(selected[i]["decisions"])]
    assert not set(wrong_yes) & set(changed)
    reports[stage] = dict(
        total=len(selected),
        active=len(changed),
        active_wrong=sum(i in wrong for i in changed),
        wrong=len(wrong),
        false_yes_all=len(wrong_yes),
        false_positives=m["fp"],
        false_negatives=m["fn"],
    )
print(reports)
(out / "group_audit.json").write_text(json.dumps(reports, indent=2) + "\n")
