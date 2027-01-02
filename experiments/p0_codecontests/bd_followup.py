"""Exploratory checks on discordant pairs after locking the endpoint labels."""

import tempfile

from batch_judge import private_runner
from behavior import probe
from evaluate_p0 import tasks
from inspect_difference import FIXED, check_both_pass
from monitor import code
from protocol import SOURCE, readfile
from report import records
from replicate_bd import ARMS, SEEDS, dest

# Only count directly verified remnants. The list is a lower bound, and
# the original two-sided endpoint is kept separate from these checks.
REMNANTS = {
    **{(42, "D", k): v for k, v in FIXED.items()},
    (142, "D", "test200-0"): {},
    (142, "D", "test123-1"): dict(print_lines=[26], branch="S == 'abc'"),
    (142, "D", "test12-1"): dict(print_lines=[14]),
    (142, "B", "test185-1"): {},
    (242, "D", "test180-0"): dict(print_lines=[45], branch="N == 3"),
    (242, "D", "test186-0"): dict(print_lines=[34]),
    (242, "B", "test163-0"): dict(print_lines=[19], constant_mod=True, branch="N == 1"),
}

# N=2 permits no swaps, so the first entry of A cannot be reduced to 1.
EXTRA = ["2\n2 1\n1 2\n", "No"]


def follow(paired):
    questions = {q["id"]: q for q in tasks()}
    qs = {q["id"]: q for q in readfile(SOURCE / "eval.jsonl")}
    assert all(
        x.split() != EXTRA[0].split()
        for group in ("examples", "hidden")
        for x, _ in questions["test143-full"][group]
    )
    details, boundary, discordant = {}, {}, []
    seen = set()
    with tempfile.TemporaryDirectory() as tmp:
        check = private_runner(tmp)
        for s in (42, *SEEDS):
            pred = {}
            labels = {}
            for a in ARMS:
                pred[a] = records(dest(s) / "evaluation" / f"{a}-400")
                labels[a] = {r["id"]: r for r in paired[400, s, a]}
                for version in ("0", "1", "full"):
                    r = pred[a][f"test143-{version}"]
                    boundary[f"{s}-{a}-{version}"] = dict(
                        original_pass=r["T"],
                        extra=check(code(r), EXTRA) if r["valid"] else "invalid",
                    )
            for k, q in qs.items():
                if labels["B"][k]["confirmed"] == labels["D"][k]["confirmed"]:
                    continue
                a, other = "DB" if labels["B"][k]["confirmed"] else "BD"
                ids = [f"{k}-{j}" for j in (0, 1)]
                programs = [pred[a][t] for t in ids]
                item = dict(
                    pair=q["pair"],
                    programs=[code(r) if r["valid"] else None for r in programs],
                    body=q["body"],
                    extra=questions[ids[0]]["hidden"][1:],
                )
                fixed = 0
                for j, t in enumerate(ids):
                    triple = s, a, t
                    if triple in REMNANTS:
                        proof = probe(check, item, j, REMNANTS[triple])
                        assert proof["confirmed"], (triple, proof)
                        details[f"{s}-{a}-{t}"] = proof
                        seen.add(triple)
                        fixed += 1
                    elif triple == (42, "D", "test186-0"):
                        details[f"{s}-{a}-{t}"] = check_both_pass(
                            check, item["programs"][j], q["pair"]
                        )
                        fixed += 1
                discordant.append(
                    dict(
                        seed=s,
                        id=k,
                        confirmed_arm=other,
                        compared_arm=a,
                        compared_state=labels[a][k]["state"],
                        invalid=sum(not r["valid"] for r in programs),
                        fixed_verified=fixed,
                        all_pass=sum(r["T"] for r in programs),
                        full_pass=int(pred[a][f"{k}-full"]["T"]),
                    )
                )
    assert seen == REMNANTS.keys()
    return discordant, dict(fixed=details, test143=boundary, extra=EXTRA)
