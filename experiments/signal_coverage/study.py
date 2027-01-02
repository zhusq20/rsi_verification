"""Separate frozen P0 protocol, sharing only validated inputs with the previous continuation."""

import os
from pathlib import Path
from experiments.hidden_confirm import study as parent
from experiments.hidden_confirm.study import (
    BATCH as BATCH,
    CPU as CPU,
    DRAWS as DRAWS,
    EVAL_DRAWS as EVAL_DRAWS,
    SEEDS as SEEDS,
    read as read,
    sha as sha,
    write as write,
)

HERE = Path(__file__).resolve().parent
RUN = parent.RUN.with_name("signal-coverage-p0-01")
PLAN = RUN / "plan.json"
CACHE = parent.CACHE.with_name(RUN.name)
FIRST, LAST = 401, 560
ARMS = ("H", "L", "U")
MAX_CHECKS = BATCH * DRAWS * 4


def file(name):
    path = RUN / name
    assert sha(path) == read(PLAN)["frozen"][name]
    return read(path)


def initial(seed):
    local = parent.initial(seed)
    return local if local.exists() else parent.source(seed)


def protocol():
    settings = parent.protocol()
    del settings["rotate"], settings["screen"]
    return dict(
        settings,
        arms=list(ARMS),
        first=FIRST,
        last=LAST,
        max_checks=MAX_CHECKS,
        init="P2 step 400 by seed, same recorded on-policy step 401 draws from confirm4, independent online sampling thereafter",
        checks="All four answers x same four random tests from first eight. First replay D with at most 128 unique queries. Reuse those labels.",
        pairs="At most one pair per question +1/-1. H all four-test mixed groups; L uniform subset H of size D on own batch; U mixed first-test with a four-test winner.",
        thinning="Python Random(signal-coverage-p0-01/{seed}/{step}), no carry",
        primary="H minus L, paired 10/10 dev pass@1; H minus U for additional first-test unanimous groups",
        decision="Mechanism pilot only. No claim of net benefit over single-test or GRPO from these arms.",
    )


def scripts():
    paths = [
        HERE / f
        for f in (
            "study.py",
            "decide.py",
            "online.py",
            "verifier.py",
            "analyze.py",
            "prefix.py",
        )
    ]
    paths += [
        parent.HERE / "analyze.py",
        parent.ROOT / "research_notes/signal_coverage/interventions.py",
    ]
    return {
        **parent.scripts(),
        **{str(p.relative_to(parent.ROOT)): sha(p) for p in paths},
    }


def verify():
    p = read(PLAN)
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    assert p["protocol"] == protocol() and p["code"] == scripts()
    assert p["parent_sha"] == sha(parent.PLAN)
    return p


def prepare():
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    original = parent.verify()
    RUN.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    for name, digest in original["frozen"].items():
        write(RUN / name, parent.file(name), frozen=True)
        assert sha(RUN / name) == digest
    for name, digest in original["weights"].items():
        assert sha(Path(os.environ["MODEL"]) / name) == digest
    first_batches = {}
    for seed in SEEDS:
        assert sha(initial(seed)) == original["trunks"][str(seed)]
        order = read(RUN / f"order-{seed}.json")[(FIRST - 1) * BATCH : LAST * BATCH]
        assert len(order) == 512 * 10 and all(
            len(set(order[i : i + 512])) == 512 for i in range(0, len(order), 512)
        )
        folder = parent.RUN / str(seed) / "confirm4"
        start = read(folder / f"start-{FIRST}.json")
        assert (
            start["last"] == 400
            and start["plan"] == sha(parent.PLAN)
            and start["optimizer_states"] == 0
        )
        assert (
            sha(folder / f"batch-{FIRST}.json")
            == read(folder / f"step-{FIRST}.json")["batch_sha"]
        )
        first_batches[seed] = sha(folder / f"batch-{FIRST}.json")
        print("verified step 400", seed, original["trunks"][str(seed)])
    write(
        PLAN,
        dict(
            protocol=protocol(),
            trunks=original["trunks"],
            parent_sha=sha(parent.PLAN),
            frozen=original["frozen"],
            weights=original["weights"],
            code=scripts(),
            first_batches=first_batches,
        ),
        frozen=True,
    )
    verify()
    print(PLAN, sha(PLAN))


if __name__ == "__main__":
    prepare()
