from collections import Counter

import pytest

from rsiv import paths
from rsiv.data.split import load_split, make_split, stage_tasks

pytestmark = pytest.mark.needs_data


def test_split_sizes_and_strata(tasks):
    s = make_split(tasks, 20261206, 30)
    dev = [t for t in tasks if s[t.task_id] == "dev"]
    assert len(dev) == 30 and sum(v == "test" for v in s.values()) == 65
    assert Counter(t.benchmark for t in dev) == {"BFCL v4": 14, "ACEBench": 16}


def test_split_deterministic(tasks):
    assert make_split(tasks, 20261206, 30) == make_split(list(reversed(tasks)), 20261206, 30)


def test_pilot_is_dev_subset(tasks, cfg):
    s = make_split(tasks, 20261206, 30)
    pilot = stage_tasks("pilot", cfg, tasks, s)
    assert len(pilot) == 10 and Counter(t.benchmark for t in pilot) == {"BFCL v4": 5, "ACEBench": 5}
    assert all(s[t.task_id] == "dev" for t in pilot)


def test_committed_split_pins_the_stages(tasks, cfg):
    committed = load_split(paths.REPO / cfg["split"]["file"])
    assert committed == make_split(tasks, cfg["seed"], cfg["split"]["n_dev"])
    ids = {s: {t.task_id for t in stage_tasks(s, cfg, tasks, committed)} for s in ("pilot", "dev", "test")}
    assert {s: len(x) for s, x in ids.items()} == {"pilot": 10, "dev": 30, "test": 65}
    assert ids["dev"].isdisjoint(ids["test"]) and ids["pilot"] <= ids["dev"]


def test_unknown_stage(tasks, cfg):
    with pytest.raises(KeyError, match="nope"):
        stage_tasks("nope", cfg, tasks, make_split(tasks, 20261206, 30))
