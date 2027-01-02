"""Fixed draws and retrospective archives. Run with masked GPU visibility."""

from itertools import product

import pytest
from availability_check import trace, score
from availability_draws import STREAM, WIDTH, N, validate
from availability_report import prompt_scores, task_scores, CRITERIA


def test_fail_fast_metrics():
    for pair in ("PW", "WP", "PP", "TW"):
        for status in product("PW", repeat=4):
            public, ten, small, extra = status
            ts = {
                "pair": pair,
                "public": public,
                "ten": ten,
                "small": small,
                "extra": extra,
            }

            def judge(_, v):
                return {"P": "pass", "W": "wrong", "T": "timeout"}[v]

            ans = trace(judge, "unused", ts)
            counts = {f: len(z) for f, z in ts.items()}
            s = score(ans, counts)
            assert bool(s["joint"]) == (pair == "PP")
            assert bool(s["strict"]) == (set(pair + public + ten) == {"P"})
            assert bool(s["public_small"]) == (set(pair + public + small) == {"P"})
            assert bool(s["intersection"]) == (
                set(pair + public + small + ten) == {"P"}
            )
            assert bool(s["expanded"]) == (
                set(pair + public + small + ten + extra) == {"P"}
            )
            if pair == "PP":
                assert ans["small"]
    ts = dict(pair=[1, 2], public=[], ten=[3, 4], small=[5], extra=[])
    all_pass = trace(lambda a, b: "pass", "test", ts)
    counts = {f: len(z) for f, z in ts.items()}
    assert all(score(all_pass, counts).values())
    with pytest.raises(AssertionError):
        score({**all_pass, "ten": "P"}, counts)


def test_fixed_prompt_id():
    qs = [{"id": str(i)} for i in range(2 * WIDTH)]
    rs = [
        dict(
            id=str(WIDTH + j // N),
            slot=j % N,
            seed=STREAM + WIDTH * N + j,
            tokens=[151645],
            stopped=True,
            response="",
        )
        for j in range(WIDTH * N)
    ]
    validate(rs, 1, qs)
    rs[0]["seed"] += N
    with pytest.raises(AssertionError):
        validate(rs, 1, qs)


def test_first_vs_any(monkeypatch):
    import availability_report as ar

    monkeypatch.setattr(ar, "MODELS", ("A0",))
    rows = []
    for v, j in product((0, 1), range(N)):
        grades = dict.fromkeys(CRITERIA, int(j == 6 and v == 1))
        rows.append(
            dict(
                id="q",
                model="A0",
                show=v,
                slot=j,
                program="x",
                tokens=10,
                cutoff=0,
                invalid=0,
                literal=0,
                **{**grades, "joint": int(j in (2, 6))},
            )
        )
    prompts = prompt_scores(rows)
    p = prompts["A0", "q", 1]
    assert p["first"] == 2 and not p["first_intersection"] and p["best_intersection"]
    tasks = task_scores(prompts, {"all": {"q"}})
    r = tasks["A0", "q"]
    assert not r["both_intersection"] and r["any_intersection"]
    for k in (1, 4, 16):
        assert r["intersection_at_" + str(k)] == k / 32
