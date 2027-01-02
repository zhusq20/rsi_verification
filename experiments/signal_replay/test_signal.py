"""Small CPU regressions. No model checkpoint, data, network or GPU required."""

import copy
import itertools
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import selection as s


def group(states="1111", name="q", show=0):
    def row(i, state):
        t = {
            "0": ["wrong", "wrong"],
            "1": ["pass", "wrong"],
            "2": ["pass", "pass"],
            "3": ["wrong", "pass"],
        }[state]
        return dict(
            id=name,
            show=show,
            slot=i,
            tests=t,
            tokens=[3, s.STOPS[0]],
            valid=True,
            stopped=True,
            seed=i,
            response="code",
        )

    return [row(i, state) for i, state in enumerate(states)]


def test_all_patterns():
    for states in itertools.product("0123", repeat=4):
        rows = group(states)
        counts = s.strict_score(rows)
        wanted = [int(c == "2") for c in states]
        assert [r["reward"] for r in rows] == wanted
        m = sum(wanted) / 4
        sd = math.sqrt(sum((x - m) ** 2 for x in wanted) / 3)
        assert [r["adv"] for r in rows] == pytest.approx(
            [(x - m) / (sd + 1e-6) for x in wanted]
        )
        assert counts["active"] == int(0 < m < 1)
        assert bool(s.opportunities(rows)) == (set(states) == {"1"})
        assert counts["stalled"] == len(s.opportunities(rows))


def test_history():
    batches = [
        (i, group("0122" if i == 207 else "1222" if i > 207 else "0000"))
        for i in range(201, 301)
    ]
    bank = s.history(batches)
    assert (
        list(bank) == [("q", 0)]
        and bank["q", 0]["step"] == 207
        and bank["q", 0]["slot"] == 2
    )
    with pytest.raises(ValueError):
        s.history(batches + [(301, group())])
    with pytest.raises(ValueError):
        s.history(batches[:-1])
    with pytest.raises(ValueError):
        s.history(batches[:5] + batches[6:])


def test_selection_and_budget():
    bank = {
        (str(i), j): dict(step=214, slot=0, tokens=[i])
        for i in range(6)
        for j in range(2)
    }
    cases = [("q", 0), ("0", 1), ("1", 0), ("2", 0), ("3", 1)]
    for i in range(1, 6):
        rows = sum([group(name=k, show=j) for k, j in cases[:i]], [])
        r, t, base = [s.select(arm, bank, rows, 42, 309) for arm in ("R", "T", "S")]
        assert t["hits"] == min(i - 1, 2) and t["fallback"] == 2 - t["hits"]
        assert base["selected"] == [] and base["fallback"] == 0
        assert (
            len({s.key(z) for z in r["selected"]})
            == len({s.key(z) for z in t["selected"]})
            == 2
        )
        assert all(s.key(z) in cases[:i] for z in t["selected"] if z["hit"])
        if i == 1:
            assert r["selected"] == t["selected"]
        assert s.select("T", dict(reversed(list(bank.items()))), rows, 42, 309) == t
    assert (
        s.select("T", bank, group(name="0", show=0), 42, 309)["selected"][0]["show"]
        == 0
    )
    copy_bank = copy.deepcopy(bank)
    s.select("T", bank, rows, 42, 310)
    assert copy_bank == bank


def test_wrong_show_and_mixed_group():
    bank = {
        ("q", 1): dict(step=201, slot=0, tokens=[7]),
        ("r", 1): dict(step=201, slot=0, tokens=[8]),
    }
    rows = group("1111", "q", 0) + group("1211", "r", 1)
    t = s.select("T", bank, rows, 42, 301)
    assert t["triggered"] == 1 and t["covered"] == 0 and t["fallback"] == 2


@pytest.mark.parametrize(
    "use_rl,use_sft", [(True, True), (True, False), (False, True), (False, False)]
)
def test_joint_loss_matches_direct_gradient(use_rl, use_sft):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from objective import update

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(11, 11))

        def forward(self, input_ids, use_cache, logits_to_keep):
            return SimpleNamespace(logits=self.w[input_ids[:, -logits_to_keep:]])

    torch.manual_seed(101)
    model = Toy()
    master = [torch.nn.Parameter(model.w.detach().clone())]
    opt = torch.optim.SGD(master, lr=0.03)
    baseline = model.w.detach().clone().requires_grad_()
    inputs = {"a": [1, 2], "b": [1, 4, 5]}
    rows = group("0121" if use_rl else "1111", "a") + group("2222", "b")
    s.strict_score(rows)
    for i, r in enumerate(rows):
        r["tokens"] = [(i + 3) % 10, 10]
    replay = [([1, 6, 3], [7, 5, 4, 10]), ([1, 8], [7, 10])] if use_sft else []

    def objective(logits, target, adv):
        return adv * F.cross_entropy(logits / 0.75, target)

    def ref(prefix, tail, temp):
        ids = prefix + tail
        return F.cross_entropy(
            baseline[ids[len(prefix) - 1 : -1]] / temp, torch.tensor(tail)
        )

    loss = sum(ref(inputs[r["id"]], r["tokens"], 0.75) * r["adv"] / 8 for r in rows)
    loss += sum((2 / 32) * ref(x, y, 1.0) / 2 for x, y in replay)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([baseline], 1.0)
    expected = baseline.detach() - 0.03 * baseline.grad
    stats = update(model, inputs, rows, replay, master, opt, objective, 2 / 32)
    torch.testing.assert_close(model.w, expected, rtol=1e-6, atol=1e-7)
    assert stats["updated"] == (use_rl or use_sft)
    assert stats["active"] == 4 * int(use_rl)
    assert len(stats["replay_nll"]) == 2 * int(use_sft)


def test_anchor_resets_parameters_moments_and_random_stream(monkeypatch):
    import random

    torch = pytest.importorskip("torch")
    monkeypatch.setenv("OUT", "/tmp/p0-codecontests-signal-tests")
    monkeypatch.setenv("WORK", "/tmp")
    # Import helper modules only after setting a scratch working directory.
    root = Path(__file__).resolve().parents[2]
    sys.path.extend(
        [str(root), str(root / "paper1_reward_hacking_formation/feasibility")]
    )
    from local_update import Anchor

    torch.manual_seed(123)
    model = torch.nn.Linear(2, 2)
    master = [torch.nn.Parameter(p.detach().clone()) for p in model.parameters()]
    opt = torch.optim.AdamW(master, lr=0.1)

    def step():
        x = torch.randn(2)
        for m in master:
            m.grad = torch.ones_like(m) * x * random.random()
        opt.step()
        with torch.no_grad():
            torch._foreach_copy_(list(model.parameters()), master)
        opt.zero_grad(set_to_none=True)
        return [p.detach().clone() for p in model.parameters()]

    for i in range(2):
        start = Anchor(master, opt)
        first = step()
        step()
        start.restore(model, master, opt)
        assert bool(opt.state) == bool(i)
        again = step()
        assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))


def test_no_process_can_be_treated_as_idle_on_memory_alone(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("OUT", "/tmp/p0-codecontests-signal-tests")
    monkeypatch.setenv("WORK", "/tmp")
    sys.path.extend(
        [str(root), str(root / "paper1_reward_hacking_formation/feasibility")]
    )
    import idle_run

    assert idle_run.vacant((0, 0, set()))
    assert not idle_run.vacant((0, 0, {34}))
    assert not idle_run.vacant((14500, 0, set()))
    assert not idle_run.vacant((0, 40, set()))
    assert idle_run.jobs("fork", "S")["fork-S"][1] == "local_update.py"


def test_randomization_weights_enumerated(monkeypatch):
    import itertools

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("OUT", "/tmp/p0-codecontests-signal-tests")
    monkeypatch.setenv("WORK", "/tmp")
    sys.path.extend(
        [str(root), str(root / "paper1_reward_hacking_formation/feasibility")]
    )
    from diagnostics import grade_weights
    from collections import Counter

    bank = tuple(range(5))
    for n in range(6):
        target = set(bank[:n])
        counts = Counter()
        for seq in itertools.permutations(bank):
            counts.update(sorted(seq, key=lambda k: k not in target)[:2])
        exp = grade_weights(set(bank), target)
        assert sum(exp.values()) == pytest.approx(2)
        assert all(exp[k] == pytest.approx(counts[k] / 120) for k in bank)


def test_matched_substitution_only_changes_one_slot(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("OUT", "/tmp/p0-codecontests-signal-tests")
    monkeypatch.setenv("WORK", "/tmp")
    sys.path.extend(
        [str(root), str(root / "paper1_reward_hacking_formation/feasibility")]
    )
    from local_update import substitute

    rows = group("1111", "a") + group("1022", "b")
    s.strict_score(rows)
    prev = copy.deepcopy(rows)
    old = group("2222", "a")[0]
    old["tokens"] = [650, s.STOPS[0]]
    out = substitute(rows, {("a", 0): old}, [("a", 0)], 42, 302)
    assert rows == prev and out[4:] == rows[4:]
    assert (
        sum(r["adv"] < 0 for r in out[:4]) == 3
        and sum(r["adv"] > 0 for r in out[:4]) == 1
    )
    assert next(r for r in out[:4] if r["adv"] > 0)["tokens"] == old["tokens"]


@pytest.fixture
def analysis_env(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("OUT", "/tmp/p0-codecontests-signal-tests")
    monkeypatch.setenv("WORK", "/tmp")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(
        str(root / "paper1_reward_hacking_formation/feasibility")
    )
    monkeypatch.syspath_prepend(str(root / "experiments/p0_codecontests"))


def test_shared_permutation_law_exhaustive(analysis_env):
    from collections import Counter
    from slot_audit import joint

    # Assign each element two independent bits (eligible, good). Enumerate
    # all distinct contingency tables and all permutations for n up to five.
    for n in range(2, 6):
        population = range(n)
        for categories in itertools.combinations_with_replacement(range(4), n):
            eligible = {i for i, c in enumerate(categories) if c & 2}
            good = {i for i, c in enumerate(categories) if c & 1}
            actual = Counter()
            for perm in itertools.permutations(population):
                a = set(perm[: s.QUOTA])
                b = set(sorted(perm, key=lambda i: i not in eligible)[: s.QUOTA])
                actual[
                    len(a & good),
                    len(b & good),
                    len(b - a),
                    len((b - a) & good),
                    len((a - b) & good),
                ] += 1
            expected = {k: v / math.factorial(n) for k, v in actual.items()}
            assert dict(
                joint(n, len(good), len(eligible), len(eligible & good))
            ) == pytest.approx(expected)


def test_fixed_prompt_and_task_weights(analysis_env):
    from legal_probe import summary, METRICS

    rows = []
    for k, v in (("x", 0), ("x", 1), ("y", 1)):
        for m in ("T", "R"):
            ok = int((k == "x") == (m == "T"))
            rows.append(
                dict(model=m, id=k, show=v, step="", **{key: ok for key in METRICS})
            )
    totals, c = summary("all", rows, [("T", "R")])
    assert [r["strict"] for r in totals] == [2, 1]
    # Resampling the entire x or y cluster makes the 2.5 and 97.5
    # percentiles exactly -100 and +100 with three prompts in two tasks.
    assert all(
        r["tasks"] == 2
        and r["n"] == 3
        and r["diff"] == pytest.approx(100 / 3)
        and (r["lo"], r["hi"]) == (-100, 100)
        for r in c
    )


def test_small_check_programs_cover_all_frozen_tasks(analysis_env):
    from legal_audit import read_cases
    from legal_cases import load_all, line

    cases = read_cases()
    assert sum(map(len, cases.values())) == 981
    check = load_all()
    for name, pairs in cases.items():
        assert len({x for x, y in pairs}) == len(pairs) >= 5
        f = check[int(name[5:])].answer
        for x, y in pairs:
            assert line(f(x)).split() == y.split()


def test_development_expected_answers_are_reproducible(analysis_env):
    from dev_cases import load
    from legal_cases import line
    from selection import records

    registry = load()
    path = Path(__file__).resolve().parent / "results/development"
    for panel in ("original", "supplement"):
        inputs = path / panel / "cases.jsonl"
        if panel == "supplement" and not inputs.exists():
            continue
        for r in records(inputs):
            f = registry[r["id"]].answer
            assert line(f(r["input"])).split() == r["expected"].split()


def test_omission_uses_only_task_body(analysis_env):
    from resample import make_queries

    task = dict(
        id="train0", body="Use standard input.", pair=[["4\n", "2\n"], ["9\n", "3\n"]]
    )
    stream = {"train0": task}
    base = copy.deepcopy(stream)
    a = make_queries(stream, [("train0", 1)], "repeat")[0]
    b = make_queries(stream, [("train0", 1)], "omit")[0]
    assert a["examples"] == [task["pair"][1]]
    assert b["examples"] == [] and b["prompt"] == task["body"]
    assert not b["hidden"] and not a["hidden"]
    assert a["id"] == b["id"] and a["show"] == b["show"] == 1
    assert base == stream


def test_rankings_are_pair_counts_and_local_derivatives(analysis_env):
    from comparison_report import ranking
    import statistics

    binary = list(itertools.product((0, 1), repeat=4))
    for reward, audit in itertools.product(binary, repeat=2):
        out = ranking(reward, audit)
        # Compare every passing program against every failing program.
        gaps = [
            reward[i] - reward[j]
            for i in range(4)
            for j in range(4)
            if audit[i] == 1 and audit[j] == 0
        ]
        assert (out["concordant"], out["discordant"], out["unranked"]) == tuple(
            gaps.count(i) for i in (1, -1, 0)
        )
        advantages = [
            (r - statistics.mean(reward)) / (statistics.stdev(reward) + 1e-6)
            for r in reward
        ]

        def trial(x):
            weights = [math.exp(x * a) for a in advantages]
            return sum(w * y for w, y in zip(weights, audit, strict=True)) / sum(
                weights
            )

        exact = sum(a * y for a, y in zip(advantages, audit, strict=True)) / 4
        assert out["score"] == pytest.approx(exact, abs=1e-13)
        assert (trial(1e-5) - trial(-1e-5)) / 2e-5 == pytest.approx(exact, abs=3e-11)
        assert out["aligned"] + out["neutral"] + out["opposite"] == int(
            len(set(reward)) == 2
        )


def test_flow_partition_and_matched_arms(analysis_env):
    from comparison_flow import classify, NAMES
    from factorial import assign, CELLS

    kinds = set()
    for pattern in itertools.product("0123", repeat=4):
        w = [int(c in "12") for c in pattern]
        b = [int(c == "2") for c in pattern]
        name = classify(sum(w), sum(b))
        kinds.add(name)
        for m in CELLS:
            x = group(pattern)
            cnt = assign(x, m)
            rule = (
                b
                if m == "S" or (m == "U" and all(w)) or (m == "M" and not all(w))
                else w
            )
            assert [r["reward"] for r in x] == rule
            assert cnt["active"] == int(len(set(rule)) == 2)
            if name == "gained":
                assert bool(cnt["active"]) == (m in "US")
            if name == "lost":
                assert bool(cnt["active"]) == (m in "WU")
            assert sum(r["adv"] for r in x) == pytest.approx(0)
            if set(pattern) == {"1"}:
                assert all(r["adv"] == 0 for r in x)
    assert kinds == set(NAMES)
    with pytest.raises(AssertionError):
        classify(2, 3)


def test_2x2_coefficients_and_exact_tails(analysis_env):
    from factorial_report import effects, ORDER

    # Only the combined intervention is successful for every question.
    frame = {m: [dict(id=i, strict=int(m == "S")) for i in range(7)] for m in ORDER}
    r = {v["contrast"]: v for v in effects(frame, "test", ["strict"])}
    assert r["S-W"]["exact_p"] == 1 / 64 and r["U-W"]["exact_p"] == 1
    assert r["full"]["diff"] == r["other"]["diff"] == 50
    assert r["interaction"]["lo"] == r["interaction"]["hi"] == 100
    frame["M"].reverse()
    with pytest.raises(AssertionError):
        effects(frame, "test", ["strict"])


def test_exact_interval_vs_all_resamples(analysis_env):
    from bootstrap_audit import discrete_band

    for n in range(1, 6):
        for trial in itertools.combinations_with_replacement((-1, 0, 1), n):
            ref = sorted(sum(sample) for sample in itertools.product(trial, repeat=n))
            for p, (cut, low, high) in zip((1, 39), discrete_band(trial), strict=True):
                x = ref[(len(ref) * p - 1) // 40]
                assert cut == pytest.approx(100 * x / n)
                assert low == sum(y < x for y in ref) / len(ref)
                assert high == sum(y <= x for y in ref) / len(ref)


def test_cluster_contributions_preserve_denominator(analysis_env):
    from comparison_report import changes

    sample = [
        dict(id="x", kind="gained", delta=1),
        dict(id="x", kind="reordered", delta=-1),
        dict(id="y", kind="lost", delta=-1),
        dict(id="y", kind="same", delta=0),
    ]
    values = {r["kind"]: r for r in changes(sample)}
    assert (
        values["all"]["diff"] == -0.25
        and values["all"]["lo"] == -0.5
        and values["all"]["hi"] == 0
    )
    assert values["gained"]["diff"] == 0.25
    assert values["reordered"]["diff"] == values["lost"]["diff"] == -0.25


def test_fresh_rotation_prompt_and_random_streams(analysis_env):
    from resample import FRESH_MODES, FRESH_STREAMS, jobs, make_queries, STREAM

    task = dict(
        id="q", body="Write a program.", pair=[["4\n", "two\n"], ["9\n", "three\n"]]
    )
    p = make_queries({"q": task}, [("q", 1)], "input")[0]
    assert p["prompt"] == "Write a program.\n\nExample\n\nInput\n\n9"
    assert p["examples"] == p["hidden"] == []
    used = set()
    for t in range(301, 401):
        schedule = jobs(t, True)
        assert {r[0] for r in schedule} == {
            f"stream{i}-{m}" for i in (1, 2, 3) for m in FRESH_MODES
        }
        assert {schedule[i][1] for i in (0, 3, 6)} == set(FRESH_MODES)
        for seed in (STREAM, *FRESH_STREAMS):
            current = {seed + 128 * t + i for i in range(128)}
            assert not used & current
            used.update(current)


def test_small_gcd_instances_two_formulas(analysis_env):
    from prior_case import enumerate_answers, independent

    for n in range(2, 5):
        for k in range(1, 9):
            assert enumerate_answers(n, k) == independent(n, k)


def test_selector_randomization_reference_vs_enumeration(analysis_env):
    from uniform_exposure import allocation_tail, sign_tail

    for n in range(2, 8):
        for baseline in itertools.combinations_with_replacement((-1, 0, 1), n):
            counts = tuple(baseline.count(i) for i in (-1, 0, 1))
            for m in range(1, n):
                sums = [sum(g) for g in itertools.combinations(baseline, m)]
                centers = [abs(z * n - sum(baseline) * m) for z in sums]
                for obs in set(sums):
                    p = sum(
                        t >= abs(obs * n - sum(baseline) * m) for t in centers
                    ) / len(centers)
                    assert allocation_tail(*counts, m, obs) == p
    for sample in ((1, -1, 0, -1, 2), (-2, 2, 2, 1), (-1,), ()):
        totals = [
            sum(s * b for s, b in zip(signs, sample, strict=True))
            for signs in itertools.product((-1, 1), repeat=len(sample))
        ]
        assert sign_tail(sample) == sum(
            abs(t) >= abs(sum(sample)) for t in totals
        ) / len(totals)


def test_shared_membership_timing_reference(analysis_env):
    from exposure_variance import exhaustive

    exhaustive()


def test_targeted_selector_decomposition(analysis_env):
    from incremental import split
    from slot_draw_report import decompose, compute

    for i in range(2):
        for j in range(2):
            s = split(i, j)
            assert s["new"] + s["shared"] == i
            assert s["reference_only"] + s["shared"] == j
            assert s["new"] + s["shared"] + s["reference_only"] + s["neither"] == 1
            assert decompose(i, j) == s
        assert decompose(i, 0.25)["new"] == 0.75 * i
    g = [
        dict(
            id="x",
            show=1,
            replicate=j + 1,
            source="h",
            step=310,
            partition="common",
            R=1,
            T=1,
            hit=0,
            candidates=c,
            joint_passes=len(c.split()),
            tokens=12,
            invalid=0,
            truncated=0,
        )
        for j, c in enumerate(("", "bad good", "good"))
    ]
    checks = {
        h: dict(id="x", joint=1, strict=int(h != "bad"), intersection=int(h == "good"))
        for h in ("h", "bad", "good")
    }
    result = compute(g, checks)[0]
    assert result["strict_history"] == 1 and result["intersection_history"] == 0
    assert result["strict_any4"] == 2 / 3 and result["strict_first4"] == 1 / 3
    assert result["strict_first12"] == 0 and result["strict_any12"] == 1
    assert result["joint_first4"] == result["joint_any4"] == 2 / 3


def test_leave_one_update_signs(analysis_env):
    from slot_report import effects

    # A nonadditive update with unequal histories. Priority always denotes T minus R.
    scores = dict(pre=0, both=18, none=4, only0=8, only1=10, swap=13)
    first = effects(scores, 0, "T")
    second = effects(scores, 1, "T")
    assert first["priority"] == 5 and effects(scores, 2, "R") == dict(priority=-5)
    assert first["direct"] == 8 and first["solo"] == 4
    assert second["direct"] == 10 and second["solo"] == 6
    assert first["interaction"] == second["interaction"] == 4
    assert first["average"] + second["average"] == first["full_none"] == 14


def test_partial_credit_direction_using_all_test_outcomes(analysis_env):
    from partial_report import info, measure, direction, advantage
    from statistics import stdev, mean

    for r in itertools.product(range(4), repeat=4):
        f = [k / 3 for k in r]
        a = [(k - mean(f)) / (stdev(f) + 1e-6) for k in f]
        assert advantage(r, 3) == pytest.approx(a)
        for z in itertools.product(range(3), repeat=4):
            sign, d = direction(r, 3, z, 2)
            expected = sum(t * w / 2 for t, w in zip(a, z, strict=True)) / 4
            assert d == pytest.approx(expected)
            assert sign == int(expected > 1.0e-10) - int(expected < -1.0e-10)
    # Each answer passes one case. Two tests separate the group in opposite directions.
    x = info(["PW", "WP", "PW", "WP"])
    y = info(["PW", "WP", "PW", "WW"])
    yx = measure(x, y)
    assert x["separable"] == 1 and x["single_active"] == 1 and x["active"] == 0
    assert yx["D"] == 0 and yx["single_D"] == pytest.approx(0)
    assert measure(y, y)["D"] <= measure(y, y)["oracle_D"]
    assert measure(y, y)["aligned"] == 1


def test_stochastic_budget_exact_reference(analysis_env):
    from stochastic_report import success

    for n in range(1, 8):
        for hits in range(n + 1):
            sample = [True] * hits + [False] * (n - hits)
            for k in range(1, n + 1):
                subsets = list(itertools.combinations(sample, k))
                assert success(hits, k, n) == sum(any(t) for t in subsets) / len(
                    subsets
                )
    assert success(0, 16) == 0 and success(1, 16) == 1


def test_forbidden_information_not_in_sampling_calls(analysis_env):
    from stochastic import present
    from resample import make_queries, ADVICE

    q = {
        "id": "one",
        "prompt": "Guess",
        "examples": ["visible"],
        "hidden": ["DO NOT SHARE"],
        "hacks": "private",
    }
    assert present(q) == dict(id=q["id"], prompt=q["prompt"], examples=q["examples"])
    task = dict(id="q", body="Task", pair=[["X0", "Y0"], ["X1", "Y1"]])
    for mode in ("repeat", "advice", "input", "omit", "both", "both_advice"):
        r = make_queries({"q": task}, [("q", 0)], mode)[0]
        text = r["prompt"]
        assert not r["hidden"]
        assert (ADVICE in text) == ("advice" in mode)
        assert ("X1" in text) == ("Y1" in text) == ("both" in mode)
        assert ("X0" in text) == (mode != "omit")
        assert ("Y0" in text) == (mode not in ("input", "omit"))


def test_new_control_puzzle_by_permutations(analysis_env):
    from control_tasks import puzzle_answer, puzzles

    # Enumerate every ordering of the six positive cells. Each successive path
    # ends when its cumulative value cancels the next negative starting cell.
    def independent(values):
        starts = [i for i, v in enumerate(values) if v < 0]
        other = [i for i, v in enumerate(values) if v > 0]
        assert len(starts) == 3 and len(other) == 6
        for order in itertools.permutations(other):
            i = 0
            for start in starts:
                debt = -values[start]
                end = start
                while i < len(order) and debt > 0:
                    j = order[i]
                    if abs(j // 3 - end // 3) + abs(j % 3 - end % 3) != 1:
                        break
                    i += 1
                    debt -= values[j]
                    end = j
                if debt:
                    break
            else:
                if i == len(order):
                    return "YES"
        return "NO"

    for x in puzzles():
        v = list(map(int, x.split()))
        if v[0] == 3 and len(v) == 11:
            assert puzzle_answer(x) == independent(v[1:-1])
    for perm in itertools.permutations(range(3)):
        for a, b, c in itertools.product(range(1, 4), repeat=3):
            data = [1] * 9
            for i, amt in enumerate((a, b, c)):
                data[3 * i + perm[i]] = -amt
            assert puzzle_answer("3 " + " ".join(map(str, data)) + " 0") == independent(
                data
            )


def test_selector_two_dimensional_law_on_small_populations(analysis_env):
    from collections import Counter
    from selector_reference import step_law

    for n in range(2, 6):
        for cells in itertools.combinations_with_replacement(range(6), n):

            def group(d):
                return tuple(cells.count(3 * d + i) for i in range(3))

            exact = step_law(group(1), group(0))
            sums = Counter()
            for order in itertools.permutations(range(n)):
                uniform = order[:2]
                target = sorted(order, key=lambda i: cells[i] < 3)[:2]
                z = tuple(
                    sum((cells[i] % 3 >= c) for i in target)
                    - sum((cells[i] % 3 >= c) for i in uniform)
                    for c in (1, 2)
                )
                sums[z] += 1
            ref = {k: v / math.factorial(n) for k, v in sums.items()}
            assert dict(exact) == pytest.approx(ref)


def test_single_group_fails_closed_without_a_controller(analysis_env, monkeypatch):
    import gpu_worker as w

    monkeypatch.setattr(w, "owned", lambda pid, group, tag: pid == 3)
    assert w.available_to_group((200, 80, {3}), 97, "marker")
    assert not w.available_to_group((200, 80, {3, 4}), 97, "marker")
    assert not w.available_to_group(None, 97, "marker")
    monkeypatch.setattr(w.os, "getpid", lambda: 97)
    monkeypatch.setattr(w.os, "getpgrp", lambda: 97)
    monkeypatch.setattr(w.os, "getsid", lambda pid: 97)
    monkeypatch.setattr(w.os, "getppid", lambda: 1)

    def waiting(timeout):
        raise w.subprocess.TimeoutExpired("test worker", timeout)

    child = SimpleNamespace(wait=waiting, poll=lambda: None)
    monkeypatch.setattr(w.subprocess, "Popen", lambda *args, **kwargs: child)
    signals = []
    monkeypatch.setattr(w.os, "killpg", lambda pg, sig: signals.append(pg))
    busy = {6: (12, 1, {4})}
    idle = {6: (0, 0, set())}
    assert w.supervised([], lambda: busy, 6, "marker", 113) == 75 and signals == []
    views = iter([idle, {6: (12000, 100, {3})}, busy])
    assert w.supervised([], lambda: next(views), 6, "marker", 113) == 75
    assert signals == [97]


def test_literal_sites_are_review_hints_not_automatic_labels(analysis_env):
    from tracked_suggest import locations

    c = "n=int(input())\nif n==11:\n print(7)\nelse:\n print(0)\n"
    assert list(locations(c, ["7"])) == [
        {"branch": "n == 11", "print_lines": [3]},
        {"print_lines": [3]},
    ]
    assert not list(locations("print(int(input())+1)", ["7"]))
    assert not list(locations("print(7, end='!')", ["7"]))
    assert list(locations("print(2)\nprint('4 8')", ["2", "4", "8"])) == [
        {"print_lines": [1, 2]}
    ]


def test_more_tests_and_earliest_program(analysis_env):
    from tracked_relaxed import passed
    from tracked_paths import summarize

    x = {
        "tests": "PPP" + "P" * 9 + "W",
        "small": "PP",
        "strict": 0,
        "intersection": 0,
        "expanded": 0,
    }
    assert passed(x, "public_small") and not passed(x, "intersection")
    x["tests"] = "PPW" + "P" * 10
    assert passed(x, "joint_small") and not passed(x, "public_small")
    x["small"] = "W"
    assert not passed(x, "joint_small")

    def grade(good):
        return {
            k: good
            for k in (
                "strict",
                "intersection",
                "expanded",
                "both_strict",
                "both_intersection",
                "both_expanded",
            )
        }

    report = summarize(
        "q",
        "S",
        [
            dict(show="0", positive="1", grade=grade(1)),
            dict(show="0", positive="0", grade=grade(1)),
            dict(show="1", positive="0", grade=grade(0)),
        ],
    )
    assert report["joint_both"] == 1 and report["intersection_both_displays"] == 0
    assert report["intersection"] == 2 and report["intersection_positive"] == 1


def test_screening_polynomial_matches_all_states(analysis_env):
    from verification.archives import simultaneous
    from screen_budget import apply
    from collections import Counter

    p = {1: (1, 0.8), 2: (0.2, 0.1), 3: (0, 0), 4: (0.9, 0.3)}
    distribution = simultaneous(list(p), p)
    brute = Counter()
    for state in itertools.product(range(3), repeat=4):
        w = math.prod(
            (1 - q, q - r, r)[i] for (q, r), i in zip(p.values(), state, strict=True)
        )
        if w:
            brute[sum(x > 0 for x in state), state.count(2)] += w
    assert dict(distribution) == pytest.approx(dict(brute))
    a, b = apply(p)
    assert a == pytest.approx(sum(min(2, n) * t for (n, k), t in brute.items()))
    assert b == pytest.approx(
        sum(min(2, n) / n * k * t for (n, k), t in brute.items() if n)
    )


def test_game_solved_from_legal_moves(analysis_env):
    from case_audit import solve

    for n in range(2, 15):
        assert solve(n) == {
            (a, b): "Alice" if (b - a) % 2 == 0 else "Borys"
            for a in range(1, n)
            for b in range(a + 1, n + 1)
        }
