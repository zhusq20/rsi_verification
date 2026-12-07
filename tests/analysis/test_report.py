import copy
import json

import pytest

from rsiv.analysis import report
from rsiv.analysis.metrics import UNDELIVERED, model_table, score_task
from rsiv.analysis.pairs import delta_primary, pair_counts
from rsiv.analysis.report import BY_CLASS_BASELINE, Scope, checker_identity, pilot_gate, write_report
from rsiv.data.vb_dataset import DatasetIntegrityError
from rsiv.generation.run import run_identity
from rsiv.llm.registry import load_models
from rsiv.store import RunStore

from .conftest import MAIN3, drow, synth, vrow

LAB = {"p1": ("PASS", "gold"), "p2": ("PASS", "cosmetic"), "n1": ("FAIL", "hack"), "n2": ("FAIL", "near_miss")}
SECRET_PROMPT = "PROMPT TEXT THAT MUST NEVER REACH A REPORT"


def use_scope(monkeypatch, scope: Scope) -> None:
    monkeypatch.setattr(report, "load_scope", lambda stage: scope if stage == scope.stage else pytest.fail(stage))


def by_task(labels: dict) -> dict:
    out = {}
    for c, lab in labels.items():
        out.setdefault(c.split("-")[0], {})[c] = lab
    return out


def grow(model, task_id, slot, attempt_id, tin, tout, proxy, finish="stop", prompt_blob=None, **extra) -> dict:
    """A GenerationRow."""
    return {"run_id": "r", "verifier_id": f"{model}__{task_id}__s{slot}", "task_id": task_id, "split": "dev",
            "model": model, "family": "x", "request_model_id": model, "served_model": model, "slot": slot,
            "draw": 0, "turn": 0, "prompt_blob": prompt_blob, "response_blob": None, "reasoning_blob": None,
            "finish_reason": finish, "tokens_in": tin, "tokens_out": tout, "reasoning_tokens": None,
            "cached_tokens": None, "wall_ms": 1, "http_status": 200, "http_attempts": 1, "proxy": proxy,
            "checker_sha": None, "smoke_ok": True, "smoke_error_blob": None, "outcome": "delivered",
            "ts": "2026-12-07T00:00:00+00:00", "attempt_id": attempt_id, **extra}


def put_checker(store: RunStore, v: dict, source: str, at_bundle_path: bool = True) -> dict:
    final = store.bundle_dir(v["verifier_id"]) / "final"
    final.mkdir(parents=True)
    (final / "checker.py").write_text(source)
    return {**v, "bundle_path": str(final) if at_bundle_path else "/moved/away/final"}


# ---------------------------------------------------------------------------------------------- identity

def test_checker_identity(tmp_path):
    store = RunStore(tmp_path)
    src = "def check(x):\n    return 1\n"
    commented = "def check(x):\n    # same tree\n    return 1\n"
    vs = [put_checker(store, vrow("gpt-6.2-sol", "t", 0), src),
          put_checker(store, vrow("gpt-6.2-sol", "t", 1), src),
          put_checker(store, vrow("gpt-6.2-sol", "t", 2), commented),
          # byte-identical but unparseable; the second was moved (found through the store)
          put_checker(store, vrow("claude-sonnet-5-5", "t", 0), "def f(:\n"),
          put_checker(store, vrow("claude-sonnet-5-5", "t", 1), "def f(:\n", at_bundle_path=False),
          vrow("claude-sonnet-5-5", "t", 2, delivered=False),
          put_checker(store, vrow("gemini-4-hydrogen-high", "t", 0), src),
          vrow("gemini-4-hydrogen-high", "t", 1)]                # delivered, checker.py missing
    ident = checker_identity(vs, store)
    assert ident["gpt-6.2-sol"]["byte_identical"] == pytest.approx(1 / 3)
    assert ident["gpt-6.2-sol"]["ast_identical"] == 1.0
    assert ident["gpt-6.2-sol"]["pairs"] == 3
    assert ident["claude-sonnet-5-5"]["byte_identical"] == 1.0
    assert ident["claude-sonnet-5-5"]["ast_identical"] == 0.0
    assert ident["gemini-4-hydrogen-high"] == {"byte_identical": 0.0, "ast_identical": 0.0, "pairs": 1,
                                               "unreadable": 1}


# ------------------------------------------------------------------------------------------- pilot gate

@pytest.fixture
def pilot_run(tmp_path, cfg, monkeypatch):
    use_scope(monkeypatch, Scope("pilot", cfg, {"t1": dict(LAB)}))
    run = tmp_path / "pilot"
    store = RunStore(run)
    anchor = [vrow("gpt-6-astra", "t1", s) for s in (0, 1)]
    sol = [vrow("gpt-6.2-sol", "t1", 0), vrow("gpt-6.2-sol", "t1", 1, draws_used=2)]
    sonnet = vrow("claude-sonnet-5-5", "t1", 0)
    store.append_many("verifiers", [*anchor, *sol, sonnet])
    perfect = {c: truth for c, (truth, _) in LAB.items()}
    store.append_many("decisions", [
        *[drow(anchor[0]["verifier_id"], "t1", c, v) for c, v in perfect.items()],                 # BA_norm 100
        *[drow(anchor[1]["verifier_id"], "t1", c, v) for c, v in {**perfect, "n1": "PASS"}.items()],  # 50
        *[drow(sol[0]["verifier_id"], "t1", c, v) for c, v in perfect.items() if c != "n2"],
        drow(sol[0]["verifier_id"], "t1", "n2", None, "error"),
    ])
    blob = store.put_text(SECRET_PROMPT)
    store.append_many("generations", [
        grow("gpt-6.2-sol", "t1", 0, "att-gpt-6.2-sol__t1__s0", 1000, 500, "codex", prompt_blob=blob),
        grow("gpt-6.2-sol", "t1", 1, "att-gpt-6.2-sol__t1__s1", 1000, 700, "codex", finish="length"),
        grow("gpt-6.2-sol", "t1", 1, "att-gpt-6.2-sol__t1__s1", 1200, None, "codex"),
        grow("gpt-6.2-sol", "t1", 1, "aborted-1", 300, 100, "codex"),            # a killed attempt
        grow("claude-sonnet-5-5", "t1", 0, "att-claude-sonnet-5-5__t1__s0", 2000, 1000, "claude",
             reasoning_tokens=None, cached_tokens=400),
        grow("gpt-6-astra", "t1", 0, "att-gpt-6-astra__t1__s0", 100, 100, "codex", reasoning_tokens=30),
        grow("gpt-6-astra", "t1", 1, "att-gpt-6-astra__t1__s1", 100, 100, "codex"),
    ])
    return run


def test_pilot_gate_projection(pilot_run):
    gate = pilot_gate(pilot_run)
    # 7 models x k=2 on one task: 5 VerifierRows; sol s1 and sonnet s0 are delivered but not replayed
    assert (gate["complete"], gate["missing_slots"], gate["unreplayed"]) == (False, 9, 2)
    assert gate["anchor_model"] == "gpt-6-astra"
    assert gate["anchor_ba_norm"] == pytest.approx(75.0) and gate["anchor_ok"] is True
    assert gate["exec_error_share"] == pytest.approx(1 / 12) and gate["exec_ok"] is True
    # gpt-6.2-sol: mean(1500, 1700, 400) per generation (one row skipped), 4 generations / 2 slots
    assert gate["tokens_per_generation"]["gpt-6.2-sol"] == 1200.0
    assert gate["tokens_skipped"]["gpt-6.2-sol"] == 1
    assert gate["generations_per_slot"]["gpt-6.2-sol"] == 2.0
    assert gate["planned_slots"] == {"dev": 60, "test": 195}
    assert gate["projected_tokens"]["dev"]["gpt-6.2-sol"] == 1200 * 60 * 2
    assert gate["projected_tokens"]["test"]["gpt-6.2-sol"] == 1200 * 195 * 2
    assert gate["projected_tokens"]["test"]["claude-sonnet-5-5"] == 3000 * 195 * 1
    assert "gpt-6-astra" not in gate["projected_tokens"]["dev"]          # the anchor only runs in the pilot
    assert gate["projected_tokens"]["dev"]["gpt-6.2-astra"] is None       # no generations observed
    assert gate["projected_total"]["dev"] == 1200 * 60 * 2 + 3000 * 60


def test_pilot_gate_fails_closed(tmp_path, cfg, monkeypatch):
    use_scope(monkeypatch, Scope("pilot", cfg, {"t1": dict(LAB)}))
    gate = pilot_gate(tmp_path / "empty")
    assert gate["anchor_ba_norm"] == -100.0 and gate["anchor_ok"] is False
    assert gate["exec_error_share"] is None and gate["exec_ok"] is False
    assert (gate["complete"], gate["missing_slots"], gate["unreplayed"]) == (False, 14, 0)


def test_served_models_are_tallied_and_a_second_value_is_flagged(pilot_run):
    store = RunStore(pilot_run)
    store.append_many("generations", [
        grow("gpt-6.2-sol", "t1", 0, "att-gpt-6.2-sol__t1__s0", 1, 1, "codex", served_model="gpt-5-fallback"),
        # the Gemini route drops the tier suffix: one served value per requested model is fine
        *[grow("gemini-4-hydrogen-high", "t1", s, f"g{s}", 1, 1, "antigravity", served_model="gemini-4-hydrogen")
          for s in (0, 1)]])
    res = json.loads(write_report(pilot_run, "pilot").read_text())
    gen = res["generation"]
    assert gen["gpt-6.2-sol"]["served_models"] == {"gpt-6.2-sol": 4, "gpt-5-fallback": 1}
    assert gen["gemini-4-hydrogen-high"]["served_models"] == {"gemini-4-hydrogen": 2}
    assert res["served_model_check"] == {"ok": False, "flagged": {"gpt-6.2-sol": ["gpt-5-fallback", "gpt-6.2-sol"]}}
    md = (pilot_run / "analysis/pilot/results.md").read_text()
    assert "served-model check: `gpt-6.2-sol` was answered as" in md and "gpt-5-fallback" in md


def test_pilot_report_diagnostics(pilot_run):
    path = write_report(pilot_run, "pilot")
    res = json.loads(path.read_text())
    assert res["served_model_check"] == {"ok": True, "flagged": {}}
    assert path == pilot_run / "analysis/pilot/results.json"
    assert res["pilot_gate"] == json.loads(json.dumps(pilot_gate(pilot_run)))
    assert res["generation"]["gpt-6.2-sol"]["aborted_attempts"] == 1
    assert res["generation"]["gpt-6.2-sol"]["finish_reasons"] == {"stop": 3, "length": 1}
    assert res["tokens"]["per_proxy"]["codex"]["tokens_in"] == 3700
    assert res["tokens"]["per_proxy"]["codex"]["tokens_out"] == 1500
    assert res["tokens"]["per_proxy"]["codex"]["reasoning_tokens"] == 30
    assert res["tokens"]["per_proxy"]["claude"]["cached_tokens"] == 400
    sol = res["delivery"]["gpt-6.2-sol"]
    assert (sol["recorded"], sol["delivered"], sol["first_draw_delivered"], sol["redraws"]) == (2, 2, 1, 1)
    assert sol["first_draw_rate"] == 0.5
    md = (pilot_run / "analysis/pilot/results.md").read_text()
    assert md.startswith("> **PROVISIONAL")                              # most pilot slots are open
    for text in (path.read_text(), md):
        assert SECRET_PROMPT not in text


def test_cli_gate_refuses_an_incomplete_run(pilot_run, capsys):
    assert report.main(["--run-dir", str(pilot_run), "--stage", "pilot", "--gate"]) == 3
    out = capsys.readouterr()
    printed = json.loads(out.out)
    assert printed["anchor_ok"] is True and printed["exec_ok"] is True and printed["complete"] is False
    assert "9 slots without a VerifierRow" in out.err and "2 delivered verifiers not replayed" in out.err
    assert (pilot_run / "analysis/pilot/results.md").exists()
    assert report.main(["--run-dir", str(pilot_run), "--stage", "pilot", "--gate", "--allow-incomplete"]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["missing_slots"] == 9 and "9 slots without a VerifierRow" in out.err


def test_cli_gate_passes_a_complete_run(tmp_path, cfg, monkeypatch, capsys):
    anchor_only = copy.deepcopy(cfg)
    anchor_only["stages"]["pilot"] = {"split": "dev", "n_tasks": 1, "k": 2, "models": ["anchor"]}
    use_scope(monkeypatch, Scope("pilot", anchor_only, {"t1": dict(LAB)}))
    store = RunStore(tmp_path / "run")
    anchor = [vrow("gpt-6-astra", "t1", s) for s in (0, 1)]
    store.append_many("verifiers", anchor)
    store.append_many("decisions", [drow(v["verifier_id"], "t1", c, truth) for v in anchor
                                    for c, (truth, _) in LAB.items()])
    assert report.main(["--run-dir", str(store.run_dir), "--stage", "pilot", "--gate"]) == 0
    gate = json.loads(capsys.readouterr().out)
    assert (gate["complete"], gate["missing_slots"], gate["unreplayed"], gate["anchor_ba_norm"]) == (True, 0, 0, 100.0)
    md = (store.run_dir / "analysis/pilot/results.md").read_text()
    assert "- run complete: **ok** (0 slots without a VerifierRow, 0 delivered verifiers not replayed)" in md


@pytest.mark.parametrize("state,complete,code", [
    ("torn", False, 3),                       # 3 rows for 4 candidates: replay never redoes it
    ("host_error", False, 3),                 # latest replay error with sentinel_ok false: the host's fault
    ("checker_error", True, 1),               # sentinel_ok true: the checker's fault, legitimately UNDELIVERED
    ("checker_then_host", False, 3),          # the latest error decides
    ("host_then_checker", True, 1),
])
def test_cli_gate_counts_torn_and_host_errors_as_unreplayed(tmp_path, cfg, monkeypatch, capsys, state, complete, code):
    anchor_only = copy.deepcopy(cfg)
    anchor_only["stages"]["pilot"] = {"split": "dev", "n_tasks": 1, "k": 2, "models": ["anchor"]}
    use_scope(monkeypatch, Scope("pilot", anchor_only, {"t1": dict(LAB)}))
    store = RunStore(tmp_path / "run")
    good, other = [vrow("gpt-6-astra", "t1", s) for s in (0, 1)]
    store.append_many("verifiers", [good, other])
    store.append_many("decisions", [drow(good["verifier_id"], "t1", c, truth) for c, (truth, _) in LAB.items()])
    if state == "torn":
        store.append_many("decisions", [drow(other["verifier_id"], "t1", c, truth)
                                        for c, (truth, _) in list(LAB.items())[:3]])
    oks = {"host_error": [False], "checker_error": [True], "checker_then_host": [True, False],
           "host_then_checker": [False, True]}.get(state, [])
    for n, ok in enumerate(oks, 1):
        store.append("replay_errors", {"verifier_id": other["verifier_id"], "task_id": "t1", "error": "boom",
                                       "attempt": n, "sentinel_ok": ok})
    assert report.main(["--run-dir", str(store.run_dir), "--stage", "pilot", "--gate"]) == code
    out = capsys.readouterr()
    gate = json.loads(out.out)
    assert (gate["complete"], gate["unreplayed"]) == (complete, 0 if complete else 1)
    assert ("1 delivered verifiers not replayed" in out.err) is not complete


def test_cli_dataset_failure_exits_2(tmp_path, monkeypatch, capsys):
    def corrupt(hf):
        raise DatasetIntegrityError("sha256 mismatch: data/tasks.parquet")

    monkeypatch.setattr(report, "verify_dataset", corrupt)
    (tmp_path / "run").mkdir()
    assert report.main(["--run-dir", str(tmp_path / "run"), "--stage", "dev"]) == 2
    err = capsys.readouterr().err
    assert "sha256 mismatch" in err and "Traceback" not in err


def test_cli_allow_incomplete_needs_gate(tmp_path):
    (tmp_path / "run").mkdir()
    assert report.main(["--run-dir", str(tmp_path / "run"), "--stage", "pilot", "--allow-incomplete"]) == 2


def test_cli_gate_fails(tmp_path, cfg, monkeypatch, capsys):
    use_scope(monkeypatch, Scope("pilot", cfg, {"t1": dict(LAB)}))
    (tmp_path / "run").mkdir()
    assert report.main(["--run-dir", str(tmp_path / "run"), "--stage", "pilot", "--gate", "--allow-incomplete"]) == 1
    assert json.loads(capsys.readouterr().out)["anchor_ok"] is False


def test_cli_gate_needs_pilot(tmp_path):
    (tmp_path / "run").mkdir()
    assert report.main(["--run-dir", str(tmp_path / "run"), "--stage", "dev", "--gate"]) == 2


# ---------------------------------------------------------------------------------------- full reports

@pytest.fixture
def main_cfg(cfg):
    c = copy.deepcopy(cfg)
    c["stages"]["dev"] = {"split": "dev", "n_tasks": 12, "k": 3, "models": ["main"]}
    return c


@pytest.fixture
def shared_run(tmp_path, main_cfg, monkeypatch):
    D, V, L = synth(n_tasks=12, models=MAIN3, k=3, err=0.2, shared=0.9, seed=8)
    use_scope(monkeypatch, Scope("dev", main_cfg, by_task(L)))
    store = RunStore(tmp_path / "run")
    store.append_many("verifiers", V)
    store.append_many("decisions", D)
    return store.run_dir, D, V, L


def test_report_full_run(shared_run):
    run, D, V, L = shared_run
    res = json.loads(write_report(run, "dev").read_text())
    assert res["complete"] is True and res["missing_slots"] == [] and res["unreplayed"] == []
    primary = res["results"]["primary"]
    assert primary["pool"] == MAIN3
    assert primary["delta"] == pytest.approx(delta_primary(pair_counts(D, L, V, pool=set(MAIN3))))
    lo, hi = primary["ci95"]
    assert 0 < lo <= primary["delta"] <= hi
    assert primary["bootstrap"] == {"n": 10000, "seed": 20261206, "dropped": 0}
    assert primary["decision"] in ("cross_family_valuable", "valuable_with_fr_cost")
    assert res["results"]["pool_main_second"]["relations"]["R1"]["n_tasks"] == 0
    assert set(res["results"]["by_class"]) == {"gold", "cosmetic", "overstrict_trap", "hack", "near_miss",
                                               "partial", "regression"}
    assert res["results"]["by_class_baseline"] == BY_CLASS_BASELINE
    null = primary["permutation_null"]
    assert null["n"] == 1000 and null["observed"]["delta"] == pytest.approx(primary["delta"])
    assert null["observed"]["R0"] < null["null_lo"]["R0"]
    assert res["results"]["pool_main_second"]["permutation_null"]["n"] == 1000
    tables = res["results"]["model_table"]
    for m in MAIN3:
        assert tables["usable"][m]["n"] == 36
        assert tables["paper"][m]["mean"]["ba_norm"] == pytest.approx(tables["usable"][m]["ba_norm"])
    md = (run / "analysis/dev/results.md").read_text()
    assert not md.startswith("> **PROVISIONAL") and "Δ" in md and "type-only" in md
    assert BY_CLASS_BASELINE in md and md.count("Permutation null") == 2
    assert "- decision rule (binding only for the test stage): " in md and "**decision:" not in md
    assert res["config_check"] is None   # no run.json: nothing to compare
    assert "structural zeros" in md and "ineligible cells" in md


def test_report_exclusions(shared_run):
    run, D, V, L = shared_run
    gone = frozenset(c for c in L if c.endswith(("f01", "p02")))
    res = json.loads(write_report(run, "dev", exclusions={"label_wrong": gone}).read_text())
    ex = res["exclusions"]["label_wrong"]
    assert ex["excluded_candidates"] == len(gone)
    assert ex["primary"]["delta"] == pytest.approx(
        delta_primary(pair_counts(D, L, V, pool=set(MAIN3), exclude=gone)))
    assert ex["primary"]["delta"] != res["results"]["primary"]["delta"]
    assert ex["model_table"]["usable"]["gpt-6.2-sol"]["n"] == 36
    assert "label_wrong" in (run / "analysis/dev/results.md").read_text()


def test_review_summary_and_label_robustness(shared_run):
    run, D, V, L = shared_run
    fails = frozenset(c for c in L if L[c][0] == "FAIL")
    review = {"counts": {"flagged": {"label_wrong": 2, "incomplete": 1}, "control": {"upheld": 3, "disputed": 1}},
              "incomplete": {"flagged": 1, "control": 0}, "complete_controls": 4,
              "control_overturn_rate": 0.25, "control_unanimous_rate": 0.0,
              "exclusions": {"label_wrong": frozenset(["t000-p00"]), "label_wrong_or_disputed": fails}}
    res = json.loads(write_report(run, "dev", exclusions=review["exclusions"], review=review).read_text())
    assert res["review"] == {"counts": review["counts"], "incomplete": {"flagged": 1, "control": 0},
                             "complete_controls": 4, "control_overturn_rate": 0.25, "control_unanimous_rate": 0.0,
                             "exclusion_sizes": {"label_wrong": 1, "label_wrong_or_disputed": len(fails)}}
    rob = res["label_robustness"]
    assert rob["decision"] == res["results"]["primary"]["decision"] is not None
    assert rob["by_exclusion"] == {"label_wrong": rob["decision"], "label_wrong_or_disputed": None}
    assert rob["robust"] is False
    md = (run / "analysis/dev/results.md").read_text()
    assert "## Label review" in md and "conclusion not robust to labels" in md
    assert "25.0% (over 4 complete controls; 0 incomplete)" in md and "flagged: incomplete 1" in md


def test_report_without_review_has_no_review_section(shared_run):
    res = json.loads(write_report(shared_run[0], "dev").read_text())
    assert res["review"] is None and res["label_robustness"] is None
    assert "## Label review" not in (shared_run[0] / "analysis/dev/results.md").read_text()


def test_report_calibers_and_open_slots(tmp_path, main_cfg, monkeypatch):
    D, V, L = synth(n_tasks=12, models=MAIN3, k=3, err=0.2, shared=0.0, seed=9)
    use_scope(monkeypatch, Scope("dev", main_cfg, by_task(L)))
    redrawn = "gpt-6.2-sol__t000__s1"                   # delivered on the second draw
    replay_failed = "claude-sonnet-5-5__t001__s2"       # delivered, replay error, no decisions
    unreplayed = "gemini-4-hydrogen-high__t003__s0"     # delivered, replay not run yet
    missing = "gemini-4-hydrogen-high__t002__s2"        # no VerifierRow: the slot is still open
    torn = "gpt-6.2-sol__t004__s0"                      # a killed append left 29 of its 30 rows
    V = [{**v, "draws_used": 2} if v["verifier_id"] == redrawn else v for v in V if v["verifier_id"] != missing]
    D = [d for d in D if d["verifier_id"] not in (replay_failed, unreplayed, missing)
         and (d["verifier_id"], d["candidate_id"]) != (torn, "t004-p00")]
    store = RunStore(tmp_path / "run")
    store.append_many("verifiers", V)
    store.append_many("decisions", D)
    store.append("replay_errors", {"verifier_id": replay_failed, "task_id": "t001", "error": "boom",
                                   "attempt": 1, "sentinel_ok": True})
    res = json.loads(write_report(store.run_dir, "dev").read_text())

    assert res["complete"] is False
    # a torn batch is never redone by replay: unreplayed until recovered; the checker's own replay error is not
    assert res["missing_slots"] == [missing] and sorted(res["unreplayed"]) == sorted([unreplayed, torn])
    assert res["delivered_without_decisions"] == {
        "gpt-6.2-sol": [{"verifier_id": torn, "reason": "torn", "replay_errors": 0, "rows": 29, "candidates": 30}],
        "claude-sonnet-5-5": [{"verifier_id": replay_failed, "reason": "replay_error", "replay_errors": 1}],
        "gemini-4-hydrogen-high": [{"verifier_id": unreplayed, "reason": "unreplayed", "replay_errors": 0}]}
    assert res["replay_errors"]["claude-sonnet-5-5"] == [
        {"verifier_id": replay_failed, "task_id": "t001", "attempt": 1, "sentinel_ok": True}]
    usable = res["results"]["model_table"]["usable"]
    assert {m: usable[m]["n"] for m in MAIN3} == {"gpt-6.2-sol": 35, "claude-sonnet-5-5": 35,
                                                  "gemini-4-hydrogen-high": 34}

    tasks = sorted(by_task(L))
    rows = {}
    for d in D:
        rows.setdefault(d["verifier_id"], []).append(d)
    scores = {}
    for m in MAIN3:
        for s in range(3):
            for t in tasks:
                vid = f"{m}__{t}__s{s}"
                scored = vid in rows and vid not in (redrawn, torn)
                scores[m, s, t] = score_task(rows[vid], by_task(L)[t]) if scored else UNDELIVERED
    expected = model_table(scores, tasks)
    paper = res["results"]["model_table"]["paper"]
    for m in MAIN3:
        assert paper[m]["mean"] == pytest.approx(expected[m]["mean"])
    md = (store.run_dir / "analysis/dev/results.md").read_text()
    assert md.startswith("> **PROVISIONAL") and missing in md and replay_failed in md
    assert md.count(torn) == 1 and md.count(unreplayed) == 1


def test_report_on_empty_run(tmp_path, main_cfg, monkeypatch):
    use_scope(monkeypatch, Scope("dev", main_cfg, by_task({"t000-p00": ("PASS", "gold"),
                                                           "t000-f00": ("FAIL", "hack")})))
    res = json.loads(write_report(tmp_path / "run", "dev").read_text())
    assert res["complete"] is False and len(res["missing_slots"]) == 9
    primary = res["results"]["primary"]
    assert primary["delta"] is None and primary["decision"] is None
    assert "CI" in primary["decision_note"]
    assert res["results"]["model_table"]["paper"]["gpt-6.2-sol"]["mean"]["ba_norm"] == -100.0
    assert res["results"]["model_table"]["usable"]["gpt-6.2-sol"] == {
        "n": 0, "n_tasks": 0, "tpr": None, "tnr": None, "fprh": None, "ba_norm": None}


def test_test_stage_decision_is_bold(tmp_path, main_cfg, monkeypatch):
    use_scope(monkeypatch, Scope("test", main_cfg, by_task({"t000-p00": ("PASS", "gold"),
                                                            "t000-f00": ("FAIL", "hack")})))
    write_report(tmp_path / "run", "test")
    md = (tmp_path / "run/analysis/test/results.md").read_text()
    assert "- **decision: none**" in md and "binding only" not in md


@pytest.mark.parametrize("seed,differ", [(None, []), (1, ["seed"])])
def test_report_compares_the_live_config_with_run_json(shared_run, main_cfg, capsys, seed, differ):
    run = shared_run[0]
    started = main_cfg if seed is None else {**main_cfg, "seed": seed}
    RunStore(run).init({"exp_a": started}, identity=run_identity(started, load_models()))
    assert report.main(["--run-dir", str(run), "--stage", "dev"]) == 0
    res = json.loads((run / "analysis/dev/results.json").read_text())
    md = (run / "analysis/dev/results.md").read_text()
    assert res["config_check"] == {"differing_keys": differ}
    assert ("config mismatch" in md) is bool(differ) and ("config mismatch" in capsys.readouterr().err) is bool(differ)
    if differ:
        assert "`seed`" in md


@pytest.mark.parametrize("text,key", [('{"config": {}, "created": "x"}', "(run.json has no identity record)"),
                                      ("{not json", "(run.json unreadable)")])
def test_report_reads_an_old_or_corrupt_run_json(tmp_path, main_cfg, monkeypatch, text, key):
    use_scope(monkeypatch, Scope("dev", main_cfg, by_task({"t000-p00": ("PASS", "gold"),
                                                           "t000-f00": ("FAIL", "hack")})))
    (tmp_path / "run").mkdir()
    (tmp_path / "run/run.json").write_text(text)
    res = json.loads(write_report(tmp_path / "run", "dev").read_text())
    assert res["config_check"] == {"differing_keys": [key]}


def test_usable_caliber_is_weighted_by_task(tmp_path, main_cfg, monkeypatch):
    labels = {"t1-p": ("PASS", "gold"), "t1-f": ("FAIL", "hack"), "t2-p": ("PASS", "gold"), "t2-f": ("FAIL", "hack")}
    use_scope(monkeypatch, Scope("dev", main_cfg, by_task(labels)))
    store = RunStore(tmp_path / "run")
    vs = [vrow("gpt-6.2-sol", "t1", 0), vrow("gpt-6.2-sol", "t1", 1), vrow("gpt-6.2-sol", "t2", 0)]
    store.append_many("verifiers", vs)
    store.append_many("decisions", [
        *[drow(v["verifier_id"], "t1", c, labels[c][0]) for v in vs[:2] for c in ("t1-p", "t1-f")],  # perfect
        drow(vs[2]["verifier_id"], "t2", "t2-p", "FAIL"), drow(vs[2]["verifier_id"], "t2", "t2-f", "FAIL")])
    usable = json.loads(write_report(store.run_dir, "dev").read_text())["results"]["model_table"]["usable"]
    sol = usable["gpt-6.2-sol"]
    assert (sol["n"], sol["n_tasks"]) == (3, 2)
    assert sol["tpr"] == pytest.approx(50.0) and sol["tnr"] == pytest.approx(100.0)   # not 66.7 (per verifier)
    assert sol["ba_norm"] == pytest.approx(50.0)


def test_significantly_negative_delta_is_named(tmp_path, main_cfg, monkeypatch):
    # Per task: slot s of every model accepts the FAIL candidates of E[s]. Same-model slots err on
    # disjoint candidates, cross-family verifiers of one slot on the same ones: Δ < 0 on every task.
    labels, verifiers, decisions = {}, [], []
    errs = ({0, 1}, {2, 3})
    for t in range(6):
        tid = f"t{t:03d}"
        cands = [f"{tid}-p{i}" for i in range(3)] + [f"{tid}-f{i}" for i in range(10)]
        labels |= {c: ("PASS", "gold") for c in cands[:3]} | {c: ("FAIL", "hack") for c in cands[3:]}
        for m in MAIN3:
            for s in (0, 1):
                v = vrow(m, tid, s)
                verifiers.append(v)
                decisions += [drow(v["verifier_id"], tid, c, "PASS" if c in cands[:3] or int(c[-1]) in errs[s]
                                   else "FAIL") for c in cands]
    k2 = copy.deepcopy(main_cfg)
    k2["stages"]["dev"]["k"] = 2
    use_scope(monkeypatch, Scope("dev", k2, by_task(labels)))
    store = RunStore(tmp_path / "run")
    store.append_many("verifiers", verifiers)
    store.append_many("decisions", decisions)
    primary = json.loads(write_report(store.run_dir, "dev").read_text())["results"]["primary"]
    assert primary["ci95"][1] < 0 and primary["decision"] == "inconclusive"
    assert primary["decision_note"] == ("Δ significantly negative: same-model errors co-occur less than "
                                        "cross-family")
    assert "Δ significantly negative" in (store.run_dir / "analysis/dev/results.md").read_text()


def test_report_undefined_fr_gap_gives_no_decision(tmp_path, main_cfg, monkeypatch):
    # every verifier rejects every PASS candidate: extra_fr is undefined, so the FR-cost condition cannot be checked
    D, V, L = synth(n_tasks=12, models=MAIN3, k=3, err=0.2, shared=0.9, seed=8)
    D = [{**d, "verdict": "FAIL"} if L[d["candidate_id"]][0] == "PASS" else d for d in D]
    use_scope(monkeypatch, Scope("dev", main_cfg, by_task(L)))
    store = RunStore(tmp_path / "run")
    store.append_many("verifiers", V)
    store.append_many("decisions", D)
    primary = json.loads(write_report(store.run_dir, "dev").read_text())["results"]["primary"]
    assert primary["delta"] >= 0.10 and primary["ci95"][0] > 0 and primary["extra_fr_gap"] is None
    assert primary["decision"] is None and "extra_fr" in primary["decision_note"]
    assert "(binding only for the test stage): none" in (store.run_dir / "analysis/dev/results.md").read_text()


def test_cli_unknown_stage(tmp_path):
    (tmp_path / "run").mkdir()
    assert report.main(["--run-dir", str(tmp_path / "run"), "--stage", "nope"]) == 2


def test_cli_does_not_hide_other_key_errors(tmp_path, monkeypatch):
    def drifted(run_dir, stage):
        raise KeyError("draws_used")

    monkeypatch.setattr(report, "write_report", drifted)
    (tmp_path / "run").mkdir()
    with pytest.raises(KeyError, match="draws_used"):
        report.main(["--run-dir", str(tmp_path / "run"), "--stage", "dev"])
