# Exp A runbook

Run every command from the repo root (`cd /mnt/disk2_from_server2/siqizhu4/rsi_verification`). `R` below is a run dir
under `runs/exp_a/`, one per stage (`pilot_<date>`, `dev_<date>`, `test_<date>`). Generation, replay, the panel and E0
refuse a run dir outside `runs/` (exit 2).

## Commands, in order

```sh
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -m rsiv.e0 --run-dir runs/exp_a/e0_<date>
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -m rsiv.llm.ping
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -m rsiv.generation.run --stage pilot --run-dir R
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -m rsiv.replay.run --run-dir R
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -m rsiv.analysis.report --run-dir R --stage pilot --gate
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -m rsiv.review.panel --run-dir R   # test run dir only
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -m rsiv.viewer --run-dir R --port 8765
```

Dev and test: the same generation → replay → report sequence with `--stage dev` / `--stage test` (the report without
`--gate`). Before test, set `prompt_freeze_sha` in `configs/exp_a.yaml` to the output of
`unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -c "from rsiv.generation.prompt import PROMPT_TEMPLATE_SHA; print(PROMPT_TEMPLATE_SHA)"`.
After the panel, rerun the test report: it adds the label review and the decision without each exclusion set.

## Exit codes and what to do

| CLI | code | meaning → action |
|---|---|---|
| ping | 0 / 1 | all OK / a model failed (kind, status printed) → fix that proxy before generating |
| generation | 0 | every slot recorded → replay |
| | 2 | a model was stopped (see below) → the stop streaks are per invocation, so a rerun on a still-broken route records up to 3 more undelivered slots: fix the route first (check with ping) or start a new run dir. Or refused, nothing generated: run dir, config, unreadable registry or proxy YAML, failed dataset check → read stderr |
| | 3 | open slots remain (paused proxy, paused sandbox, bad_request slot) → rerun the same command |
| | 4 | another generation process holds `R/.generation.lock` → wait for it |
| | 5 | sandbox preflight failed, no model called → fix bwrap/host, rerun |
| | 6 | aborted on an unexpected error (traceback printed once) → fix the bug, rerun (resumes) |
| | 7 | the live configs differ from `R/run.json` (differing keys named) → restore them, or use a new run dir |
| | 130 | Ctrl-C → rerun (resumes) |
| replay | 0 / 3 | all replayed / some delivered verifiers have no decisions (`replay_errors`; `sentinel_ok: true` = the checker, not the host) → rerun |
| | 2 / 4 / 5 | run dir refused or dataset check failed / another replay or E0 holds `R/.replay.lock` / host preflight failed, nothing replayed |
| report | 0 / 1 | written (gate passes) / `--gate` failed anchor or execution errors → stop and investigate (§9) |
| | 2 / 3 | usage, no run dir, unknown stage, failed dataset check / `--gate` on an incomplete run → finish generation and replay (or `--allow-incomplete`) |
| panel | 0 / 3 | complete / pairs open (exhausted retries, a bad_request: rerun) or incomplete (an answer unparseable after the re-ask: final, enters no exclusion set) |
| | 2 | a reviewer stopped (404/403 at once, 3 bad_requests in a row), or refused, nothing asked: run dir, test stage incomplete / unreplayed, failed dataset check, unusable registry → fix and rerun |
| | 4 / 6 / 130 | `R/.review.lock` held / aborted on a bug / Ctrl-C → rerun resumes |
| e0 | 0 / 1 | passed / a check failed (printed) |
| | 2 / 4 / 5 | refused (outside `runs/`, has a `run.json`, empty `--tasks`) / lock held / host preflight failed |

"Not replayed" (report `--gate` 3, panel 2) means: no full decision batch and no latest replay error that is the
checker's own (`sentinel_ok: true`). A torn batch (see below) and a host-side replay error (`sentinel_ok: false`) count
as not replayed; a checker's own replay error makes that verifier UNDELIVERED and counts as done.

Report warnings on stderr (also in `results.md`): `config mismatch` (live configs ≠ run.json identity; the report
follows the live configs), `served-model check` (a model answered under more than one served id: suspect a proxy
fallback), `conclusion not robust to labels`.

## Resume semantics

- **Run identity (#3).** The first generation writes `run.json` with the identity (dataset, seed, split, model lists,
  anchor, stages, max_redraws, prompt template sha, each model's request id/family/proxy/params) and its sha256. Every
  later generation compares and refuses with exit 7 on a difference. Concurrency, replay_workers, reviewers and
  prompt_freeze_sha are not part of it. Run dirs from before this scheme have no identity and are refused. The report
  and viewer only read run.json.
- **Draw budget (#8).** A draw counts iff it reached a model-caused end (no code block, truncated, smoke failure after
  its repair). A draw cut off by a pause, an abort or Ctrl-C, mid-repair included, does not count and is redrawn. A
  rerun continues the slot's budget (`max_redraws + 1` draws in all) and its `draws_used`; a slot whose budget is
  already spent is recorded undelivered without a call. A call already in flight finishes its own retries after an
  abort or Ctrl-C.
- **Systematic stops (#9).** 404 (model unavailable) and 403 stop the model at once. A bad_request leaves its slot open;
  3 in a row on one model stop it. 3 undelivered slots in a row (completion order) stop it with
  `systematic_undelivered`. All exit 2. Recorded slots stay recorded: there is no reopen tool. The streaks count
  within one invocation only, so a rerun against a route that is still broken records up to 3 more undelivered
  slots: fix the route first (check it with ping), or start a new run dir. The panel applies the same bad_request rule
  to reviewers (a bad_request leaves that pair open).
- **A stranded or polluted run → start a new run dir** (fix the cause first): wrong config, a broken route that recorded
  undelivered slots, rows from a fallback model.

## Manual recovery: torn decision batch (#16)

A verifier killed mid-way through its decision write keeps fewer rows than candidates; replay never redoes it, and the
report lists it as `torn: N rows for M candidates` (and the gate and panel count it as not replayed). With no
replay or E0 running on `R`:

```sh
cp R/decisions.jsonl R/decisions.jsonl.bak
unset VIRTUAL_ENV; UV_LINK_MODE=copy /home/siqizhu4/.local/bin/uv run python -c '
import json, sys
p, vid = sys.argv[1] + "/decisions.jsonl", sys.argv[2]
*lines, tail = open(p, encoding="utf-8").read().split("\n")
def parses(line):
    try:
        json.loads(line)
        return True
    except ValueError:
        return False
dropped = [tail] if tail else []
if lines and not parses(lines[-1]):
    dropped.append(lines.pop())
keep = [line for line in lines if json.loads(line)["verifier_id"] != vid]
open(p, "w", encoding="utf-8").write("".join(line + "\n" for line in keep))
print(f"removed {len(lines) - len(keep)} rows of {vid}; dropped {len(dropped)} unparseable last line(s)")
' R VERIFIER_ID
```

The script also drops an unparseable last line (the partial tail a killed write leaves; the store ignores it anyway)
and says how many it dropped. Then rerun replay (it replays that verifier) and the report.

## Proxy versions (#12)

Each `stages` row and each panel `review_runs` row records `proxies: {name: {port, version}}`. The port comes from the
proxy's base URL; the version is **declared** in `configs/models.yaml` (claude v8.0.23, codex v8.1.17, antigravity
v8.1.17), not probed. Update it there when a proxy binary changes.

## Residuals / methods limitations

- The sandbox does not unshare SysV IPC and sets no cgroup limits (CPU, memory, pids).
- The vendored runner captures checker stdout unbounded and keeps only a 200-byte stderr tail; the repair prompt and
  `smoke_error_blob` see only that tail, no stdout (#22; fixing it means editing `third_party/`).
- The viewer binds 127.0.0.1 but other local users on this host can read it, and `POST /reload` has no CSRF token (#24).
- The curveball permutation null keeps ineligible cells as structural zeros; its chain may not connect every matrix
  with the same margins, so the null is conservative (#18; results show the ineligible-cell count).
- A slot killed between its last GenerationRow and its VerifierRow is redrawn on resume (one extra draw at most).
