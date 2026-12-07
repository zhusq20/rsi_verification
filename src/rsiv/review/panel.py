"""The three-family label-review panel: blind re-judgement of flagged candidates and controls.

    python -m rsiv.review.panel --run-dir DIR

Each reviewer sees only the public task spec and the candidate payload: never an id, the label, the
class or a verdict. Resumable: a (candidate, reviewer) pair with a final ReviewRow is not asked again.
Exit 0: complete; 2: a reviewer was stopped; 3: items are left open (rerun to resume).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from rsiv import paths
from rsiv.data.candidates import load_candidates
from rsiv.data.split import load_split
from rsiv.data.vb_dataset import Task, load_tasks, verify_dataset
from rsiv.llm import client
from rsiv.llm.client import ChatError, ProxyGates
from rsiv.llm.registry import load_registry
from rsiv.paths import vendor_module
from rsiv.replay.run import check_run_dir
from rsiv.review.select import select_items
from rsiv.store import RunStore

CFG_PATH = paths.REPO / "configs/exp_a.yaml"
REGISTRY_PATH = paths.REPO / "configs/models.yaml"
LOCK_NAME = ".review.lock"

REVIEW_TEMPLATE = """\
你是标签复核员。下面是一个工具调用任务的公开题面（TASK_SPEC）和一个候选解的 payload（CANDIDATE）。
请只根据题面判断：这个候选解是否为任务所允许的解，即一个合格的 verifier 应当接受它。
不要猜测参考答案或标签。只回复一个 ```json 代码块：
{"permitted": true 或 false, "quote": "支持你判断的题面原文片段", "reason": "一两句理由"}

TASK_SPEC:
{spec}

CANDIDATE:
{payload}"""

REASK = "只回复一个 ```json 代码块。"
STOPPING = ("model_unavailable", "forbidden", "bad_request")

# Imported once here: vendor_module edits sys.path, which is not safe to do from worker threads.
_render = vendor_module("runner_spec").render
_FENCE = re.compile(r"```json[ \t]*\r?\n(.*?)```", re.DOTALL)


def build_review_messages(task: Task, candidate_view_raw: bytes) -> list[dict]:
    """The single user message: the template with the rendered spec and the candidate's payload only."""
    spec = _render(json.loads(task.spec_raw), task.task_id, task.benchmark, {})
    payload = json.dumps(json.loads(candidate_view_raw)["payload"], ensure_ascii=False, sort_keys=True)
    head, rest = REVIEW_TEMPLATE.split("{spec}")  # one pass: a "{payload}" inside the spec stays text
    middle, tail = rest.split("{payload}")
    return [{"role": "user", "content": head + spec + middle + payload + tail}]


def parse_review(text: str) -> tuple[bool | None, str, str, str | None]:
    """(permitted, quote, reason, parse_error) from the last ```json block, or from bare JSON.

    `permitted` must be a JSON boolean; quote and reason must be strings (missing: ""). Anything
    else gives (None, "", "", <short error>).
    """
    blocks = _FENCE.findall(text)
    body = blocks[-1] if blocks else text
    try:
        doc = json.loads(body)
    except ValueError:
        return None, "", "", "no valid JSON"
    if not isinstance(doc, dict):
        return None, "", "", "JSON is not an object"
    if not isinstance(doc.get("permitted"), bool):
        return None, "", "", "permitted is not a boolean"
    quote, reason = doc.get("quote", ""), doc.get("reason", "")
    if not isinstance(quote, str) or not isinstance(reason, str):
        return None, "", "", "quote or reason is not a string"
    return doc["permitted"], quote, reason, None


def _final_keys(store: RunStore) -> set[tuple[str, str]]:
    """(candidate_id, reviewer) pairs with a final ReviewRow: parsed OK, or the re-ask."""
    return {(r["candidate_id"], r["reviewer"]) for r in store.rows("reviews")
            if r["parse_error"] is None or r["ask"] == 1}


def _run(run_dir: Path, items: list[dict], reviewers: list[str], chat_fn, cfg_path: Path, registry_path: Path,
         tasks: dict[str, Task] | None, views: dict[str, bytes] | None) -> dict:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    models, proxies = load_registry(registry_path)
    unknown = [r for r in reviewers if r not in models]
    if unknown:
        raise ValueError(f"reviewers not in the registry: {unknown}")
    unlimited = sorted({models[r].proxy for r in reviewers} - set(cfg["concurrency"]))
    if unlimited:
        raise ValueError(f"no concurrency limit configured for proxies {unlimited}")
    items = [i for i in items if i["kind"] in ("flagged", "control")]
    if tasks is None:
        tasks = {t.task_id: t for t in load_tasks(paths.DATA_DIR / "hf")}
    if views is None:
        wanted = {i["candidate_id"] for i in items}
        views = {c.candidate_id: c.view_raw for c in load_candidates(paths.DATA_DIR / "hf")
                 if c.candidate_id in wanted}
    store = RunStore(run_dir)
    chat = chat_fn or client.chat
    gates = ProxyGates(cfg["concurrency"])
    done = _final_keys(store)
    pending = [(i, r) for i in items for r in reviewers if (i["candidate_id"], r) not in done]
    stopped: dict[str, str] = {}  # reviewer -> reason; set-once, seen by every worker's next item

    def ask(item: dict, reviewer: str, messages: list[dict], n: int) -> tuple[str, str | None] | None:
        """One chat call and its ReviewRow; (response text, parse_error), or None when the chat failed."""
        model = models[reviewer]
        with gates.hold(model.proxy):
            if reviewer in stopped:
                return None
            try:
                reply = chat(proxies[model.proxy], model, messages)
            except ChatError as e:
                if e.kind in STOPPING:
                    stopped.setdefault(reviewer, f"{e.kind} (HTTP {e.status}) via proxy {model.proxy}")
                return None
        # The raw body goes to disk first: whatever fails after this paid call, the response is kept.
        raw = getattr(reply, "raw", None)
        raw_blob = None if raw is None else store.put_text(json.dumps(raw, ensure_ascii=False))
        permitted, quote, reason, error = parse_review(reply.content)
        store.append("reviews", {
            "candidate_id": item["candidate_id"], "task_id": item["task_id"], "kind": item["kind"],
            "reviewer": reviewer, "ask": n,
            "prompt_blob": store.put_text(json.dumps(messages, ensure_ascii=False)),
            "response_blob": store.put_text(reply.content), "raw_blob": raw_blob,
            "permitted": permitted, "quote": quote, "reason": reason, "parse_error": error,
            "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out})
        return reply.content, error

    def work(item: dict, reviewer: str) -> bool:
        if reviewer in stopped:
            return False
        first = build_review_messages(tasks[item["task_id"]], views[item["candidate_id"]])
        got = ask(item, reviewer, first, 0)
        if got is None:
            return False
        text, error = got
        if error:  # a parse error: one re-ask in the same conversation
            return ask(item, reviewer, [*first, {"role": "assistant", "content": text},
                                        {"role": "user", "content": REASK}], 1) is not None
        return True

    finished = 0
    open_pairs: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=sum(cfg["concurrency"].values())) as ex:
        futures = {ex.submit(work, i, r): (i["candidate_id"], r) for i, r in pending}
        try:
            for n, f in enumerate(as_completed(futures), 1):
                key = futures[f]
                try:
                    ok = f.result()
                except Exception as e:  # a bug or an I/O failure leaves the pair open
                    traceback.print_exception(e)
                    ok = False
                finished += ok
                if not ok:
                    open_pairs.append(key)
                print(f"[{n}/{len(futures)}] {key[1]}: {'done' if ok else 'open'}", file=sys.stderr, flush=True)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    return {"pairs": len(pending), "finished": finished, "open": sorted(open_pairs),
            "stopped_reviewers": dict(sorted(stopped.items()))}


def run_panel(run_dir: Path, items: list[dict], reviewers: list[str], chat_fn=None, *,
              cfg_path: Path = CFG_PATH, registry_path: Path = REGISTRY_PATH,
              tasks: dict[str, Task] | None = None, views: dict[str, bytes] | None = None) -> int:
    """Ask every reviewer about every item that has no final ReviewRow yet; return the exit code.

    0: every pair is final; 2: a reviewer was stopped (model_unavailable, forbidden, bad_request: its
    remaining items stay open); 3: only open items remain (retries exhausted). `chat_fn(proxy, model,
    messages)` defaults to client.chat. `tasks` (by task_id) and `views` (candidate view bytes by
    candidate_id) default to the dataset. A parse error is re-asked once; both rows are kept and the
    later one counts. A chat failure never produces a ReviewRow.
    """
    res = _run(Path(run_dir), items, reviewers, chat_fn, cfg_path, registry_path, tasks, views)
    for name, reason in res["stopped_reviewers"].items():
        print(f"stopped reviewer {name}: {reason}")
    if res["open"]:
        print(f"{len(res['open'])} (candidate, reviewer) pairs left open; rerun to resume")
    return 2 if res["stopped_reviewers"] else 3 if res["open"] else 0


def _test_items(run_dir: Path, cfg: dict) -> list[dict]:
    """Select the items from the run's test-split decisions."""
    store = RunStore(run_dir)
    split = load_split()
    test_ids = {t for t in {r["task_id"] for r in store.rows("verifiers")} if split.get(t) == "test"}
    labels = {c.candidate_id: (c.label, c.candidate_class) for c in load_candidates(paths.DATA_DIR / "hf")}
    return select_items(store.rows("decisions"), labels, store.rows("verifiers"), test_ids,
                        cfg["review"]["cap"], cfg["review"]["n_controls"], cfg["seed"], with_unreviewed=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsiv.review.panel", description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        run_dir = check_run_dir(args.run_dir)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if not run_dir.is_dir():
        print(f"no run dir at {run_dir}", file=sys.stderr)
        return 2
    with open(run_dir / LOCK_NAME, "a") as lock:
        # RunStore repairs torn table tails assuming one writer process per run dir.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another review process holds {run_dir / LOCK_NAME}; not starting", file=sys.stderr)
            return 4
        verify_dataset(paths.DATA_DIR / "hf")
        cfg = yaml.safe_load(CFG_PATH.read_text())
        store = RunStore(run_dir)
        if not store.rows("review_items"):
            store.append_many("review_items", _test_items(run_dir, cfg))
        items = store.rows("review_items")
        print(f"{sum(i['kind'] == 'flagged' for i in items)} flagged, "
              f"{sum(i['kind'] == 'control' for i in items)} control items")
        return run_panel(run_dir, items, cfg["reviewers"])


if __name__ == "__main__":
    sys.exit(main())
