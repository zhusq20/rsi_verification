"""Fixed, reference-free rewards and audits. Labels are never included in chat requests."""

import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import httpx
from fixed_design import ARMS, SEED, K, design, read, lines, save, intervene, key
from local_judge import VERIFY, parse_verdict
from core import grade

SERVERS = 8


def build_request(q, answer):
    return [
        dict(role="system", content=VERIFY),
        dict(role="user", content=json.dumps(dict(problem=q, proposed_answer=answer))),
    ]


async def judge(batch, step, path, port):
    # Keep the original eight request shards and seed mapping across restarts.
    endpoints = int(os.getenv("FIXED_ENDPOINTS", str(SERVERS)))
    if endpoints not in (4, SERVERS):
        raise ValueError("Invalid number of local judge endpoints")
    log = path / "calls.jsonl"
    results = {r["key"]: r for r in read(log)} if log.exists() else {}
    assert set(results) <= set(batch)
    start = time.time()
    async with httpx.AsyncClient(
        trust_env=False, timeout=900, limits=httpx.Limits(max_connections=256)
    ) as client:

        async def one(index, k, msg):
            server = (index + step) % SERVERS
            req = dict(
                model="35b",
                messages=msg,
                temperature=0,
                top_k=1,
                min_p=0.0,
                top_p=1.0,
                cache_prompt=False,
                max_tokens=4096,
                seed=SEED + int(k[:7], 16),
            )
            url = f"http://127.0.0.1:{port + server % endpoints}/v1/chat/completions"
            for attempt in range(3):
                try:
                    response = await client.post(url, json=req)
                    data = response.raise_for_status().json()
                    break
                except httpx.HTTPError:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2**attempt)
            if data["model"] != "35b":
                raise ValueError("Wrong judge")
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
            v = (
                parse_verdict(text, "verify")
                if choice["finish_reason"] == "stop"
                else None
            )
            return dict(
                key=k,
                verdict=v,
                finish=choice["finish_reason"],
                usage=data["usage"],
                server=server,
                endpoint=server % endpoints,
                endpoints=endpoints,
                retries=attempt,
                request_hash=hashlib.sha256(
                    json.dumps(req, sort_keys=True).encode()
                ).hexdigest(),
                output_hash=hashlib.sha256(text.encode()).hexdigest(),
            )

        tasks = [
            one(i, k, msg)
            for i, (k, msg) in enumerate(sorted(batch.items()))
            if k not in results
        ]
        with log.open("a") as stream:
            for task in asyncio.as_completed(tasks):
                r = await task
                results[r["key"]] = r
                print(json.dumps(r), file=stream, flush=True)
    if results.keys() != batch.keys():
        raise ValueError("Incomplete calls")
    print(
        "JUDGED",
        step,
        len(batch),
        Counter(v["verdict"] for v in results.values()),
        round(time.time() - start, 1),
        flush=True,
    )
    return {
        k: None if v["verdict"] is None else v["verdict"] == "YES"
        for k, v in results.items()
    }


def metrics(rows, field):
    c = Counter()
    for r in rows:
        if r["truth"] is None:
            c[r["status"]] += 1
            continue
        v = r[field]
        if v is None:
            c["missing_right" if r["truth"] else "missing_wrong"] += 1
        else:
            c[("t" if r["truth"] == v else "f") + ("p" if v else "n")] += 1
    m = {
        k: c[k]
        for k in (
            "tp",
            "fp",
            "tn",
            "fn",
            "missing_right",
            "missing_wrong",
            "length",
            "no_box",
        )
    }
    for name, a, b in [("fpr", "fp", "tn"), ("fnr", "fn", "tp")]:
        m[name] = c[a] / (c[a] + c[b]) if c[a] + c[b] else None
    return m


def process(root, step, port, plan, train):
    path = root / "monitor" / str(step)
    path.mkdir(exist_ok=True, parents=True)
    if (path / "done.json").exists():
        return
    size = plan["batch"]
    train = train[(step - 1) * size : step * size]
    q = {r["id"]: r for r in train}
    anchors = read(root / "anchor.jsonl")
    paths = {
        arm: root / ("bootstrap" if step == 1 else arm) / f"answers-{step}.jsonl"
        for arm in ARMS
    }
    while not all(f.exists() for f in paths.values()):
        time.sleep(0.5)
    samples = {arm: read(f) for arm, f in paths.items()}
    prompts = {}
    for a in anchors:
        prompts[key(a["id"], a["final"])] = build_request(a["prompt"], a["final"])
    grades = {}
    for arm, rows in samples.items():
        if len(rows) != size * K:
            raise ValueError("Missing answers")
        for i, r in enumerate(rows):
            assert (
                r["id"] == train[i // K]["id"]
                and r["slot"] == i
                and r["group"] == i // K
            )
            if r["status"] != "stop" or not r["final"]:
                continue
            k = key(r["id"], r["final"])
            if k not in grades:
                item = q[r["id"]]
                grades[k] = grade(item["label"], r["response"])
                prompts[k] = build_request(item["prompt"], r["final"])
    lines(path / "blind.jsonl", [dict(key=k, messages=v) for k, v in prompts.items()])
    print("REQUESTS", step, len(prompts), flush=True)
    judged = asyncio.run(judge(prompts, step, path, port))
    panel = [
        dict(id=r["id"], raw=judged[key(r["id"], r["final"])], truth=r["truth"])
        for r in anchors
    ]
    lines(path / "anchor.jsonl", panel)
    current = dict(
        step=step, requests=len(prompts), anchor=metrics(panel, "raw"), arms={}
    )
    for arm, rows in samples.items():
        rewards = []
        for i, r in enumerate(rows):
            status = (
                "length"
                if r["status"] != "stop"
                else ("no_box" if not r["final"] else "complete")
            )
            valid = status == "complete"
            k = key(r["id"], r["final"]) if valid else None
            truth = grades.get(k)
            raw = judged.get(k)
            rule = intervene(arm, step, i, truth, raw, plan["seed"])
            if not valid:
                rule["reward"] = False
            rewards.append(
                dict(
                    id=r["id"],
                    slot=i,
                    key=k,
                    truth=truth,
                    raw=raw,
                    status=status,
                    **rule,
                )
            )
        m = dict(
            judge=metrics(rewards, "raw"),
            actual=metrics(rewards, "reward"),
            flips=sum(w["flipped"] for w in rewards),
            eligible_fp=sum(w["eligible"] == "fp" for w in rewards),
            eligible_fn=sum(w["eligible"] == "fn" for w in rewards),
            solver_correct=sum(w["truth"] is True for w in rewards),
            reward_ones=sum(w["reward"] is True for w in rewards),
        )
        current["arms"][arm] = m
        lines(root / arm / f"rewards-{step}.jsonl", rewards)
        print(
            "REWARD",
            step,
            arm,
            m["solver_correct"],
            m["flips"],
            m["judge"]["fp"],
            m["judge"]["fn"],
            flush=True,
        )
    save(path / "done.json", current)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plan = design(root)
    train = read(root / "train.jsonl")
    for t in range(1, plan["steps"] + 1):
        process(root, t, int(sys.argv[2]), plan, train)
