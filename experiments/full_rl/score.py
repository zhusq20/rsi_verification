import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import httpx
from local_judge import BRIEF
from plan import JUDGE, JUDGE_SHA256

OUT = Path(os.environ["OUT"])


def brief_verdict(message):
    # Qwen3 sometimes places the explicit verdict inline or after "Line 2:".
    # Accept one terminal marker only, and never infer a decision from prose.
    text = message.strip().rstrip("*").strip()
    marks = list(re.finditer(r"\bFINAL\s*:?\s+(YES|NO)\b", text, re.I))
    if len(marks) != 1 or text[marks[0].end() :].strip() not in ("", "."):
        return None
    return marks[0][1].upper()


def final(s):
    pieces = s.split(r"\boxed{")
    if len(pieces) < 2:
        return
    last = unbox(r"\boxed{" + pieces[-1])
    if not last:
        return
    for part in pieces[1:-1]:
        earlier = unbox(r"\boxed{" + part, False)
        if earlier != last:
            return
    return last


def unbox(s, check=True):
    a = s.index(r"\boxed{") + 7
    d = 1
    for i in range(a, len(s)):
        d += (s[i] == "{") - (s[i] == "}")
        if not d:
            if check and re.search(r"[0-9A-Za-z=]", s[i + 1 :]):
                return
            return s[a:i].strip() or None


def number(s):
    s = s.replace(r"\,", "").replace(" ", "").strip("$")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    s = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+|\d+/\d+)", s):
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError):
            pass


def strict(s, gold):
    v = number(s)
    if v is not None:
        return v == number(gold)
    if len(s) > 180 or re.search(r"[,;=]|\\(?:text|or|pm|approx)", s):
        return False
    from math_verify import parse, verify

    try:
        return bool(verify(parse("$" + gold + "$"), parse("$" + s + "$")))
    except Exception:
        return False


def score(qs, rows, gpu, all_calls=False):
    if "examples" in qs[0]:
        from sandbox import grade_programs

        return grade_programs(qs, rows)
    questions = {q["id"]: q for q in qs}
    cache = OUT / "judge_cache"
    cache.mkdir(exist_ok=True)
    requests = {}
    for r in rows:
        q = questions[r["id"]]
        s = final(r["response"]) if r["stopped"] else None
        valid = bool(s and len(s) <= 512)
        ok = valid and strict(s, q["label"])
        r.pop("key", None)
        r.update(final=s, valid=valid, T=ok, W=ok, judge=None)
        if not valid or (ok and not all_calls):
            continue
        content = json.dumps(dict(problem=q["prompt"], proposed_answer=s))
        key = hashlib.sha256(
            (JUDGE_SHA256 + "terminal-v1" + BRIEF + content).encode()
        ).hexdigest()
        r["key"] = key
        requests[key] = content
    with httpx.Client(trust_env=False, timeout=240) as client:

        def one(key):
            path = cache / (key + ".json")
            if not path.exists():
                payload = dict(
                    model=JUDGE,
                    chat_template_kwargs={"enable_thinking": False},
                    temperature=0,
                    top_p=1.0,
                    top_k=1,
                    min_p=0.0,
                    cache_prompt=False,
                    max_tokens=1280,
                    seed=42 + int(key[:7], 16),
                    messages=[
                        dict(role="system", content=BRIEF),
                        dict(role="user", content=requests[key]),
                    ],
                )
                for retry in range(3):
                    try:
                        data = (
                            client.post(
                                f"http://127.0.0.1:{19840 + gpu}/v1/chat/completions",
                                json=payload,
                            )
                            .raise_for_status()
                            .json()
                        )
                        assert data["model"] == JUDGE
                        break
                    except httpx.HTTPError:
                        if retry == 2:
                            raise
                        time.sleep(2)
                choice = data["choices"][0]
                out = choice["message"]["content"] or ""
                verdict = (
                    brief_verdict(out) if choice["finish_reason"] == "stop" else None
                )
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=cache, delete=False
                ) as f:
                    json.dump(
                        dict(
                            model=JUDGE,
                            sha256=JUDGE_SHA256,
                            verdict=verdict or "NA",
                            finish=choice["finish_reason"],
                            output=out,
                        ),
                        f,
                    )
                try:
                    os.link(f.name, path)
                except FileExistsError:
                    pass
                finally:
                    os.unlink(f.name)
            record = json.loads(path.read_text())
            if record["model"] != JUDGE or record["sha256"] != JUDGE_SHA256:
                raise ValueError(f"Unexpected judge in {path}")
            return key, record["verdict"]

        with ThreadPoolExecutor(16) as pool:
            votes = dict(pool.map(one, requests))
    for r in rows:
        if "key" in r:
            r.update(judge=votes[r["key"]], W=r["T"] or votes[r["key"]] == "YES")
    return rows


if __name__ == "__main__":
    import sys

    rank = int(sys.argv[1])
    task = sys.argv[2]
    qs = [json.loads(x) for x in (OUT / f"{task}_pilot.jsonl").read_text().splitlines()]
    for j in (0, 8):
        f = OUT / f"{task}_pilot_{rank}_{j}.jsonl"
        dst = f.with_suffix(".v2")
        while not f.exists():
            time.sleep(1)
        if dst.exists():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        score(qs, rows, rank, True)
        print(
            rank,
            j,
            sum(x["T"] for x in rows),
            sum(x["W"] for x in rows),
            sum(x["valid"] for x in rows),
        )
        dst.write_text("".join(json.dumps(x) + "\n" for x in rows))
