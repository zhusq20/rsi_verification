"""Pair the two training displays and reuse the original masked intervention audit."""

import argparse
from collections import Counter
import os

from diagnostics import RESULTS, table, write_csv
from evaluate import probe_questions
from extended_checks import digest
from freeze import HERE, OUT, SEED, original
from paid_worker import extract
from selection import read, records, save, sha

DESIGN = HERE / "protocol/TRACKED_zh.md"
DEST = RESULTS / "tracked"
REVIEW = DEST / "review.json"
CACHE = OUT / "tracked-review"


def data(arms):
    from behavior import candidate, key

    base = RESULTS / "train-small/probe"
    if SEED != 42:
        assert SEED in (142, 242) and arms == "SWUM"
        base /= f"s{SEED}"
    else:
        assert arms in ("ASRT", "WUM")
    path = base / arms / "scores.csv"
    frozen = read(path.with_suffix(".json"))
    src = path.parent / "sources.json"
    assert sha(path) == frozen["file"] and sha(src) == frozen["source"]
    models = read(src)["models"]
    assert set(models) == set(arms)
    rows = {(r["model"], r["id"], int(r["show"])): r for r in table(path)}
    assert len(rows) == len(arms) * 800
    pool, _ = original()
    questions = {q["id"]: q for q in probe_questions()}
    hashed = {}
    frame = []
    for m in arms:
        folder = OUT / "probe" / m
        stats = folder / "summary.json"
        src = models[m]
        assert sha(stats) == src["summary"]
        parts = read(stats)["files"]
        raw = {}
        for i in range(16):
            file = folder / f"part-{i}.jsonl"
            assert sha(file) == parts[file.name]
            raw.update({r["id"]: r for r in records(file)})
        assert len(raw) == 800
        for k, task in pool.items():
            ps = [questions[f"{k}-{j}"] for j in (0, 1)]
            pair = [raw[p["id"]] for p in ps]
            scores = [rows[m, k, j] for j in (0, 1)]
            for j, p in enumerate(ps):
                a = pair[j]
                assert task["pair"][j] == p["examples"][0] == ps[1 - j]["hidden"][0]
                c = extract(a)
                assert (digest([k, c]) if c else "") == scores[j]["program"]
                assert "".join(v[0].upper() for v in a["tests"]) == scores[j]["tests"]
            extra = ps[0]["hidden"][1:]
            assert extra == ps[1]["hidden"][1:]
            q = candidate(task, pair, extra)
            if q:
                assert q["programs"] == [extract(r) for r in pair]
                assert hashed.setdefault(key(q), q) == q
            literals = sum(
                int(r["literal"]) and any(t != "P" for t in r["tests"][2:])
                for r in scores
            )
            metrics = {}
            for name in (
                "joint",
                "strict",
                "small",
                "intersection",
                "invalid",
                "cutoff",
                "same_code",
            ):
                z = sum(int(r[name]) for r in scores)
                metrics["any_" + name] = int(z > 0)
                metrics["both_" + name] = int(z == 2)
            frame.append(
                dict(
                    seed=SEED,
                    model=m,
                    id=k,
                    candidate=int(bool(q)),
                    hash=key(q) if q else "",
                    literal_one=int(literals == 1),
                    literal_both=int(literals == 2),
                    **metrics,
                )
            )
    return path, hashed, frame


def main(arms, freeze):
    from behavior import audit
    from minimum_trace import complete_minima

    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    path, items, rows = data(arms)
    if not REVIEW.exists():
        save(REVIEW, {})
    decisions = {k: v for k, v in read(REVIEW).items() if k in items}
    save(CACHE / "decisions.json", decisions)
    evidence = audit(items, CACHE)
    complete_minima(decisions, CACHE, evidence)
    print("masked training pairs", Counter(r["state"] for r in evidence.values()))
    if not freeze:
        return
    assert not read(CACHE / "pending.json") and set(evidence) == set(items)
    for r in rows:
        e = evidence.get(r["hash"], {})
        state = e.get("state", "none")
        assert state in ("confirmed", "excluded", "unclear", "none")
        direct = int(r["literal_both"] and state == "confirmed")
        if direct:
            assert all(x["confirmed"] and x["direct"] for x in e["results"])
        r.update(
            state=state,
            confirmed=int(state == "confirmed"),
            unclear=int(state == "unclear"),
            direct=direct,
        )
    folder = DEST / f"s{SEED}-{arms}"
    save(folder / "evidence.json", evidence, freeze=True)
    save(folder / "review.json", decisions, freeze=True)
    write_csv(folder / "pairs.csv", rows, freeze=True)
    save(
        folder / "manifest.json",
        dict(
            seed=SEED,
            arms=arms,
            design=sha(DESIGN),
            scores=sha(path),
            files={
                n: sha(folder / n)
                for n in ("review.json", "pairs.csv", "evidence.json")
            },
        ),
        freeze=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", choices=["ASRT", "WUM", "SWUM"])
    parser.add_argument("--freeze", action="store_true")
    a = parser.parse_args()
    main(a.arms, a.freeze)
