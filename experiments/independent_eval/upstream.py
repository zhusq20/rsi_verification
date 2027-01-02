"""Use only on-disk test columns. Never retrieve anything or read reference solutions."""

import re
import random
from collections import Counter
from pathlib import Path
from census import (
    BASE,
    Prior,
    norm,
    body,
    SEED,
    check,
    select,
    load,
    read,
    write,
    history,
)


def local_only(path, start, stop, file):
    assert file.stat().st_size == stop - start
    return file.read_bytes()


def additional(old, cf):
    import codecontests_source as cache

    cache.retrieve = local_only
    previous = Prior()
    for tag in ("", "_train"):
        for r in read(Path("data/upstream/cure/CodeContests" + tag + ".json")):
            previous.add(r["question"], True)
    for f in [
        "boundary-cf-v1/400/train",
        "boundary-cf-v1/400/eval",
        "boundary-cf-v1/400/expanded/items",
        "generalization-01/test",
    ]:
        for q in load(BASE / (f + ".json")):
            previous.add(q["prompt"], True)
    for q in cf:
        previous.add(q["prompt"], True)
        old.add(q["id"][3:].replace("-", "/"))
    counts = Counter()
    out = []
    for j, file in enumerate(cache.source_files()):
        if not file["path"].startswith("data/train-"):
            continue
        records = cache.read_shard(j, file, ["name", "description", "public_tests"])
        for field in ["private_tests", "generated_tests"]:
            for r, tests in zip(
                records, cache.read_shard(j, file, [field]), strict=True
            ):
                r.update(tests)
        for idx, r in enumerate(records):
            counts["total"] += 1
            desc = r["description"]
            identity = f"dm-{j}-{idx}"
            match = re.match(r"^(\d+)_([A-Za-z]\d*)\.", r["name"])
            if match and "/".join(match.groups()) in old:
                counts["known_cf"] += 1
                continue
            if re.search(
                r"(?i)\b(?:interactive|examples?|samples?)\b", body(desc)
            ) or not re.search(r"(?im)^Examples?[ \t]*:?[ \t]*$", desc):
                counts["format"] += 1
                continue
            if len(body(desc)) > 6500:
                counts["length"] += 1
                continue

            def pairs(field):
                t = r[field]
                return list(zip(t["input"], t["output"], strict=True))

            public = pairs("public_tests")
            if not public or any(not x.strip() or not y.strip() for x, y in public):
                counts["public"] += 1
                continue
            hidden = {}
            skip = {norm(x) for x, y in public}
            conflict = False
            for field in ["private_tests", "generated_tests"]:
                for k, (x, y) in enumerate(pairs(field)):
                    if (
                        not x.strip()
                        or not y.strip()
                        or max(len(x), len(y)) > 4000
                        or norm(x) in skip
                    ):
                        continue
                    if norm(hidden.setdefault(norm(x), (field, k, x, y))[3]) != norm(y):
                        conflict = True
                        break
            if conflict or len(hidden) < 10:
                counts["tests"] += 1
                continue
            rng = random.Random(str(SEED) + identity)
            cases = list(hidden.values())
            rng.shuffle(cases)
            cases.sort(key=lambda t: t[0] != "private_tests")
            ts = [[x, y] for _, _, x, y in cases[:10]]
            q = select(dict(prompt=desc, id=identity, examples=public, hidden=ts))
            if isinstance(q, str):
                counts["filter"] += 1
                continue
            q.update(
                tests=ts,
                source="deepmind",
                name=r["name"],
                indices=[[f, i] for f, i, x, y in cases[:10]],
            )
            reason = check(q)
            if reason or not previous.add(q["prompt"]):
                counts[reason or "near_duplicate"] += 1
                continue
            counts["accepted"] += 1
            out.append(q)
    print("additional", counts, flush=True)
    return out, dict(counts)


if __name__ == "__main__":
    used, old, sources = history()
    cf = read(Path("/tmp/rsi-independent-cf.json"))[0]
    write(Path("/tmp/rsi-independent-dm.json"), additional(old, cf))
