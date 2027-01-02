"""Accept only a complete replay with exact matches on overlaps."""

from data import OUT, tasks, N, save
import json
import shutil


def main():
    old = OUT / "hidden200"
    new = OUT / "replay-hidden200"
    assert (new / "complete.json").exists()
    pool = tasks()
    compared = 0
    for i in range(8):
        assert (old / f"done-{i}.json").exists()
        shard = pool[i::8]
        for start in range(0, len(shard), 8):
            path = new / f"judge-{i}-{start}.json"
            assert (
                [(r["id"], r["slot"]) for r in json.loads(path.read_text())]
                == [
                    (r["id"], r["slot"])
                    for r in map(
                        json.loads,
                        (old / f"gen-{i}-{start}.jsonl").read_text().splitlines(),
                    )
                ]
                == [(q["id"], j) for q in shard[start : start + 8] for j in range(N)]
            )
            dest = old / path.name
            if dest.exists():
                assert dest.read_bytes() == path.read_bytes(), path
                compared += 1
    assert compared >= 8
    for p in new.glob("judge-*.json"):
        if not (old / p.name).exists():
            shutil.copyfile(p, old / p.name)
    save(
        old / "replay-verified.json",
        dict(exact_shards=compared, total=64, programs=len(pool) * N),
    )
    for i in range(8):
        save(old / f"graded-{i}.json", dict(tasks=len(pool[i::8])))
    print("shards identical", compared)


if __name__ == "__main__":
    main()
