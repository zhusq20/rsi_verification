"""Fixed-sample retry diagnostic, same two weak tests for both sets of four."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from random import Random
from replay import RUN, save
from endpoint import answers


def main():
    ids = [q["id"] for q in json.loads((RUN / "train.json").read_text())]
    data = {}
    with ThreadPoolExecutor(8) as pool:
        for batch in pool.map(answers, range(0, 384, 4)):
            data.update(batch)
    history = Counter()
    counts = {key: Counter() for key in ("all", "random", "history")}
    expected = Counter()
    rng = Random(42)
    for start in range(0, 64, 8):
        rng.shuffle(ids)
        for k in range(0, len(ids), 12):
            zeros = []
            passed = {}
            for q in ids[k : k + 12]:
                tests = rng.sample(range(4), 2)
                p = (data[q][start : start + 4, tests] == "P").all(axis=1)
                passed[q] = int(p.sum())
                if not p.any():
                    zeros.append((q, tests))
            # No use of the extra four answers for routing. Ignore retries in future history.
            rng.shuffle(zeros)
            n = min(len(zeros), 2)
            ranked = sorted(zeros, key=lambda x: -history[x[0]])

            def outcomes(q, tests):
                extra = data[q][start + 4 : start + 8]
                ok = (extra[:, tests] == "P").all(axis=1)
                full = (extra == "P").all(axis=1)
                wrong = (extra[:, 4:] == "W").any(axis=1)
                return dict(
                    groups=1,
                    any_pass=int(ok.any()),
                    any_full=int(full.any()),
                    wrong_without_full=int((ok & wrong).any() and not full.any()),
                    positive_wrong=int((ok & wrong).sum()),
                    positive_full=int(full.sum()),
                )

            for m, chosen in (
                ("all", zeros),
                ("random", zeros[:n]),
                ("history", ranked[:n]),
            ):
                for q, tests in chosen:
                    record = outcomes(q, tests)
                    counts[m].update(record)
                    if m == "all":
                        expected.update(
                            {key: n * v / len(zeros) for key, v in record.items()}
                        )
            history.update(passed)
    assert (
        counts["random"]["groups"]
        == counts["history"]["groups"]
        == round(expected["groups"])
    )
    counts["random_expectation"] = {k: round(v, 3) for k, v in expected.items()}
    save("retry.csv", [dict(policy=m, **d) for m, d in counts.items()])


if __name__ == "__main__":
    main()
