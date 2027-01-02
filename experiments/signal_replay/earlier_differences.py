"""Document changes at input level in the repeat on archived development answers."""

import ast
from collections import Counter
from attainability import DEST, paths
from diagnostics import table, write_csv
from extended_checks import digest
from paid_worker import extract
from selection import records, save


def audit():
    first = table(DEST / "answers.csv")
    second = table(DEST / "answers-repeat.csv")
    files = dict(paths())
    result = []
    for a, b in zip(first, second, strict=True):
        if a == b:
            continue
        assert {k for k in a if a[k] != b[k]} == {"status"}
        label, question = a["model"], a["id"]
        qid = question + "-" + a["version"]
        answers = [
            r
            for j in range(8)
            for r in records(files[label] / f"part-{j}.jsonl")
            if r["id"] == qid
        ]
        assert len(answers) == 1
        code = extract(answers[0])
        assert digest([question, code]) == a["program"]
        tree = ast.parse(code)
        calls = [
            ast.unparse(n.func)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and ast.unparse(n.func).startswith("random.")
        ]
        changes = [
            (i, u, v)
            for i, (u, v) in enumerate(zip(a["status"], b["status"], strict=True))
            if u != v
        ]
        assert changes and a["passed"] == b["passed"] == "0"
        result.append(
            dict(
                model=label,
                id=question,
                version=a["version"],
                program=a["program"],
                changes=len(changes),
                zero_based=" ".join(str(i) for i, u, v in changes),
                first="".join(u for i, u, v in changes),
                second="".join(v for i, u, v in changes),
                random_calls=" ".join(calls),
                stable_wrong=sum(
                    u == v == "W" for u, v in zip(a["status"], b["status"], strict=True)
                ),
            )
        )
    summary = Counter((r["id"], r["random_calls"]) for r in result)
    print(summary, len(result))
    write_csv(DEST / "differences.csv", result, freeze=True)
    counts = dict(
        answers=len(result),
        changed_inputs=sum(r["changes"] for r in result),
        any_random_calls=sum(bool(r["random_calls"]) for r in result),
        also_wrong=sum(r["stable_wrong"] > 0 for r in result),
    )
    save(DEST / "differences.json", counts, freeze=True)
    print(counts)


if __name__ == "__main__":
    audit()
