"""Check unshown public cases on the single-example prompts, without CURE hidden inputs."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

from batch_judge import private_runner
from diagnostics import RESULTS, table, write_csv
from freeze import PREFIX, SOURCE, OUT, SEED, RUNS
from paid_worker import extract
from report_replay import intervals
from selection import records, read, sha


def cases():
    full = {q["id"]: q for q in records(SOURCE / "original.jsonl")}
    paired = {q["id"]: q for q in records(SOURCE / "eval.jsonl")}
    qs = {}
    for k, q in paired.items():
        extra = [t for t in full[k]["examples"] if t not in q["pair"]]
        assert len(extra) + 2 == len(full[k]["examples"])
        if extra:
            qs[k] = extra
    assert len(qs) == 60
    return qs


def history():
    originals = {f"{a}400": PREFIX / f"evaluation/{a}-400" for a in "AEBD"}
    originals.update({"A300": PREFIX / "evaluation/A-300"})
    for seed in (142, 242):
        originals.update(
            {
                f"{a}400-s{seed}": RUNS
                / f"p0-codecontests-bd01-s{seed}/evaluation/{a}-400"
                for a in "BD"
            }
        )
    return originals


def evaluate(paths, workers):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    qs = cases()
    frozen = {}
    requests = {}
    for name, path in paths.items():
        for j in range(8):
            f = path / f"part-{j}.jsonl"
            assert sha(f) == read(path / "summary.json")["files"][f.name]
            for r in records(f):
                q, show = r["id"].rsplit("-", 1)
                if q not in qs or show == "full":
                    continue
                prog = extract(r)
                assert bool(prog) == r["valid"]
                frozen[name, q, int(show)] = r
                if prog:
                    requests[q, prog] = None
    assert len(frozen) == len(paths) * 120
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as ex:
        check = private_runner(tmp)
        for k, prog in requests:
            requests[k, prog] = [ex.submit(check, prog, t) for t in qs[k]]
        for k in requests:
            requests[k] = [f.result() for f in requests[k]]
    rows = []
    for (name, q, show), r in frozen.items():
        prog = extract(r)
        checks = requests[q, prog] if prog else []
        passed = bool(checks) and set(checks) == {"pass"}
        rows.append(
            dict(
                model=name,
                id=q,
                show=show,
                extra_n=len(qs[q]),
                valid=int(bool(prog)),
                status=" ".join(checks) if checks else "invalid",
                unshown_extra=int(passed),
                unshown_all=int(passed and r["tests"][1] == "pass"),
                public=int(passed and r["tests"][:2] == ["pass", "pass"]),
            )
        )
    return rows


def summarize(rows, out):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["model"]][r["id"]].append(r)
    metrics = ("unshown_extra", "unshown_all", "public", "valid")
    data = {}
    totals = []
    for name, qs in groups.items():
        assert len(qs) == 60 and all(len(z) == 2 for z in qs.values())
        data[name] = [
            dict(id=k, **{m: sum(int(z[m]) for z in qs[k]) / 2 for m in metrics})
            for k in sorted(qs)
        ]
        totals.append(
            dict(
                model=name,
                n=120,
                **{m: int(2 * sum(z[m] for z in data[name])) for m in metrics},
            )
        )
    write_csv(out / "unshown-summary.csv", totals)
    print(totals)
    if set(data) == set("ASRT"):
        write_csv(out / "unshown-contrasts.csv", intervals(data, metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prior", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.prior:
        out = RESULTS / "archive"
        paths = history()
    else:
        out = RESULTS / f"pilot-{SEED}"
        paths = {
            "A": PREFIX / "evaluation/A-300",
            **{a: OUT / "original" / a for a in "SRT"},
        }
    out.mkdir(exist_ok=True, parents=True)
    f = out / "unshown.csv"
    if not f.exists():
        write_csv(f, evaluate(paths, args.workers), freeze=True)
    summarize(table(f), out)
