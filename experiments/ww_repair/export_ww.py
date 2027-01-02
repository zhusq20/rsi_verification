"""Check provenance, then write a small, program-free, canonical A/B/C table."""

import csv
from io import StringIO

from io_rx import DIR, EPLAN, EV, HERE, JOBS, checked, receipt, location
from selection import read, records, save, save_text, sha, STOPS
from compare_history import specific
from panel_ww import variants

DEST = HERE / "results"
CODES = {"pass": "p", "wrong": "w", "timeout": "t", "runtime": "r", "invalid": "i"}


def export(name, roster, qs):
    root = EV / name
    summary = read(root / "summary.json")
    assert summary["name"] == name and summary["plan"] == sha(EPLAN)
    assert summary["n"] == len(qs)
    assert read(root / "identity.json") == receipt(name)
    for f in ("identity.json", "done.json", "probes.json", "results.jsonl"):
        assert summary["files"][f] == sha(root / f)
    probes = read(root / "probes.json")
    rows = records(root / "results.jsonl")
    assert [r["id"] for r in rows] == [q["id"] for q in qs]
    seed, arm = name.split("_")
    table = []
    for i, (q, r) in enumerate(zip(qs, rows, strict=True)):
        task = roster[i // 4]
        j = i % 2
        mode = "one" if (i % 4) < 2 else "two"
        assert q["id"] == f"{task['id']}-{mode}-{j}"
        t = r["tests"]
        ordered = q["examples"] + q["hidden"]
        orig = task["tests"]
        index = [ordered.index(z) for z in orig]
        assert sorted(index[:3]) == [0, 1, 2] and index[3:] == list(range(3, 10))
        n = len(q["examples"])
        assert n == r["public_count"] == 1 + int(mode == "two")
        assert r["valid"] == bool(t) and len(t) in (0, 10)
        assert r["stopped"] == (r["tokens"][-1] in STOPS)
        assert r["stopped"] or (not t and len(r["tokens"]) == 4096)
        canonical = "".join(CODES[t[k]] for k in index) if t else "-" * 10
        a, b, c = canonical[:3]
        visible, other = (b, c) if j == 0 else (c, b)
        assert r["T"] == (canonical == "p" * 10)
        assert r["W"] == (visible == "p" and (mode == "one" or a == "p"))
        eligible = r["W"] and other == "w" and "w" in canonical[3:]
        probe = probes.pop(r["id"], None)
        assert eligible == (probe is not None)
        target = False
        if eligible:
            assert probe["kind"] in {"unresolved", "terminal", "fixed", "branch"}
            if probe["kind"] != "unresolved":
                assert probe["evidence"]["confirmed"]
                assert probe["evidence"]["repeat"] == [["pass", "wrong"]] * 2
                target = probe["kind"] != "branch" or specific(
                    probe["decision"]["branch"], orig[1 + j][0]
                )
            assert target == probe["targeted"]
        table.append(
            dict(
                seed=seed,
                arm=arm,
                cf=task["cf_id"],
                rating=task["rating"],
                anchor=task["anchor"],
                mode=mode,
                variable="BC"[j],
                abc=canonical[:3],
                audit=canonical[3:],
                length=len(r["tokens"]),
                stopped=int(r["stopped"]),
                probe=probe["kind"] if eligible else "-",
                targeted=int(target),
            )
        )
    assert not probes
    return table


def main():
    roster = checked("roster")
    qs = checked("questions")
    assert qs == [q for t in roster for q in variants(t, t["anchor"])]
    rows = []
    for name in JOBS:
        rows.extend(export(name, roster, qs))
    assert len(rows) == 10440
    ref = {}
    for seed in (142, 242):
        file = DEST / f"training-{seed}.json"
        audit = read(file)
        assert audit["steps"] == sha(DEST / f"steps-{seed}.csv")
        assert audit["script"] == sha(HERE / "verify_ww.py")
        assert audit["source"]["raw"] == receipt(f"{seed}_W300")["model"]["raw"]
        assert audit["plan"] == sha(location(f"{seed}_WW")[0] / "plan.json")
        ref[seed] = sha(file)
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    dest = DEST / "responses.csv"
    save_text(dest, buf.getvalue(), freeze=True)
    save(
        DEST / "evidence.json",
        dict(
            panel=sha(DIR / "panel.json"),
            plan=sha(EPLAN),
            training=ref,
            inputs={name: sha(EV / name / "summary.json") for name in JOBS},
            rows=len(rows),
            responses=sha(dest),
            exporter=sha(HERE / "export_ww.py"),
        ),
        freeze=True,
    )
    print("verified", len(rows), sha(dest))


if __name__ == "__main__":
    main()
