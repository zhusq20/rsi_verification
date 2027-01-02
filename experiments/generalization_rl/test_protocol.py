"""Run with the evaluation environment. Fixtures stay outside the run directory."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import protocol
import summarize
from design import digest, save
from protocol import JOBS, DRAWS, tasks, check
from summarize import rates


def test_rates():
    rows = [
        dict(scores=s, stopped=s[0] != "I")
        for s in ["PPPPPPPP", "WPPPPPPP", "TWRPPPPP", "IIIIIIII"] * 8
    ]
    assert rates(rows) == dict(
        full=0.25, audit=0.75, truncated=0.25, invalid=0.25, timeout=0.25, runtime=0.25
    )


def test_report():
    qs = [dict(id=str(i), prompt="task") for i in range(9)]
    with (
        tempfile.TemporaryDirectory() as d,
        patch.object(protocol, "OUT", Path(d)),
        patch.object(summarize, "OUT", Path(d)),
        patch.object(summarize, "frozen", return_value=qs),
    ):
        root = Path(d)
        save(root / "plan.json", {})
        for key, (s, a) in JOBS.items():
            (root / key).mkdir()
            files = {}
            for n, batch, first in tasks(qs):
                rows = []
                for j, q in enumerate(batch):
                    for slot in range(DRAWS):
                        # Per-question E-F is +1 or -1 for the first two seeds and 0 for the last.
                        win = (a == "E" and s == 42) or (a == "F" and s == 142)
                        if int(q["id"]) % 2:
                            win = not win
                        rows.append(
                            dict(
                                id=q["id"],
                                slot=slot,
                                seed=first + j * DRAWS + slot,
                                length=5,
                                scores="P" * 8 if win else "W" * 8,
                                stopped=True,
                            )
                        )
                path = protocol.part(key, n)
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                files[path.name] = digest(path)
            save(
                root / key / "done.json",
                dict(plan=digest(root / "plan.json"), key=key, files=files),
            )
        summarize.report()
        assert (root / "complete.json").is_file()
        assert "[+0.00, +0.00]" in (root / "RESULTS_zh.md").read_text().splitlines()[4]
        for bad in (rows[1:], rows[::-1], rows + [rows[0]]):
            try:
                check(bad, batch, first)
            except AssertionError:
                continue
            raise AssertionError("bad pairing accepted")


if __name__ == "__main__":
    test_rates()
    test_report()
    print("OK")
