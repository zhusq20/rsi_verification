"""Export the two frozen datasets separately from the paired model measurements."""

import csv
from zipfile import ZipFile, ZIP_DEFLATED

from panel import ARMS, DEST as EXTRA, sha, read
from primary import DEST as MAIN

PANELS = {"primary": MAIN, "extension": EXTRA}
OUT = MAIN.parent / "seed42-independent-results"


def archive():
    OUT.mkdir(exist_ok=True)
    dest = OUT / "independent-877.zip"
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "README.txt",
            "Primary: 639 CURE tasks. Extension: 238 additional tasks. Report separately.\nUse prompts.json only for generation. Never send tests.json, provenance.json or audit.json to the model.\nMatch tests by task ID. The manifests retain the hash of a separate reserve file, intentionally not exported.\n",
        )
        for name, root in PANELS.items():
            plan = read(root / "plan.json")
            z.write(root / "plan.json", name + "/plan.json")
            for f, h in plan["data"].items():
                if f != "reserve.json":
                    assert sha(root / f) == h
                    z.write(root / f, name + "/" + f)
    with ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist()) == 11
    print(dest, sha(dest))


def measurements():
    rows = []
    for name, root in PANELS.items():
        for stage, folder in [("initial", root), ("gpu_only", root / "gpu-only")]:
            entries = read(folder / "questions.json")
            info = read(root / "provenance.json")
            for q, r in zip(entries, info, strict=True):
                assert q["id"] == r["id"]
                row = dict(
                    panel=name,
                    stage=stage,
                    id=q["id"],
                    source=q["source"],
                    device=q["device"],
                )
                for arm in ARMS:
                    for k, v in q[arm].items():
                        row[f"{arm}_{k}"] = v
                rows.append(row)
    assert len(rows) == 1754
    with (OUT / "questions.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    archive()
    if all((p / "gpu-only/RESULTS_zh.md").exists() for p in PANELS.values()):
        measurements()
