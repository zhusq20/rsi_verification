"""Export only short code sites and the recorded outcome of each intervention."""

import csv
import json
from dynamics import write
from blind import digest

records = []
labels = {int(r["masked"]): r for r in csv.DictReader(open("judgments.csv"))}
for r in json.load(open("masked.json")):
    i, j = r["blind"], r["version"]
    q = json.load(open(f"/tmp/pairs-blind/{i:03}.json"))
    assert digest(q) == r["hash"]
    c = q["programs"][j].splitlines()
    lines = r.get("lines", [])
    records.append(
        dict(
            masked=i,
            version="AB"[j],
            kind=r["kind"],
            answer=" ".join(q["pair"][j][1].split()),
            output_site=" | ".join(f"{n} {c[n - 1].strip()}" for n in lines),
            unchanged_on_other=r["same"],
            on_extra=r["extra_result"],
            unchanged_on_extra=r["extra_same"],
            marker_on_shown=r.get("marker", ["", ""])[0],
            marker_on_other=r.get("marker", ["", ""])[1],
            after_disabling_branch=r.get("disabled", ""),
            note=labels[i]["note"],
        )
    )
write("evidence.csv", records)
