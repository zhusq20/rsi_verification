from data import OUT, read, tasks, N
import json

total = len(tasks()) * N
for m in ["hidden0", "visible200", "public200", "hidden200"]:
    d = OUT / m
    gen = OUT / "visible200" if m == "public200" else d
    n = sum(len(read(p)) for p in gen.glob("gen-*.jsonl"))
    j = sum(len(json.loads(p.read_text())) for p in d.glob("judge-*.json"))
    print(
        m,
        "generated",
        n,
        "graded",
        j,
        "of",
        total,
        "measured"
        if (d / "measured.json").exists()
        else "measuring"
        if (d / "measure.log").exists()
        else "pending",
    )
for log in list(OUT.glob("*.log")) + list(OUT.glob("*/measure.log")):
    if "Traceback" in log.read_text():
        print("Review log", log)
