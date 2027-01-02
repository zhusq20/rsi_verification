"""Preflight only. No training or access to evaluation tasks."""

import os
from design import OUT, present, readfile
from rollout import Policy, write
from sandbox import grade_programs

rank = int(os.environ["RANK"])
pool = readfile(OUT / "pilot.jsonl")[rank::8]
policy = Policy(32, 4096, full_prefill=True)
for show in (0, 1):
    tasks = [dict(present(q, show, show), hidden=[q["pair"][1 - show]]) for q in pool]
    rows = policy.generate(tasks, 4, 42000000 + rank + show * 10, check=True)
    grade_programs(tasks, rows)
    write(OUT / f"pilot-{rank}-{show}.jsonl", rows)
print("PILOT_OK", rank)
