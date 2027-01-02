import sys
import torch
from data import tasks, N, OUT, ckpt, prompt, save, read
from rollout import Policy, write

rank = int(sys.argv[1])
pool = tasks()[rank::8]
policy = Policy(96, 4096, full_prefill=True)
for mode in ["hidden0", "visible200", "hidden200"]:
    if mode == "visible200":
        state = torch.load(ckpt(), map_location="cpu", mmap=True, weights_only=True)
        policy.model.load_state_dict(state, strict=True)
        del state
    for start in range(0, len(pool), 8):
        qs = [prompt(q, mode) for q in pool[start : start + 8]]
        path = OUT / mode / f"gen-{rank}-{start}.jsonl"
        if path.exists():
            rows = read(path)
        else:
            rows = policy.generate(
                qs, N, 2911800 + rank * 100 + start, limit=2048, check=start == 0
            )
            write(path, rows)
        assert [(r["id"], r["slot"]) for r in rows] == [
            (q["id"], j) for q in qs for j in range(N)
        ]
        print("SAVED", mode, rank, start, len(rows), flush=True)
    save(OUT / mode / f"done-{rank}.json", dict(tasks=len(pool), rows=len(pool) * N))
