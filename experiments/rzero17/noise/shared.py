"""Run the common first challenger, initial evaluation and first question pool once."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.environ["NEW"])
import pipeline as p

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as p.pool:
        pending = []
        try:
            q = p.train(
                "questioner", "q1", p.BASE, p.FAST / "prompts.parquet", p.BASE, pending
            )
            p.evaluate("base", p.BASE)
            p.make_pool(1, q, p.BASE)
            for job in pending:
                job.result()
            p.status("shared_ready")
        except Exception as exc:
            p.status("failed", error=str(exc))
            raise
