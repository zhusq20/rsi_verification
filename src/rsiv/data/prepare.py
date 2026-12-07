"""Fetch the dataset, fix the dev/test split, build evaluator views."""
from __future__ import annotations

import json

import yaml

from rsiv.data.candidates import load_candidates
from rsiv.data.split import SPLIT_PATH, make_split
from rsiv.data.vb_dataset import fetch_dataset, load_tasks
from rsiv.data.views import build_views
from rsiv.paths import DATA_DIR, REPO


def main() -> None:
    cfg = yaml.safe_load((REPO / "configs/exp_a.yaml").read_text())
    hf = fetch_dataset()
    tasks = load_tasks(hf)
    split = make_split(tasks, cfg["seed"], cfg["split"]["n_dev"])
    if SPLIT_PATH.exists():
        if json.loads(SPLIT_PATH.read_text()) != split:
            raise SystemExit(f"{SPLIT_PATH} exists and differs from the computed split; refusing to overwrite")
        print(f"split unchanged: {SPLIT_PATH}")
    else:
        SPLIT_PATH.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")
        print(f"split written: {SPLIT_PATH}")
    views = DATA_DIR / "views"
    if views.exists():
        print(f"views exist: {views}")
    else:
        build_views(views, tasks, load_candidates(hf))
        print(f"views built: {views}")
    for name in ("dev", "test"):
        ids = {t.task_id for t in tasks if split[t.task_id] == name}
        by_b = {}
        for t in tasks:
            if t.task_id in ids:
                by_b[t.benchmark] = by_b.get(t.benchmark, 0) + 1
        print(name, len(ids), by_b)


if __name__ == "__main__":
    main()
