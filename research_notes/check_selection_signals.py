"""CPU checks of pinned Actor-Curator sampling and SEC feedback, without model training."""

import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/upstream/selector-check"
RUN = ROOT / "runs/tango/paper-baseline-02"


def extract(path, digest, *names):
    """Compile only the requested top-level definitions or the trainer's sampling if."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unrecognized upstream file: {path}")
    tree = ast.parse(data)
    if names:
        nodes = [n for n in tree.body if getattr(n, "name", None) in names]
        assert len(nodes) == len(names)
    else:
        nodes = [
            n for n in ast.walk(tree) if isinstance(n, ast.If) and n.lineno == 1331
        ]
        assert len(nodes) == 1 and nodes[0].end_lineno == 1470
    return compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec")


class Candidates:
    def __init__(self, scores):
        self.batch = {"values": scores[:, None]}

    def __len__(self):
        return len(self.batch["values"])


class Options(SimpleNamespace):
    def get(self, key, default):
        return getattr(self, key, default)


def check_sampler(ac):
    code = extract(
        ac / "verl/trainer/ppo/ray_trainer.py",
        "852dae81f3d21a6381c52d544d6095578979eacf09c5091c7508f0603b66cbfa",
    )
    opts = Options(
        sampler="uniform",
        temperature=1.0,
        top_p=0.9,
        top_p_annealing=False,
        num_samples=256,
        dormant_steps=20,
        critic_warmup=5,
        train_critic_only=False,
    )
    config = Options(adv_predictor=opts, data=Options(train_batch_size=2048))
    scores = torch.zeros(2048)
    scores[:256] = 2.0
    counts = {}
    for step in (25, 26):
        state = dict(
            torch=torch,
            np=np,
            self=Options(config=config, global_steps=step),
            adv_predictor_batch=Candidates(scores),
        )
        hits = []
        for seed in range(128):
            torch.manual_seed(seed)
            exec(code, state)
            selected = state["sampled_idx"]
            assert len(selected) == len(selected.unique()) == 256
            assert selected.min() >= 0 and selected.max() < 2048
            hits.append(int((selected < 256).sum()))
        counts[str(step)] = float(np.mean(hits))
    assert 29 < counts["25"] < 35 and counts["26"] > 80
    return {
        "candidates": 2048,
        "first_256_score": 2,
        "other_score": 0,
        "selected": 256,
        "num_seeds": 128,
        "mean_selected_from_first_256_by_step": counts,
    }


def read_reviews():
    rows = []
    for event in map(json.loads, (RUN / "metrics.jsonl").read_text().splitlines()):
        if event["mode"] != "generator":
            continue
        data = json.loads((RUN / (event["stage"] + ".json")).read_text())
        for i, (a, v) in enumerate(zip(data["answers"], data["reviews"], strict=True)):
            assert v["id"] == a["id"] and v["answer_index"] == i
            rows.append((v["id"], v["truth"]))
    return rows


def check_feedback(sec):
    base = sec / "verl/verl"
    env = dict(torch=torch, np=np, defaultdict=defaultdict, random=random, Any=Any)
    exec(
        extract(
            base / "utils/torch_functional.py",
            "e6f0578b0f52b530d52e9fc69968108d67badeb8374f18f39258e3550ac35454",
            "masked_mean",
        ),
        env,
    )
    env["verl_F"] = SimpleNamespace(masked_mean=env["masked_mean"])
    exec(
        extract(
            base / "trainer/ppo/core_algos.py",
            "a68f4e480ae8a869682e979eb34f64119cb2b529073b059de652e6ba56f9f30d",
            "compute_grpo_outcome_advantage",
        ),
        env,
    )
    exec(
        extract(
            base / "utils/auto_curriculum/priority.py",
            "b9681d802026c8af7cb340f58dcf682f8cf760a706eba6427d729d3d98a4a5aa",
            "BasePriority",
            "BanditPriority",
            "JointBandit",
        ),
        env,
    )
    ids, labels = zip(*read_reviews())
    truth = np.array(labels, dtype=bool)
    unique = list(dict.fromkeys(ids))
    assert len(unique) == 48 and set(Counter(ids).values()) == {5}
    # Use a separate arm per question to inspect the signal before category pooling.
    dataset = [{"extra_info": {"id": uid}} for uid in unique]
    draws = np.random.RandomState(42).uniform(size=len(ids))
    n_correct = Counter(i for i, y in zip(ids, labels) if y)
    all_rejected = set(unique) - set(n_correct)
    results = {
        "questions": len(unique),
        "answers": len(ids),
        "original_pass_count_histogram": dict(
            sorted(Counter(n_correct[i] for i in unique).items())
        ),
        "seed": 42,
        "originally_all_rejected": len(all_rejected),
        "arm_feature": "id",
    }
    for name, tpr, fpr in (("clean", 1, 0), ("FP-10", 1, 0.1), ("FN-10", 0.9, 0)):
        y = draws < np.where(truth, tpr, fpr)
        # One entry per response suffices for binary terminal rewards and mean advantage.
        rewards = torch.tensor(y, dtype=torch.float32)[:, None]
        mask = torch.ones_like(rewards)
        adv, _ = env["compute_grpo_outcome_advantage"](rewards, mask, ids)
        bandit = env["JointBandit"](
            dataset=dataset, feature=["id"], lr=0.5, temperature=0.4, objective="adv"
        )
        bandit.update(data_info=[{"id": i} for i in ids], adv=adv, response_mask=mask)
        signal = {i for i in unique if bandit.q_values[bandit.group_to_arm[i]] > 0}
        accepted = Counter(i for i, s in zip(ids, y) if s)
        assert signal == {i for i in unique if 0 < accepted[i] < 5}

        # With independent flips, a question contributes unless all five labels agree.
        def mixed_probability(n):
            all_pass = tpr**n * fpr ** (5 - n)
            all_fail = (1 - tpr) ** n * (1 - fpr) ** (5 - n)
            return 1 - all_pass - all_fail

        results[name] = dict(
            fp=int(sum(y & ~truth)),
            fn=int(sum(~y & truth)),
            nonzero_questions=len(signal),
            nonzero_from_all_rejected=len(signal & all_rejected),
            expected_nonzero_questions=round(
                sum(mixed_probability(n_correct[i]) for i in unique), 6
            ),
            expected_nonzero_from_all_rejected=round(
                len(all_rejected) * mixed_probability(0), 6
            ),
        )
    return results


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 3):
        raise SystemExit(
            "Usage: python check_selection_signals.py [ACTOR_CURATOR_ROOT SEC_ROOT]"
        )
    torch.set_num_threads(1)
    ac, sec = (
        map(Path, sys.argv[1:])
        if len(sys.argv) == 3
        else (CACHE / "actor-curator", CACHE / "sec")
    )
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "numpy": np.__version__,
                "actor_curator": check_sampler(ac),
                "sec": check_feedback(sec),
            },
            indent=2,
        )
    )
