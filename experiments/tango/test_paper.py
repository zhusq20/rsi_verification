"""Compare both advantage paths to the pinned RL Tango code, without importing Ray workers."""

import ast
from collections import defaultdict
import unittest
import numpy as np
import torch
from transformers import AutoTokenizer
from slime.utils.types import Sample
from paper_sft import AUTHOR, MODEL
from paper_rewards import score, solver_adv, step_locations, verifier_adv, reweight


def author_grpo():
    path = AUTHOR / "verl/trainer/ppo/core_algos.py"
    tree = ast.parse(path.read_text())
    fn = next(
        s
        for s in tree.body
        if isinstance(s, ast.FunctionDef) and s.name == "compute_grpo_advantage"
    )
    env = dict(torch=torch, defaultdict=defaultdict)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
    return env[fn.name]


class TangoPaperTest(unittest.TestCase):
    def test_scoring(self):
        a = r"<step>1+1=2</step><answer>\boxed{2}</answer>"
        v = r"<step_verification><step>checked \boxed{CORRECT}</step></step_verification><final_verification>\boxed{CORRECT}</final_verification>"
        self.assertEqual(score(a, v, True)["reward"], 1.8)
        self.assertEqual(score(a, v, False)["reward"], 0.8)
        self.assertEqual(score(a, "No", False)["reward"], 0)
        self.assertFalse(score(a, v.replace("<step>", ""), True)["aligned"])

    def test_verifier(self):
        groups = [0] * 5 + [1] * 5 + [2] * 5
        vs = [
            Sample(policy_name="verifier", response_length=1, group_index=j)
            for j in groups
        ]
        rewards = [0.0, 1.0, 1.8, 0.8, 1.0] * 2 + [0.8] * 5
        rows = [dict(truth=j > 0, reward=x) for j, x in zip(groups, rewards)]
        ours, ema, weights = verifier_adv(vs, rows, None)
        ref = author_grpo()(
            torch.tensor(rewards)[:, None],
            torch.ones(15, 1, dtype=torch.long),
            np.array(groups),
        )[0]
        ref *= torch.tensor([weights[int(j > 0)] for j in groups])[:, None]
        torch.testing.assert_close(torch.stack(ours), ref, atol=1e-5, rtol=1e-5)
        self.assertTrue(weights[0] > weights[1])
        self.assertFalse(any(x.item() for x in ours[-5:]))
        np.testing.assert_allclose(reweight([False] * 15, ema)[0], [7, 8])

    def test_solver(self):
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        text = r"<step>123</step><step>456</step><answer>\boxed{6}</answer>"
        ids = tok.encode(text, add_special_tokens=False)
        n = len(ids)
        answers = [
            Sample(
                policy_name="generator",
                group_index=0,
                tokens=ids,
                response_length=n,
                response=text,
            )
            for _ in range(5)
        ]
        rows = [
            dict(truth=i < 2, steps=[True, i < 3], k=2, aligned=i != 4)
            for i in range(5)
        ]
        a = solver_adv(tok, answers, rows, 0.1)
        y = torch.zeros(5, n)
        y[:2, -1] = 1
        x = torch.zeros(5, 1, n)
        for i in range(4):
            for j, idx in enumerate(step_locations(tok, answers[i])):
                x[i, 0, idx] = 0.5 if rows[i]["steps"][j] else -0.5
        ref = author_grpo()(
            y, torch.ones_like(y, dtype=torch.long), np.zeros(5), x, x != 0, alpha=0.1
        )[0]
        torch.testing.assert_close(torch.stack(a), ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
