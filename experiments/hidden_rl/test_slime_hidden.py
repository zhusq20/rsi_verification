"""Run under slime_env.sh with SLIME_PY. No calls to the live trainer."""

import json
import os
import unittest
from pathlib import Path

import torch
from hidden_data import order
from rollout import prompt
from slime_hidden import policy_loss
from transformers import AutoTokenizer


class AdapterTest(unittest.TestCase):
    def test_loss(self):
        torch.manual_seed(42)
        for advantage in (-1.5, -0.5, 0, 0.5, 1.5):
            x = torch.randn(41, 153, requires_grad=True)
            y = torch.randint(153, (41,))
            old = torch.nn.functional.cross_entropy(x / 0.75, y) * advantage
            new = policy_loss(x, y, advantage)
            torch.testing.assert_close(
                torch.autograd.grad(old, x)[0],
                torch.autograd.grad(new, x)[0],
                rtol=1e-5,
                atol=1e-8,
            )

    def test_prompt(self):
        tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
        ids = [prompt(tok, q) for q in order()[:512]]
        self.assertLessEqual(max(map(len, ids)), 2048)
        if os.getenv("REFERENCE_PROMPTS"):
            self.assertEqual(
                ids, json.loads(Path(os.environ["REFERENCE_PROMPTS"]).read_text())
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_sampling(self):
        from seeded_sampling import ExponentialRace

        race = ExponentialRace()
        params = [dict(seed=42), dict(seed=43)]
        gens = [torch.Generator(device="cuda").manual_seed(i) for i in (42, 43)]
        for batch in [[0, 1], [1], [1, 0]]:
            x = torch.randn(len(batch), 151936, device="cuda")
            noisy = race(x, [params[i] for i in batch])
            for j, i in enumerate(batch):
                ref = torch.softmax(x[j] / 0.75, dim=-1) / torch.empty_like(
                    x[j]
                ).exponential_(generator=gens[i])
                self.assertEqual(noisy[j].argmax().item(), ref.argmax().item())


if __name__ == "__main__":
    unittest.main()
