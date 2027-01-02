"""CPU-only tests for budget accounting and the fresh sampler's input."""

import asyncio
import sys
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from fresh import collect
from length_report import JOBS, WIN, classify, deltas


class LengthTests(unittest.TestCase):
    def test_new_requests_start_at_the_prompt(self):
        calls = []

        async def generate(input_ids, sampling_params, custom_logit_processor):
            calls.append((input_ids, sampling_params["custom_params"]["seed"]))
            self.assertEqual(sampling_params["max_new_tokens"], 4096)
            return {
                "output_ids": [7, 151645],
                "meta_info": {"prompt_tokens": len(input_ids)},
            }

        engine = SimpleNamespace(async_generate=generate)
        tok = SimpleNamespace(decode=lambda ids, **kw: "answer")
        rollout = SimpleNamespace(prompt=lambda tok, q: q["ids"])
        qs = [{"id": str(i), "examples": [], "ids": [13, i]} for i in range(2)]
        with patch.dict(sys.modules, {"rollout": rollout}):
            rows = asyncio.run(collect(engine, tok, "processor", 42, 8, qs))
        self.assertEqual(len(rows), 32)
        for j, (ids, seed) in enumerate(calls):
            self.assertEqual(ids, [13, j // 16])
            self.assertEqual(seed, 42600000 + 128 + j)
            self.assertEqual(rows[j]["slot"], j % 16)

    def test_limits_and_invalid(self):
        for n, stop, mask, expected in [
            (2048, True, WIN, (1, 1, 0, 0, 0)),
            (2049, True, WIN, (0, 1, 1, 1, 0)),
            (4096, True, WIN, (0, 1, 1, 1, 0)),
            (4096, False, "I" * 10, (0, 0, 0, 1, 1)),
            (3060, True, "1" * 9 + "0", (0, 0, 0, 1, 0)),
        ]:
            x = classify({"tokens": [1] * n, "stopped": stop}, mask)
            self.assertEqual(
                tuple(x[k] for k in ("pass2", "pass4", "late", "cut2", "cut4")),
                expected,
            )
        with self.assertRaises(AssertionError):
            classify({"tokens": [1] * 4096, "stopped": False}, WIN)

    def test_paired_effects(self):
        q = {j: {k: Counter(pass2=3, pass4=3, late=0) for k in range(93)} for j in JOBS}
        for v in q[42, "group8"].values():
            v.update(pass4=1, late=1)
        d = deltas(q)
        self.assertEqual(d["group8-rotate/late"]["pooled"], [1 / 32] * 3)
        self.assertEqual(d["pair8-rotate/pass4"]["pooled"], [0] * 3)


if __name__ == "__main__":
    unittest.main()
