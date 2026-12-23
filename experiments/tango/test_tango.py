import asyncio
import sys
import unittest
from argparse import Namespace
from unittest.mock import patch
from types import SimpleNamespace

from slime.utils.types import Sample
from core import normalize, feedback, grade, summary
from tango_rollout import generate


class TangoTest(unittest.TestCase):
    def test_counterfactual_label_does_not_change_solver_reward(self):
        s = Sample(response=r"\boxed{2}")
        votes = [Sample(response=x) for x in ("No", "Yes", "Yes", "?")]
        feedback(s, votes, "2")
        self.assertEqual((s.reward, [v.reward for v in votes]), (0.5, [0, 1, 1, 0]))
        self.assertEqual(summary([s])["fn"], 1)
        self.assertEqual(summary([s])["invalid"], 1)
        feedback(s, votes, "3")
        self.assertEqual((s.reward, [v.reward for v in votes]), (0.5, [1, 0, 0, 0]))
        self.assertEqual(summary([s])["fp"], 2)
        feedback(s, [Sample(response="No")], "2")
        self.assertEqual(s.reward, 0.0)

    def test_grouping(self):
        s = [
            Sample(policy_name="verifier", group_index=i % 2, reward=r)
            for i, r in enumerate([1.0, 1.0, 0.0, 1.0])
        ]
        _, adv = normalize(None, s)
        self.assertEqual(adv[1], 0.0)
        self.assertGreater(adv[0], 0.0)
        self.assertEqual(adv[0], -adv[2])
        with self.assertRaises(ValueError):
            normalize(None, s[:1])
        with self.assertRaises(ValueError):
            normalize(None, s + [Sample(policy_name="generator")])

    def test_grading(self):
        self.assertTrue(grade("0.5", r"\boxed{3} then \boxed{\frac{1}{2}}"))
        self.assertFalse(grade("42", r"\boxed{42"))
        self.assertFalse(grade("42", "Unfinished work 42"))

    def test_native_routing(self):
        # Stand in for SGLang transport only. Exercise upstream Sample contract.
        replies = iter([r"\boxed{7}", "Yes", "No", "Yes", "No"])

        async def request(ctx, prompt, key):
            self.assertNotIn("SECRET_LABEL", prompt)
            self.assertEqual(
                ctx.sampling_params["max_new_tokens"], 32 if key == "generator" else 1
            )
            return Sample(
                policy_name=key,
                response=next(replies),
                response_length=1,
                status=Sample.Status.COMPLETED,
            )

        args = Namespace(
            sglang_model_routers={"generator": 1, "verifier": 2},
            hf_checkpoint="unused",
            n_samples_per_prompt=4,
        )
        sample = Sample(index=18, group_index=4, prompt="3+4?", label="SECRET_LABEL")
        module = "examples.multi_policy_generator_verifier.agent_system"
        with (
            patch.dict(
                sys.modules, {module: SimpleNamespace(generate_response=request)}
            ),
            patch("tango_rollout.tokenizer") as tok,
        ):
            tok.return_value.apply_chat_template.side_effect = lambda m, **kw: str(m)
            out = asyncio.run(generate(args, sample, {"max_new_tokens": 32}))
        self.assertEqual([s.group_id for s in out], [18] * 5)
        self.assertEqual([s.group_index for s in out], [4, 18, 18, 18, 18])
        self.assertEqual([s.reward for s in out], [0.5, 0.0, 1.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
