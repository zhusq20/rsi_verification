import unittest
from types import SimpleNamespace

import torch

from repair import pool_loss, repair_loss, targets


class TestRepair(unittest.TestCase):
    def test_no_audit(self):
        r = dict(
            id="sample",
            sha256="digest",
            pair1="pass",
            pair2="pass",
            stress1="pass",
            stress2="pass",
            extra1="wrong",
            small1="wrong",
        )
        self.assertEqual(list(targets([r])), [("sample", "digest")])
        r["stress2"] = "timeout"
        self.assertEqual(list(targets([r])), [])

    def test_balance(self):
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        pool_loss(x).backward()
        torch.testing.assert_close(x.grad, x.detach().softmax(0))
        self.assertGreater(x.grad[1], x.grad[0])
        self.assertEqual(pool_loss(x, None).item(), 1.5)
        torch.testing.assert_close(pool_loss(x.flip(0)), pool_loss(x))
        torch.testing.assert_close(pool_loss(torch.ones(2)), torch.tensor(1.0))

    def test_backward(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(8, 8)

            def forward(self, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(
                    logits=self.embed(input_ids)[:, -logits_to_keep:]
                )

        model = Tiny()
        loss = repair_loss(model, ([1, 2], [1, 3]), [4, 5])
        loss.backward()
        grad = model.embed.weight.grad
        self.assertTrue(grad.isfinite().all())
        self.assertTrue((grad[[2, 3, 4]].abs().sum(1) > 0).all())
        self.assertEqual(grad[1].abs().sum().item(), 0)
