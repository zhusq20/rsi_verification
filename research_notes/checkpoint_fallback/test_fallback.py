from itertools import product
import unittest

from fallback import solve


class TestFallback(unittest.TestCase):
    def test_all_outcomes(self):
        for primary, secondary in product([True, False], repeat=2):
            calls = []

            def generate(name):
                calls.append(name)
                return name

            outcome = solve(
                lambda: generate("S"),
                lambda: generate("A"),
                {"S": primary, "A": secondary}.__getitem__,
            )
            self.assertEqual(calls, ["S"] if primary else ["S", "A"])
            self.assertEqual(outcome, "A" if secondary and not primary else "S")
