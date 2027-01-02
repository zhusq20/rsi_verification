"""The four status classes exhaust every nested binary labeling pattern."""

from itertools import product
import pytest
from credit_direction import FLOW, NUMBERS, transfer
from verification.direction import account
from rare_inputs import cases


def test_every_advantage_change():
    for seq in product(range(4), repeat=4):
        p, b, y = [sum(s >= i for s in seq) for i in (1, 2, 3)]
        calculated = transfer(p, b, y)
        independent = account(seq)
        for key in (*FLOW, *NUMBERS):
            assert calculated[key] == pytest.approx(independent[key], abs=1e-12)
    assert transfer(4, 0, 0)["removed"] == 0
    assert transfer(4, 4, 4)["verified"] == 0
    assert transfer(4, 1, 1)["verified"] == pytest.approx(1.5, abs=4e-6)


def test_larger_cases_fit():
    d = cases()
    assert len(d) == 4 and sum(map(len, d.values())) == 23
