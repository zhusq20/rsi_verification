"""Independent inputs and expected outputs for every task in the recovery audit."""

from . import numbers as n, graphs as g, strings as s
from rare_inputs import blackboard_cases

MAKERS = {
    291: n.idols,
    321: n.pairs,
    724: lambda: n.bags(True),
    1062: blackboard_cases,
    1527: lambda: n.bags(False),
    1658: s.digits,
    1950: n.cakes,
    2065: n.ratios,
    2154: s.trees,
    2189: n.angles,
    2221: n.cards,
    2283: n.boxes,
    2457: g.intervals,
    2658: g.reversal,
    3360: s.game,
    3385: g.transport,
    3418: g.paths_even,
    3657: s.palindromes,
    3989: n.bottles,
    4030: n.buttons,
    4514: g.hopscotch,
}


def proposed():
    data = {}
    for q, make in MAKERS.items():
        cases = list(make())
        assert cases and len(cases) == len(set(name for name, x, y in cases)) == len(
            set(x for name, x, y in cases)
        )
        assert all(
            x.endswith("\n") and 0 < len(y.encode()) < 2**20 and y.endswith("\n")
            for _, x, y in cases
        )
        data["train" + str(q)] = cases
    return data
