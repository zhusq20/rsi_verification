"""Supplement to the 85-task request frame. Never register tasks in the original set."""

from importlib import import_module
from pathlib import Path
from random import Random
from legal_cases import Check, ints as ints, lines as lines

REGISTRY = {}


def task(ident, reason, inputs):
    def use(f):
        key = "train" + str(ident)
        assert key not in REGISTRY
        REGISTRY[key] = Check(reason, list(inputs), f)
        return f

    return use


def draw(ident):
    return Random("full-bank-v1-" + str(ident))


def cases(*seq):
    return [lines(a) for a in seq]


def arrays(seq):
    return [lines(len(a), list(a)) for a in seq]


def load():
    for p in sorted(Path(__file__).parent.glob("block_*.py")):
        import_module("." + p.stem, __name__)
    return REGISTRY
