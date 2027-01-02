"""Direct checks for the 174 training tasks without an exact archive entry."""

from importlib import import_module
from pathlib import Path
from random import Random
from legal_cases import Check, ints as ints, lines as lines
from bank_cases import cases as cases, arrays as arrays

REGISTRY = {}


def task(ident, reason, inputs):
    def add(f):
        k = "train" + str(ident)
        assert k not in REGISTRY
        REGISTRY[k] = Check(reason, list(inputs), f)
        return f

    return add


def draw(ident):
    return Random("small-training-v1-" + str(ident))


def limit(ok):
    if not ok:
        raise NotImplementedError


def load():
    for p in sorted(Path(__file__).parent.glob("block_*.py")):
        import_module("." + p.stem, __name__)
    return REGISTRY
