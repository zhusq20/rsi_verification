"""Small legal instances for the 85 tasks with exact historical matches on fixed A."""

from dataclasses import dataclass
from typing import Callable


@dataclass
class Check:
    reason: str
    inputs: list[str]
    answer: Callable


REGISTRY: dict[int, Check] = {}


def line(x):
    if isinstance(x, (tuple, list)):
        return " ".join(map(str, x))
    return str(x)


def lines(*items):
    return "\n".join(line(x) for x in items) + "\n"


def ints(x):
    return list(map(int, x.split()))


def record(ids, reason, inputs):
    instances = list(inputs)

    def decorate(f):
        for code in ids if isinstance(ids, tuple) else (ids,):
            assert code not in REGISTRY
            REGISTRY[code] = Check(reason, instances, f)
        return f

    return decorate


def load_all():
    from . import pairs, extra_a, extra_b, extra_c, extra_d  # noqa: F401

    return REGISTRY
