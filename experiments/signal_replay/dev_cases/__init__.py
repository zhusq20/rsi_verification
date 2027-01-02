"""Additional small task-specific checks for all development questions with a pass."""

from legal_cases import Check, lines as lines, ints as ints
from random import Random

REGISTRY: dict[str, Check] = {}


def task(key, reason, inputs):
    def decorate(f):
        k = f"test{key}" if isinstance(key, int) else key
        assert k not in REGISTRY
        REGISTRY[k] = Check(reason, list(inputs), f)
        return f

    return decorate


def supplement(k, reason, inputs):
    return task("train" + str(k), reason, inputs)


def singles(*v):
    return [lines(a) for a in v]


def batches(seq):
    return [lines(len(seq), *seq)] + [lines(1, s) for s in seq]


def rng(k):
    return Random("signal-legal/" + str(k))


def load():
    from . import original_a  # noqa: F401

    from . import original_b  # noqa: F401

    from . import original_c  # noqa: F401

    from . import original_d  # noqa: F401

    from . import original_e  # noqa: F401

    from . import supplement_a  # noqa: F401

    from . import supplement_b  # noqa: F401

    from . import supplement_c  # noqa: F401

    from . import supplement_d  # noqa: F401

    from . import supplement_e  # noqa: F401

    return REGISTRY
