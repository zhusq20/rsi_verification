"""Statement-only cases for newly eligible questions in the sampling audit."""

from legal_cases import Check

REGISTRY: dict[str, Check] = {}
VALIDATORS = {}
EXHAUSTED = set()


def task(n, reason, inputs):
    def save_method(fn):
        k = f"test{n}" if isinstance(n, int) else n
        assert k not in REGISTRY
        REGISTRY[k] = Check(reason, list(inputs), fn)
        return fn

    return save_method
