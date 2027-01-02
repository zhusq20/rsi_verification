"""Supplemental statement-based tests for the two new scoring replications."""

from legal_cases import Check

REGISTRY: dict[str, Check] = {}


def task(key, reason, inputs):
    def add(f):
        assert key not in REGISTRY
        REGISTRY[key] = Check(reason, list(inputs), f)
        return f

    return add
