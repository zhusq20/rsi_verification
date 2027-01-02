"""Deterministic, statement-based inputs and reference implementations for development."""

import importlib
import inspect

REGISTRY = {}


def ints(s):
    return list(map(int, s.split()))


def line(*v):
    return " ".join(map(str, v))


def lines(v):
    return "\n".join(map(lambda x: str(x).rstrip("\n"), v)) + "\n"


def serial(xs):
    """Allocate readable unique names to a fixed sequence of separate inputs."""
    return [(f"case-{j}", str(x).rstrip("\n") + "\n") for j, x in enumerate(xs, 1)]


def group(xs):
    """Serialize inputs with a leading item count."""
    xs = list(xs)
    return str(len(xs)) + "\n" + lines(xs)


def width(xs):
    """Serialize a single array with its length."""
    return str(len(xs)) + "\n" + line(*xs)


def register(key, description, examples, exhausted=""):
    def add(f):
        assert key not in REGISTRY
        REGISTRY[key] = (description, list(examples), f, exhausted)
        return f

    return add


def task(n, *args, **kwargs):
    return register(f"test{n}", *args, **kwargs)


def supplement(n, *args, **kwargs):
    return register(f"train{n}", *args, **kwargs)


def reference(k):
    f = REGISTRY[k][2]
    body = inspect.getsource(f).split("\ndef " + f.__name__ + "(")[-1]
    shared = "\n".join(inspect.getsource(g) for g in (ints, line, lines))
    return (
        "import sys\n"
        + shared
        + "\ndef "
        + f.__name__
        + "("
        + body
        + f"\nprint({f.__name__}(sys.stdin.read()))\n"
    )


def make(panel):
    importlib.import_module("." + panel, __package__)
    prefix = {"original": "test", "supplement": "train"}[panel]
    keys = sorted(k for k in REGISTRY if k.startswith(prefix))
    data = {}
    for k in keys:
        method, examples, solver, empty = REGISTRY[k]
        cases = []
        for name, x in examples:
            x = x.rstrip("\n") + "\n"
            assert x.split()
            y = str(solver(x)).rstrip("\n") + "\n"
            cases.append((name, x, y))
        assert len({v[0] for v in cases}) == len(cases)
        assert len({tuple(v[1].split()) for v in cases}) == len(cases)
        assert cases or empty
        data[k] = cases
    return data
