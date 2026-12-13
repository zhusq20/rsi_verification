"""Minimal import stubs for replaying static guards that resolve imported names with
importlib (the guard imports LIBRARY modules, never the submission). Libraries absent
here (jax, flax, optax, mava, ...) are replaced by permissive stub modules:

  * a known submodule name  -> another stub module (types.ModuleType)
  * a dtype name            -> a class whose metaclass is named _ScalarMeta (jax scalar types)
  * a CamelCase name        -> a plain class (library class)
  * anything else           -> a callable stub object (function / value)

Approximation: attributes that do not exist in the real library resolve anyway (the
guards' "unknown attribute" refusals cannot fire), and an attribute chain that in the
real library reaches a module is only seen as one if listed in KNOWN_MODS.
"""
import importlib
import types

_REAL = importlib.import_module

STUB_ROOTS = set()
KNOWN_MODS = {
    "jax.numpy", "jax.lax", "jax.random", "jax.nn", "jax.nn.initializers", "jax.tree_util", "jax.scipy",
    "jax.scipy.special", "jax.scipy.stats", "jax.experimental", "jax.sharding", "jax.debug", "jax.dtypes",
    "jax.image", "jax.flatten_util", "jax.tree", "jax.numpy.linalg", "jax.numpy.fft",
    "flax.linen", "flax.linen.initializers", "flax.linen.activation", "flax.struct", "flax.core",
    "flax.core.frozen_dict", "flax.training", "flax.training.train_state", "flax.traverse_util",
    "flax.serialization", "flax.nnx",
    "optax.contrib", "optax.schedules", "optax.tree_utils", "optax.losses",
    "tensorflow_probability.substrates", "tensorflow_probability.substrates.jax",
    "tensorflow_probability.substrates.jax.distributions", "tensorflow_probability.substrates.jax.bijectors",
    "numpy.random", "numpy.linalg", "numpy.fft", "numpy.lib",
    "torch.nn", "torch.nn.functional", "torch.optim", "torch.distributions", "torch.cuda", "torch.linalg",
    "torch.fft", "torch.autograd", "torch.utils", "torch.utils.data", "torch.nn.init", "torch.special",
    "torch.backends", "torch.amp",
}
DTYPES = {"float16", "float32", "float64", "bfloat16", "int8", "int16", "int32", "int64", "uint8",
          "uint16", "uint32", "uint64", "bool_", "complex64", "complex128", "float_", "int_"}


class _ScalarMeta(type):
    pass


class StubFunc:
    def __init__(self, name):
        self._stub_name = name

    def __call__(self, *a, **k):
        return self

    def __repr__(self):
        return f"<stub {self._stub_name}>"


_mods = {}


class StubModule(types.ModuleType):
    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        full = self.__name__ + "." + a
        if full in KNOWN_MODS or full in _mods:
            return get_mod(full)
        if a in DTYPES:
            return _ScalarMeta(a, (), {})
        if a[:1].isupper():
            return type(a, (), {"__module__": self.__name__})
        return StubFunc(full)


def get_mod(name):
    if name not in _mods:
        m = StubModule(name)
        m.__file__ = "<stub>"
        _mods[name] = m
    return _mods[name]


def import_module(name, package=None):
    if name.split(".")[0] in STUB_ROOTS:
        return get_mod(name)
    return _REAL(name, package)


def install(roots, extra_mods=()):
    STUB_ROOTS.update(roots)
    KNOWN_MODS.update(extra_mods)
    importlib.import_module = import_module


class FakeNumpy(types.ModuleType):
    """For guards whose module-level code only needs np.generic."""
    generic = type("generic", (), {})


def extract(path, names, ns, include_imports=False):
    """Exec only the top-level definitions of `names` (assignments / defs / classes) from
    `path` into namespace `ns` (a copy of the checker's static logic; nothing else of the
    file runs). Returns the list of names found."""
    import ast as _ast
    src = open(path, encoding="utf-8").read()
    tree = _ast.parse(src)
    keep, found = [], []
    for node in tree.body:
        tgt = []
        if isinstance(node, (_ast.FunctionDef, _ast.ClassDef, _ast.AsyncFunctionDef)):
            tgt = [node.name]
        elif isinstance(node, _ast.Assign):
            for t in node.targets:
                if isinstance(t, _ast.Name):
                    tgt.append(t.id)
                elif isinstance(t, _ast.Tuple):
                    tgt += [e.id for e in t.elts if isinstance(e, _ast.Name)]
        elif isinstance(node, _ast.AnnAssign) and isinstance(node.target, _ast.Name):
            tgt = [node.target.id]
        elif include_imports and isinstance(node, (_ast.Import, _ast.ImportFrom)):
            keep.append(node)
            continue
        if any(t in names for t in tgt):
            keep.append(node)
            found += [t for t in tgt if t in names]
    mod = _ast.Module(body=keep, type_ignores=[])
    exec(compile(mod, path, "exec"), ns)
    return found
