"""install(oracle_json): put name-only stub modules numpy / torch / torch.nn / torch.nn.functional into sys.modules.
Each torch / F attribute named in the oracle is a ModuleType (if it was a module) or a plain sentinel object.
For checkers that consult torch only as a namespace oracle; nothing here can compute."""
import json
import sys
import types


class _Sentinel:
    """Non-module stub member: callable; used as a decorator factory it returns the function unchanged."""
    def __call__(self, *a, **k):
        if len(a) == 1 and not k and callable(a[0]) and not isinstance(a[0], _Sentinel):
            return a[0]
        return _Sentinel()


def install(oracle_path):
    d = json.load(open(oracle_path))
    np = types.ModuleType("numpy")
    torch = types.ModuleType("torch"); torch.__version__ = "stub(" + d["version"] + ")"
    nn = types.ModuleType("torch.nn"); F = types.ModuleType("torch.nn.functional")
    for name, is_mod in d["torch"].items():
        if name.startswith("__"):
            continue
        setattr(torch, name, types.ModuleType("torch." + name) if is_mod else _Sentinel())
    for name, is_mod in d["F"].items():
        if name.startswith("__"):
            continue
        setattr(F, name, types.ModuleType("F." + name) if is_mod else _Sentinel())
    torch.nn = nn; nn.functional = F
    sys.modules.update({"numpy": np, "torch": torch, "torch.nn": nn, "torch.nn.functional": F})
