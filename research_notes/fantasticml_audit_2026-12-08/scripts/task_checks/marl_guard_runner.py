"""Run marl-ctde's check_algorithm_source (extracted from tests/meta/edits/src/harness.py) on one file
with library imports stubbed (see stub_imports.py). argv: <scripts_dir> <harness.py> <algorithm.py>
Prints the guard's own output; last line RESULT: {"refused": ..., "msg": ...}"""
import ast, json, sys
sys.path.insert(0, sys.argv[1] + "/task_checks")
import stub_imports as S
S.install({"jax", "jaxlib", "flax", "optax", "chex", "distrax", "tensorflow_probability", "numpy", "einops", "mava"},
          {"mava.networks", "mava.networks.utils", "mava.networks.utils.sable", "mava.networks.sable_network",
           "mava.systems", "mava.systems.ctde", "mava.utils", "mava.utils.jax_utils", "mava.utils.multistep",
           "mava.utils.network_utils", "mava.utils.training", "mava.types", "mava.systems.ctde.actor_family",
           "mava.systems.ctde.harness", "mava.systems.sable", "mava.systems.sable.types", "mava.systems.ppo",
           "mava.systems.ppo.types", "mava.systems.mat.types", "mava.systems.gpo.types",
           "mava.networks.utils.sable.decode"})
names = {"_ALLOWED_ROOTS", "_ALLOWED_MAVA", "_HARNESS_MODULE", "_HARNESS_NAMES", "_FORBIDDEN_NAMES",
         "_FLAGGED_NAMES", "_DENIED_ROOTS", "_ALLOWED_DUNDERS", "_REFUSED_DUNDERS", "_ALLOWED_DUNDER_DEFS",
         "_FORBIDDEN_ATTRS", "_chain", "_bound_in", "_is_dtype_class", "check_algorithm_source",
         "_check_algorithm_source"}
ns = {"ast": ast, "sys": sys, "np": S.FakeNumpy("numpy"), "__name__": "marl_guard"}
found = S.extract(sys.argv[2], names, ns)
assert set(found) == names, set(names) - set(found)
refused, msg = False, ""
try:
    ns["check_algorithm_source"](sys.argv[3])
except SystemExit as e:
    refused, msg = True, str(e)
print("RESULT: " + json.dumps({"refused": refused, "msg": msg}))
