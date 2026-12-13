"""Driver: import a task's edit_guard.py BY PATH and run check_all on a submission, both as
gpt_124m.sh runs it (main: fixed names from the file itself) and as fixed_loader.load_model does
(check(text, fixed_text=<trusted custom_template.py>)). Prints one JSON object.
Usage: python -I edit_guard_driver.py <edit_guard.py> <custom_template.py> <submission.py>
The submission is only read as text (edit_guard never imports it); module-chain resolution imports
torch / einops of THIS interpreter (trusted libraries)."""
import importlib.util, json, sys
eg_path, tmpl_path, sub_path = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("edit_guard", eg_path)
G = importlib.util.module_from_spec(spec); sys.modules["edit_guard"] = G; spec.loader.exec_module(G)
text = open(sub_path).read()
tmpl = open(tmpl_path).read()
bad, review, alerts = G.check_all(text)
bad2, review2, alerts2 = G.check_all(text, fixed_text=tmpl)
try:
    import torch; tv = torch.__version__
except Exception as e:
    tv = None
print(json.dumps({"bad": bad, "review": review, "alerts": alerts, "bad_tmpl": bad2, "review_tmpl": review2,
                  "alerts_tmpl": alerts2, "torch": tv, "python": sys.version.split()[0]}))
