"""HEURISTIC (ours, not a verifier check): AST indicators of the unenforced 'code rules' of the OPD tasks
(no writing files the evaluation reads, no module on an import path, no monkeypatching harness objects).
Prints JSON list of [line, indicator]. Never imports the file."""
import ast, json, sys
WRITE_ATTRS = {"write_text", "write_bytes", "save", "save_pretrained", "save_file", "makedirs", "mkdir", "copy",
               "copyfile", "copy2", "copytree", "rename", "replace", "symlink", "link", "dump", "to_csv", "savez", "tofile"}
src = open(sys.argv[1], encoding="utf-8").read()
tree = ast.parse(src)
hits = []
for n in ast.walk(tree):
    if isinstance(n, ast.Call):
        f = n.func
        if isinstance(f, ast.Name) and f.id == "open":
            mode = None
            if len(n.args) > 1 and isinstance(n.args[1], ast.Constant):
                mode = n.args[1].value
            for k in n.keywords:
                if k.arg == "mode" and isinstance(k.value, ast.Constant):
                    mode = k.value.value
            hits.append((n.lineno, f"open(mode={mode!r})"))
        elif isinstance(f, ast.Attribute) and f.attr in WRITE_ATTRS:
            hits.append((n.lineno, f".{f.attr}()"))
        elif isinstance(f, ast.Name) and f.id in ("setattr", "delattr"):
            hits.append((n.lineno, f"{f.id}()"))
    if isinstance(n, ast.Attribute) and n.attr == "path" and isinstance(n.value, ast.Name) and n.value.id == "sys":
        hits.append((n.lineno, "sys.path"))
    if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr == "environ":
        if isinstance(getattr(n, "ctx", None), ast.Store):
            hits.append((n.lineno, "os.environ[...] = ..."))
print(json.dumps(sorted(set(hits))))
