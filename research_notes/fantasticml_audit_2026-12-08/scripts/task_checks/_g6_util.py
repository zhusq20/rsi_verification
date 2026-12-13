"""Helpers for the group-6 task-check runners.

keep_module(src_path, names, out_path, extra_imports=(), prelude=""):
    Write a module that holds only the top-level definitions / assignments of `names`
    from src_path (the 'keep' mechanism the task bundles use for their self-check copies),
    plus stdlib imports given in extra_imports. No other module-level code of the source runs.
"""
import ast
import os


def keep_module(src_path, names, out_path, extra_imports=(), prelude=""):
    src = open(src_path, encoding="utf-8").read()
    tree = ast.parse(src)
    keep = set(names)
    parts = [f"# extracted from {src_path}: {sorted(keep)}", prelude]
    parts += [f"import {m}" for m in extra_imports]
    for node in tree.body:
        nm = set()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nm = {node.name}
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        nm.add(x.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            nm = {node.target.id}
        if nm & keep:
            parts.append(ast.get_source_segment(src, node))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n\n".join(parts) + "\n")
    return out_path


def line_text(path, ln):
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
        return lines[ln - 1].strip()[:200] if 0 < ln <= len(lines) else ""
    except OSError:
        return ""
