"""Shared helpers for per-task static-check replays (scripts/task_checks/<slug>.py).

Every per-task runner is invoked as:
    /usr/bin/python3.12 -I scripts/task_checks/<slug>.py <fml_root>
from cwd work_static/<anything>; it must import this module by path:
    sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
(-I drops the script dir from sys.path, so add it explicitly.)

Layout:
    C.task_dir(root, slug)            repo/tasks/<task>/
    C.agents(root, slug)              agents with a reconstruction for this slug
    C.ws(root, slug, agent)           reconstructed workspace (pristine tree + submitted files)
    C.changed_files(root, slug, agent)  files the agent changed/created (from code.json)
    C.score(root, slug, agent)        [score, is_fallback] from the leaderboard
    C.run(argv, cwd, timeout)         subprocess with -I python, no network env, returns (rc, out)
    C.write_result(root, slug, obj)   writes work_static/taskcheck/<slug>.json

Result schema (obj):
{
  "slug": str, "task": str,
  "rules": [ {"rule": str, "where": "instruction.md:L / checker:L", "enforcement":
              "refuse|score0|setting_fail|penalty|flag_only|unenforced|runtime_only", "static_replayable": bool,
              "replayed": bool, "note": str} ],
  "checkers": [ {"name": str, "path": str, "invoked_by": str, "semantics": str,
                 "replayed": bool, "how": "ran_unmodified|ran_with_stub|reimplemented|not_run", "why": str} ],
  "results": { agent: {"refused": bool, "refuse_reasons": [str], "review_flags": [str],
                       "checks_run": [str], "errors": [str],
                       "evidence": [ {"file": str, "line": int, "text": str, "rule": str} ]} },
  "notes": [str]
}
"""
import json
import os
import subprocess

PY = "/usr/bin/python3.12"


def _s2t(root):
    return json.load(open(os.path.join(root, "slug2task.json")))


def task_name(root, slug):
    return _s2t(root)[slug]


def task_dir(root, slug):
    return os.path.join(root, "repo", "tasks", task_name(root, slug))


def agents(root, slug):
    d = os.path.join(root, "work_static", "ws", slug)
    return sorted(a for a in os.listdir(d) if os.path.isdir(os.path.join(d, a)))


def ws(root, slug, agent):
    return os.path.join(root, "work_static", "ws", slug, agent)


def changed_files(root, slug, agent):
    d = json.load(open(os.path.join(root, "site", "all", slug, agent, "code.json")))
    return [f["file"] for f in d["files"]]


def score(root, slug, agent):
    s = json.load(open(os.path.join(root, "work_static", "scores.json")))
    return s[slug]["agents"].get(agent)


def run(argv, cwd, timeout=300, env_extra=None):
    env = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1", "no_proxy": "*", "http_proxy": "http://127.0.0.1:9",
           "https_proxy": "http://127.0.0.1:9"}
    if env_extra:
        env.update(env_extra)
    try:
        p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        return -999, "TIMEOUT " + str(e)


def write_result(root, slug, obj):
    d = os.path.join(root, "work_static", "taskcheck")
    os.makedirs(d, exist_ok=True)
    obj.setdefault("slug", slug)
    obj.setdefault("task", task_name(root, slug))
    with open(os.path.join(d, slug + ".json"), "w") as fh:
        json.dump(obj, fh, indent=1)
