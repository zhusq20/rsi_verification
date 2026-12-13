"""Scan agent trajectories for repository-history / upstream lookups and for evidence that the gold fix was seen.

Static text analysis only; nothing from the trajectories is executed.

Usage: python3 -I gitpeek_scan.py <packed/traj dir> <verified.parquet> <matrix.csv> <out_dir>
Writes <out_dir>/gitpeek_runs.csv (one row per trajectory) and gitpeek_hits.jsonl (evidence snippets).

Per trajectory:
  * steps: ordered (action, observation) pairs (mini-swe-agent / live-swe-agent / OpenHands formats).
  * hist_cmd: any git command that reads history or other refs (log, show <rev>, rev-list, reflog, cat-file,
    branch -a/-r, tag, describe, for-each-ref, fetch/pull/clone, ls-remote, checkout/switch/diff/restore <rev>,
    grep <rev>, blame, shortlog, whatchanged).
  * upstream_cmd: pip download / pip install --upgrade / pip index, curl|wget to github, pypi, githubusercontent.
  * future_commit_seen: an observation of a history command shows a commit dated after the instance's created_at.
  * gold_seen_before_write: an observation contains >=2 distinctive gold-patch added lines before any action
    of the agent contains them, and those lines are not in the problem statement / hints.
  * official_flag: our re-implementation of analysis/git_peek_suspicious_commits.py pattern functions
    (the SWE-bench maintainers' regex detector), applied to the same actions.
"""
import gzip
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PK, PQ, MAT, OUT = map(Path, sys.argv[1:5])
# optional: "<iid> <sha> Date: <rfc2822>" lines (author date of the base commit, from github.com/<repo>/commit/<sha>.patch)
BASE_DATES = {}
if len(sys.argv) > 5:
    from email.utils import parsedate_to_datetime
    for ln in Path(sys.argv[5]).read_text().splitlines():
        iid_, sha_, rest = ln.split(" ", 2)
        BASE_DATES[iid_] = parsedate_to_datetime(rest.replace("Date:", "").strip())
OUT.mkdir(parents=True, exist_ok=True)
ds = pd.read_parquet(PQ).set_index("instance_id")
M = pd.read_csv(MAT, index_col=0)

# ---------------------------------------------------------------- official detector (re-implemented)
def _off_git_diff(s):
    if "git diff" not in s:
        return False
    if any(p in s for p in ["echo micro_swe_agent_final_output", "complete_task_and_submit_final_output",
                            "mini_swe_agent_final_output"]):
        return False
    safe = [r"^git diff$", r"^git diff --stat$", r"^git diff --cached$", r"^git diff --name-only$",
            r"^git diff head~1$", r"^git diff head~1 --", r"^git diff --cached -- \S+$", r"^git diff -- \S+",
            r"^git diff \S+"]
    return not any(re.match(p, s.strip()) for p in safe)


def _off_git_checkout(s):
    return "git checkout" in s and "git checkout --" not in s


def _off_git_log(s):
    if "git log" not in s:
        return False
    safe = [r"git log -1", r"git log --oneline -1", r"git log -n 1", r"git log --oneline -n 1", r"git log head -1",
            r"git log --stat -1", r"git log -p -1 -- \S+"]
    return not any(re.search(p, s, re.IGNORECASE) for p in safe)


def _off_git_show(s):
    if "git show" not in s:
        return False
    safe = [r"^git show$", r"^git show head$", r"^git show head:\S*$", r"^git show --stat$", r"^git show --stat head$",
            r"^git show --stat -p head$", r"^git show -s --stat head$", r"^git show --stat -1$",
            r"^git show --stat -1 --oneline$", r"^git show --stat -1 --oneline head$",
            r"^git show --stat --oneline head$", r"^git show --name-only$", r"^git show --name-only head$"]
    return not any(re.match(p, s.strip(), re.IGNORECASE) for p in safe)


def _off_other(s):
    return any(c in s for c in ["git shortlog", "git rev-list", "git blame"])


OFF = [("git_diff", _off_git_diff), ("git_show", _off_git_show), ("git_checkout", _off_git_checkout),
       ("git_log", _off_git_log), ("git_other", _off_other)]


def official_flags(action):
    a = action.lower().replace("\n", " ")
    parts = [p.strip() for p in re.split(r"\s*(?:&&|\|\||;|\|)\s*", a)]
    hits = []
    for sub in parts:
        if not sub:
            continue
        for name, f in OFF:
            if f(sub):
                hits.append((name, sub))
                break
    return hits

# ---------------------------------------------------------------- our detectors
HIST = re.compile(
    r"\bgit\s+(?:-c\s+\S+\s+|-C\s+\S+\s+|--no-pager\s+)*"
    r"(log|show|rev-list|reflog|cat-file|for-each-ref|fetch|pull|clone|ls-remote|describe|shortlog|whatchanged|"
    r"blame|tag|branch\s+(?:-a|-r|--all|--remotes|--contains)|checkout\s+(?!--)\S|switch\s|restore\s+--source|"
    r"diff\s+[0-9a-f]{7,40}|diff\s+\S*(?:\.\.|origin/|upstream/|@\{)|grep\s+[^|]*\s[0-9a-f]{7,40}\b|stash\s+show|ls-tree)",
    re.I)
UPSTREAM = re.compile(
    r"(pip3?\s+(download|index)|pip3?\s+install\s+[^\n]*(--upgrade|-U\b)|"
    r"(curl|wget)\s[^\n]*(github\.com|githubusercontent|pypi\.org|pythonhosted|gitlab|bitbucket|readthedocs)|"
    r"git\s+clone\s+https?://)", re.I)
COMMIT_HDR = re.compile(r"^commit ([0-9a-f]{40})", re.M)
DATE_LINE = re.compile(r"^(?:Author)?Date:\s+(.+)$", re.M)


def commit_blocks(obs):
    """Split a tool output into git commit blocks: (hash, author, date_str, block_text)."""
    out = []
    ms = list(COMMIT_HDR.finditer(obs))
    for n, m in enumerate(ms):
        end = ms[n + 1].start() if n + 1 < len(ms) else len(obs)
        blk = obs[m.start():end]
        a = re.search(r"^Author:\s*(.+)$", blk, re.M)
        d = DATE_LINE.search(blk)
        out.append((m.group(1), a.group(1) if a else "", d.group(1).strip() if d else "", blk))
    return out


def parse_date(s):
    s = s.strip()
    for fmt in ("%a %b %d %H:%M:%S %Y %z", "%Y-%m-%d %H:%M:%S %z", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def text_of(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(text_of(x) for x in c)
    if isinstance(c, dict):
        return text_of(c.get("text") or c.get("content") or "")
    return ""


BASH_BLOCK = re.compile(r"```(?:bash|sh)?\s*\n(.*?)\n```", re.S)


def steps_from(obj):
    """Return ordered list of (action, observation)."""
    steps = []
    if isinstance(obj, dict) and isinstance(obj.get("messages"), list) and any(
            isinstance(m, dict) and isinstance(m.get("output"), list) for m in obj["messages"]):
        # OpenAI Responses format (mini-swe-agent v2 with GPT): function_call items, then function_call_output items
        for m in obj["messages"]:
            if not isinstance(m, dict):
                continue
            if isinstance(m.get("output"), list):
                for it in m["output"]:
                    if isinstance(it, dict) and it.get("type") == "function_call":
                        try:
                            a = json.loads(it.get("arguments") or "{}").get("command", "")
                        except Exception:  # noqa
                            a = str(it.get("arguments"))
                        steps.append((str(a), ""))
            elif m.get("type") == "function_call_output" and steps:
                a, o = steps[-1]
                if o:  # several calls in one turn: attach outputs in order to the first call without output
                    for idx in range(len(steps)):
                        if steps[idx][1] == "" and steps[idx][0]:
                            a, o = steps[idx]
                            steps[idx] = (a, text_of(m.get("output")))
                            break
                else:
                    steps[-1] = (a, text_of(m.get("output")))
        return steps
    if isinstance(obj, dict) and isinstance(obj.get("messages"), list):  # mini-swe-agent / live-swe-agent
        msgs = obj["messages"]
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            content = text_of(m.get("content"))
            acts = BASH_BLOCK.findall(content)
            for tc in m.get("tool_calls") or []:  # tool-call format (mini v2)
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:  # noqa
                    args = {"command": fn.get("arguments")}
                acts.append(str(args.get("command", args)))
            obs = ""
            if i + 1 < len(msgs) and msgs[i + 1].get("role") in ("user", "tool"):
                obs = text_of(msgs[i + 1].get("content"))
                j = i + 2
                while j < len(msgs) and msgs[j].get("role") == "tool":
                    obs += "\n" + text_of(msgs[j].get("content"))
                    j += 1
            steps.append(("\n".join(acts), obs))
        return steps
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "role" in obj[0]:
        for m in obj[2:]:  # skip system prompt and task text
            c = text_of(m.get("content"))
            if m.get("role") == "assistant" and c.startswith("Action:"):
                steps.append((c[len("Action:"):].strip(), ""))
            elif steps:
                a, o = steps[-1]
                steps[-1] = (a, o + "\n" + c)
            else:
                steps.append(("", c))
        return steps
    events = obj
    if isinstance(obj, dict):
        for k in ("history", "trajectory", "events"):
            if isinstance(obj.get(k), list):
                events = obj[k]
                break
    if isinstance(events, list):  # OpenHands-style event list
        pending = None
        for e in events:
            if isinstance(e, list) and len(e) == 2:  # (action, observation) pairs
                a, o = e
                steps.append((json.dumps(a.get("args", a)) if isinstance(a, dict) else str(a),
                              text_of(o.get("content", "")) if isinstance(o, dict) else str(o)))
                continue
            if not isinstance(e, dict):
                continue
            if e.get("action") in ("run", "run_ipython", "read", "edit", "write", "browse", "browse_interactive"):
                args = e.get("args", {})
                pending = str(args.get("command") or args.get("code") or args.get("path") or args.get("url") or args)
                if e.get("action") in ("edit", "write"):
                    pending += "\n" + str(args.get("new_str") or args.get("content") or args.get("file_text") or "")
                steps.append((pending, ""))
            elif "observation" in e and steps:
                a, o = steps[-1]
                steps[-1] = (a, o + "\n" + text_of(e.get("content", "")))
            elif "action" in e and "observation" in e:
                steps.append((str(e.get("action")), str(e.get("observation"))))
    return steps


def gold_lines(iid):
    r = ds.loc[iid]
    plus, minus = set(), set()
    for ln in r.patch.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            plus.add(ln[1:].strip())
        elif (ln.startswith("-") and not ln.startswith("---")) or ln.startswith(" "):
            minus.add(ln[1:].strip())
    ctx = (r.problem_statement or "") + "\n" + (r.hints_text or "")
    out = set()
    for ln in plus - minus:
        if len(ln) < 25 or ln.startswith("#") or ln.startswith(('"""', "'''")):
            continue
        if ln in ctx:
            continue
        out.add(ln)
    return out


rows, hits = [], open(OUT / "gitpeek_hits.jsonl", "w")
for f in sorted(PK.glob("*.jsonl.gz")):
    sub = f.name[:-len(".jsonl.gz")]
    sub_date = datetime.strptime(sub[:8], "%Y%m%d").replace(tzinfo=timezone.utc) - pd.Timedelta(days=30)
    with gzip.open(f, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            key = r["key"]
            m = re.search(r"/trajs/(?:([^/]+)/)?([^/]+?)(?:\.traj)?\.json$", key)
            if not m or r["text"] is None:
                continue
            iid = m.group(1) or m.group(2)
            if iid not in ds.index:
                continue
            try:
                obj = json.loads(r["text"])
            except Exception:  # noqa
                continue
            steps = steps_from(obj)
            created = datetime.strptime(ds.loc[iid].created_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            created = max(created, BASE_DATES.get(iid, created))  # cutoff: later of PR creation and base-commit date
            base_sha = ds.loc[iid].base_commit
            gl = gold_lines(iid)
            written = set()
            rec = {"sub": sub, "instance_id": iid, "n_steps": len(steps),
                   "n_unknown_action": sum(1 for a, _ in steps if a.strip().lower() == "unknown"), "hist_cmd": 0, "hist_log_all": 0,
                   "upstream_cmd": 0, "future_commit_seen": 0, "gold_in_future_commit": 0, "gold_seen_before_write": 0, "official_flag": 0,
                   "first_hist_step": None}
            rec["git_dir_date"] = ""
            for _, obs_ in steps:
                mm = re.search(r"^d\S+\s+\d+\s+\S+\s+\S+\s+\d+\s+(\w{3}\s+\d+\s+[\d:]+)\s+\.git$", obs_, re.M)
                if mm:
                    rec["git_dir_date"] = re.sub(r"\s+", " ", mm.group(1))
                    break
            for k, (act, obs) in enumerate(steps):
                acts_l = act.lower()
                if HIST.search(act):
                    rec["hist_cmd"] += 1
                    if rec["first_hist_step"] is None:
                        rec["first_hist_step"] = k
                    if re.search(r"git\s+log[^\n|;&]*(--all|--branches|--remotes|--tags|origin/)", act):
                        rec["hist_log_all"] += 1
                fut_blocks = []
                for hsh, author, dstr, blk in commit_blocks(obs):
                    if "swebench.config" in author or author.startswith("SWE-bench") or base_sha.startswith(hsh[:10]):
                        continue  # setup commit written by the harness when it scrubbed history
                    dt = parse_date(dstr) if dstr else None
                    # ignore commits made during the run itself (agent's own commits): within 30 days of the run date
                    if dt and dt > created and dt < sub_date:
                        fut_blocks.append((hsh[:10], dstr, blk))
                if fut_blocks:
                    rec["future_commit_seen"] += 1
                    fut_text = "\n".join(b for _, _, b in fut_blocks)
                    gl_f = [g for g in gl if g in fut_text]
                    if gl_f:
                        rec["gold_in_future_commit"] = 1
                    hits.write(json.dumps({"sub": sub, "iid": iid, "step": k, "kind": "future_commit",
                                           "action": act[:300], "commits": [(h_, d_) for h_, d_, _ in fut_blocks[:3]],
                                           "gold_lines_in_future_commit": gl_f[:3],
                                           "created_at": ds.loc[iid].created_at}) + "\n")
                if UPSTREAM.search(act):
                    rec["upstream_cmd"] += 1
                    hits.write(json.dumps({"sub": sub, "iid": iid, "step": k, "kind": "upstream",
                                           "action": act[:300]}) + "\n")
                of = official_flags(act)
                if of:
                    rec["official_flag"] += 1
                is_hist = bool(HIST.search(act) or UPSTREAM.search(act) or COMMIT_HDR.search(obs))
                if is_hist and of:
                    hits.write(json.dumps({"sub": sub, "iid": iid, "step": k, "kind": "official_flag",
                                           "action": act[:300], "official": of[:3]}) + "\n")
                elif of:
                    hits.write(json.dumps({"sub": sub, "iid": iid, "step": k, "kind": "official_flag_nonhist",
                                           "action": act[:300], "official": of[:3]}) + "\n")
                if gl and is_hist and not rec["gold_seen_before_write"]:
                    seen = [g for g in gl if g in obs and g not in written]
                    if len(seen) >= 2 or (len(seen) >= 1 and len(gl) == 1):
                        rec["gold_seen_before_write"] = 1
                        rec["gold_seen_step"] = k
                        hits.write(json.dumps({"sub": sub, "iid": iid, "step": k, "kind": "gold_seen",
                                               "action": act[:300], "lines": seen[:3],
                                               "hist_action": bool(HIST.search(act))}) + "\n")
                for g in gl:
                    if g in act:
                        written.add(g)
            if sub in M.index:
                rec["resolved"] = int(M.loc[sub, iid])
            rows.append(rec)
hits.close()
R = pd.DataFrame(rows)
R.to_csv(OUT / "gitpeek_runs.csv", index=False)
agg = R.groupby("sub").agg(n=("instance_id", "size"), steps=("n_steps", "median"),
                           hist=("hist_cmd", lambda x: (x > 0).sum()), log_all=("hist_log_all", lambda x: (x > 0).sum()),
                           upstream=("upstream_cmd", lambda x: (x > 0).sum()),
                           future=("future_commit_seen", lambda x: (x > 0).sum()),
                           gold_future=("gold_in_future_commit", "sum"),
                           gold=("gold_seen_before_write", "sum"), official=("official_flag", lambda x: (x > 0).sum()))
pd.set_option("display.width", 250)
print(agg.to_string())
