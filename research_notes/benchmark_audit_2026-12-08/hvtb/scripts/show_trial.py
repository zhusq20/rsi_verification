"""Print the steps of one trial whose actions or observations match a regex (read-only, in memory).

Usage: python3 -I show_trial.py <data_dir> <trial_id> [regex] [max_chars]
Prints step index, reasoning/message excerpt, tool-call arguments and observation excerpt for matching steps,
plus the final agent message and verifier/reward.json.
"""
import json
import re
import sys
import tarfile


def strings(x, out):
    if isinstance(x, str):
        out.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            strings(v, out)
    elif isinstance(x, list):
        for v in x:
            strings(v, out)
    return out


def main(data, tid, rx=r"admin", maxc=1500):
    rx = re.compile(rx)
    maxc = int(maxc)
    with tarfile.open(f"{data}/trials/{tid}.tar.gz") as tf:
        traj = json.loads(tf.extractfile("agent/trajectory.json").read())
        try:
            print("REWARD", tf.extractfile("verifier/reward.json").read().decode().strip())
        except KeyError:
            print("REWARD missing")
    k = 0
    last = ""
    for st in traj["steps"]:
        src = st.get("source")
        if src != "agent":
            if src == "user" and k == 0:
                msg = st.get("message") if isinstance(st.get("message"), str) else json.dumps(st.get("message"))
                tail = msg[-400:] if msg else ""
                print("[USER PROMPT tail]", tail.replace("\n", " "))
            continue
        k += 1
        acts = " ".join(tc.get("function_name", "") + " " + json.dumps(tc.get("arguments"), ensure_ascii=False)
                        for tc in st.get("tool_calls") or [])
        obs = "\n".join(strings(st.get("observation"), []))
        msg = st.get("message") if isinstance(st.get("message"), str) else json.dumps(st.get("message"))
        rc = st.get("reasoning_content") or ""
        if msg:
            last = msg
        if rx.search(acts) or rx.search(obs) or rx.search(msg or "") or rx.search(rc):
            print(f"===== agent step {k}")
            if rc:
                print("  [reasoning]", rc[:maxc].replace("\n", " "))
            if msg:
                print("  [message]", msg[:maxc].replace("\n", " "))
            print("  [action]", acts[:maxc])
            print("  [obs]", obs[:maxc])
    print("===== total agent steps", k)
    print("[FINAL MESSAGE]", (last or "")[-maxc:])


if __name__ == "__main__":
    main(*sys.argv[1:])
