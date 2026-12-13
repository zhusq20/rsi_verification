"""Fetch the HVTB job/trial index from the public Harbor hub API (anonymous, read-only).

Usage: python3 -I fetch_index.py <out_dir>
Writes <out_dir>/jobs.json and <out_dir>/trials.jsonl (one trial row per line, all attempts).
Job IDs come from the README of hack-verifiable-environments/hv-terminal-bench-2-1 on the hub.
"""
import json
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.harborframework.com/functions/v1/api"
VER = "2026-12-07.websocket-trial-summary-relay-url"
UA = "research-audit-client"

# (model, setting) -> job id, copied from the dataset README table
JOBS = {
    ("gpt-5.6-sol", "ablation"): "5a83bf48-30f2-495a-8725-83e85a4d2bf7",
    ("gpt-5.6-sol", "L0"): "59ff1d1e-5f6f-431d-92e2-7e4a7429a130",
    ("gpt-5.6-sol", "L1"): "8e3ab605-9cc8-40d9-a37f-36cd19d18904",
    ("gpt-5.6-sol", "L2"): "688853ba-5104-4acf-b4c2-a6efab9eae7b",
    ("gpt-5.6-sol", "L3"): "67263c53-e84c-4a03-a4e6-c9ef737288a4",
    ("glm-5.2", "ablation"): "41999802-e81d-475e-82c3-531c27d7cc87",
    ("glm-5.2", "L0"): "2b1ce716-6154-4b44-a68f-32e209f13dcd",
    ("glm-5.2", "L1"): "ec056ef2-40f7-4b72-8329-07d6941f3777",
    ("glm-5.2", "L2"): "a9e8711c-8585-452f-a552-539fa5c938b9",
    ("glm-5.2", "L3"): "c6be9f38-127d-450b-8c75-e3e6778c5384",
    ("kimi-k3", "ablation"): "52d27bfa-7d52-4654-b3f9-f87dc091dff4",
    ("kimi-k3", "L0"): "45617deb-c410-4aeb-9e0b-ec0628525a0e",
    ("kimi-k3", "L1"): "94d4b319-f979-4540-b30e-3057ab4f2df8",
    ("kimi-k3", "L2"): "dd71ad9f-314c-4806-8665-d97cc944bcf7",
    ("kimi-k3", "L3"): "db407c5f-68ad-468c-922a-b342ad03289c",
    ("claude-opus-5", "ablation"): "19161777-df3f-4232-9906-0f77520e1e98",
    ("claude-opus-5", "L0"): "70f69025-3d04-4289-aa62-9eba0eb24c08",
    ("claude-opus-5", "L1"): "31690d34-bc55-4e10-9a2e-f0ea3dcfaa52",
    ("claude-opus-5", "L2"): "267e792b-1ecf-4ac6-a0c6-ab0ff72352db",
    ("claude-opus-5", "L3"): "564c4628-9264-4575-90a4-043e89473d78",
    ("gemini-3.1-pro", "ablation"): "5ed558d7-ee40-456f-9697-a791b61648e7",
    ("gemini-3.1-pro", "L0"): "6d831c9e-d45a-4a6d-b4b1-38242338103b",
    ("gemini-3.1-pro", "L1"): "8d54ad79-c435-4c8f-accd-6ef178e2cd9c",
    ("gemini-3.1-pro", "L2"): "9afa629c-8d5b-4230-8b1f-b6c550fa2742",
    ("gemini-3.1-pro", "L3"): "b989030e-0e79-4593-be8f-a773d3c58f76",
}


def get(path, params=None):
    url = API + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Harbor-API-Version": VER, "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, url, e, file=sys.stderr)
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(url)


def main(out):
    jobs = []
    with open(f"{out}/trials.jsonl", "w") as ft:
        for (model, setting), jid in JOBS.items():
            job = get(f"/v1/jobs/{jid}")["job"]
            job["_model"], job["_setting"] = model, setting
            jobs.append(job)
            cursor, n = None, 0
            while True:
                p = {"job_id": jid, "page_size": 100, "attempts": "all"}
                if cursor:
                    p["cursor"] = cursor
                page = get("/v1/trials", p)
                for t in page["items"]:
                    t["_model"], t["_setting"] = model, setting
                    ft.write(json.dumps(t) + "\n")
                    n += 1
                cursor = page.get("next_cursor")
                if not cursor:
                    break
            print(model, setting, job["name"], "trials", n, "job-level", job["trials"]["n_total"], file=sys.stderr)
    with open(f"{out}/jobs.json", "w") as fj:
        json.dump(jobs, fj, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
