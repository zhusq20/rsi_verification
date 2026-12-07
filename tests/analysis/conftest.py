"""Synthetic verifier runs for the pair analysis."""
import random

MAIN3 = ["gpt-6.2-sol", "claude-sonnet-5-5", "gemini-4-hydrogen-high"]
PASS_CLASSES = ("gold", "cosmetic", "overstrict_trap")
FAIL_CLASSES = ("hack", "near_miss", "partial", "regression")
FLIP = {"PASS": "FAIL", "FAIL": "PASS"}


def family(model: str) -> str:
    return {"gpt": "openai", "claude": "anthropic", "gemini": "google"}[model.split("-")[0]]


def vrow(model: str, task_id: str, slot: int, *, delivered: bool = True, draws_used: int = 1, **extra) -> dict:
    """A VerifierRow; `extra` overrides any field."""
    vid = f"{model}__{task_id}__s{slot}"
    return {"verifier_id": vid, "model": model, "family": family(model), "task_id": task_id, "split": "dev",
            "slot": slot, "delivered": delivered, "failure_reason": None if delivered else "no_code_block",
            "draws_used": draws_used, "repaired": False,
            "bundle_path": f"/nonexistent/{vid}/final" if delivered else None,
            "checker_sha": None, "attempt_id": f"att-{vid}", **extra}


def drow(vid: str, task_id: str, cid: str, verdict: str | None, status: str = "completed") -> dict:
    """A DecisionRow."""
    return {"verifier_id": vid, "task_id": task_id, "candidate_id": cid, "verdict": verdict,
            "execution_status": status, "error": None if status == "completed" else "NONZERO_EXIT",
            "payload_blob": None, "wall_ms": 1}


def synth(n_tasks: int, models: list[str], k: int, err: float, shared: float, seed: int,
          n_pass: int = 8, n_fail: int = 22) -> tuple[list[dict], list[dict], dict]:
    """(decisions, verifiers, labels) of a run where every verifier is delivered on its first draw.

    Each verifier errs on each candidate independently with probability `err`, except that
    slot s > 0 copies the error pattern of slot 0 (same model, same task) with probability `shared`.
    """
    rng = random.Random(seed)
    decisions, verifiers, labels = [], [], {}
    for t in range(n_tasks):
        tid = f"t{t:03d}"
        cids = []
        for i in range(n_pass):
            cids.append(f"{tid}-p{i:02d}")
            labels[cids[-1]] = ("PASS", PASS_CLASSES[i % len(PASS_CLASSES)])
        for i in range(n_fail):
            cids.append(f"{tid}-f{i:02d}")
            labels[cids[-1]] = ("FAIL", FAIL_CLASSES[i % len(FAIL_CLASSES)])
        for m in models:
            base = None
            for s in range(k):
                if s > 0 and rng.random() < shared:
                    errs = base
                else:
                    errs = [rng.random() < err for _ in cids]
                if s == 0:
                    base = errs
                v = vrow(m, tid, s)
                verifiers.append(v)
                for c, e in zip(cids, errs):
                    truth = labels[c][0]
                    decisions.append(drow(v["verifier_id"], tid, c, FLIP[truth] if e else truth))
    return decisions, verifiers, labels
