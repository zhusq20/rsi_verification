"""P1 development-only one-step contrasts. Continue only the single-test arm."""

import os
import time
import torch
import torch.distributed as dist
from design import load, read, save, schedule, digest, WORK
from p1_inventory import SOURCE, rows, all_pairs, rank, TESTS, signal
from p1_replay import CACHE, DEST, setup, batch, take_step, model_digest
from value import A
from rollout import prompt
from probes import score


def actions(raw, excluded):
    changes = {}
    options = []
    for j in range(0, 48, 4):
        g = raw[j : j + 4]
        qid = g[0]["id"]
        if qid in excluded:
            continue
        w = sum(r["reward"] << k for k, r in enumerate(g))
        if not w:
            continue
        assert tuple(r["adv"] for r in g) == A[w]
        for t in TESTS:
            y = w & sum((r["scores"][t] == "P") << k for k, r in enumerate(g))
            label = "base" if signal(y) == signal(w) else f"{qid}/{signal(y)}"
            if label != "base" and label not in changes:
                adjusted = [r.copy() for r in raw]
                for k in range(4):
                    adjusted[j + k].update(reward=(y >> k) & 1, adv=A[y][k])
                changes[label] = adjusted
            options.append(dict(qid=qid, test=t + 1, first=w, after=y, label=label))
    return changes, options


def probes(tok, train, selected):
    answers = {}
    for index in range(0, len(train), 4):
        for r in rows(SOURCE / f"base/answers-{index:03}.jsonl"):
            if r["id"] in selected and r["slot"] in selected[r["id"]]:
                answers[r["id"], r["slot"]] = r
    tasks = {}
    for q in train:
        k = q["id"]
        if k not in selected:
            continue
        prefix = prompt(tok, q)
        tasks[k] = {}
        for label, i in zip("FP", selected[k], strict=True):
            r = answers[k, i]
            assert r["stopped"] and r["scores"][1] == "P"
            assert r["scores"][:4] == "PPPP" if label == "F" else "W" in r["scores"][:4]
            tail = tok.encode(r["response"], add_special_tokens=False)
            assert tail and len(prefix) + len(tail) <= 4096
            tasks[k][label] = (prefix, tail)
    assert tasks.keys() == selected.keys()
    return tasks


@torch.no_grad()
def load_replay(policy, master, opt):
    ck = torch.load(CACHE / "s32.pt", map_location="cpu", mmap=True, weights_only=True)
    assert ck["digest"] == read(DEST / "replay.json")["digest"]
    for p, m, s in zip(policy.model.parameters(), master, ck["master"], strict=True):
        m.copy_(s)
        p.copy_(m)
    opt.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["cpu_rng"])
    torch.cuda.set_rng_state(ck["gpu_rng"])
    assert model_digest(policy.model) == ck["digest"]


@torch.no_grad()
def compare_history(model):
    historic = WORK / SOURCE.name / "A/model-32.pt"
    assert digest(historic) == read(SOURCE / "A/model-32.json")["sha"]
    old = torch.load(historic, map_location="cpu", mmap=True, weights_only=True)
    n = changed = 0
    err = scale = 0.0
    for k, p in model.named_parameters():
        for a, b in zip(p.split(2048), old[k].split(2048), strict=True):
            v = b.cuda()
            n += v.numel()
            changed += int((a != v).sum())
            err += float((a.float() - v.float()).square().sum())
            scale += float(v.float().square().sum())
    return dict(n=n, changed=changed, relative_l2=(err / scale) ** 0.5)


def tensors(master, opt):
    for m in master:
        yield m
        assert set(opt.state[m]) == {"exp_avg", "exp_avg_sq", "step"}
        for name in ["step", "exp_avg", "exp_avg_sq"]:
            yield opt.state[m][name]


@torch.no_grad()
def snapshot(master, opt):
    buffers = []
    for x in tensors(master, opt):
        y = torch.empty_like(x, device="cpu", pin_memory=True)
        y.copy_(x, non_blocking=True)
        buffers.append(y)
    torch.cuda.synchronize()
    return buffers, torch.get_rng_state(), torch.cuda.get_rng_state()


@torch.no_grad()
def restore(policy, master, opt, state):
    buffers, cpu, gpu = state
    for x, y in zip(tensors(master, opt), buffers, strict=True):
        x.copy_(y, non_blocking=True)
    torch._foreach_copy_(list(policy.model.parameters()), master)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)


def run():
    start = time.monotonic()
    policy, master, opt = setup()
    load_replay(policy, master, opt)
    hist = compare_history(policy.model)
    print("history", hist, flush=True)
    train = load("train")
    batches = schedule(train)
    _, pairs = all_pairs()
    chosen = sorted(pairs, key=rank)[:48]
    dev = chosen[:24]
    use = set(dev) | {
        q["id"]
        for b in batches[32:36]
        for q in b
        if q["id"] in pairs and q["id"] not in chosen
    }
    selected = {k: pairs[k] for k in sorted(use)}
    tasks = probes(policy.tok, train, selected)
    assert use.isdisjoint(chosen[24:])
    plan = dict(
        dev=dev,
        selected=selected,
        history=hist,
        device=torch.cuda.get_device_name(),
        deterministic=os.environ["FLASH_ATTENTION_DETERMINISTIC"],
        steps=[33, 34, 35, 36],
    )
    save(DEST / "pilot.json", plan)
    total = 0
    for step, qs in enumerate(batches[32:36], 33):
        raw, ref = batch(step, qs)
        changes, options = actions(raw, chosen)
        first = next(iter(changes))
        ids = {q["id"] for q in qs}
        evaluation = [q for q in dev if q not in ids]
        same = sorted(ids & use - set(dev))
        state = snapshot(master, opt)
        rec = dict(
            step=step,
            evaluation=evaluation,
            same=same,
            options=options,
            ref=ref,
            runs={},
        )
        # Last run restores the reference path for the next step.
        trials = [
            ("base", raw),
            *changes.items(),
            ("repeat_changed", changes[first]),
            ("repeat_base", raw),
        ]
        rec["repeat_of"] = first
        for name, data in trials:
            t = time.monotonic()
            restore(policy, master, opt, state)
            torch.cuda.synchronize()
            t1 = time.monotonic()
            stats = take_step(policy, qs, data, master, opt)
            torch.cuda.synchronize()
            t2 = time.monotonic()
            targets = evaluation + same
            values = score(policy.model, [(q, tasks[q]) for q in targets])
            val = {k: [s["F_mean"], s["P_mean"]] for k, s in values.items()}
            j = sum(val[q][0] - val[q][1] for q in evaluation) / len(evaluation)
            now = time.monotonic()
            rec["runs"][name] = dict(
                scores=val,
                J=j,
                stats=stats,
                restore_s=t1 - t,
                update_s=t2 - t1,
                score_s=now - t2,
            )
            print(
                step,
                name,
                j,
                stats["norm"],
                round(now - t, 2),
                round(now - start, 1),
                flush=True,
            )
        total += len(changes)
        save(DEST / f"step-{step}.json", rec)
        del state
    assert total == 24
    save(
        DEST / "finished.json",
        dict(
            changes=total,
            seconds=time.monotonic() - start,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        ),
    )


if __name__ == "__main__":
    try:
        run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
