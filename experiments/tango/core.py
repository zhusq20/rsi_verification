"""Tango-style outcome feedback. No reference answer enters either chat."""

import json
import random
from argparse import Namespace
from collections import Counter

import yaml
from math_verify import parse, verify
from slime.utils.data import read_file
from slime.utils.policy_config import parse_policy_configs
from slime.utils.types import Sample
from slime.rollout._fanout_test_helpers import grpo_normalize_by_group_index

SLIME_REV = "42869181ccce4abb706d9491c6d7ce302d0ea934"
HF_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ROLES = ("generator", "verifier")
TEMPERATURE = {"generator": 0.75, "verifier": 1.5}
SUFFIX = r" Let's think step by step and output the final answer within \boxed{}."


def load_questions(path, seed):
    rows = []
    for row in read_file(str(path)):
        question = row["prompt"][0]["content"].removesuffix(SUFFIX).strip()
        rows.append(
            dict(
                id=str(row["id"]),
                prompt=question,
                label=row["reward_model"]["ground_truth"],
            )
        )
    random.Random(seed).shuffle(rows)
    return rows


def prepare_data(data, seed, n_train, n_eval, output):
    train = load_questions(data / "math7500_train.parquet", seed)
    test = load_questions(data / "test.parquet", seed + 1)

    def key(r):
        return "".join(r["prompt"].split())

    seen = {key(r) for r in test}
    distinct = {}
    for r in train:
        if key(r) not in seen:
            distinct.setdefault(key(r), r)
    train = list(distinct.values())
    if not (0 < n_train <= len(train) and 0 < n_eval <= len(test)):
        raise ValueError("Requested split does not fit the disjoint datasets")
    for name, rows in [("train", train[:n_train]), ("eval", test[:n_eval])]:
        (output / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    return train[:n_train], test[:n_eval]


def policies(slime, output, model, batch, answers, votes, lr):
    # Preserve the upstream paired actor/engine schema and separate buffers.
    source = slime / "examples/multi_policy_generator_verifier/config.yaml"
    obj = yaml.safe_load(source.read_text())
    for policy in obj["policies"]:
        solver = policy["name"] == "generator"
        policy.update(hf_checkpoint=str(model), save=str(output / policy["name"]))
        policy["megatron"].update(
            n_samples_per_prompt=answers if solver else votes,
            global_batch_size=batch * answers,
            rollout_temperature=TEMPERATURE[policy["name"]],
            lr=lr,
        )
    config = output / "policies.yaml"
    config.write_text(yaml.safe_dump(obj, sort_keys=False))
    result = {c.name: c for c in parse_policy_configs(str(config))}
    if set(result) != set(ROLES) or answers < 2 or votes < 2:
        raise ValueError("Expected two grouped policies")
    return result


def chat(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def solve_prompt(tokenizer, question):
    return chat(
        tokenizer,
        "Use at most three short lines of calculation. No headings. Put the "
        "final answer in \\boxed{}.\n\n" + question,
    )


def check_prompt(tokenizer, question, response):
    # Two fixed demonstrations of the output contract. No target-task gold labels.
    def case(q, proposed):
        return {
            "role": "user",
            "content": f"Question: {q}\nProposed answer: {proposed}\nIs this correct?",
        }

    messages = [
        {
            "role": "system",
            "content": "You are a strict math verifier. Reply Yes only if the proposed answer is complete and correct. Reply No if it is missing, incomplete, or wrong. Do not explain.",
        },
        case("Solve x+2=7", r"x=\boxed{5}"),
        {"role": "assistant", "content": "Yes"},
        case("Compute 9-4", r"\boxed{6}"),
        {"role": "assistant", "content": "No"},
        case(question, last_box(response) or "Missing"),
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def last_box(text):
    pos = text.rfind(r"\boxed{")
    if pos < 0:
        return None
    start = pos + len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip() or None
    return None


def grade(label, response):
    final = last_box(response)
    if not final:
        return False
    if final == label.strip():
        return True
    return bool(verify(parse("$" + label + "$"), parse("$" + final + "$")))


def verdict(text):
    return {"yes": True, "no": False}.get(text.strip().lower())


def feedback(answer, votes, label):
    """Only sampled approvals train the solver. Invalid votes earn zero on both sides."""
    truth = grade(label, answer.response)
    decisions = [verdict(v.response) for v in votes]
    answer.reward = sum(d is True for d in decisions) / len(decisions)
    answer.metadata.update(truth=truth, decisions=decisions)
    for v, decision in zip(votes, decisions, strict=True):
        v.reward = float(decision is not None and decision == truth)
        v.metadata.update(truth=truth, decision=decision)


def normalize(args, samples):
    # Verifier groups are per candidate, not per original math problem.
    if len({s.policy_name for s in samples}) != 1:
        raise ValueError("Normalize each policy separately")
    if min(Counter(s.group_index for s in samples).values()) < 2:
        raise ValueError("Incomplete group")
    return grpo_normalize_by_group_index(args or Namespace(reward_key=None), samples)


def summary(answers):
    cm = Counter()
    for s in answers:
        for d in s.metadata["decisions"]:
            cm[
                "invalid"
                if d is None
                else ("T" if d == s.metadata["truth"] else "F") + ("P" if d else "N")
            ] += 1
    tp, fp, tn, fn = (cm[k] for k in ("TP", "FP", "TN", "FN"))
    n = len(answers)
    return dict(
        n=n,
        correct=sum(s.metadata["truth"] for s in answers),
        boxed=sum(last_box(s.response) is not None for s in answers),
        truncated=sum(s.status == Sample.Status.TRUNCATED for s in answers),
        mean_reward=sum(s.reward for s in answers) / n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        invalid=cm["invalid"],
        fpr=fp / (fp + tn) if fp + tn else None,
        fnr=fn / (fn + tp) if fn + tp else None,
    )
