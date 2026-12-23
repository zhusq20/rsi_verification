"""Replay environment references only. No weights, optimization or teacher calls."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from agent_system.environments.env_manager import AlfWorldEnvironmentManager
from agent_system.environments.env_package.alfworld import (
    alfworld_projection,
    build_alfworld_envs,
)
from agent_system.environments.env_package.alfworld.envs import (
    compute_reward,
    get_environment,
    load_config_file,
)
from omegaconf import OmegaConf

ROOT = Path(os.environ["SKILL"])
CONFIG = ROOT / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"


def reference(game):
    return json.loads(Path(game).read_text())["walkthrough"]


def verify(split, batch=16):
    """Run all validation games once through SkillRL's TextWorld backend."""
    start = time.monotonic()
    config = load_config_file(CONFIG)
    assert config["env"]["type"] == "AlfredTWEnv"
    base = get_environment("AlfredTWEnv")(config, train_eval=split)
    total = len(base.game_files)
    assert total > 0
    env = base.init_env(batch_size=batch)
    env.seed(72)
    seen, counts, failed = set(), Counter(), []
    steps = 0
    try:
        for offset in range(0, total, batch):
            _, info = env.reset()
            # Ignore the padding games on the final reset.
            games = info["extra.gamefile"][: total - offset]
            paths = [reference(game) for game in games]
            for t in range(max(map(len, paths))):
                cmds = [p[t] if t < len(p) else "look" for p in paths]
                _, _, dones, info = env.step(cmds + ["look"] * (batch - len(cmds)))
                for i, path in enumerate(paths):
                    if t >= len(path):
                        continue
                    steps += 1
                    if t + 1 == len(path):
                        game = Path(games[i])
                        seen.add(game)
                        counts[game.parts[-3].split("-")[0]] += 1
                        reward = compute_reward({"won": info["won"][i]})
                        if not (dones[i] and reward == 10):
                            failed.append(
                                str(game.relative_to(os.environ["ALFWORLD_DATA"]))
                            )
            print(split, len(seen), "/", total, flush=True)
    finally:
        env.close()
    assert len(seen) == total == sum(counts.values())
    return dict(
        games=total,
        passed=total - len(failed),
        failed=failed,
        by_type=dict(counts),
        reference_actions=steps,
        batch=batch,
        seconds=round(time.monotonic() - start, 2),
    )


def group_test(n):
    """One group of n CPU workers. First follows a reference, others look around."""
    import ray

    start = time.monotonic()
    ray.init(
        address="local",
        include_dashboard=False,
        num_cpus=n,
        num_gpus=0,
        object_store_memory=256 * 1024**2,
        _temp_dir=str(Path.cwd() / "ray"),
        _node_ip_address="127.0.0.1",
        log_to_driver=False,
    )
    try:
        config = OmegaConf.create(
            {
                "env": {
                    "history_length": 2,
                    "use_skills_only_memory": True,
                    "skills_only_memory": {
                        "skills_json_path": str(
                            ROOT / "memory_data/alfworld/claude_style_skills.json"
                        ),
                        "top_k": 6,
                    },
                }
            }
        )
        envs = build_alfworld_envs(
            str(CONFIG),
            seed=42,
            env_num=1,
            group_n=n,
            resources_per_worker={"num_cpus": 1},
            is_train=True,
        )
        try:
            manager = AlfWorldEnvironmentManager(envs, alfworld_projection, config)
            obs, _ = manager.reset({})
            game = manager.gamefile[0]
            task = manager.tasks[0]
            assert (
                len(set(manager.gamefile)) == len(set(manager.tasks)) == 1
                and obs["image"] is None
            )
            trace = []
            for action in reference(game):
                replies = [
                    "<think>Replay</think><action>" + a + "</action>"
                    for a in [action] + ["look"] * (n - 1)
                ]
                obs, rewards, dones, infos = manager.step(replies)
                assert all("### General Principles" in x for x in obs["text"])
                assert all(info["is_action_valid"] for info in infos)
                trace.append(
                    dict(
                        action=action,
                        rewards=rewards.tolist(),
                        won=[bool(info["won"]) for info in infos],
                        done=list(map(bool, dones)),
                    )
                )
            assert trace[-1]["won"] == trace[-1]["done"] == [True] + [False] * (n - 1)
            assert trace[-1]["rewards"] == [10.0] + [0.0] * (n - 1)
            manager.reset({})
            assert len(set(manager.gamefile)) == 1 and manager.gamefile[0] != game
            return dict(
                workers=n,
                task=task,
                split="train",
                other_actions="look",
                steps=trace,
                skills_in_followups=True,
                next_task=manager.tasks[0],
                seconds=round(time.monotonic() - start, 2),
            )
        finally:
            envs.close()
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=["validation", "group"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.test == "validation":
        result = {
            s: verify(s) for s in ["eval_in_distribution", "eval_out_of_distribution"]
        }
    else:
        result = group_test(args.workers)
    Path(args.test + ".json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if args.test == "validation" and any(row["failed"] for row in result.values()):
        raise SystemExit("Some reference walks did not reach the goal")
