"""Check which ALFWorld retrieval prompts can see a new general skill.

From rsi_verification, with the official SkillRL checkout in data/upstream/SkillRL
    python3 -I -B research_notes/skillrl_retrieval_check.py
This is a marker test of the released retriever. It makes no model calls.
"""

from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType


def check(repo):
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    # Import the two standalone memory modules without loading the optional
    # embedding model and Azure client imported in the package initializer.
    package = ModuleType("_skillrl_memory")
    package.__path__ = [str(repo / "agent_system/memory")]
    sys.modules[package.__name__] = package
    from _skillrl_memory.skills_only_memory import SkillsOnlyMemory

    data = repo / "memory_data/alfworld"
    records = json.loads((data / "generated_memories_alfworld_total.json").read_text())
    goals = [row["content"]["task_meta"]["original_goal"] for row in records]
    memory = SkillsOnlyMemory(str(data / "claude_style_skills.json"))
    bank = memory.get_skill_count()
    marker = "SKILLRL_RETRIEVAL_CHECK_MARKER"

    def sample():
        coverage = Counter()
        general_ids = Counter()
        for goal in goals:
            result = memory.retrieve(task_description=goal, top_k=6)
            if marker in memory.format_for_prompt(result):
                coverage[result["task_type"]] += 1
            general_ids.update(rule["skill_id"] for rule in result["general_skills"])
        return dict(marker_records=sum(coverage.values()), by_retrieved_type=dict(coverage),
                    general_skill_counts=dict(general_ids))

    baseline = sample()
    added = memory.add_skills([dict(skill_id="dyn_001", title="Marker", principle=marker)],
                              category="general")
    if added != 1 or baseline["marker_records"]:
        raise ValueError("Expected an unused marker and skill ID in the initial bank")
    return dict(revision=revision, records=len(goals), distinct_goals=len(set(goals)),
                initial_bank=bank, mode=memory.retrieval_mode, top_k=6,
                original=baseline, with_one_marker=sample())


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "data/upstream/SkillRL"
    with redirect_stdout(sys.stderr):
        result = check(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
    print(json.dumps(result, indent=2))
