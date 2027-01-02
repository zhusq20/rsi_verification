"""Build a deterministic local bundle by allowlist. Never read raw rollouts or checkpoints."""

import argparse
import hashlib
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTICLE = ROOT / "paper"
EARLY = HERE.parent / "p0_codecontests"
NAME = "Beyond-Stricter-Verification"
PROPOSAL = "reports/solution_first_zh.md"
METHODS = {
    "experiments/feedback_rl": "sample.py",
    "experiments/full_rl": "isolated.py plan.py rollout.py sandbox.py score.py train.py",
    "experiments/hidden_rl": "hidden_data.py paid_worker.py seeded_sampling.py slime_hidden.py train_hidden.py",
    "experiments/partial_rl": "env.sh design.py weights.py",
    "experiments/rule_pairs": "design.py",
    "experiments/tango": "local_judge.py",
    "experiments/transfer": "batch_judge.py data.py judge.py",
    "experiments/p0_codecontests": (
        "env.sh plan.json bd_fresh.py behavior.py evaluate_p0.py judge_pair.py monitor.py protocol.py replay.py report.py "
        "bd_followup.py bd_report.py bd_replay.py replicate_bd.py continue_rl.py four_way.py"
    ),
    "paper1_reward_hacking_formation/feasibility": "rule_pairs.py",
    "research_notes/rule_pairs_review": "blind.py cache.py dynamics.py",
}


def files():
    allowed = {}

    def take(path, destination=None):
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(ROOT)
        ):
            raise ValueError(f"Missing or symlinked source {path}")
        name = destination or path.relative_to(ROOT).as_posix()
        assert not name.startswith("/") and ".." not in name and name not in allowed
        allowed[name] = path

    take(HERE / "check_bundle.py", "check.py")
    take(HERE / "bundle_intro.md", "README.md")
    take(ROOT / PROPOSAL)
    for p in [
        *ARTICLE.glob("*.typ"),
        *ARTICLE.glob("*.py"),
        *ARTICLE.glob("*.bib"),
        *ARTICLE.glob("*.txt"),
    ]:
        take(p)
    for name in (NAME + ".pdf", NAME + "-zh.pdf"):
        take(ARTICLE / name)
    for p in (ARTICLE / "figures").iterdir():
        if p.suffix in (".pdf", ".png", ".svg", ".md", ".py", ".tex"):
            take(p)
    for p in HERE.rglob("*"):
        if p.suffix not in (".py", ".csv", ".md", ".json", ".jsonl", ".sh"):
            continue
        rel = p.relative_to(HERE)
        if any(f.startswith(".") or f == "__pycache__" for f in rel.parts):
            continue
        if p.name in ("check_bundle.py", "make_bundle.py", "bundle_intro.md"):
            continue
        if p.suffix == ".jsonl":
            assert p.name in (
                "cases.jsonl",
                "methods.jsonl",
                "exhausted.jsonl",
                "logprobs.jsonl",
            )
        if p.suffix == ".json" and rel.parts[0] not in ("protocol", "results"):
            raise ValueError(rel)
        if p.suffix in (".csv", ".jsonl") and rel.parts[0] != "results":
            raise ValueError(rel)
        if p.name in ("pending.json", "prompts.json", "weights.json", "rollouts.json"):
            raise ValueError(rel)
        take(p)
    for sub in ("bd_replications", "four_way"):
        for p in (EARLY / sub).glob("*.csv"):
            take(p)
    for folder, filenames in METHODS.items():
        for name in filenames.split():
            take(ROOT / folder / name)
    return allowed


def package(path):
    plan = files()
    assert path.suffix == ".zip" and not path.resolve().is_relative_to(HERE)
    path.parent.mkdir(exist_ok=True, parents=True)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        archive = Path(tmp) / path.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:

            def emit(name, data):
                record = ZipInfo(NAME + "/" + name, (2026, 12, 30, 0, 0, 0))
                record.external_attr = 0o100644 << 16
                bundle.writestr(
                    record, data, compress_type=ZIP_DEFLATED, compresslevel=6
                )

            for name, src in sorted(plan.items()):
                data = src.read_bytes()
                if name == PROPOSAL:
                    # Preserve the historical text but do not promise access to
                    # laboratory-only raw batches or server-side notebooks.
                    historical = re.sub(
                        r"\[([^\]\n]+)\]\([^)\n]+\)", r"\1", data.decode()
                    )
                    notice = (
                        "> 本文件为合稿前的提案。复核包保留提案文字，"
                        "省略了通往服务器原始记录的链接。"
                        "结果见[当前研究简报](../paper/Beyond-Stricter-Verification-zh.pdf)。\n\n"
                    )
                    data = (notice + historical).encode()
                if src.suffix in (
                    ".py",
                    ".sh",
                    ".csv",
                    ".md",
                    ".json",
                    ".jsonl",
                    ".txt",
                    ".typ",
                    ".tex",
                ):
                    if any(
                        x in data
                        for x in (
                            b"/ossfs/workspace/",
                            b"Bearer sk-",
                            b"-----BEGIN PRIVATE KEY-----",
                        )
                    ):
                        raise ValueError(
                            f"Machine-specific or private material in {name}"
                        )
                hashes[name] = hashlib.sha256(data).hexdigest()
                emit(name, data)
            manifest = "".join(f"{v}  {k}\n" for k, v in hashes.items())
            emit("SHA256SUMS", manifest.encode())
        with ZipFile(archive) as bundle:
            assert not bundle.testzip() and len(bundle.infolist()) == 1 + len(hashes)
        archive.replace(path)
    print(
        path,
        len(hashes),
        "files",
        path.stat().st_size,
        "bytes",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("out", type=Path)
    package(arg.parse_args().out)
