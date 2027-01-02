"""Check persisted BF16 tensors even when a local uncompressed copy exists."""

from design import ARMS, CHECKS, OUT, read, save, digest
from weights import restore


def verify(arms=ARMS):
    for step in CHECKS:
        for model in arms:
            f = OUT / model / f"model-{step}.json"
            if not f.exists():
                continue
            dest = OUT / model / f"verified-{step}.json"
            sha = digest(f)
            if (
                dest.exists()
                and read(dest)["meta"] == sha
                and digest(f.with_suffix(".zst")) == read(f)["packed"]
            ):
                continue
            restore(model, step, check_only=True)
            save(dest, dict(meta=sha, arm=model, step=step))
            print("verified", model, step, flush=True)


if __name__ == "__main__":
    verify()
