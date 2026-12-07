"""Live probe: `python -m rsiv.llm.ping [--models a,b]`."""
from __future__ import annotations

import argparse

from rsiv.llm.client import ChatError, chat
from rsiv.llm.registry import load_registry

PROBE = "Reply with the single word OK."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None, help="comma-separated model names")
    args = ap.parse_args(argv)
    models, proxies = load_registry()
    names = args.models.split(",") if args.models else list(models)
    bad = 0
    for name in names:
        m = models[name]
        try:
            r = chat(proxies[m.proxy], m, [{"role": "user", "content": PROBE}], max_tries=2)
            reply = r.content.strip().replace("\n", " ")[:60]
            print(f"{name:26s} OK    served={r.served_model} {r.wall_ms}ms tokens_in={r.tokens_in} reply={reply!r}")
        except ChatError as e:
            bad += 1
            print(f"{name:26s} FAIL  kind={e.kind} status={e.status}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
