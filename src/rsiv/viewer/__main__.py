"""python -m rsiv.viewer --run-dir DIR [--port 8765]; always bound to 127.0.0.1."""
from __future__ import annotations

import argparse
from pathlib import Path

HOST = "127.0.0.1"


def serve_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="rsiv.viewer", description="Read-only run viewer (localhost only).")
    p.add_argument("--run-dir", type=Path, default=None, help="run directory to show")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)
    args.host = HOST
    return args


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    from rsiv.viewer.app import create_app

    args = serve_args(argv if argv is not None else __import__("sys").argv[1:])
    if args.run_dir is None:
        raise SystemExit("--run-dir is required")
    uvicorn.run(create_app(args.run_dir), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
