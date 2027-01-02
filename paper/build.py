"""Build the English manuscript or the Chinese research brief without a GPU."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile

HOME = Path(__file__).resolve().parent
DEFAULT = HOME / "Beyond-Stricter-Verification.pdf"
BRIEF = HOME / "Beyond-Stricter-Verification-zh.pdf"


def build(out, brief=False):
    local = HOME.parent / "runs/full_rl/signal-literature/typeset"
    if local.exists():
        sys.path.insert(0, str(local))
    import typst

    with tempfile.TemporaryDirectory() as tmp:
        fonts = [str(HOME / "fonts")] if (HOME / "fonts").is_dir() else []
        if brief:
            # Use the CJK font available with PyMuPDF even on a headless node.
            import pymupdf
            from fontTools.ttLib import TTFont

            path = Path(tmp) / "DroidSansFallback.ttf"
            path.write_bytes(pymupdf.Font("cjk").buffer)
            # MuPDF strips the full and PostScript names needed for Typst discovery.
            face = TTFont(str(path), recalcTimestamp=False)
            for name, value in {
                3: "DroidSansFallback-Regular",
                4: "Droid Sans Fallback Regular",
                6: "DroidSansFallback",
                16: "Droid Sans Fallback",
                17: "Regular",
            }.items():
                face["name"].setName(value, name, 3, 1, 0x409)
            face.save(str(path))
            fonts.append(tmp)
        data, warnings = typst.compile_with_warnings(
            str(HOME / ("brief_zh.typ" if brief else "main.typ")),
            root=str(HOME),
            font_paths=fonts,
            timestamp=int(datetime(2026, 12, 29, tzinfo=timezone.utc).timestamp()),
        )
    for problem in warnings:
        print(str(problem), file=sys.stderr)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes(data)
    print(out.name, len(data), "bytes", len(warnings), "warnings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    build(args.out or (BRIEF if args.brief else DEFAULT), args.brief)
