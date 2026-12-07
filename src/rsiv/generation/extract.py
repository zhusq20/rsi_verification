"""Pull checker.py out of a model reply.

A fence is a LINE whose stripped text starts with ```: a ``` inside prose or inside a code line (a
string literal, say) is not one. Fences pair in order, the first opening a block and the next closing
it; extract_checker and is_cut_off share this one rule.
"""
from __future__ import annotations

import re

FENCE = "```"
_PYTHON_TAG = re.compile(r"(?:python|py)", re.IGNORECASE)


def _blocks(text: str) -> tuple[list[tuple[str, str]], bool]:
    """([(info string, body)] of the closed blocks in order, whether a block is left open at the end)."""
    blocks: list[tuple[str, str]] = []
    info, body = None, []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped.startswith(FENCE):
            if info is not None:
                body.append(line)
        elif info is None:
            info, body = stripped.lstrip("`"), []
        else:
            blocks.append((info, "".join(f"{b}\n" for b in body)))
            info = None
    return blocks, info is not None


def extract_checker(text: str) -> str | None:
    """The body of the last closed ```python (or ```py, any case) block, or None if there is none.

    An unterminated block never matches, so a cut-off reply yields None rather than partial code.
    """
    bodies = [body for info, body in _blocks(text)[0] if _PYTHON_TAG.match(info)]
    return bodies[-1] if bodies else None


def is_cut_off(text: str) -> bool:
    """An odd number of fence lines: the last block was opened and never closed.

    Such a reply is truncated even when the route did not report finish_reason "length"; an earlier
    closed block in it must not be mined.
    """
    return _blocks(text)[1]
