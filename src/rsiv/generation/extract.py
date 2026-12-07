"""Pull checker.py out of a model reply."""
from __future__ import annotations

import re

_BLOCK = re.compile(r"```(?:python|py)[^\n]*\n(.*?)```", re.DOTALL)


def extract_checker(text: str) -> str | None:
    """The body of the last closed ```python (or ```py) block, or None if there is none.

    An unterminated block never matches, so a cut-off reply yields None rather than partial code.
    """
    blocks = _BLOCK.findall(text)
    return blocks[-1] if blocks else None
