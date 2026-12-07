"""Pull checker.py out of a model reply."""
from __future__ import annotations

import re

_BLOCK = re.compile(r"```(?:python|py)[^\n]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_checker(text: str) -> str | None:
    """The body of the last closed ```python (or ```py, any case) block, or None if there is none.

    An unterminated block never matches, so a cut-off reply yields None rather than partial code.
    """
    blocks = _BLOCK.findall(text)
    return blocks[-1] if blocks else None


def is_cut_off(text: str) -> bool:
    """An odd number of ``` fences (counted wherever they stand, as extract_checker pairs them): the last
    block was opened and never closed.

    Such a reply is truncated even when the route did not report finish_reason "length"; an earlier
    closed block in it must not be mined.
    """
    return text.count("```") % 2 == 1
