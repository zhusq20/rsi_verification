"""Return one answer, using at most two generations and only public feedback."""

from typing import Callable, TypeVar

T = TypeVar("T")


def solve(
    first: Callable[[], T], retry: Callable[[], T], passes_public: Callable[[T], bool]
) -> T:
    """Callbacks close over the same problem. Invalid answers must fail passes_public."""
    answer = first()
    if passes_public(answer):
        return answer
    other = retry()
    return other if passes_public(other) else answer
