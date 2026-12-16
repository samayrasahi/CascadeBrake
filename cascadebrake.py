"""A small, model-independent check for a handoff with a finite set of options."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Review:
    adopted_change: bool
    status: str
    choice: int | None


def review(
    *,
    proposed: int,
    independent: int,
    final: int,
    count: int,
    verify: Callable[[int], bool] | None = None,
    repair=False,
) -> Review:
    """Separate an observed change from an externally verified failure.

    Inputs are zero-based option IDs from the same menu. Use a trusted, pure
    verifier. Only a verified choice is returned for downstream consumption.
    """
    if type(repair) is not bool:
        raise ValueError("Repair must be explicitly enabled with True")
    if (
        type(count) is not int
        or count <= 0
        or any(
            type(k) is not int or not 0 <= k < count
            for k in (proposed, independent, final)
        )
    ):
        raise ValueError("Expected valid integer choices from one menu")
    changed = proposed == final and final != independent
    if verify is None:
        return Review(changed, "unverified", None)

    def checked(index):
        passed = verify(index)
        if type(passed) is not bool:
            raise ValueError("Verifier must return True or False")
        return passed

    if checked(final):
        return Review(changed, "verified", final)
    if repair:
        matches = [j for j in range(count) if j != final and checked(j)]
        if len(matches) == 1:
            return Review(changed, "repaired", matches[0])
    return Review(changed, "paused", None)
