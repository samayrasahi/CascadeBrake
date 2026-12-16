"""Guard a CSV mapping before downstream code reads any cells."""

from collections.abc import Sequence
from dataclasses import dataclass


class ReviewRequired(ValueError):
    """No unambiguous, trusted mapping exists. Leave the import paused."""


@dataclass(frozen=True)
class Decision:
    column: int
    stopped: bool
    reason: str


def check_column(
    header: Sequence[str], field: str, proposed: int, *, repair=False
) -> Decision:
    """Require an exact, unique header. Never guess a replacement by similarity."""
    if not field or header.count(field) != 1:
        raise ReviewRequired(f"Missing or ambiguous header for {field!r}")
    expected = header.index(field)
    if type(proposed) is int and proposed == expected:
        return Decision(expected, False, "verified")
    if not repair:
        raise ReviewRequired(f"Rejected column {proposed!r} for {field!r}")
    return Decision(expected, True, "replaced from unique header")


def verified_totals(header, rows, fields, proposals, *, repair=False):
    """Check the entire mapping before consuming the first row."""
    if len(fields) != len(proposals) or len(set(fields)) != len(fields):
        raise ReviewRequired("Expected one proposal per distinct requested field")
    decisions = [
        check_column(header, field, p, repair=repair)
        for field, p in zip(fields, proposals)
    ]
    totals = dict.fromkeys(fields, 0)
    for row in rows:
        if len(row) != len(header):
            raise ReviewRequired("Row width does not match header")
        for field, decision in zip(fields, decisions):
            value = row[decision.column]
            if len(value) > 18 or not value.isascii() or not value.isdecimal():
                raise ReviewRequired("Expected nonnegative counts up to 18 digits")
            totals[field] += int(value)
    return totals, decisions
