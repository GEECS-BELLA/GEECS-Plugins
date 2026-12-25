"""A scan's ``scan.log`` in the form that :mod:`geecs_mcp.look.logs` tells: a time, then the words, on every line."""

from __future__ import annotations

import re
from typing import Optional

from geecs_mcp.identity import InvalidArgument

_HEAD = re.compile(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d(?:\.\d+)?) (.*)")
#: The thread and the scan's own name, the same on nearly every line.
_SAME = re.compile(r" \[[^\]]*\] scan=\S* -")
#: Numbers standing alone: a digit in a name stays, for ``UC_Amp2`` and ``UC_Amp4`` are two devices.
_NUMBER = re.compile(r"\b0x[0-9a-fA-F]+\b|(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
#: How a traceback begins; one with a cause has several, the error itself last.
_TRACEBACK = "Traceback (most recent call last):"
#: How a line inside a traceback begins.
WITHIN = "| "
_CLOCK = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d(\.\d+)?)?")


def clock(text: Optional[str]) -> Optional[str]:
    """A time as the log writes it, or a refusal: it has no zone and no ages."""
    if text is None:
        return None
    if not _CLOCK.fullmatch(text):
        raise InvalidArgument(f"not a time as the scan's log writes it, such as 2026-12-08T15:36: {text!r}")  # fmt: skip
    return text.replace(" ", "T")


def kind_of(words: str) -> Optional[str]:
    """What lines alike have in common; none for the dozens inside a traceback."""
    return None if words.startswith(WITHIN) else _NUMBER.sub("#", words)


def _error(rows: list[str]) -> int:
    """Which of an entry's *rows* names its error: the first after its last traceback that is not indented."""
    start = max((n for n, r in enumerate(rows) if r.startswith(_TRACEBACK)), default=None)  # fmt: skip
    if start is None:
        return len(rows) - 1
    return next((n for n in range(start + 1, len(rows)) if not rows[n][0].isspace()), len(rows) - 1)  # fmt: skip


def lines(text: str, since: Optional[str], until: Optional[str]) -> str:
    """The lines from *since* to *until* (that minute or second included).

    A traceback's have the time of their entry, and all but the one that
    names its error begin with ``WITHIN``.
    """
    told: list[str] = []

    def tell(at: str, rows: list[str]) -> None:
        # some lines have whole seconds: a time is compared as far as both go
        if (since and at < since[: len(at)]) or (until and at[: len(until)] > until):
            return
        error = _error(rows)
        told.extend(f"{at} {r if n in (0, error) else WITHIN + r.strip()}" for n, r in enumerate(rows))  # fmt: skip

    at, entry = "-", []
    for row in text.splitlines():
        if m := _HEAD.fullmatch(row):
            if entry:
                tell(at, entry)
            at, entry = f"{m[1]}T{m[2]}", [_SAME.sub(":", m[3], count=1)]
        elif row.strip():
            entry.append(row)
    if entry:
        tell(at, entry)
    return "\n".join(told)
