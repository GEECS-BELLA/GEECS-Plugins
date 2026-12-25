"""A scan's ``scan.log`` in the form that :mod:`geecs_mcp.look.logs` tells: a time, then the words, on every line."""

from __future__ import annotations

import re
from typing import Optional

from geecs_mcp.identity import InvalidArgument

_HEAD = re.compile(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d(?:\.\d+)?) (.*)")
#: The thread and the scan's own name, the same on nearly every line.
_SAME = re.compile(r" \[[^\]]*\] scan=\S* -")
#: Numbers standing alone: a digit in a name stays, for ``UC_Amp2`` and ``UC_Amp4`` are two devices.
_NUMBER = re.compile(
    r"\b0x[0-9a-fA-F]+\b|(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?!\w)"
)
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


def lines(text: str, since: Optional[str], until: Optional[str]) -> str:
    """The lines from *since* to *until* (that minute or second included).

    A traceback's have the time of their entry, and all but its last, the
    error, begin with ``WITHIN``.
    """
    told, at = [], "-"
    rows = [r for r in text.splitlines() if r.strip()]
    heads = [_HEAD.fullmatch(r) for r in rows]
    for n, (row, m) in enumerate(zip(rows, heads, strict=True)):
        if m:
            at, row = f"{m[1]}T{m[2]}", _SAME.sub(":", m[3], count=1)
        elif n + 1 < len(rows) and not heads[n + 1]:
            row = WITHIN + row.strip()
        if (since and at < since) or (until and at[: len(until)] > until):
            continue
        told.append(f"{at} {row}")
    return "\n".join(told)
