"""A log told briefly: what kinds of line it has, how often and from when to when, and its raw lines."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Optional

#: Kinds and raw lines told at most, and the length of one.
KINDS, LINES, WIDTH = 60, 200, 400

_COLOUR = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_OWN_TIME = re.compile(r"\d{4}[/-]\d\d[/-]\d\d[ T][\d:.]+Z?\s*")
_NUMBER = re.compile(r"0x[0-9a-fA-F]+|\d+")

Line = tuple[str, str]


def parse(text: str) -> list[Line]:
    """``(Docker's time, the words)`` of every line that says something."""
    out = []
    for raw in text.splitlines():
        at, _, words = raw.partition(" ")
        words = "".join(c for c in _COLOUR.sub("", words) if c.isprintable()).strip()
        if words:
            out.append((at, words))
    return out


def kind_of(words: str) -> Optional[str]:
    """What an IOC's lines have in common when only their numbers and times differ."""
    return _NUMBER.sub("#", _OWN_TIME.sub("", words))


def kinds(lines: list[Line], of: Callable[[str], Optional[str]] = kind_of) -> list[dict[str, Any]]:  # fmt: skip
    """The lines of one kind as one, in the order they first came; ``of`` tells a line's kind, ``None`` for a line that has none."""
    found: dict[str, dict[str, Any]] = {}
    for at, words in lines:
        if (kind := of(words)) is None:
            continue
        if (row := found.get(kind)) is None:
            found[kind] = {"text": words[:WIDTH], "times": 1, "first": at, "last": at}
        else:
            row["times"] += 1
            row["last"] = at
    return list(found.values())


def tell(text: str, contains: Optional[str], last: int, first: int, of: Callable[[str], Optional[str]] = kind_of) -> dict[str, Any]:  # fmt: skip
    """The log's kinds of line and its raw lines, those with ``contains`` (case ignored) when given."""
    lines = parse(text)
    whole = len(lines)
    if contains:
        lines = [x for x in lines if contains.lower() in x[1].lower()]
    rows = kinds(lines, of)
    # what was said last is kept, a fault of the first day that goes on included; shown in the order it began
    newest = sorted(range(len(rows)), key=lambda n: rows[n]["last"])[-KINDS:]
    out: dict[str, Any] = {"lines_read": whole, "lines_matched": len(lines), "kinds": [rows[n] for n in sorted(newest)]}  # fmt: skip
    if len(rows) > KINDS:
        out["kinds_left_out"] = len(rows) - KINDS
    first, last = (max(0, min(n, LINES)) for n in (first, last))
    if first:
        out["first"] = [f"{at} {w[:WIDTH]}" for at, w in lines[:first]]
    if last:
        out["last"] = [f"{at} {w[:WIDTH]}" for at, w in lines[-last:]]
    return out
