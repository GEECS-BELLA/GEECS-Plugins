"""Tags: the words an author marked with ``#`` in a body.

A type button inserts a template whose prefill carries its tag (``#laser``);
a typist writes the same thing by hand. Either way the body is the truth
and this module reads the tags back out of it at save, so the store can
index them without anyone maintaining a category column.

What counts as a tag is deliberately narrow: ``#`` followed by an ASCII
letter, then ASCII letters, digits, ``-`` or ``_``, at most 32
characters — a run that ends in ``-`` is not a tag at all — and not glued
to a preceding word character (any script) or link punctuation. ``#1`` (an issue number), ``C#``, a URL fragment
(``?#top``), a markdown anchor link (``[see](#results)``) and a heading
(``# Title`` — the space rules it out) are all left alone. Anything
inside a code span or a fenced block is skipped: ``#include`` in a
snippet is not a category.
"""

from __future__ import annotations

import re

_FENCE = re.compile(r"```.*?```|~~~.*?~~~", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
#: Both kinds of code, fences first, for the one pass ``without_tag`` makes.
_CODE = re.compile(_FENCE.pattern + "|" + _INLINE_CODE.pattern, re.S)
#: ``(?<!\]\()`` refuses a markdown anchor link ``[see](#results)``; a
#: tag in plain parentheses ``(#laser)`` is still a tag. The trailing
#: lookahead is Unicode-aware on purpose: ``#eé`` is not the tag ``e``.
_TAG = re.compile(
    r"(?<!\]\()(?<![\w#&/.?])#([A-Za-z](?:[A-Za-z0-9_-]{0,30}[A-Za-z0-9_])?)(?![\w-])"
)


def parse_tags(body_md: str) -> list[str]:
    """Return the tags in a body, lower-cased, first occurrence first."""
    text = _INLINE_CODE.sub(" ", _FENCE.sub(" ", body_md or ""))
    seen: dict[str, None] = {}
    for match in _TAG.finditer(text):
        seen.setdefault(match.group(1).lower(), None)
    return list(seen)


def without_tag(body_md: str, tag: str) -> str:
    """Return ``body_md`` with every ``#tag`` (any case) taken out.

    The same rule as :func:`parse_tags`, so only what counts as that tag
    goes: ``#conclusions`` or ``C#conclusion`` stay, and so does the text
    inside code (a fence or a code span), which is not a tag there.
    """
    want = tag.lower()

    def strip(text: str) -> str:
        return _TAG.sub(
            lambda m: "" if m.group(1).lower() == want else m.group(0), text
        )

    out, at = [], 0
    for code in _CODE.finditer(body_md or ""):
        out += [strip(body_md[at : code.start()]), code.group(0)]
        at = code.end()
    out.append(strip((body_md or "")[at:]))
    return "".join(out)
