"""FRAME_CONTRACT.md and the code name the same things."""

from __future__ import annotations

import re
from pathlib import Path

from geecs_frame_relay import contract

PAGE = (Path(__file__).parent.parent / "FRAME_CONTRACT.md").read_text()


def _first_column(table: str) -> list[str]:
    block = re.search(
        rf"<!-- pinned:{table} -->\n(.*?)<!-- /pinned:{table} -->", PAGE, re.S
    )
    assert block, f"FRAME_CONTRACT.md has no pinned:{table} table"
    rows = [r for r in block.group(1).splitlines() if r.startswith("|")][2:]
    return [r.split("|")[1].strip().strip("`") for r in rows]


def test_the_version_is_the_title_s() -> None:
    assert PAGE.startswith(f"# The frame contract, version {contract.VERSION}\n")


def test_query_parameters() -> None:
    assert tuple(_first_column("query")) == contract.QUERY


def test_headers() -> None:
    assert tuple(_first_column("headers")) == contract.HEADERS


def test_statuses() -> None:
    assert tuple(int(s) for s in _first_column("statuses")) == contract.STATUSES


def test_refusal_keys() -> None:
    assert tuple(_first_column("refusal")) == contract.REFUSAL_KEYS
    holders = re.search(r"`holders` \| one object per stream held: (.*?) \|", PAGE)
    assert holders
    assert tuple(re.findall(r"`(\w+)`", holders.group(1))) == contract.HOLDER_KEYS


def test_forms_modes_and_encodings_are_named_on_the_page() -> None:
    for word in contract.FORMS + contract.BIN_MODES + contract.ENCODINGS:
        assert f"`{word}`" in PAGE


def test_the_rate_ceiling() -> None:
    ceiling = re.search(r"<!-- pinned:ceiling -->(.*?)<!-- /pinned:ceiling -->", PAGE)
    assert ceiling
    assert float(ceiling.group(1)) == contract.MAX_RATE_HZ
