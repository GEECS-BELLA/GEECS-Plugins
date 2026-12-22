"""The page's number reader (SI prefixes) and duration text: si-number.js."""

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_PKG = Path(__file__).resolve().parents[1] / "geecs_scanner"

PARSE = {
    "3m": 0.003,
    "3M": 3e6,
    "1.1m": 0.0011,
    "-2.5u": -2.5e-6,
    "2.5µ": 2.5e-6,
    "500 n": 5e-7,
    "1.5k": 1500,
    "2G": 2e9,
    "4p": 4e-12,
    "7f": 7e-15,
    "1T": 1e12,
    ".5": 0.5,
    "1e-3": 0.001,
    "2E3k": 2e6,
    " 0.25 ": 0.25,
    "10": 10,
}
REFUSED = [
    "",
    " ",
    "m",
    "3 ms",
    "3mm",
    "3x",
    "1e",
    "0x12",
    "NaN",
    "Infinity",
    "1e999",
    "3,5",
    "1/2",
]
DURATION = {
    0.2: "< 1 s",
    12: "12 s",
    59.6: "1 min 00 s",
    250: "4 min 10 s",
    3725: "1 h 02 min 05 s",
    36000: "10 h 00 min 00 s",
}


def _run(body: str) -> dict:
    if not node_available():  # pragma: no cover
        pytest.skip("node not available")
    harness = "var window = {};\n" + (_PKG / "static/si-number.js").read_text() + body
    out = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    return json.loads(out.stdout)


def test_parse_reads_si_prefixes_and_refuses_anything_else() -> None:
    """A number may end in one case-sensitive SI prefix; units and expressions are refused."""
    data = _run(
        f"""
const P = window.GeecsNumber.parse;
console.log(JSON.stringify({{
  good: {json.dumps(list(PARSE))}.map(P),
  bad: {json.dumps(REFUSED)}.map(t => Number.isNaN(P(t))),
}}));
"""
    )
    assert data["good"] == list(PARSE.values())
    assert all(data["bad"]), dict(zip(REFUSED, data["bad"]))


def test_duration_reads_hours_minutes_seconds() -> None:
    """The scan estimate is hours, minutes and seconds, whole seconds."""
    data = _run(
        f"console.log(JSON.stringify({json.dumps(list(DURATION))}.map(window.GeecsNumber.duration)));"
    )
    assert data == list(DURATION.values())


def test_the_page_loads_it_first_and_its_decimal_fields_keep_text() -> None:
    """A number input would blank "3m"; the decimal fields are text, and the reader loads first."""
    page = (_PKG / "templates/console.html").read_text()
    first = page.index("path='si-number.js'")
    assert (
        first < page.index("path='sweep-composer.js'") < page.index("path='scanner.js'")
    )
    for field in ("period", "mv-val", "sweep-center"):
        start = page.index(f'id="{field}"')
        tag = page[start : page.index(">", start)]
        assert 'type="text"' in tag and 'inputmode="decimal"' in tag, field


def test_move_shows_the_number_a_prefixed_value_moves_to() -> None:
    """Move goes straight to a device: a prefix is echoed as its number before the click."""
    page = (_PKG / "templates/console.html").read_text()
    assert 'id="mv-val-hint"' in page
    script = (_PKG / "static/scanner.js").read_text()
    start = script.index('$("mv-val").addEventListener("input"')
    assert '$("mv-val-hint").textContent' in script[start : start + 400]
