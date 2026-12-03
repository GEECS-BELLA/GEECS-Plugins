"""``zoom.js``: a plain click on a note's image toggles it to full width.

Run under node against a fake link inside a grid figure; a click is
handed to the script's document listener with a chosen button and
modifiers, and the case reports the classes, the title and whether the
browser's own navigation was stopped. Both pages load the script.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_web_theme.testing import node_available

from geecs_logbook.app import create_app

_ZOOM = Path(__file__).resolve().parents[1] / "geecs_logbook/static/zoom.js"

_HARNESS = r"""
const fs = require("fs");
// `node -e` has no script path in argv, so the arguments are the LAST two.
const [src, clicksJson] = process.argv.slice(-2);
const listeners = {};
const document = { addEventListener: (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); } };
function classes() {
  const s = new Set();
  return { contains: (c) => s.has(c), toggle: (c, on) => { if (on) s.add(c); else s.delete(c); }, list: () => [...s] };
}
const fig = { tagName: "FIGURE", classList: classes() };
const link = {
  classList: classes(), title: "", attrs: {},
  setAttribute(k, v) { this.attrs[k] = v; },
  closest: (sel) => (sel === "a.zoom" ? link : sel === "figure" ? fig : null),
};
const img = { closest: (sel) => link.closest(sel) };
const other = { closest: () => null };
new Function("document", fs.readFileSync(src, "utf8"))(document);
const out = [];
for (const c of JSON.parse(clicksJson)) {
  let stopped = false;
  const ev = Object.assign({ button: 0, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false,
    defaultPrevented: false, target: c.on === "other" ? other : img,
    preventDefault() { stopped = true; } }, c.ev || {});
  listeners.click.forEach((fn) => fn(ev));
  out.push({ stopped, link: link.classList.list(), fig: fig.classList.list(),
    expanded: link.attrs["aria-expanded"] || null, title: link.title });
}
process.stdout.write(JSON.stringify(out));
"""


def clicks(*events: dict) -> list[dict]:
    """What the page looks like after each click, in order."""
    if not node_available():
        pytest.skip("node not installed")
    out = subprocess.run(
        ["node", "-e", _HARNESS, str(_ZOOM), json.dumps(list(events))],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(out.stdout)


def test_a_plain_click_enlarges_and_a_second_shrinks() -> None:
    """The link and its figure take ``zoomed``; the browser does not navigate."""
    first, second = clicks({}, {})
    assert first["stopped"] and first["link"] == ["zoomed"] == first["fig"]
    assert first["expanded"] == "true" and first["title"].startswith("Click to shrink")
    assert second["stopped"] and second["link"] == [] == second["fig"]
    assert second["expanded"] == "false" and second["title"].startswith(
        "Click to enlarge"
    )


@pytest.mark.parametrize(
    "ev",
    [
        {"metaKey": True},
        {"ctrlKey": True},
        {"shiftKey": True},
        {"altKey": True},
        {"button": 1},
    ],
)
def test_a_modified_or_middle_click_is_the_browsers(ev: dict) -> None:
    """⌘/Ctrl/Shift/Alt and the middle button open the file, untouched."""
    (r,) = clicks({"ev": ev})
    assert not r["stopped"] and r["link"] == []


def test_a_click_elsewhere_is_ignored() -> None:
    """Only a click inside a zoom link does anything."""
    (r,) = clicks({"on": "other"})
    assert not r["stopped"] and r["link"] == []


def test_both_pages_load_the_script(share: Path, tmp_path: Path) -> None:
    """The scans book's day page and the ops book's month page."""
    client = TestClient(
        create_app("Undulator", base_directory=share, notes_db=tmp_path / "n.db")
    )
    for url in ("/day/2026-09-11", "/month/2026-09"):
        assert "/static/zoom.js" in client.get(url).text, url
