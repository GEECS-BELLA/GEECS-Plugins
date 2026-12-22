"""The top bar's page switcher: read from one variable, opened elsewhere.

The menu is server-rendered (``geecs_web_theme.web.surface_menu``) from
``GEECS_SURFACES``; ``kit.js`` only places it and marks the page already
open, which runs here under node.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient

from geecs_web_theme import static_dir
from geecs_web_theme.testing import node_available
from geecs_web_theme.web import (
    SURFACES_ENV,
    Surface,
    make_templates,
    surface_menu,
    surfaces_from_env,
)

_LIST = (
    "Data Portal=https://door.example/portal; Scanner=http://10.0.0.5:8300 ;"
    " Logbook = https://door.example/undulator/logbook/"
)


def test_entries_are_read_in_order_and_trimmed() -> None:
    assert surfaces_from_env({SURFACES_ENV: _LIST}) == [
        Surface("Data Portal", "https://door.example/portal"),
        Surface("Scanner", "http://10.0.0.5:8300"),
        Surface("Logbook", "https://door.example/undulator/logbook/"),
    ]


@pytest.mark.parametrize(
    "entry",
    [
        "Bad=javascript:alert(1)",
        "Bad=/portal",
        "Bad=ftp://host/x",
        "=https://door.example/x",
        "no separator at all",
        "Bad=https://",
        "",
    ],
)
def test_an_entry_that_cannot_be_opened_is_dropped(entry: str) -> None:
    assert surfaces_from_env({SURFACES_ENV: f"{entry};Ok=https://door.example/ok"}) == [
        Surface("Ok", "https://door.example/ok")
    ]


def test_unset_renders_nothing() -> None:
    assert surface_menu({}) == ""
    assert surface_menu({SURFACES_ENV: " ; "}) == ""


def test_every_entry_opens_in_a_new_window_and_is_escaped() -> None:
    html = str(
        surface_menu(
            {SURFACES_ENV: 'A<b>=https://h.example/a?x=1&y="2"; B=https://h.example/b'}
        )
    )
    assert html.count('target="_blank" rel="noopener"') == 2
    assert "A&lt;b&gt;" in html and "<b>" not in html
    assert "x=1&amp;y=&quot;2&quot;" in html
    assert 'popovertarget="geecs-surfaces"' in html and 'id="geecs-surfaces"' in html


def test_every_template_gets_the_menu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "page.html").write_text("<header>{{ surface_menu() }}</header>")
    templates = make_templates(tmp_path)
    app = FastAPI()

    @app.get("/")
    def page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "page.html", {})

    client = TestClient(app)
    assert client.get("/").text == "<header></header>"
    monkeypatch.setenv(SURFACES_ENV, "Portal=https://door.example/portal")
    assert 'href="https://door.example/portal"' in client.get("/").text


_KIT = r"""
global.window = { GEECS_THEME: { themes: [], densities: [] }, location: {} };
global.document = {
  readyState: "loading", documentElement: { setAttribute() {}, getAttribute() { return null; } },
  addEventListener() {}, querySelector() { return null; }, querySelectorAll() { return []; },
  getElementById() { return null; },
};
require(process.argv[1]);
const links = JSON.parse(process.argv[2]).map((href) => ({ href }));
const out = JSON.parse(process.argv[3]).map((here) => {
  const hit = window.GeecsKit.currentSurface(links, new URL(here));
  return hit ? hit.href : null;
});
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not node_available(), reason="node not installed")
def test_the_open_page_is_marked_by_its_longest_matching_address() -> None:
    links = [
        "https://door.example/portal",
        "https://door.example/undulator/logbook/",
        "https://door.example/",
        "http://10.0.0.5:8300",
    ]
    heres = [
        "https://door.example/portal/run/26_1210/5",
        "https://door.example/portalx/page",
        "https://door.example/undulator/logbook/day/2026-12-21",
        "http://10.0.0.5:8300/?tab=queue",
        "http://10.0.0.5:8310/",
    ]
    result = subprocess.run(
        [
            "node",
            "-e",
            _KIT,
            str(static_dir() / "kit.js"),
            json.dumps(links),
            json.dumps(heres),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == [
        "https://door.example/portal",
        "https://door.example/",
        "https://door.example/undulator/logbook/",
        "http://10.0.0.5:8300",
        None,
    ]


_REPO = Path(__file__).resolve().parents[2]
_SKIP = {".claude", "extras", "docs", "tests", ".git", "node_modules", "site"}


def _top_bar_templates() -> list[Path]:
    found = []
    for page in _REPO.glob("*/**/templates/**/*.html"):
        if _SKIP.intersection(page.relative_to(_REPO).parts):
            continue
        if 'class="topbar"' in page.read_text(encoding="utf-8"):
            found.append(page)
    return found


def test_every_surfaces_top_bar_carries_the_menu() -> None:
    pages = _top_bar_templates()
    assert len(pages) >= 10, pages  # the walk still finds the surfaces
    missing = [
        str(p.relative_to(_REPO))
        for p in pages
        if "surface_menu()" not in p.read_text()
    ]
    assert not missing, f"a top bar without {{{{ surface_menu() }}}}: {missing}"
