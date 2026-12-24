"""The rail and the panel over a chosen kind: every kind listed, grouped, explained and linked."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_schemas import KIND_STORAGE, REFERS_TO, FileStorage
from geecs_web_theme.testing import node_available

from geecs_configurator.kinds import _PLACES, CONSUMERS, GROUPS, GUIDE, UNGROUPED, kinds, rail  # fmt: skip

LISTED = {k for k, s in KIND_STORAGE.items() if isinstance(s, FileStorage)} | {"family_file"}  # fmt: skip
_JS = Path(__file__).resolve().parents[1] / "geecs_configurator/static/configurator.js"


def _rail(page: str) -> str:
    return page[page.index('<aside class="rail">') : page.index("</aside>")]


def test_every_kind_the_rail_lists_has_its_text() -> None:
    """A new kind fails here until its author writes its ``GUIDE`` entry."""
    assert set(GUIDE) == LISTED
    for kind, guide in GUIDE.items():
        assert guide.group in GROUPS, kind
        assert guide.name and guide.what and guide.edit_when, kind
        # a word spelled like a kind is one: a typo would be shown as written, unlinked
        assert not [w for w in guide.builds_on if re.fullmatch(r"[a-z_]+", w) and w not in GUIDE], kind  # fmt: skip
        # what the documents name is REFERS_TO's to say, once
        assert not set(guide.builds_on) & set(REFERS_TO.get(kind, ())), kind


def test_the_rail_shows_every_kind_once_grouped_by_plain_name(client: TestClient) -> None:  # fmt: skip
    nav = _rail(client.get("/?experiment=Bench&kind=preset").text)
    assert sorted(re.findall(r"kind=(\w+)\"", nav)) == sorted(LISTED)
    assert re.findall(r"<h4>(.*?)</h4>", nav) == list(GROUPS)
    assert re.search(r'kind=preset" aria-current="page">Presets</a>', nav)
    marked = set(re.findall(r'kind=(\w+)"[^>]*>[^<]*<span class="tier"', nav))
    assert marked == {k.kind for k in kinds() if k.group and k.tier != "operator"}
    assert ">read-only</span>" in nav and ">operator</span>" not in nav


def test_a_kind_without_text_is_still_listed_last(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.delitem(GUIDE, "scan_type")
    *_, (title, _, members) = rail(kinds())
    assert (title, [k.name for k in members]) == (UNGROUPED[0], ["Scan type"])
    page = client.get("/?experiment=Bench&kind=scan_type").text
    assert "<h1>Scan type</h1>" in page and "kind=scan_type" in _rail(page)


def test_builds_on_and_used_by_follow_the_tables() -> None:
    listed = {k.kind: k for k in kinds()}
    for kind, named in REFERS_TO.items():
        for other in named:
            shown = (kind, other) != ("optimizer_config", "himg_job")  # a name only
            assert (other in {r.kind for r in listed[kind].builds_on}) == shown, kind
            assert (kind in {r.kind for r in listed[other].used_by}) == shown, other
    for kind, readers in CONSUMERS.items():
        places = [r.name for r in listed[kind].used_by if not r.kind]
        assert places and set(places) <= set(_PLACES.values()), (kind, readers)


def test_the_panel_over_a_kind(client: TestClient) -> None:
    page = client.get("/?experiment=Bench&kind=setup&id=low_power.yaml").text
    about = page[page.index('class="panel about"') : page.index(">Files<")]
    assert "<h1>Setups</h1>" in about and '<code class="dim">setup</code>' in about
    assert all(f"<dt>{t}</dt>" in about for t in ("Edit when", "Builds on", "Used by"))
    assert 'href="/?experiment=Bench&amp;kind=screen">Screens</a>' in about
    assert "other setups" in about and "LabVIEW devices" in about


@pytest.mark.parametrize("kind", ["panel_devices", "native_devices", "camera_panel"])
def test_an_experiment_run_from_labview_is_told_none_is_normal(client: TestClient, kind: str) -> None:  # fmt: skip
    page = client.get(f"/?experiment=Bench&kind={kind}").text
    assert GUIDE[kind].empty and GUIDE[kind].empty in page and "LabVIEW" in GUIDE[kind].empty  # fmt: skip
    assert "None in Bench yet." in client.get("/?experiment=Bench&kind=preset").text


def test_find_over_the_files_only_when_there_are_many(client: TestClient, root: Path) -> None:  # fmt: skip
    assert 'id="find-doc"' not in client.get("/?experiment=Bench&kind=trigger_profile").text  # fmt: skip
    assert 'aria-label="Find in Setups"' in _with_setups(client, root)


def _with_setups(client: TestClient, root: Path) -> str:
    for i in range(8):
        (root / f"scanner_configs/experiments/Bench/setups/s{i}.yaml").write_text(f"name: s{i}\nsteps:\n  - {{do: wait, seconds: 1}}\n")  # fmt: skip
    return client.get("/?experiment=Bench&kind=setup").text


_FIND = """
const on = {}, find = { value: "", addEventListener: (k, f) => { on[k] = f; } }, count = { textContent: "" };
const rows = ["low_power.yaml", "far.yaml", "Low.yaml"].map((t) => ({ textContent: t, hidden: false }));
global.window = { GeecsOperator: { get: () => "" } };
global.document = { body: { dataset: { kind: "setup", id: "" } }, querySelector: () => null, querySelectorAll: () => rows,
  getElementById: (id) => ({ "find-doc": find, "find-doc-count": count })[id] || null };
require(process.argv[1]);
const at = (text) => { find.value = text; on.input(); return [rows.map((r) => r.hidden), count.textContent]; };
console.log(JSON.stringify([at("LOW"), at("")]));
"""


def test_find_hides_the_files_that_miss_the_words() -> None:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    done = subprocess.run(["node", "-e", _FIND, str(_JS)], text=True, capture_output=True, timeout=30)  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [[[False, True, False], "2 of 3 shown"], [[False] * 3, ""]]  # fmt: skip
