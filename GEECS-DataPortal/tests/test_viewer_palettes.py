"""Every camera viewer's colour maps, held together.

The browser viewers' one palette list (GeecsWebTheme's ``frame-viewer.js``:
``PALETTES``) against the maps this portal offers (``plotter.images.CMAPS``)
and the tables it draws with (GEECS-Data-Utils' ``io/colour_tables.py``). The
test lives here because this package depends on both of the others, so a
change to any of the three files runs it (docs/web_services/camera_viewers.md).
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from geecs_data_utils.io import colour_tables
from geecs_web_theme import static_dir

from geecs_portal.plotter.images import CMAPS

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")  # fmt: skip

_VIEWER = """
const v = require(process.argv[1]);
console.log(JSON.stringify({ ids: v.PALETTES.map((p) => p.id), labels: v.PALETTES.map((p) => p.label),
  drawn: v.PALETTES.map((p) => v.knownMap(p.id)), maps: Object.keys(v.MAPS), names: v.paletteNames,
  default: v.DEFAULT_PALETTE, ni_binary: v.NI_BINARY, labview: v.LABVIEW }));
"""


def _viewer() -> dict:
    """frame-viewer.js's palette registry and the tables it holds, as node evaluates them."""
    path = str(static_dir() / "frame-viewer.js")
    return json.loads(subprocess.check_output(["node", "-e", _VIEWER, path], text=True))


@needs_node
def test_the_viewers_list_is_whole_and_offered_here() -> None:
    """Every map the viewers draw is listed (none listed they cannot draw), labelled, the default among them, and the portal offers each."""
    v = _viewer()
    assert (
        all(v["drawn"])
        and v["names"] == v["ids"]
        and len(set(v["ids"])) == len(v["ids"])
    )
    assert (
        set(v["maps"]) <= set(v["ids"])
        and all(v["labels"])
        and v["default"] in v["ids"]
    )
    alias = {"grey": "gray"}  # matplotlib spells it gray
    assert [i for i in v["ids"] if alias.get(i, i) not in CMAPS] == []


@needs_node
def test_the_tables_drawn_twice_are_one() -> None:
    """GEECSplotter's LabVIEW tables and NI's Binary table: the browser's copy is GEECS-Data-Utils', value for value."""
    v = _viewer()
    assert v["labview"] == colour_tables.TABLES
    assert [tuple(c) for c in v["ni_binary"]] == list(colour_tables.NI_BINARY)
