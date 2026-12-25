"""What the scan-variable and move pickers offer and what typed text means (static/scannables.js), under node."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_JS = Path(__file__).resolve().parents[1] / "geecs_scanner/static/scannables.js"

_HARNESS = r"""
const S = require(process.argv[1]), [list, typed] = JSON.parse(require("fs").readFileSync(0, "utf8"));
const rows = S.rows(list);
console.log(JSON.stringify([rows, typed.map((t) => (S.match(rows, t) || {}).name || null)]));
"""


def _run(devices: dict, typed: tuple[str, ...] = ()) -> list:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    listed = [{"name": d, "variables": [{"name": "x", "alias": "", "units": "", **v} for v in found]} for d, found in devices.items()]  # fmt: skip
    done = subprocess.run(["node", "-e", _HARNESS, str(_JS)], input=json.dumps([{"devices": listed}, list(typed)]), capture_output=True, text=True, timeout=30)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_aliased_first_by_alias_then_the_rest_by_name() -> None:
    rows, _ = _run(
        {
            "U_Zaber": [{"scan_as": "Position", "alias": "zed stage"}],
            "U_Jet": [{"scan_as": "Position.Axis 3", "alias": "Jet_Z (mm)", "units": "mm"}, {"scan_as": "b"}, {"scan_as": "A"}],
            "Box": [{"name": "c_delay", "scan_as": "C:Delay_RBV"}, {"name": "mode", "scan_as": None}],
            "u_emq": [{"scan_as": "Current"}],
        }
    )  # fmt: skip
    assert [r["name"] for r in rows] == [
        "U_Jet:Position.Axis 3",
        "U_Zaber:Position",
        "Box:C:Delay_RBV",  # the name a scan sends, never the list's own
        "u_emq:Current",
        "U_Jet:A",
        "U_Jet:b",
    ]
    assert rows[0] == {"name": "U_Jet:Position.Axis 3", "alias": "Jet_Z (mm)", "units": "mm"}  # fmt: skip


def test_typed_text_names_a_setting_in_any_case_or_by_an_alias_it_alone_has() -> None:
    devices = {
        "U_S1H": [{"scan_as": "Current", "alias": "Jet X"}],
        "U_Hexapod": [{"scan_as": "ypos"}],
        "U_EMQ": [{"scan_as": "Ch1", "alias": "shared"}, {"scan_as": "Ch2", "alias": "shared"}],
    }  # fmt: skip
    means = {
        "U_S1H:Current": "U_S1H:Current",
        "  u_s1h:current ": "U_S1H:Current",  # pasted off a log line
        "jet x": "U_S1H:Current",
        "U_S1H": None,  # a prefix is not a variable
        "   ": None,
        "shared": None,  # never a guess at which was meant
    }
    assert _run(devices, tuple(means))[1] == list(means.values())
