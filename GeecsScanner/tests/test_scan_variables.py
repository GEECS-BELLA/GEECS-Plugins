"""The scan-variable listing judged against the worker's own device tree."""

from __future__ import annotations

import pytest

from geecs_schemas import ScanVariables

from geecs_scanner.service import ScannerService
from geecs_scanner.service.demo import DemoQueueClient, DemoResolver
from geecs_scanner.service.streams import StreamCache

_CATALOG = {
    "variables": {
        "Slit": {"target": "U_S1H:Current", "kind": "motor"},
        "Jet z": {"target": "U_ESP_JetXYZ:Position Axis 3", "kind": "motor"},
        "Lamp": {"target": "U_1HzShiftedBox:delay.Channel_C", "kind": "setpoint"},
    }
}

#: What the worker bound: the slit and the jet axis by its safe name.
_TREE = ["U_S1H", "U_S1H.current", "U_ESP_JetXYZ.position_axis_3"]


class _Catalog(DemoResolver):
    def scan_variable_catalog(self):
        return ScanVariables.model_validate(_CATALOG)


def _listing(tree, *, reopening: bool = False) -> dict:
    streams = StreamCache()

    class _Client(DemoQueueClient):
        def allowed_device_names(self):
            if isinstance(tree, Exception):
                raise tree
            return list(tree)

    service = ScannerService(
        _Client(streams, period=0),
        _Catalog(),
        experiment="Exp",
        identity="test",
        streams=streams,
    )
    if reopening:
        service._reopening.set()
    return {v.name: v for v in service.scan_variables()}


def test_an_entry_the_worker_does_not_know_is_not_scannable() -> None:
    """A LabVIEW name left behind when the device moved native: the preflight would refuse it."""
    rows = _listing(_TREE)
    assert rows["Slit"].scannable and rows["Slit"].target == "U_S1H:Current"
    # Spelled as a person types it: the worker's safe name matches, so it stays.
    assert rows["Jet z"].scannable
    lamp = rows["Lamp"]
    assert not lamp.scannable
    assert "U_1HzShiftedBox:delay.Channel_C" in lamp.reason


@pytest.mark.parametrize("tree", [[], RuntimeError("manager unreachable")])
def test_no_tree_judges_nothing(tree) -> None:
    """A closed environment or no manager: every entry stays as listed."""
    rows = _listing(tree)
    assert all(v.scannable and v.reason is None for v in rows.values())


def test_mid_reopen_judges_nothing() -> None:
    """The tree is the old environment's until the reopen ends: no verdict from it."""
    rows = _listing(_TREE, reopening=True)
    assert all(v.scannable and v.reason is None for v in rows.values())
