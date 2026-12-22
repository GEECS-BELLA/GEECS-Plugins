"""live_analysis_rules.js under node: each row one rule of the live-analysis page (skipped without node)."""

from __future__ import annotations

from typing import Any

from tests._node import call_all, needs_node

NAMES = ["unique_id", "flags", "charge_pC"]


def sample(id_: Any, value: Any, stamp: Any = 100.0, names: list[str] = NAMES) -> dict:
    return {"names": names, "values": [id_, 0, value], "stamp": stamp}


ROWS: list[tuple[str, str, list[Any], Any]] = [
    # the elements, named by the IOC's own layout (append-only: either may be the longer)
    ("readings: each element by its layout name", "readings", [["a", "b"], [1, 2]], [{"index": 0, "name": "a", "value": 1}, {"index": 1, "name": "b", "value": 2}]),
    ("readings: an element the layout does not name", "readings", [["a"], [1, 2]], [{"index": 0, "name": "a", "value": 1}, {"index": 1, "name": "element 1", "value": 2}]),
    ("readings: a name with no value yet", "readings", [["a", "b"], [1]], [{"index": 0, "name": "a", "value": 1}, {"index": 1, "name": "b", "value": None}]),
    # the flags as the contract names its bits
    ("flags: none set", "flagWords", [0], "none"),
    ("flags: NoBeam alone", "flagWords", [2], "NoBeam"),
    ("flags: NoResult and Edited", "flagWords", [9], "NoResult · Edited"),
    ("flags: a bit the contract does not name", "flagWords", [18], "NoBeam · bit 4"),
    ("flags: unread", "flagWords", [None], ""),
    # a frame's identity: its id and its stamp; none before the first frame
    ("key: id and stamp", "frameKey", [sample(7, 1.5)], "7|100"),
    ("key: the IOC's NaN sample before the first frame", "frameKey", [sample(None, None, None)], None),
    ("key: no id is no frame, whatever its stamp", "frameKey", [sample(None, None, 631152000.0)], None),
    ("record: the sample before the first frame adds nothing", "record", [None, sample(None, None, 631152000.0), 0], {"layout": "unique_id,flags,charge_pC", "key": None, "points": {}}),
    # the trend kept per value element (never the id or the flags)
    ("record: a first frame", "record", [None, sample(7, 1.5), 0], {"layout": "unique_id,flags,charge_pC", "key": "7|100", "points": {"charge_pC": [[100000, 1.5]]}}),
    ("record: the same frame asked again adds nothing", "record", [{"layout": "unique_id,flags,charge_pC", "key": "7|100", "points": {"charge_pC": [[100000, 1.5]]}}, sample(7, 1.5), 0], {"layout": "unique_id,flags,charge_pC", "key": "7|100", "points": {"charge_pC": [[100000, 1.5]]}}),
    ("record: a failed value is a gap, never a zero", "record", [{"layout": "unique_id,flags,charge_pC", "key": "7|100", "points": {"charge_pC": [[100000, 1.5]]}}, sample(8, None, 101.0), 0], {"layout": "unique_id,flags,charge_pC", "key": "8|101", "points": {"charge_pC": [[100000, 1.5], [101000, None]]}}),
    ("record: a new layout starts afresh", "record", [{"layout": "unique_id,flags,old", "key": "7|100", "points": {"old": [[100000, 1.0]]}}, sample(8, 2.0, 101.0), 0], {"layout": "unique_id,flags,charge_pC", "key": "8|101", "points": {"charge_pC": [[101000, 2.0]]}}),
    ("record: no stamp, the page's time", "record", [None, sample(7, 1.5, None), 5000], {"layout": "unique_id,flags,charge_pC", "key": "7|null", "points": {"charge_pC": [[5000, 1.5]]}}),
    ("record: past the cap the oldest go", "record", [{"layout": "unique_id,flags,charge_pC", "key": "7|100", "points": {"charge_pC": [[1, 1], [2, 2]]}}, sample(8, 3.0, 101.0), 0, 2], {"layout": "unique_id,flags,charge_pC", "key": "8|101", "points": {"charge_pC": [[2, 2], [101000, 3.0]]}}),
    # the source: a link only when the registry knows the stream's device and a page draws it
    ("source: a link to the device's page", "sourceLine", [{"stream": "B:ict:Pva1:Image", "source": {"name": "ict", "kind": "trace"}}, "/room"], {"text": "B:ict:Pva1:Image", "href": "/room/device/trace/ict", "name": "ict"}),
    ("source: no roster device", "sourceLine", [{"stream": "B:x:Image", "source": None}, ""], {"text": "B:x:Image", "href": None, "name": None, "note": "no device on the module's roster serves it"}),
    ("source: a family no page draws", "sourceLine", [{"stream": "B:x:Image", "source": {"name": "x", "kind": None}}, ""], {"text": "B:x:Image", "href": None, "name": "x", "note": "no page draws its family"}),
    ("source: no stream", "sourceLine", [{"stream": ""}, ""], {"text": "the analysis names no stream", "href": None, "name": None}),
    # the steps as text, one step a line
    ("steps: one a line", "stepsText", ['[{"bounds":[[1,2],[3,4]],"step":"roi"},{"step":"background"}]'], '{"bounds":[[1,2],[3,4]],"step":"roi"}\n{"step":"background"}'),
    ("steps: none", "stepsText", ["[]"], "no steps"),
    ("isSample: the route's body", "isSample", [{"names": ["UniqueId"], "values": [1]}], True),
    ("isSample: an answer that is not one (a proxy's page read as {})", "isSample", [{}], False),
    ("isSample: nothing", "isSample", [None], False),
    ("steps: cut text shown as served", "stepsText", ['[{"step":"ro'], '[{"step":"ro'),
    ("steps: unread", "stepsText", [None], "—"),
    # values shown by the camera page's rule
    ("shown: a number", "shown", [1.23456], "1.235"),
    ("shown: null", "shown", [None], "—"),
]  # fmt: skip


@needs_node
def test_every_row() -> None:
    got = call_all("live_analysis_rules.js", [(fn, args) for _, fn, args, _ in ROWS])
    for (name, _, _, want), answer in zip(ROWS, got):
        assert answer == want, name
