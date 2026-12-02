"""The shot gate's frame: what makes it safe, and that a rendered frame reads back."""

from __future__ import annotations

import json

import pytest

from geecs_core.shot_gate import (
    PROTOCOL_VERSION,
    GateMessage,
    InterlockVerdict,
    parse_frame,
    render_frame,
)


def frame_body(
    ok: bool = True,
    reason: str = "",
    stamp: float | None = None,
    *,
    v: int = PROTOCOL_VERSION,
    interlocks: dict | None = None,
) -> dict:
    """One frame body, one interlock by default (extra keys are ignored by readers)."""
    if interlocks is None:
        interlocks = {
            "Camera Check": {
                "unsafe": not ok,
                "diagnostic": reason,
                "evaluated": 1790000000.0,
                "data_stamp": stamp,
            }
        }
    return {
        "v": v,
        "seq": 0,
        "ok": ok,
        "reason": "" if ok else reason,
        "interlocks": interlocks,
    }


def _parse(body: dict | bytes) -> GateMessage:
    return parse_frame(body if isinstance(body, bytes) else json.dumps(body).encode())


def test_a_safe_frame_is_safe_and_carries_its_data_stamps() -> None:
    message = _parse(frame_body(True, stamp=1790000000.05))
    assert message == GateMessage(True, "", (1790000000.05,))
    steady = _parse(frame_body(True, stamp=None))  # a vacuum gauge: no data stamp
    assert steady.safe and steady.data_stamps == ()


def test_an_unsafe_interlock_is_not_safe_even_when_ok_says_so() -> None:
    body = frame_body(True)
    body["interlocks"]["Vacuum"] = {"unsafe": True, "diagnostic": "1e-4 Torr"}
    message = _parse(body)
    assert not message.safe and message.reason == "Vacuum: 1e-4 Torr"
    unsafe = _parse(frame_body(False, "centroidx off target by 7.2 px"))
    assert not unsafe.safe and unsafe.reason == "centroidx off target by 7.2 px"


@pytest.mark.parametrize(
    "body, why",
    [
        (frame_body(True, v=2), "protocol version 2"),
        (frame_body(True, interlocks={}), "no interlocks registered"),
        ({"v": 1, "ok": True}, "no interlocks"),
        (frame_body(True, interlocks={"A": {"unsafe": "no"}}), "no unsafe flag"),
        (frame_body(True, stamp="soon"), "data_stamp"),  # type: ignore[arg-type]
        (b"not json", "not understood"),
        (b"[1, 2]", "not a JSON object"),
        (b"\xff\xfe", "not understood"),  # not UTF-8
        pytest.param(b"[" * 60000, "RecursionError", id="too-deep"),
        pytest.param(
            json.dumps(frame_body(True))
            .replace('"data_stamp": null', '"data_stamp": 1' + "0" * 400)
            .encode(),
            "not finite",
            id="stamp-overflows-a-float",
        ),
    ],
)
def test_a_frame_not_understood_is_not_safe(body, why: str) -> None:
    message = _parse(body)
    assert not message.safe and why in message.reason


class TestRenderReadsBack:
    """A frame the server renders is read by the same module's parser."""

    def read(self, *args) -> GateMessage:
        return parse_frame(render_frame(*args).encode("utf-8"))

    def test_safe_with_its_stamps(self) -> None:
        msg = self.read(True, "", {"a": InterlockVerdict(False, "", 7.0)})
        assert msg == GateMessage(True, "", (7.0,))

    def test_a_null_stamp_is_left_out(self) -> None:
        msg = self.read(True, "", {"a": InterlockVerdict(False)})
        assert msg.safe and msg.data_stamps == ()

    def test_ok_with_an_unsafe_entry_is_not_safe(self) -> None:
        msg = self.read(True, "", {"a": InterlockVerdict(True, "x")})
        assert not msg.safe and msg.reason == "a: x"

    def test_not_ok_carries_the_reason(self) -> None:
        msg = self.read(False, "why", {"a": InterlockVerdict(False, "", 1.0)})
        assert msg == GateMessage(False, "why", (1.0,))

    def test_no_interlocks_is_not_safe(self) -> None:
        assert not self.read(True, "", {}).safe

    def test_the_body_is_versioned(self) -> None:
        body = json.loads(render_frame(True, "", {}))
        assert body["v"] == PROTOCOL_VERSION

    def test_a_non_finite_stamp_is_refused(self) -> None:
        with pytest.raises(ValueError):
            render_frame(True, "", {"a": InterlockVerdict(False, "", float("nan"))})
