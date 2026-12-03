"""A failed run is said on the page, not left in the History table.

The page's ``failureNotice`` runs under node over queue answers shaped as
``/api/queue`` serves them; the demo's ``fail()`` pins that a failed item
reaches that answer as ``failed`` with its exit message.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_web_theme.testing import node_available

_PKG = Path(__file__).resolve().parents[1] / "geecs_scanner"


def _item(uid: str, state: str, detail: str = "") -> dict:
    return {
        "item_uid": uid,
        "state": state,
        "summary": f"count · {uid}",
        "detail": detail,
    }


def _notices(cases: list[tuple[dict, str | None]]) -> list:
    script = (_PKG / "static" / "scanner.js").read_text()
    m = re.search(
        r"\n  function failureNotice\(q, shown\) \{\n(.*?)\n  \}\n", script, re.S
    )
    assert m, "failureNotice is a top-level function of the page's IIFE"
    k = re.search(r"var K = \{[^}]*\};", script).group(0)
    harness = (
        k
        + f"\nfunction failureNotice(q, shown) {{\n{m.group(1)}\n}}\n"
        + f"var cases = {json.dumps(cases)};\n"
        + "console.log(JSON.stringify(cases.map(function (c) { return failureNotice(c[0], c[1]); })));\n"
    )
    out = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    return json.loads(out.stdout)


def test_the_newest_failure_is_said_once() -> None:
    if not node_available():  # pragma: no cover
        pytest.skip("node not available")
    timeout = "Plan failed: TimeoutError: ca://bella:cam_x:save:SP"
    failed = _item("a", "failed", timeout)
    idle_failed = {"running": None, "waiting": [], "finished": [failed]}
    with_waiting = {
        "running": None,
        "waiting": [_item("b", "queued")],
        "finished": [failed],
    }
    first, again, waiting = _notices(
        [(idle_failed, None), (idle_failed, "a"), (with_waiting, None)]
    )
    assert first["uid"] == "a"
    assert timeout in first["text"] and "Start submits a new scan" in first["text"]
    assert again is None  # dismissed or already shown: never repeated
    assert "Start queue" in waiting["text"]


def test_no_notice_for_success_stop_running_or_an_older_failure() -> None:
    if not node_available():  # pragma: no cover
        pytest.skip("node not available")
    failed = _item("a", "failed", "Plan failed: boom")
    cases = [
        ({"running": None, "waiting": [], "finished": []}, None),
        (
            {"running": None, "waiting": [], "finished": [_item("c", "ok"), failed]},
            None,
        ),
        ({"running": None, "waiting": [], "finished": [_item("d", "degraded")]}, None),
        ({"running": _item("e", "running"), "waiting": [], "finished": [failed]}, None),
    ]
    assert _notices(cases) == [None, None, None, None]


def test_a_failed_item_reaches_the_queue_answer_with_its_message(
    client: TestClient, preset_doc: dict, manager
) -> None:
    body = {"preset": preset_doc, "acknowledged": ["gateway_liveness"]}
    assert client.post("/api/submit", json=body).status_code == 200
    manager.fail("Plan failed: TimeoutError: ca://bella:cam_x:save:SP")
    done = client.get("/api/queue").json()["finished"][0]
    assert done["state"] == "failed"
    assert "TimeoutError: ca://bella:cam_x:save:SP" in done["detail"]
