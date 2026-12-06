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


def _item(uid: str, state: str, detail: str = "", word: str | None = None) -> dict:
    return {
        "item_uid": uid,
        "state": state,
        "word": word or state,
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


TIMEOUT = "Plan failed: TimeoutError: ca://bella:cam_x:save:SP"


def _failed_queue(client: TestClient, preset_doc: dict, manager) -> dict:
    """The demo's own ``/api/queue`` answer just after a failure."""
    body = {"preset": preset_doc, "acknowledged": ["gateway_liveness"]}
    assert client.post("/api/submit", json=body).status_code == 200
    manager.fail(TIMEOUT)
    return client.get("/api/queue").json()


def test_a_failed_item_reaches_the_queue_answer_with_its_message(
    client: TestClient, preset_doc: dict, manager
) -> None:
    q = _failed_queue(client, preset_doc, manager)
    done = q["finished"][0]
    assert done["state"] == "failed" and TIMEOUT in done["detail"]
    assert q["running"] is None and q["waiting"], "the failed scan waits at the front"


def test_the_newest_failure_is_said_once(
    client: TestClient, preset_doc: dict, manager
) -> None:
    if not node_available():  # pragma: no cover
        pytest.skip("node not available")
    q = _failed_queue(client, preset_doc, manager)
    uid = q["finished"][0]["item_uid"]
    first, again = _notices([(q, None), (q, uid)])
    assert first["uid"] == uid
    assert first["text"].startswith("Last scan failed: ") and TIMEOUT in first["text"]
    assert "back at the front" in first["text"] and "Start queue" in first["text"]
    assert again is None  # dismissed or already shown: never repeated
    # the operator removed the failed scan's copy, then reloaded
    skipped = dict(q, waiting=[_item("b", "queued")])
    (after,) = _notices([(skipped, None)])
    assert "back at the front" not in after["text"]
    assert "runs count · b next" in after["text"]


def test_a_halt_is_said_as_halted() -> None:
    if not node_available():  # pragma: no cover
        pytest.skip("node not available")
    halted = _item("h", "failed", "halted by the manager", word="halted")
    (notice,) = _notices(
        [({"running": None, "waiting": [], "finished": [halted]}, None)]
    )
    assert notice["text"].startswith("Last scan halted: ")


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
        (
            {
                "running": None,
                "waiting": [],
                "finished": [_item("d", "degraded", word="stopped")],
            },
            None,
        ),
        ({"running": _item("e", "running"), "waiting": [], "finished": [failed]}, None),
    ]
    assert _notices(cases) == [None, None, None, None]
