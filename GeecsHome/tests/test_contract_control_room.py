"""The Control Room's own app behind the home: a change to ``/api/home/devices`` fails here."""

from __future__ import annotations

import httpx
from geecs_control_room.app import create_app
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings

from geecs_home.sources import Sources

ROSTER = [
    {"name": "Fine", "family": "motor_record", "state": "live"},
    {"name": "Alarmed", "family": "motor_record", "state": "live"},
    {"name": "Unread", "family": "motor_record", "state": "live"},
    {"name": "Gone", "family": "motor_record", "state": "unreachable"},
]
VERDICT = {"Fine": "live", "Alarmed": "error", "Gone": "unreachable"}


def _module(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/devices"):
        return httpx.Response(200, json={"experiment": "Bench", "devices": ROSTER})
    if path.endswith("/journal"):
        return httpx.Response(200, json=[])
    name = path.rsplit("/", 1)[-1]
    if name not in VERDICT:
        raise httpx.ReadTimeout("too long")
    role = {"role": "readback", "axis": None, "verdict": VERDICT[name]}
    return httpx.Response(200, json={"heartbeat": "live", "roles": [role]})


async def test_the_control_rooms_answer_is_read(tmp_path):
    settings = Settings(experiment="Bench", configs_root=tmp_path, canopy_url="http://canopy.test", read_key="k")  # fmt: skip
    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(_module))  # fmt: skip
    room = create_app(settings, module)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=room))
    answer = await Sources(client).devices("http://room")
    assert answer["ok"], answer
    rows = answer["rows"]
    assert {n: (r["word"], r["alarm"], r["unread"]) for n, r in rows.items()} == {
        "Fine": ("live", False, False),
        "Alarmed": ("live", True, False),
        "Unread": ("live", False, True),
        "Gone": ("unreachable", False, False),
    }
    assert rows["Gone"]["cause"] and rows["Fine"]["kind"] == "motor"
    await client.aclose()
    await module.aclose()
