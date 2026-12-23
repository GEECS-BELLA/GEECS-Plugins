"""The presets page and the baseline it polls, over a stubbed module."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from geecs_control_room.module_client import ModuleClient
from geecs_control_room.presets import baseline
from geecs_control_room.settings import Settings


def test_the_page_carries_its_dialogs_and_the_operator(client: TestClient) -> None:
    html = client.get("/presets").text
    for part in ('id="operator"', 'id="preset-rows"', 'id="preset-save"', 'id="preset-diff"', 'id="preset-restore"', "/static/presets.js"):  # fmt: skip
        assert part in html


async def test_the_baseline_sums_the_golden_diffs_and_is_none_without_one(settings: Settings) -> None:  # fmt: skip
    presets = [{"id": "g1", "name": "a", "golden": True, "scope": {"devices": ["X"]}}, {"id": "n", "name": "b", "golden": False, "scope": {}}, {"id": "g2", "name": "c", "golden": True, "scope": {"screen": ["none"]}}]  # fmt: skip
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(
            request.url.path
            + ("?" + request.url.query.decode() if request.url.query else "")
        )
        if request.url.path.endswith("/presets"):
            return httpx.Response(200, json={"presets": presets})
        return httpx.Response(
            200,
            json={
                "counts": {"differs": 2 if "g1" in request.url.path else 1},
                "rows": [
                    {"word": "differs"},
                    {
                        "word": "stale" if "g2" in request.url.path else "same"
                    },  # a word the module has not got yet: still not compared
                ],
            },
        )

    module = ModuleClient(
        "http://canopy.test", "k", transport=httpx.MockTransport(answer)
    )
    body = await baseline(settings, module)
    assert (body["golden"], body["differs"], body["incomplete"], [p["name"] for p in body["presets"]]) == (2, 3, 1, ["a", "c"])  # fmt: skip
    assert sorted(asked)[1:] == [
        "/geecs/v1/presets/g1/diff",
        "/geecs/v1/presets/g2/diff",
    ]  # a golden's own scope: the module's; no screen file here
    presets[:] = [presets[1]]
    assert await baseline(settings, module) == {"ok": True, "golden": 0, "differs": 0, "incomplete": 0, "presets": []}  # fmt: skip
    silent = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down"))))  # fmt: skip
    assert (await baseline(settings, silent))["ok"] is False
