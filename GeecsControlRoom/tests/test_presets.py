"""The presets page and the baseline it polls, over a stubbed module."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from geecs_control_room.app import create_app
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.presets import baseline
from geecs_control_room.settings import Settings


def test_the_page_carries_its_dialogs_and_the_operator(client: TestClient) -> None:
    html = client.get("/presets").text
    for part in ('id="operator"', 'id="preset-rows"', 'id="preset-save"', 'id="preset-diff"', 'id="preset-restore"', "/static/presets.js"):  # fmt: skip
        assert part in html


def test_a_scope_offers_every_family_the_module_saves(settings: Settings) -> None:
    """The registry's and the roster's: a GEECS DB device's type is a scope too."""
    roster = [{"name": "U_PLC", "family": "PLC", "source": "gateway", "state": "live"}]

    def answer(request: httpx.Request) -> httpx.Response:
        body = {"presets": []} if request.url.path.endswith("/presets") else {"devices": roster}  # fmt: skip
        return httpx.Response(200, json=body)

    settings.experiment_dir.mkdir(parents=True)
    (settings.experiment_dir / "panel_devices.yaml").write_text("schema_version: 1\ndevices:\n  ps1: {family: easydriver, prefix: 'b:ps1:'}\n")  # fmt: skip
    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(answer))  # fmt: skip
    with TestClient(create_app(settings, module)) as c:
        assert c.get("/api/home/presets").json()["families"] == ["PLC", "easydriver"]


def test_a_page_that_writes_names_its_experiment(settings: Settings, module: ModuleClient, tmp_path: Path) -> None:  # fmt: skip
    """Two Control Rooms of one facility: the header and the restore say which."""
    home = tmp_path / "home-site.yaml"
    home.write_text("facility: LabA\nexperiments: [{id: bench, title: Bench}]\n")
    with TestClient(create_app(replace(settings, home_file=home), module)) as c:
        assert '<span class="sub">LabA</span>' in c.get("/").text
        for page in ("/presets", "/setups", "/camera-panels"):
            assert '<span class="sub">Bench</span>' in c.get(page).text
        assert "Restore on Bench?" in c.get("/presets").text


async def test_the_baseline_sums_the_golden_diffs_and_is_none_without_one() -> None:  # fmt: skip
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
    body = await baseline(module)
    assert (body["golden"], body["differs"], body["incomplete"], [p["name"] for p in body["presets"]]) == (2, 3, 1, ["a", "c"])  # fmt: skip
    assert sorted(asked)[1:] == [
        "/geecs/v1/presets/g1/diff",
        "/geecs/v1/presets/g2/diff",
    ]  # a golden's own scope: the module's; no screen file here
    presets[:] = [presets[1]]
    assert await baseline(module) == {"ok": True, "golden": 0, "differs": 0, "incomplete": 0, "presets": []}  # fmt: skip
    silent = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down"))))  # fmt: skip
    assert (await baseline(silent))["ok"] is False
