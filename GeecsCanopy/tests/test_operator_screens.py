"""The operator viewer's read and write contracts against the real module routes."""

import json
from pathlib import Path

import httpx

from geecs_canopy.testing import make_env


async def test_screen_contract(tmp_path: Path, monkeypatch) -> None:
    env = make_env(tmp_path / "configs")
    folder = env.folder / "screens"
    folder.mkdir()
    screen = {
        "schemaVersion": "1.0",
        "kind": "screen",
        "id": "status",
        "macros": [],
        "metadata": {
            "title": "Status",
            "size": {"width": 120, "height": 40},
            "source": {"type": "test"},
        },
        "root": {
            "id": "value",
            "type": "geecs-set",
            "geometry": {"x": 0, "y": 0, "width": 120, "height": 40},
            "props": {
                "label": "Current",
                "target": "geecs://ps1/current_sp",
                "readback": "geecs://ps1/current",
            },
        },
    }
    path = folder / "status.screen.json"
    path.write_text(json.dumps(screen))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=env.app), base_url="http://sim"
    ) as client:
        url = "/v1/screens/Test/documents/status"
        assert (await client.get(url)).json() == {
            "experiment": "Test",
            "screen": screen,
            "reads": ["geecs://ps1/current"],
            "targets": ["geecs://ps1/current_sp"],
        }
        state = (
            await client.get("/v1/screens/Test/state?device=ps1&device=missing")
        ).json()
        assert state["devices"].keys() == {"ps1"}
        role = next(
            r for r in state["devices"]["ps1"]["roles"] if r["role"] == "current_sp"
        )
        assert role["writable"] and role["pv"] and "value" not in role
        device = state["devices"]["ps1"]
        assert {"state", "heartbeat", "source", "roles"} <= device.keys()
        monitored = next(r for r in device["roles"] if r["role"] == "current")
        assert monitored["read"] == "monitor" and monitored["verdict"] == "unknown"
        assert {"axis", "units", "text", "pv", "writable"} <= monitored.keys()
        for bindings in ({}, None):
            formula = {"name": "origin", "expression": "120"}
            if bindings is not None:
                formula["bindings"] = bindings
            path.write_text(json.dumps(screen | {"formulas": [formula]}))
            assert (await client.get(url)).status_code == 422
        props = screen["root"]["props"]
        for field, value in (
            ("readback", "geecs://typo/current"),
            ("label", "formula://missing"),
        ):
            previous, props[field] = props[field], value
            path.write_text(json.dumps(screen))
            assert (await client.get(url)).status_code == 422
            props[field] = previous
        path.write_text(json.dumps(screen))
        assert (await client.get(url.replace("Test", "Other"))).status_code == 409
        assert (
            await client.post(
                "/v1/devices/ps1/put?experiment=Other",
                json={"operator": "ann", "role": "current_sp", "value": 1},
            )
        ).status_code == 409
        assert env.hare.puts == []

        async def empty_roster():
            return {}

        with monkeypatch.context() as patch:
            patch.setattr(env.module, "devices", empty_roster)
            assert (await client.get(url)).status_code == 422
            patch.setattr(
                type(env.module),
                "sources",
                property(lambda _: {"gateway": {"error": "offline"}}),
            )
            assert (await client.get(url)).status_code == 503
            raw = screen | {
                "root": screen["root"]
                | {
                    "type": "geecs-readout",
                    "props": {"label": "Signal", "pv": "sim:signal"},
                }
            }
            path.write_text(json.dumps(raw))
            assert (await client.get(url)).status_code == 200
        path.write_text(json.dumps(screen))
        shared = env.module.settings.configs_root / "shared.screen.json"
        path.rename(shared)
        path.symlink_to(shared)
        assert (await client.get(url)).json()["screen"] == screen
        outside = tmp_path / "unowned.screen.json"
        assert not outside.is_relative_to(env.module.settings.configs_root)
        path.unlink()
        path.symlink_to(outside)
        assert (await client.get(url)).json()["code"] == "invalid_screen"
        path.unlink()
        path.write_text("{}")
        assert (await client.get(url)).status_code == 422
