"""A check step's verdict here beside the one the Control Room's own run gives: ``geecs_canopy``'s Executor, in process."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from geecs_canopy.testing import live, make_env
from geecs_schemas import Setup

from geecs_configurator.setup_check import DeviceList, check_devices


async def _run(tmp_path: Path, step: dict, words: list[str], reading: int) -> str:
    """How the module's run of *step* alone ends, its bit's record reading *reading*."""
    env = make_env(tmp_path)
    device = (await env.module.devices())[step["device"]]
    pv = device.pv({r.name: r for r in device.roles}[step["variable"]], None)
    env.hare.meta[pv] = {"enumChoices": words} if words else {}
    env.hare.values[pv] = live(reading)
    (env.folder / "setups").mkdir()
    (env.folder / "setups" / "s.yaml").write_text(yaml.safe_dump({"name": "s", "steps": [step]}))  # fmt: skip
    transport = httpx.ASGITransport(app=env.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        run = (await http.post("/v1/actions/s/run", json={"operator": "ann"})).json()
        for _ in range(200):
            state = (await http.get(f"/v1/actions/runs/{run['runId']}")).json()
            if state["state"] in ("done", "failed"):
                assert state["steps"][0].get("code") in (None, "check_failed"), state
                return state["state"]
            await asyncio.sleep(0.01)
    raise AssertionError(state)


@pytest.mark.parametrize("words", [["off", "on"], []], ids=["labelled", "plain"])
@pytest.mark.parametrize("expected", [0, 1, 1.0, "on", "On", "1"])
def test_a_check_on_a_bit_is_a_problem_when_no_state_passes_it(words: list[str], expected: Any, tmp_path: Path) -> None:  # fmt: skip
    step = {"do": "check", "device": "ps1", "variable": "output", "expected": expected}
    ends = [asyncio.run(_run(tmp_path / str(n), step, words, n)) for n in (0, 1)]
    bit = {"name": "output", "spellings": [], "axis": None, "role": "output", "units": "", "kind": "number", "integer": True, "min": 0, "max": 1, "options": [], "reads": words, "writable": False, "set_as": None, "trigger": None, "readback_pv": "pv"}  # fmt: skip
    listed = DeviceList.model_validate({"devices": [{"name": "ps1", "source": "native", "connected": True, "variables": [bit]}], "complete": True, "detail": ""})  # fmt: skip
    found = check_devices(Setup.model_validate({"name": "s", "steps": [step]}), listed)
    assert bool(found.problems) == ("done" not in ends)
