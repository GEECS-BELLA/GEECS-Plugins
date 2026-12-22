"""A live analysis (GEECS-Schemas' ``live_analysis`` family) is carried as any panel device: read only, its sample never read here, its source found by prefix."""

import asyncio

import httpx
import pytest

from geecs_canopy.testing import PANELS, live, make_env, write_documents

LIVE = PANELS + '  bench_charge: {family: live_analysis, prefix: "bench:charge:"}\n'


@pytest.fixture
def env(tmp_path):
    env = make_env(tmp_path)
    write_documents(tmp_path, panels=LIVE)
    env.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=env.app), base_url="http://t"
    )
    return env


async def test_the_roster_names_each_devices_prefix(env):
    body = (await env.client.get("/v1/devices")).json()
    prefixes = {d["name"]: d["prefix"] for d in body["devices"]}
    assert (
        prefixes["bench_charge"] == "bench:charge:" and prefixes["ps1"] == "bench:ps1:"
    )
    # a registry device's prefix is the naming rule's, as the module reads its PVs
    cam = (await env.client.get("/v1/devices/Cam1")).json()
    assert all(r["pv"].startswith(prefixes["Cam1"]) for r in cam["roles"])


async def test_a_live_analysis_is_read_only_and_its_sample_is_never_watched(env):
    body = (await env.client.get("/v1/devices/bench_charge")).json()
    assert body["family"] == "live_analysis" and body["actions"] == []
    roles = {r["role"]: r for r in body["roles"]}
    assert not any(r["writable"] or r["writePv"] for r in roles.values())
    sample = roles["sample"]
    assert (sample["pv"], sample["read"], sample["verdict"]) == ("bench:charge:Sample_RBV", "never", None)  # fmt: skip
    # the text records are monitored (the module judges them; Hare carries them to the page)
    assert (roles["steps"]["read"], roles["sample_layout"]["read"]) == (
        "monitor",
        "monitor",
    )


async def test_a_live_analysis_is_live_while_its_counters_advance(env):
    await env.client.get("/v1/devices/bench_charge")
    await asyncio.sleep(0)
    received, analysed = "bench:charge:Received_RBV", "bench:charge:Analysed_RBV"
    env.hare.on_frame({received: live(1), analysed: live(1)})
    env.clock[0] += 1
    env.hare.on_frame({received: live(2), analysed: live(2)})
    roles = {r["role"]: r for r in (await env.client.get("/v1/devices/bench_charge")).json()["roles"]}  # fmt: skip
    assert roles["received"]["verdict"] == roles["analysed"]["verdict"] == "live"
    env.clock[0] += 10  # past the stale window: frames stopped arriving
    roles = {r["role"]: r for r in (await env.client.get("/v1/devices/bench_charge")).json()["roles"]}  # fmt: skip
    assert roles["analysed"]["verdict"] == "stale"
