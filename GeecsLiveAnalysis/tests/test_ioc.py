"""The IOC end to end on loopback: a fake camera's PVA stream in, Channel Access out.

The real command runs in a subprocess against a p4p server posting
NTNDArray frames; the records are read back over CA with aioca. Every
address is 127.0.0.1 with automatic address lists off.
"""

from __future__ import annotations

import asyncio
import os
import re
import socket
import subprocess
import sys
import time

import numpy as np
import pytest
from conftest import spot
from p4p.nt import NTNDArray
from p4p.server import Server
from p4p.server.thread import SharedPV

from geecs_live_analysis.analysis import FLAG_SATURATED, Analyzer, RawFrame
from geecs_live_analysis.config import load_config, read_recipe

STAMP = 1_700_000_123.25


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.bind(("127.0.0.1", 0))
        return udp.getsockname()[1]


def ntndarray(data: np.ndarray, unique_id: int, stamp: float):
    value = NTNDArray().wrap(data)
    value["uniqueId"] = unique_id
    value["timeStamp.secondsPastEpoch"] = int(stamp)
    value["timeStamp.nanoseconds"] = round((stamp % 1) * 1e9)
    # Marked as changed on every post, as areaDetector sends it: a monitor
    # carries only the fields a post changes.
    value["codec.name"] = ""
    return value


@pytest.fixture
def camera():
    pv = SharedPV(initial=ntndarray(spot(), 1, STAMP - 1))
    server = Server(
        providers=[{"test:uc_testfocus:PVA:OUTPUT": pv}],
        conf={
            "EPICS_PVAS_INTF_ADDR_LIST": "127.0.0.1",
            "EPICS_PVAS_SERVER_PORT": "0",
            "EPICS_PVAS_BROADCAST_PORT": "0",
        },
        useenv=False,
    )
    try:
        yield pv, server.conf()
    finally:
        server.stop()


@pytest.fixture
def ioc(instance_path, camera, monkeypatch):
    _, pva = camera
    ca_port = free_port()
    env = {
        **os.environ,
        "EPICS_PVA_ADDR_LIST": f"127.0.0.1:{pva['EPICS_PVAS_BROADCAST_PORT']}",
        "EPICS_PVA_AUTO_ADDR_LIST": "NO",
        "EPICS_CA_SERVER_PORT": str(ca_port),
        "EPICS_CAS_INTF_ADDR_LIST": "127.0.0.1",
        "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1",
        "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "geecs_live_analysis", str(instance_path)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    monkeypatch.setenv("EPICS_CA_ADDR_LIST", f"127.0.0.1:{ca_port}")
    monkeypatch.setenv("EPICS_CA_AUTO_ADDR_LIST", "NO")
    try:
        yield process
    finally:
        process.kill()
        output = process.communicate(timeout=10)[0].decode(errors="replace")
        print(output)


async def wait_for(pv: str, predicate, timeout: float = 30.0, **kwargs):
    from aioca import caget

    deadline = time.monotonic() + timeout
    while True:
        try:
            value = await caget(pv, timeout=1.0, **kwargs)
            if predicate(value):
                return value
        except Exception:
            if time.monotonic() > deadline:
                raise
        if time.monotonic() > deadline:
            raise TimeoutError(pv)
        await asyncio.sleep(0.1)


def test_frames_in_records_out(instance_path, camera, ioc):
    from aioca import DBR_CHAR_STR, FORMAT_TIME, caget, camonitor, purge_channel_caches

    pv, _ = camera
    prefix = "test:testfocus_com:"
    data = spot(centre=(90.0, 40.0), peak=9000.0)  # saturated by design

    async def run():
        await wait_for(prefix + "Analysed_RBV", lambda v: v > 0)
        # A compressed frame is refused, and the stream lives on.
        bad = ntndarray(data, 41, STAMP - 0.5)
        bad["value"] = np.arange(5, dtype=np.uint8)
        bad["codec.name"] = "lz4"
        pv.post(bad)
        refused = await wait_for(
            prefix + "StreamStatus_RBV",
            lambda v: "compressed" in v,
            datatype=DBR_CHAR_STR,
        )
        assert await caget(prefix + "Connected_RBV") == 0
        pv.post(ntndarray(data, 42, STAMP))
        await wait_for(prefix + "UniqueId_RBV", lambda v: v == 42)
        sample = await caget(prefix + "Sample_RBV", format=FORMAT_TIME)
        x = await caget(prefix + "x_CoM_RBV", format=FORMAT_TIME)
        layout = await caget(prefix + "SampleLayout_RBV", datatype=DBR_CHAR_STR)
        recipe = await caget(prefix + "Recipe_RBV", datatype=DBR_CHAR_STR)
        core = await caget(prefix + "Core_RBV", datatype=DBR_CHAR_STR)
        status = await caget(prefix + "StreamStatus_RBV", datatype=DBR_CHAR_STR)
        connected = await caget(prefix + "Connected_RBV")

        # An unchanged value still posts each frame's stamp to a monitor.
        stamps: list[float] = []
        flags = camonitor(
            prefix + "Flags_RBV",
            lambda v: stamps.append(v.timestamp),
            format=FORMAT_TIME,
        )
        await asyncio.sleep(0.5)
        pv.post(ntndarray(data, 43, STAMP + 1))
        await wait_for(prefix + "UniqueId_RBV", lambda v: v == 43)
        await asyncio.sleep(0.5)
        flags.close()
        purge_channel_caches()  # no channel outlives this loop to see the IOC go
        return sample, x, layout, recipe, core, status, connected, refused, stamps

    sample, x, layout, recipe, core, status, connected, refused, stamps = asyncio.run(
        run()
    )
    config = load_config(instance_path)
    expected = Analyzer(config, read_recipe(config.recipe)).analyze(
        RawFrame(data, 42, STAMP)
    )
    assert layout == "UniqueId,Flags,x_CoM,y_CoM,image_total,saturated_pixels"
    assert recipe.startswith("UC_TestFocus.yaml@")
    assert "frame refused" in refused
    assert status.endswith(": connected") and connected == 1  # the refusal is cleared
    assert core.startswith("geecs-analysis ")
    assert stamps[-2:] == pytest.approx([STAMP, STAMP + 1], abs=1e-6)
    assert list(sample) == pytest.approx(list(expected.sample))
    assert sample[0] == 42 and int(sample[1]) == FLAG_SATURATED
    assert float(x) == pytest.approx(expected.scalars["x_CoM"])
    assert sample.timestamp == pytest.approx(STAMP, abs=1e-6)
    assert x.timestamp == pytest.approx(STAMP, abs=1e-6)


#: The contract's records (PV_CONTRACT.md) for the fixture's recipe: the
#: beam measure's scalars, then the host's. A rename here is a contract change.
CONTRACT = {
    "RawMax_RBV": "ai",
    "SaturatedPixels_RBV": "longin",
    "Sample_RBV": "waveform",
    "UniqueId_RBV": "longin",
    "Flags_RBV": "longin",
    "AnalysisTime_RBV": "ai",
    "Received_RBV": "longin",
    "Dropped_RBV": "longin",
    "Analysed_RBV": "longin",
    "SampleLayout_RBV": "waveform",
    "Recipe_RBV": "waveform",
    "Core_RBV": "waveform",
    "Stream_RBV": "waveform",
    "Connected_RBV": "bi",
    "LastError_RBV": "waveform",
    "StreamStatus_RBV": "waveform",
}
PER_FRAME = {
    "RawMax_RBV",
    "SaturatedPixels_RBV",
    "Sample_RBV",
    "UniqueId_RBV",
    "Flags_RBV",
    "AnalysisTime_RBV",
}

BUILD = """
import sys
from softioc import builder
from geecs_live_analysis.analysis import Analyzer
from geecs_live_analysis.config import load_config, read_recipe
from geecs_live_analysis.ioc import Records
from geecs_live_analysis.source import LatestSlot
config = load_config(sys.argv[1])
Records(Analyzer(config, read_recipe(config.recipe)), LatestSlot())
builder.WriteRecords(sys.argv[2])
"""


def test_the_records_are_the_contract(instance_path, tmp_path):
    """Every record's name and type, and the per-frame records' stamp and posting."""
    db = tmp_path / "records.db"
    subprocess.run(
        [sys.executable, "-c", BUILD, str(instance_path), str(db)], check=True
    )
    records = {}
    for kind, name, body in re.findall(
        r'record\((\w+), "test:testfocus_com:(\w+)"\)\s*\{(.*?)\}', db.read_text(), re.S
    ):
        records[name] = (kind, dict(re.findall(r'field\((\w+),\s*"([^"]*)"\)', body)))
    config = load_config(instance_path)
    keys = Analyzer(config, read_recipe(config.recipe)).keys
    expected = {**{f"{key}_RBV": "ai" for key in keys}, **CONTRACT}
    assert {name: kind for name, (kind, _) in records.items()} == expected
    per_frame = PER_FRAME | {f"{key}_RBV" for key in keys}
    for name in per_frame:
        fields = records[name][1]
        assert fields["TSE"] == "-2", name
        if records[name][0] != "waveform":
            assert fields["MDEL"] == "-1", name
