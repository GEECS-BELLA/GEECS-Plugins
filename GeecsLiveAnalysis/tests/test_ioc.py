"""The IOC end to end on loopback: a fake camera's PVA stream in, Channel Access out.

The real command runs in a subprocess against a p4p server posting
NTNDArray frames; the records are read back over CA with aioca. Every
address is 127.0.0.1 with automatic address lists off.
"""

from __future__ import annotations

import asyncio
import os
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


async def wait_for(pv: str, predicate, timeout: float = 30.0):
    from aioca import caget

    deadline = time.monotonic() + timeout
    while True:
        try:
            value = await caget(pv, timeout=1.0)
            if predicate(value):
                return value
        except Exception:
            if time.monotonic() > deadline:
                raise
        if time.monotonic() > deadline:
            raise TimeoutError(pv)
        await asyncio.sleep(0.1)


def test_frames_in_records_out(instance_path, camera, ioc):
    from aioca import DBR_CHAR_STR, FORMAT_TIME, caget, purge_channel_caches

    pv, _ = camera
    prefix = "test:testfocus_com:"
    data = spot(centre=(90.0, 40.0), peak=9000.0)  # saturated by design

    async def run():
        await wait_for(prefix + "Analysed_RBV", lambda v: v > 0)
        pv.post(ntndarray(data, 42, STAMP))
        await wait_for(prefix + "UniqueId_RBV", lambda v: v == 42)
        sample = await caget(prefix + "Sample_RBV", format=FORMAT_TIME)
        x = await caget(prefix + "x_CoM_RBV", format=FORMAT_TIME)
        layout = await caget(prefix + "SampleLayout_RBV", datatype=DBR_CHAR_STR)
        recipe = await caget(prefix + "Recipe_RBV", datatype=DBR_CHAR_STR)
        status = await caget(prefix + "StreamStatus_RBV", datatype=DBR_CHAR_STR)
        purge_channel_caches()  # no channel outlives this loop to see the IOC go
        return sample, x, layout, recipe, status

    sample, x, layout, recipe, status = asyncio.run(run())
    config = load_config(instance_path)
    expected = Analyzer(config, read_recipe(config.recipe)).analyze(
        RawFrame(data, 42, STAMP)
    )
    assert layout == "UniqueId,Flags,x_CoM,y_CoM,image_total,saturated_pixels"
    assert recipe.startswith("UC_TestFocus.yaml@")
    assert status.endswith(": connected")  # p4p's initial Disconnected is cleared
    assert list(sample) == pytest.approx(list(expected.sample))
    assert sample[0] == 42 and int(sample[1]) == FLAG_SATURATED
    assert float(x) == pytest.approx(expected.scalars["x_CoM"])
    assert sample.timestamp == pytest.approx(STAMP, abs=1e-6)
    assert x.timestamp == pytest.approx(STAMP, abs=1e-6)
