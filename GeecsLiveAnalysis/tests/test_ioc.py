"""The IOC end to end on loopback: a fake camera's PVA stream in, Channel Access out.

The real command runs in a subprocess against a p4p server posting
NTNDArray frames; the records are read back over CA with aioca. Every
address is 127.0.0.1 with automatic address lists off.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import time

import numpy as np
import pytest
from conftest import frog_trace, ramp, spot
from p4p.nt import NTNDArray
from p4p.server import Server
from p4p.server.thread import SharedPV

from geecs_live_analysis.analysis import (
    FLAG_EDITED,
    FLAG_SATURATED,
    Analyzer,
    RawFrame,
)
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


#: One CA port for every IOC this module starts, one after another: the CA
#: client library reads its address list once per process, so a second
#: test's IOC on another port would never be found.
CA_PORT: list[int] = []


def run_ioc(instance_path, camera, monkeypatch, module="geecs_live_analysis"):
    """The real command on an instance file, on this module's CA port; killed after."""
    _, pva = camera
    if not CA_PORT:
        CA_PORT.append(free_port())
    ca_port = CA_PORT[0]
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
        [sys.executable, "-m", module, str(instance_path)],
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


@pytest.fixture
def ioc(instance_path, camera, monkeypatch):
    yield from run_ioc(instance_path, camera, monkeypatch)


@pytest.fixture
def live_ioc(live_instance_path, camera, monkeypatch):
    """The IOC on an instance that takes steps put while it runs."""
    yield from run_ioc(live_instance_path, camera, monkeypatch)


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


def test_steps_put_over_ca_run_from_the_next_frame(
    live_instance_path, camera, live_ioc
):
    """A put of steps is taken between frames, a bad one refused, a revert the file again."""
    import json

    from aioca import DBR_CHAR_STR, caget, caput, purge_channel_caches

    pv, _ = camera
    prefix = "test:testfocus_com:"
    data = spot(centre=(90.0, 40.0))
    edit = [
        {"step": "roi", "bounds": [[10, 110], [30, 150]]},
        {"step": "background_constant", "level": 40},
        {"step": "clip_below", "level": 0},
    ]

    async def text(name):
        return await caget(prefix + name, datatype=DBR_CHAR_STR)

    async def frame(uid):
        pv.post(ntndarray(data, uid, STAMP + uid))
        await wait_for(prefix + "UniqueId_RBV", lambda v: v == uid)
        return await caget(prefix + "Sample_RBV")

    async def run():
        await wait_for(prefix + "Analysed_RBV", lambda v: v > 0)
        out = {"file": await frame(50), "file_steps": await text("Steps_RBV")}
        await caput(
            prefix + "Steps", json.dumps(edit), datatype=DBR_CHAR_STR, wait=True
        )
        await wait_for(prefix + "Revision_RBV", lambda v: v == 1)
        out["edited"] = await frame(51)
        out["steps"] = await text("Steps_RBV")
        out["applied"] = await text("Applied_RBV")
        out["edited_rbv"] = await caget(prefix + "Edited_RBV")
        await caput(
            prefix + "Steps",
            '[{"step": "no_such_step"}]',
            datatype=DBR_CHAR_STR,
            wait=True,
            throw=False,
        )
        out["refused"] = await wait_for(prefix + "Refused_RBV", lambda v: v == 1)
        out["error"] = await text("SettingsError_RBV")
        out["after_bad"] = await frame(52)
        out["revision_after_bad"] = await caget(prefix + "Revision_RBV")
        out["setting_after_bad"] = await text("Steps")
        await caput(prefix + "Revert", 1, wait=True)
        await wait_for(prefix + "Revision_RBV", lambda v: v == 2)
        out["reverted"] = await frame(53)
        out["reverted_setting"] = await text("Steps")
        out["reverted_edited"] = await caget(prefix + "Edited_RBV")
        out["reverted_applied"] = await text("Applied_RBV")
        purge_channel_caches()
        return out

    out = asyncio.run(run())
    config = load_config(live_instance_path)
    analyzer = Analyzer(config, read_recipe(config.recipe))
    analyzer.apply_steps(json.dumps(edit))
    expected = analyzer.analyze(RawFrame(data, 51, STAMP + 51))
    assert list(out["edited"]) == pytest.approx(list(expected.sample))
    assert int(out["edited"][1]) & FLAG_EDITED and not int(out["file"][1]) & FLAG_EDITED
    assert (
        json.loads(out["steps"]) == edit
        and out["edited_rbv"] == 1
        and (out["applied"] == analyzer.applied and "+" in out["applied"])
    )
    # the refused put: counted, says why, and what runs is unchanged
    assert out["refused"] == 1 and "no_such_step" in out["error"]
    assert out["revision_after_bad"] == 1
    assert list(out["after_bad"])[2:] == pytest.approx(list(out["edited"])[2:])
    assert json.loads(out["setting_after_bad"]) == edit
    # the revert: the file's numbers and identity, the setting showing the file's steps
    assert list(out["reverted"])[2:] == pytest.approx(list(out["file"])[2:])
    assert not int(out["reverted"][1]) & FLAG_EDITED and out["reverted_edited"] == 0
    assert out["reverted_setting"] == out["file_steps"]
    applied = out["reverted_applied"]
    assert applied.startswith("UC_TestFocus.yaml@") and "+" not in applied


def test_a_put_completes_applied_a_revert_is_posted_a_deep_nest_refused(
    live_instance_path, camera, live_ioc
):
    """What a client sees: completion means applied, monitors see a revert, nothing slips past."""
    import json

    from aioca import DBR_CHAR_STR, caget, camonitor, caput, purge_channel_caches

    prefix = "test:testfocus_com:"
    edit = [{"step": "background_constant", "level": 40}]

    async def text(name):
        return await caget(prefix + name, datatype=DBR_CHAR_STR)

    async def run():
        await wait_for(prefix + "Analysed_RBV", lambda v: v > 0)
        file_steps = await text("Steps_RBV")
        seen: list[str] = []
        watch = camonitor(prefix + "Steps", seen.append, datatype=DBR_CHAR_STR)
        await caput(
            prefix + "Steps", json.dumps(edit), datatype=DBR_CHAR_STR, wait=True
        )
        at_completion = (await caget(prefix + "Revision_RBV"), await text("Steps_RBV"))
        await caput(prefix + "Revert", 1, wait=True)
        reverted = (await caget(prefix + "Revision_RBV"), await text("Steps"))
        await caput(
            prefix + "Steps", "[" * 3000, datatype=DBR_CHAR_STR, wait=True, throw=False
        )
        refused = await wait_for(prefix + "Refused_RBV", lambda v: v == 1)
        deep = (await text("Steps"), await text("SettingsError_RBV"))
        await asyncio.sleep(0.3)
        watch.close()
        purge_channel_caches()
        return file_steps, at_completion, reverted, refused, deep, list(seen)

    file_steps, at_completion, reverted, refused, deep, seen = asyncio.run(run())
    # blocking records: once the put completes the steps are taken and shown
    assert at_completion[0] == 1 and json.loads(at_completion[1]) == edit
    assert reverted == (2, file_steps)
    # a monitor on the setting saw the edit and then the file's steps again
    assert file_steps in seen[2:]
    # nested past the JSON parser's depth: counted and worded, the record unchanged
    assert refused == 1 and deep[0] == file_steps and "not JSON" in deep[1]


def test_an_instance_without_live_steps_refuses_the_put(instance_path, camera, ioc):
    from aioca import DBR_CHAR_STR, caget, caput, purge_channel_caches

    prefix = "test:testfocus_com:"

    async def run():
        await wait_for(prefix + "Analysed_RBV", lambda v: v > 0)
        await caput(
            prefix + "Steps", "[]", datatype=DBR_CHAR_STR, wait=True, throw=False
        )
        refused = await wait_for(prefix + "Refused_RBV", lambda v: v == 1)
        error = await caget(prefix + "SettingsError_RBV", datatype=DBR_CHAR_STR)
        revision = await caget(prefix + "Revision_RBV")
        steps = await caget(prefix + "Steps", datatype=DBR_CHAR_STR)
        purge_channel_caches()
        return refused, error, revision, steps

    refused, error, revision, steps = asyncio.run(run())
    assert refused == 1 and "live_steps: false" in error and revision == 0
    assert steps != "[]"  # the setting keeps the file's steps


#: The contract's records (PV_CONTRACT.md) for the fixture's recipe: the
#: beam measure's scalars, then the host's. A rename here is a contract change.
CONTRACT = {
    "RawMax_RBV": "ai",
    "SaturatedPixels_RBV": "longin",
    "Sample_RBV": "waveform",
    "UniqueId_RBV": "longin",
    "Flags_RBV": "longin",
    "AnalysisTime_RBV": "ai",
    "Note_RBV": "waveform",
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
    "Steps": "waveform",
    "Steps_RBV": "waveform",
    "Revert": "bo",
    "MeasureEdits_RBV": "waveform",
    "Edited_RBV": "bi",
    "Revision_RBV": "longin",
    "Applied_RBV": "waveform",
    "SettingsError_RBV": "waveform",
    "Refused_RBV": "longin",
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


@pytest.mark.parametrize("which", ["instance_path", "live_frog_path"])
def test_every_fixed_record_says_what_it_is(which, request, tmp_path):
    """Each fixed record carries its RECORD_DESC text, 39 characters at most; a scalar or a
    measure number none. The GRENOUILLE's instance adds the curves and the measure's records."""
    from geecs_live_analysis.ioc import RECORD_DESC

    path = request.getfixturevalue(which)
    db = tmp_path / "records.db"
    subprocess.run([sys.executable, "-c", BUILD, str(path), str(db)], check=True)
    prefix = re.escape(load_config(path).prefix)
    desc = {
        name: dict(re.findall(r'field\((\w+),\s*"([^"]*)"\)', body)).get("DESC")
        for name, body in re.findall(
            rf'record\(\w+, "{prefix}([\w:]+)"\)\s*\{{(.*?)\}}', db.read_text(), re.S
        )
    }
    assert desc
    assert all(0 < len(text) <= 39 for text in RECORD_DESC.values())
    for name, text in desc.items():
        assert text == RECORD_DESC.get(name), name
    if which == "live_frog_path":  # every key names a record the IOC builds
        assert set(RECORD_DESC) <= set(desc), set(RECORD_DESC) - set(desc)


def test_a_pulses_curves_are_served_with_their_frames_stamp(
    frog_path, camera, monkeypatch
):
    from aioca import DBR_CHAR_STR, FORMAT_TIME, caget, purge_channel_caches

    pv, _ = camera
    prefix = "test:testfrog_pulse:"

    async def run():
        await wait_for(prefix + "Analysed_RBV", lambda v: v > 0)
        pv.post(ntndarray(np.zeros((576, 768), np.uint8), 51, STAMP - 1))
        await wait_for(prefix + "UniqueId_RBV", lambda v: v == 51)
        why = await caget(prefix + "Note_RBV", datatype=DBR_CHAR_STR)
        pv.post(ntndarray(frog_trace(), 52, STAMP))
        await wait_for(prefix + "UniqueId_RBV", lambda v: v == 52)
        curves = await caget(prefix + "Curves_RBV", format=FORMAT_TIME)
        layout = await caget(prefix + "CurvesLayout_RBV", datatype=DBR_CHAR_STR)
        note = await caget(prefix + "Note_RBV", datatype=DBR_CHAR_STR)
        # the same id again (a camera restarted), another frame: the array says so itself
        count = await caget(prefix + "Analysed_RBV")
        pv.post(ntndarray(frog_trace(delay_fwhm=120.0), 52, STAMP + 1))
        await wait_for(prefix + "Analysed_RBV", lambda v: v > count)
        again = await caget(prefix + "Curves_RBV")
        purge_channel_caches()
        return why, curves, layout, note, count, again

    for _ in run_ioc(frog_path, camera, monkeypatch):
        why, curves, layout, note, count, again = asyncio.run(run())
    config = load_config(frog_path)
    expected = Analyzer(config, read_recipe(config.recipe)).analyze(
        RawFrame(frog_trace(), 52, STAMP)
    )
    assert why and note == ""  # a dark frame says so, the next clears it
    assert curves.timestamp == pytest.approx(STAMP, abs=1e-6)
    assert curves[0] == 52 and curves[1] == count
    assert again[0] == 52 and again[1] == count + 1
    assert not np.allclose(again[2:], curves[2:], equal_nan=True)
    np.testing.assert_allclose(curves[2:], expected.curves[2:])
    assert [c["name"] for c in json.loads(layout)][0] == "temporal_intensity"


def test_a_retrievals_numbers_are_put_over_ca(live_frog_path, camera, monkeypatch):
    from aioca import DBR_CHAR_STR, caget, caput, purge_channel_caches

    pv, _ = camera
    prefix = "test:testfrog_pulse:"

    async def look(*names):
        return [await caget(prefix + n) for n in names]

    async def frame(uid):
        pv.post(ntndarray(frog_trace(), uid, STAMP + uid))
        await wait_for(prefix + "UniqueId_RBV", lambda v: v == uid)
        return await look("main_peak_fwhm_RBV", "Flags_RBV")

    async def run():
        await wait_for(prefix + "Analysed_RBV", lambda v: v > 0)
        out = {"file": await frame(60)}
        out["shown"] = await look("Measure:delt", "Measure:iterations_RBV")
        # two at once: both taken, and shown when each put completes
        await asyncio.gather(caput(prefix + "Measure:delt", 0.6, wait=True), caput(prefix + "Measure:iterations", 30, wait=True))  # fmt: skip
        out["put"] = await look("Measure:delt_RBV", "Measure:iterations_RBV", "Edited_RBV", "Revision_RBV")  # fmt: skip
        out["edits"] = await caget(prefix + "MeasureEdits_RBV", datatype=DBR_CHAR_STR)
        out["edited"] = await frame(61)
        await caput(prefix + "Measure:iterations", 5000, wait=True, throw=False)
        await wait_for(prefix + "Refused_RBV", lambda v: v == 1)
        out["refused"] = await look("Measure:iterations", "Measure:iterations_RBV", "Revision_RBV")  # fmt: skip
        out["why"] = await caget(prefix + "SettingsError_RBV", datatype=DBR_CHAR_STR)
        await caput(prefix + "Revert", 1, wait=True)
        await wait_for(prefix + "Measure:iterations", lambda v: v == 60)
        out["reverted"] = await look("Measure:delt", "Measure:delt_RBV", "Edited_RBV", "Revision_RBV")  # fmt: skip
        # the IOC's own write of a revert swallows no later put
        await caput(prefix + "Measure:iterations", 40, wait=True)
        out["again"] = await look("Measure:iterations_RBV", "Edited_RBV")
        purge_channel_caches()
        return out

    for _ in run_ioc(live_frog_path, camera, monkeypatch):
        out = asyncio.run(run())
    assert out["shown"] == [0.85, 60]
    assert out["put"] == [0.6, 30, 1, 2]
    assert json.loads(out["edits"]) == {"delt": 0.6, "iterations": 30}
    config = load_config(live_frog_path)
    analyzer = Analyzer(config, read_recipe(config.recipe))
    analyzer.apply_measure("delt", 0.6)
    analyzer.apply_measure("iterations", 30)
    expected = analyzer.analyze(RawFrame(frog_trace(), 61, STAMP + 61)).scalars
    assert out["edited"][0] == pytest.approx(expected["main_peak_fwhm"])
    assert out["edited"][0] != pytest.approx(out["file"][0])
    assert out["edited"][1] & FLAG_EDITED and not out["file"][1] & FLAG_EDITED
    assert out["refused"] == [30, 30, 2] and "iterations" in out["why"]
    assert out["reverted"] == [0.85, 0.85, 0, 3]
    assert out["again"] == [40, 1]


def test_an_instance_serves_only_the_numbers_it_names(live_frog_path, frog_path, tmp_path):  # fmt: skip
    def served(path):
        db = tmp_path / f"{path.stem}.db"
        subprocess.run([sys.executable, "-c", BUILD, str(path), str(db)], check=True)
        return dict((n, k) for k, n in re.findall(r'record\((\w+), "[^"]*(Measure:\w+)"', db.read_text()))  # fmt: skip

    assert served(frog_path) == {}
    whole, real = ["iterations", "starts"], ["target_error", "max_time", "delt", "dellam", "lam0"]  # fmt: skip
    want = {f"Measure:{n}": "longout" for n in whole} | {f"Measure:{n}_RBV": "longin" for n in whole}  # fmt: skip
    want |= {f"Measure:{n}": "ao" for n in real} | {f"Measure:{n}_RBV": "ai" for n in real}  # fmt: skip
    assert served(live_frog_path) == want


# ---- the live wavefront's program (geecs-live-wavefront), on the stand-in WaveKit
@pytest.fixture
def wavefront_ioc(wavefront_path, camera, monkeypatch):
    yield from run_ioc(
        wavefront_path, camera, monkeypatch, "geecs_live_analysis.wavefront"
    )


async def _no_wavefront_and_no_alarm(p: str) -> None:
    """A dark frame: NaN in every number and map, never the last one, and no alarm."""
    from aioca import DBR_CHAR_STR, FORMAT_TIME, caget

    assert await caget(p + "Light_RBV") == 2 and await caget(p + "Valid_RBV") == 0
    assert np.isnan(await caget(p + "PhaseMap_RBV")).all()
    for number in ("PhaseRms_RBV", "PhasePv_RBV", "AnalysisTime_RBV"):
        none = await caget(p + number, format=FORMAT_TIME)
        assert np.isnan(none) and none.severity == 0, number
    assert "dark" in await caget(p + "LastError_RBV", datatype=DBR_CHAR_STR)


def test_a_wavefront_is_served_set_grabbed_and_lifted(
    wavefront_path, camera, wavefront_ioc
):
    """The contract over CA: maps with the frame's stamp, puts that take, LIFT on request."""
    from aioca import DBR_CHAR_STR, FORMAT_TIME, caget, caput, purge_channel_caches

    pv, _ = camera
    p = "test:haso_wavefront:"
    data = ramp()

    async def frame(uid: int, pixels=data):
        pv.post(ntndarray(pixels, uid, STAMP + uid))
        await wait_for(p + "UniqueId_RBV", lambda v: v == uid)

    async def run():
        await wait_for(p + "Connected_RBV", lambda v: v == 1)
        await frame(10)
        phase = await caget(p + "PhaseMap_RBV", format=FORMAT_TIME)
        assert phase.timestamp == pytest.approx(STAMP + 10, abs=1e-6)
        np.testing.assert_array_equal(phase, data.ravel())
        assert (await caget(p + "MapX_RBV"), await caget(p + "MapY_RBV")) == (8, 6)
        assert await caget(p + "Valid_RBV") == 1
        lift = await caget(p + "Lift:PhaseRms_RBV", format=FORMAT_TIME)
        assert np.isnan(lift) and lift.severity == 0  # none asked for: no alarm

        await caput(p + "Pupil:Left", 1.0, wait=True)
        await caput(p + "Pupil:Right", 99.0, wait=True)  # clipped to the sensor
        await caput(p + "Pupil:Enable", 1, wait=True)
        await frame(11)
        assert await caget(p + "Pupil:Right") == 4.0
        inside = np.isfinite(await caget(p + "PhaseMap_RBV")).reshape(6, 8)
        assert inside[:, 2:].all() and not inside[:, :2].any()

        await caput(p + "GrabFrames", 1, wait=True)
        await caput(p + "Background:Grab", 1, wait=True)
        assert await caget(p + "Background:State_RBV") == 1
        await frame(12)
        await wait_for(p + "Background:State_RBV", lambda v: v == 2)
        taken = await caget(p + "Background:Taken_RBV", datatype=DBR_CHAR_STR)
        assert "mean of 1" in taken

        await caput(p + "Lift:Compute", 1, wait=True)
        await wait_for(p + "Lift:UniqueId_RBV", lambda v: v == 12)
        assert len(await caget(p + "Lift:PhaseMap_RBV")) == 12 * 16

        # a put that cannot be kept: the record goes back to what runs
        state = wavefront_path.parent / "state"
        state.chmod(0o500)
        try:
            await caput(p + "Pupil:Enable", 0, wait=True)
            assert await caget(p + "Pupil:Enable") == 1
            assert "pupil_on" in await caget(
                p + "SettingsError_RBV", datatype=DBR_CHAR_STR
            )
        finally:
            state.chmod(0o700)
        # refused, so no change: the last frame ran with the settings of now
        assert await caget(p + "SettingsRevision_RBV") == await caget(
            p + "Revision_RBV"
        )

        await frame(13, np.full((6, 8), 4, np.uint8))  # dark
        await _no_wavefront_and_no_alarm(p)
        purge_channel_caches()

    asyncio.run(run())
