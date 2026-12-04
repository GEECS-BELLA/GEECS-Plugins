"""NativeCamera — a native EPICS areaDetector camera as a strict GEECS detector, on mocks.

The IOC side was verified on a bench camera (geecs-epics#2: the stack
layout; a software trigger gives one frame per press and none while
armed and idle).  Pinned here: the camera is stopped and put in trigger
mode *before* the HDF capture starts and armed once per run, the software
source presses ``TriggerSoftware`` per shot and Line1 does not, a missed
frame is the GEECS timeout, the
writer keeps the IOC's layout with SWMR off, the row stamp is the frame's
EPICS timestamp in the LabVIEW epoch through the reader's own conversion,
``unstage`` restores the camera, a bounded fly prepare (a counted batch)
is refused, and an unbounded prepare streams the frames the writer wrote,
armed and guarded as a strict run is.
"""

from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path, PurePosixPath

import pytest

pytest.importorskip("aioca")

from bluesky import RunEngine
from ophyd_async.core import (
    OnOff,
    StaticFilenameProvider,
    StaticPathProvider,
    callback_on_mock_put,
    get_mock_execute,
    set_mock_value,
)
from ophyd_async.epics.adcore import ADImageMode

from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET, epics_timestamp_to_unix

from geecs_bluesky.devices.detector import (
    STRICT_TRIGGER_INFO,
    UNBOUNDED_TRIGGER_INFO,
    FlyTriggerInfo,
)
from geecs_bluesky.devices import native
from geecs_bluesky.devices.native import (
    AsynConnect,
    NativeCamera,
    NativeTriggerSource,
    camera_liveness_word,
)
from geecs_bluesky.exceptions import (
    GeecsConfigurationError,
    GeecsDeviceDownError,
    GeecsTriggerTimeoutError,
)
from geecs_bluesky.plans.registry import liveness_gate
from tests.ca_mock_helpers import connect_mock

LAYOUT = "/epics/ioc/config/hdf5_layout.xml"
#: The two prepares that arm the camera: a strict shot and the stream path.
BOTH_PATHS = pytest.mark.parametrize(
    "info", [STRICT_TRIGGER_INFO, UNBOUNDED_TRIGGER_INFO], ids=["strict", "stream"]
)
#: A real bench frame's EPICS timestamp (ADCore 3.14, 2026-10-22).
SEC, NSEC = 1161484182, 872442764


def _run(RE: RunEngine, make_awaitable):
    async def call():
        return await make_awaitable()

    return asyncio.run_coroutine_threadsafe(call(), RE._loop).result(timeout=10.0)


@pytest.fixture
def RE() -> RunEngine:
    return RunEngine()


def _camera(
    RE: RunEngine, tmp_path: Path, source=NativeTriggerSource.SOFTWARE, **kwargs
) -> tuple[NativeCamera, list[str]]:
    """A connected mock camera, free-running before the run, and a log of its puts."""
    provider = StaticPathProvider(
        StaticFilenameProvider("ADTEST_CAM1"),
        PurePosixPath(tmp_path / "Scan001" / "ADTEST_CAM1"),
    )
    cam = NativeCamera(
        "ADTEST_CAM1",
        "undulator:adtest_cam1:",
        trigger_source=source,
        path_provider=provider,
        name="adtest_cam1",
        **kwargs,
    )
    connect_mock(RE, cam)
    d, h = cam.driver, cam.hdf
    set_mock_value(d.acquire, True)  # free-running live view
    set_mock_value(d.trigger_mode, OnOff.OFF)
    set_mock_value(d.trigger_source, NativeTriggerSource.LINE1)
    set_mock_value(d.image_mode, ADImageMode.CONTINUOUS)
    set_mock_value(d.asyn_connect, AsynConnect.CONNECT)
    set_mock_value(d.data_type, "UInt8")
    set_mock_value(d.color_mode, "Mono")
    set_mock_value(d.array_size_x, 1280)
    set_mock_value(d.array_size_y, 1024)
    set_mock_value(h.file_path_exists, True)
    set_mock_value(h.xml_file_name, LAYOUT)
    set_mock_value(h.epics_ts_sec, SEC)
    set_mock_value(h.epics_ts_nsec, NSEC)
    log: list[str] = []
    for label, signal in (
        ("acquire", d.acquire),
        ("trigger_mode", d.trigger_mode),
        ("trigger_source", d.trigger_source),
        ("image_mode", d.image_mode),
        ("capture", h.capture),
    ):
        callback_on_mock_put(
            signal, lambda value, label=label, **_: log.append(f"{label}={value}")
        )
    return cam, log


def _frames_on_software_trigger(cam: NativeCamera) -> list[int]:
    """Each TriggerSoftware press writes one frame; returns the press counter."""
    presses: list[int] = []

    def press(*_, **__):
        presses.append(1)
        set_mock_value(cam.hdf.num_captured, len(presses))

    get_mock_execute(cam.driver.trigger_software).side_effect = press
    return presses


def test_pvs_live_under_the_prefix(RE: RunEngine, tmp_path: Path) -> None:
    cam, _ = _camera(RE, tmp_path)
    assert cam.driver.trigger_mode.source.endswith(
        "undulator:adtest_cam1:cam1:TriggerMode_RBV"
    )
    assert cam.hdf.capture.source.endswith("undulator:adtest_cam1:HDF1:Capture_RBV")
    assert cam.plugin_backed and not cam.native_save and cam.count_zeroed


def test_camera_is_stopped_and_set_to_trigger_before_the_capture_starts(
    RE: RunEngine, tmp_path: Path
) -> None:
    """No free-run frame can reach the stack: stop + trigger mode, then capture, then start."""
    cam, log = _camera(RE, tmp_path)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    capture = log.index("capture=True")
    assert log.index("acquire=False") < capture
    assert log.index(f"trigger_mode={OnOff.ON}") < capture
    assert log.index(f"trigger_source={NativeTriggerSource.SOFTWARE}") < capture
    assert log.index(f"image_mode={ADImageMode.CONTINUOUS}") < capture
    assert log.index("acquire=True") > capture
    # Strict prepares every shot: the camera is not touched again.
    before = list(log)
    for _ in range(3):
        _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert [
        entry for entry in log[len(before) :] if not entry.startswith("capture")
    ] == []


def test_the_writer_keeps_the_ioc_layout_and_swmr_off(
    RE: RunEngine, tmp_path: Path
) -> None:
    """The stock prepare clears XMLFileName and turns SWMR on; both come back."""
    cam, _ = _camera(RE, tmp_path)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert _run(RE, lambda: cam.hdf.xml_file_name.get_value()) == LAYOUT
    assert _run(RE, lambda: cam.hdf.swmr_mode.get_value()) is False
    assert str(_run(RE, lambda: cam.hdf.file_path.get_value())).endswith("ADTEST_CAM1/")


def test_software_shot_presses_once_and_stamps_the_row(
    RE: RunEngine, tmp_path: Path
) -> None:
    cam, _ = _camera(RE, tmp_path)
    presses = _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())

    async def shots(n):
        out = []
        for _ in range(n):
            await cam.prepare(STRICT_TRIGGER_INFO)
            await cam.trigger()
            out.append(await cam.read())
        docs = [doc async for doc in cam.collect_asset_docs()]
        return out, docs

    readings, docs = _run(RE, lambda: shots(3))
    assert len(presses) == 3
    expected = float(epics_timestamp_to_unix(SEC, NSEC)) + LABVIEW_EPOCH_OFFSET
    assert readings[0]["adtest_cam1-acq_timestamp"]["value"] == expected
    datums = _frame_datums(docs)
    # One frame per shot, contiguous from frame 0 (what Tiled's consolidator reads).
    assert sum(d["indices"]["stop"] - d["indices"]["start"] for d in datums) == 3
    assert datums[0]["indices"]["start"] == 0
    assert not cam.missed_shot


@pytest.mark.parametrize(
    "source", [NativeTriggerSource.LINE0, NativeTriggerSource.LINE1]
)
def test_a_hardware_line_waits_for_the_edge_and_never_presses(
    RE: RunEngine, tmp_path: Path, source: NativeTriggerSource
) -> None:
    cam, log = _camera(RE, tmp_path, source=source)
    presses = _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert f"trigger_source={source.value}" in log

    async def shot():
        status = cam.trigger()
        await asyncio.sleep(0.05)
        assert not status.done
        set_mock_value(cam.hdf.num_captured, 1)  # the timing system's edge
        await status

    _run(RE, shot)
    assert presses == []


#: TriggerSource choices as the cameras' GenICam enumerations offer them.
BASLER_CHOICES = ("Software", "Line1", "Line3", "Line4", "Action1")
BLACKFLY_CHOICES = ("Software", "Line0", "Line2", "Line3")


def _offer_choices(signal, choices) -> None:
    """Give a mock enum PV the choices a real IOC reports (the mock has no API for it)."""
    signal._connector.backend.soft_backend.metadata["choices"] = list(choices)


@pytest.mark.parametrize("choices", [BASLER_CHOICES, BLACKFLY_CHOICES])
def test_the_trigger_source_signal_connects_whatever_lines_the_camera_has(
    choices: tuple[str, ...],
) -> None:
    """Connect demands no line: a Basler (no Line0) and a Blackfly (no Line1) both connect.

    The converter aioca builds at connect from the PV's enum choices, for the
    signal's own datatype — an enum type there would refuse any camera
    missing one of its members.
    """
    from types import SimpleNamespace

    from aioca import DBR_ENUM
    from ophyd_async.epics.core._aioca import make_converter

    driver = native.NativeDriverIO("undulator:adtest_cam1:cam1:")
    pv = SimpleNamespace(datatype=DBR_ENUM, element_count=1, enums=choices)
    converter = make_converter(driver.trigger_source.datatype, {"TriggerSource": pv})
    assert converter.metadata["choices"] == list(choices)


@pytest.mark.parametrize(
    ("source", "choices"),
    [
        (NativeTriggerSource.SOFTWARE, BASLER_CHOICES),
        (NativeTriggerSource.LINE1, BASLER_CHOICES),
        (NativeTriggerSource.SOFTWARE, BLACKFLY_CHOICES),
        (NativeTriggerSource.LINE0, BLACKFLY_CHOICES),
    ],
)
def test_a_source_among_the_cameras_choices_is_set(
    RE: RunEngine, tmp_path: Path, source: NativeTriggerSource, choices
) -> None:
    cam, log = _camera(RE, tmp_path, source=source)
    _offer_choices(cam.driver.trigger_source, choices)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert f"trigger_source={source.value}" in log
    assert _run(RE, lambda: cam.driver.trigger_source.get_value()) == source.value


@BOTH_PATHS
def test_a_line_the_camera_lacks_is_refused_before_the_camera_is_touched(
    RE: RunEngine, tmp_path: Path, info
) -> None:
    """``line0`` on a Basler: a named refusal at the first prepare, no put, no capture."""
    cam, log = _camera(RE, tmp_path, source=NativeTriggerSource.LINE0)
    _offer_choices(cam.driver.trigger_source, BASLER_CHOICES)
    _run(RE, lambda: cam.stage())
    with pytest.raises(
        GeecsConfigurationError,
        match=r"trigger_source line0 \('Line0'\) is not one of this camera's "
        r"TriggerSource choices \(Software, Line1, Line3, Line4, Action1\)"
        r".*native_devices\.yaml",
    ):
        _run(RE, lambda: cam.prepare(info))
    # No driver put and no capture started (stage's capture=False is the stock disarm).
    assert log == ["capture=False"]
    assert _run(RE, lambda: cam.driver.acquire.get_value()) is True  # still live view


def test_a_missed_frame_is_the_geecs_timeout(RE: RunEngine, tmp_path: Path) -> None:
    """No frame: GeecsTriggerTimeoutError carrying the writer's reason, and an empty stamp."""
    cam, _ = _camera(RE, tmp_path)  # software source, but no frame ever lands
    set_mock_value(cam.hdf.write_message, "Error opening file")
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    with pytest.raises(GeecsTriggerTimeoutError, match="Error opening file"):
        _run(RE, lambda: cam.trigger())
    assert cam.missed_shot
    reading = _run(RE, lambda: cam.read())
    assert math.isnan(reading["adtest_cam1-acq_timestamp"]["value"])


def test_unstage_restores_the_camera_and_closes_the_file(
    RE: RunEngine, tmp_path: Path
) -> None:
    cam, log = _camera(RE, tmp_path)
    _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    _run(RE, lambda: cam.trigger())
    _run(RE, lambda: cam.unstage())
    d = cam.driver
    assert _run(RE, lambda: d.trigger_mode.get_value()) == OnOff.OFF
    assert _run(RE, lambda: d.trigger_source.get_value()) == NativeTriggerSource.LINE1
    assert _run(RE, lambda: d.acquire.get_value()) is True  # live view again
    assert _run(RE, lambda: cam.hdf.capture.get_value()) is False
    # A second run programs the camera again from scratch.
    log.clear()
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert f"trigger_mode={OnOff.ON}" in log


def test_a_camera_resting_in_trigger_mode_runs_quietly_and_is_returned_armed(
    RE: RunEngine, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An IOC that arms its trigger at boot is the usual case: no warning, and unstage leaves it armed."""
    cam, log = _camera(RE, tmp_path)
    set_mock_value(cam.driver.trigger_mode, OnOff.ON)
    _frames_on_software_trigger(cam)
    with caplog.at_level("WARNING", logger="geecs_bluesky.devices.native"):
        _run(RE, lambda: cam.stage())
        _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
        _run(RE, lambda: cam.trigger())
        _run(RE, lambda: cam.unstage())
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert log.index("acquire=False") < log.index("capture=True")  # stopped first
    assert _run(RE, lambda: cam.driver.trigger_mode.get_value()) == OnOff.ON


def test_a_lock_left_by_another_worker_is_taken_over_with_a_warning(
    RE: RunEngine, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A killed worker leaves RUN:Lock set; the next worker's run names the old owner."""
    cam, _ = _camera(RE, tmp_path)
    set_mock_value(cam.run_lock.lock, True)
    set_mock_value(cam.run_lock.owner, "oldhost:4242 @09:15")
    _frames_on_software_trigger(cam)
    with caplog.at_level("WARNING", logger="geecs_bluesky.devices.native"):
        _run(RE, lambda: cam.stage())
        _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "oldhost:4242" in warnings[0]
    assert _run(RE, lambda: cam.run_lock.owner.get_value()) != "oldhost:4242 @09:15"


def test_a_lock_kept_by_this_workers_failed_restore_is_not_a_warning(
    RE: RunEngine, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The same session's own lock (a failed restore kept it) is not another worker's leftover."""
    cam, _ = _camera(RE, tmp_path)
    _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    cam._session.programmed = False  # a new run, the lock still this session's
    with caplog.at_level("WARNING", logger="geecs_bluesky.devices.native"):
        _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("quota", [1, 5])
def test_a_bounded_fly_prepare_is_refused(
    RE: RunEngine, tmp_path: Path, quota: int
) -> None:
    """A bounded batch (even of one shot) is refused; a kickoff needs an unbounded prepare."""
    from ophyd_async.core import DetectorTrigger

    bounded = FlyTriggerInfo(
        trigger=DetectorTrigger.EXTERNAL_EDGE, number_of_events=quota
    )
    cam, log = _camera(RE, tmp_path)
    _run(RE, lambda: cam.stage())
    log.clear()  # stage itself stops the writer (capture=False)
    with pytest.raises(GeecsConfigurationError, match="no counted batch"):
        _run(RE, lambda: cam.prepare(bounded))
    assert log == []  # refused before anything touched the camera
    with pytest.raises(GeecsConfigurationError, match="unbounded prepare"):
        _run(RE, lambda: cam.kickoff())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    with pytest.raises(GeecsConfigurationError, match="unbounded prepare"):
        _run(RE, lambda: cam.kickoff())


def _skipping_frame(cam: NativeCamera, skip: int) -> list[int]:
    """Each press writes one frame, except press number *skip* (1-based): the camera drops it."""
    presses: list[int] = []

    def press(*_, **__):
        presses.append(1)
        written = len(presses) - (len(presses) >= skip)
        set_mock_value(cam.hdf.num_captured, written)

    get_mock_execute(cam.driver.trigger_software).side_effect = press
    return presses


def test_a_stream_collects_the_frames_written_and_none_skipped(
    RE: RunEngine, tmp_path: Path
) -> None:
    """Unbounded prepare, kickoff, five presses with the third frame dropped: four datums' worth, from 0."""
    cam, log = _camera(RE, tmp_path)
    presses = _skipping_frame(cam, skip=3)
    _run(RE, lambda: cam.stage())

    async def run():
        await cam.prepare(UNBOUNDED_TRIGGER_INFO)
        await cam.kickoff()
        docs = []
        for shot in range(5):
            await cam.press()
            if shot == 1:  # a mid-run collect: the frames so far
                docs += [doc async for doc in cam.collect_asset_docs()]
        await cam.complete()
        keys = await cam.describe_collect()
        docs += [doc async for doc in cam.collect_asset_docs()]
        return keys, docs

    keys, docs = _run(RE, run)
    assert len(presses) == 5  # one press each, nothing pending fired again
    # Datum-only, no event column: the frames, then the writer's built-in
    # per-frame attributes under their bare names, so a reader of the run
    # in Tiled has the EPICS stamp pair to time the frames by.
    builtins = [name for name, _ in native.BUILTIN_ATTRIBUTES]
    assert list(keys) == ["adtest_cam1", *builtins]
    resources = [doc for name, doc in docs if name == "stream_resource"]
    assert {r["data_key"]: r["parameters"]["dataset"] for r in resources} == {
        "adtest_cam1": "/entry/data/data",
        **{name: f"/entry/instrument/NDAttributes/{name}" for name in builtins},
    }
    assert {r["uri"] for r in resources} == {resources[0]["uri"]}  # one file
    datums = [doc for name, doc in docs if name == "stream_datum"]
    by_resource: dict[str, list] = {}
    for d in datums:
        by_resource.setdefault(d["stream_resource"], []).append(d["indices"])
    assert len(by_resource) == len(resources)
    for indices in by_resource.values():  # every dataset: the same frames
        assert indices == [{"start": 0, "stop": 2}, {"start": 2, "stop": 4}]
    with pytest.raises(GeecsConfigurationError, match="never triggered"):
        _run(RE, lambda: cam.trigger())
    assert len(presses) == 5
    _run(RE, lambda: cam.unstage())
    assert _run(RE, lambda: cam.driver.trigger_mode.get_value()) == OnOff.OFF
    assert _run(RE, lambda: cam.driver.acquire.get_value()) is True  # live view back
    assert not _locked(RE, cam)


def test_an_attribute_the_layout_already_lists_is_declared_once(
    RE: RunEngine, tmp_path: Path
) -> None:
    """An inline XML naming a built-in: one resource per key, never two concatenated."""
    cam, _ = _camera(RE, tmp_path, source=NativeTriggerSource.LINE1)
    set_mock_value(
        cam.driver.nd_attributes_file,
        '<Attributes><Attribute name="NDArrayUniqueId" type="PARAM" '
        'source="ARRAY_COUNTER" datatype="INT"/></Attributes>',
    )
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(UNBOUNDED_TRIGGER_INFO))
    set_mock_value(cam.hdf.num_captured, 1)
    _run(RE, lambda: cam.kickoff())
    _run(RE, lambda: cam.complete())
    docs = _run(RE, lambda: _collect(cam))
    keys = [d["data_key"] for n, d in docs if n == "stream_resource"]
    assert sorted(keys) == sorted(
        ["adtest_cam1", *(name for name, _ in native.BUILTIN_ATTRIBUTES)]
    )


def test_a_frame_before_the_kickoff_stays_in_the_stream(
    RE: RunEngine, tmp_path: Path
) -> None:
    """An edge between the prepare and the kickoff: no stock "only prepared up to" refusal."""
    cam, _ = _camera(RE, tmp_path, source=NativeTriggerSource.LINE1)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(UNBOUNDED_TRIGGER_INFO))
    set_mock_value(cam.hdf.num_captured, 1)
    _run(RE, lambda: cam.kickoff())
    _run(RE, lambda: cam.complete())
    docs = _run(RE, lambda: _collect(cam))
    assert [d["indices"] for d in _frame_datums(docs)] == [{"start": 0, "stop": 1}]


def test_a_frame_during_the_kickoff_does_not_fail_it(
    RE: RunEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Edges arriving while the kickoff reads the count: every read sees one more frame."""
    cam, _ = _camera(RE, tmp_path, source=NativeTriggerSource.LINE1)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(UNBOUNDED_TRIGGER_INFO))
    sig, reads = cam.hdf.num_captured, []
    stock_get = sig.get_value

    async def advancing(*args, **kwargs):
        reads.append(1)
        set_mock_value(sig, len(reads))
        return await stock_get(*args, **kwargs)

    monkeypatch.setattr(sig, "get_value", advancing)
    _run(RE, lambda: cam.kickoff())
    assert reads  # the kickoff read a count that moved under it


async def _collect(cam: NativeCamera) -> list:
    return [doc async for doc in cam.collect_asset_docs()]


def _frame_datums(docs: list, key: str = "adtest_cam1") -> list[dict]:
    """The stream datums of the frames dataset (*key*), not of its attribute datasets."""
    frames = {
        doc["uid"]
        for name, doc in docs
        if name == "stream_resource" and doc["data_key"] == key
    }
    return [
        doc
        for name, doc in docs
        if name == "stream_datum" and doc["stream_resource"] in frames
    ]


def test_a_press_outside_trigger_presses_once(RE: RunEngine, tmp_path: Path) -> None:
    cam, _ = _camera(RE, tmp_path)
    presses = _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())
    with pytest.raises(GeecsConfigurationError, match="needs an unbounded prepare"):
        _run(RE, lambda: cam.press())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    with pytest.raises(GeecsConfigurationError, match="presses inside trigger"):
        _run(RE, lambda: cam.press())  # a frame outside any row
    assert presses == []
    _run(RE, lambda: cam.unstage())
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(UNBOUNDED_TRIGGER_INFO))
    assert presses == []  # arming presses nothing
    _run(RE, lambda: cam.press())
    assert presses == [1]
    _run(RE, lambda: cam.unstage())
    with pytest.raises(GeecsConfigurationError, match="would be lost"):
        _run(RE, lambda: cam.press())  # onto the restored live view
    assert presses == [1]


@pytest.mark.parametrize(
    "source", [NativeTriggerSource.LINE0, NativeTriggerSource.LINE1]
)
def test_a_hardware_source_camera_is_never_pressed(
    RE: RunEngine, tmp_path: Path, source: NativeTriggerSource
) -> None:
    cam, _ = _camera(RE, tmp_path, source=source)
    presses = _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(UNBOUNDED_TRIGGER_INFO))
    with pytest.raises(GeecsConfigurationError, match="only a Software-source"):
        _run(RE, lambda: cam.press())
    assert presses == []


def test_liveness_reads_the_asyn_connection(RE: RunEngine, tmp_path: Path) -> None:
    cam, _ = _camera(RE, tmp_path)
    assert _run(RE, lambda: cam.connected_status.get_value()) == "Connected"
    set_mock_value(cam.driver.asyn_connect, AsynConnect.DISCONNECT)
    assert _run(RE, lambda: cam.connected_status.get_value()) == "Disconnected"
    assert camera_liveness_word(AsynConnect.CONNECT) == "Connected"


@pytest.mark.parametrize(
    ("word", "refused"), [(AsynConnect.CONNECT, False), (AsynConnect.DISCONNECT, True)]
)
def test_the_run_gate_judges_a_connected_camera_by_its_asyn_connection(
    RE: RunEngine, tmp_path: Path, word, refused
) -> None:
    cam, _ = _camera(RE, tmp_path)
    set_mock_value(cam.driver.asyn_connect, word)
    if refused:
        with pytest.raises(GeecsDeviceDownError, match="ADTEST_CAM1 DISCONNECTED"):
            RE(liveness_gate(object(), [cam]))
    else:
        RE(liveness_gate(object(), [cam]))


def test_the_run_gate_refuses_a_camera_whose_ioc_never_answers(
    RE: RunEngine, tmp_path: Path, monkeypatch
) -> None:
    """Unconnected, its liveness read would raise and pass fail-open (the bug)."""
    monkeypatch.setattr(native, "LIVENESS_CONNECT_TIMEOUT_S", 0.5)
    cam = NativeCamera(
        "ADTEST_CAM1",
        "geecs_test_no_such_ioc:",
        trigger_source=NativeTriggerSource.SOFTWARE,
        path_provider=StaticPathProvider(
            StaticFilenameProvider("ADTEST_CAM1"), PurePosixPath(tmp_path)
        ),
        name="adtest_cam1",
    )
    with pytest.raises(GeecsDeviceDownError, match="ADTEST_CAM1 DISCONNECTED"):
        RE(liveness_gate(object(), [cam]))


def test_the_run_gate_refuses_a_connected_camera_whose_ioc_died(
    RE: RunEngine, tmp_path: Path, monkeypatch
) -> None:
    """A long-lived worker keeps the channel; a read that fails now is down, not live."""
    cam, _ = _camera(RE, tmp_path)

    async def silent():
        raise TimeoutError("no reply")

    monkeypatch.setattr(cam.driver.asyn_connect, "get_value", silent)
    with pytest.raises(GeecsDeviceDownError, match="ADTEST_CAM1 DISCONNECTED"):
        RE(liveness_gate(object(), [cam]))


def test_column_header_is_the_device_stamp(RE: RunEngine, tmp_path: Path) -> None:
    cam, _ = _camera(RE, tmp_path)
    assert cam._column_headers == {
        "adtest_cam1-acq_timestamp": "ADTEST_CAM1 acq_timestamp"
    }


def test_the_path_provider_hands_a_linux_ioc_a_posix_path(tmp_path: Path) -> None:
    """Same provider and scan-folder rules as the gateway's plugin; POSIX for the IOC."""
    from geecs_bluesky.data_paths import native_ioc_save_path
    from geecs_bluesky.devices.hdf_plugin import PluginPathProvider
    from geecs_bluesky.plans.claim_scan import GeecsScanPathProvider

    shared = GeecsScanPathProvider()
    shared.point_at(tmp_path / "Scan009")
    provider = PluginPathProvider(
        shared, "ADTEST_CAM1", plugin_path=native_ioc_save_path, path_type=PurePosixPath
    )
    with pytest.raises(FileNotFoundError, match="claimed by the scanner"):
        provider("adtest_cam1")
    assert not (tmp_path / "Scan009").exists()  # never a scan folder
    (tmp_path / "Scan009").mkdir()
    info = provider("adtest_cam1")
    assert isinstance(info.directory_path, PurePosixPath)
    assert str(info.directory_path).endswith("/Scan009/ADTEST_CAM1")
    assert info.filename == "ADTEST_CAM1"


def test_native_ioc_save_path_is_the_identity_unless_configured(monkeypatch) -> None:
    """Same-path mount by default; a configured root rebases the scan path onto it."""
    from geecs_bluesky import data_paths

    monkeypatch.setattr(data_paths, "_local_base_path", lambda: "/mnt/hdna2/data")
    monkeypatch.setattr(data_paths, "_read_paths_entry", lambda key: None)
    scan = "/mnt/hdna2/data/Undulator/Y2026/10-Oct/26_1022/scans/Scan001/ADTEST_CAM1"
    assert data_paths.native_ioc_save_path(scan) == scan
    monkeypatch.setattr(data_paths, "_read_paths_entry", lambda key: "/data")
    assert (
        data_paths.native_ioc_save_path(scan)
        == "/data/Undulator/Y2026/10-Oct/26_1022/scans/Scan001/ADTEST_CAM1"
    )
    with pytest.raises(ValueError, match="not under the local data root"):
        data_paths.native_ioc_save_path("/elsewhere/x")


@BOTH_PATHS
def test_a_refused_trigger_setup_fails_the_prepare(
    RE: RunEngine, tmp_path: Path, info
) -> None:
    """A refused GenICam write completes its put: the readback check catches it."""
    cam, _ = _camera(RE, tmp_path)
    # A mock put callback's return value is what the record ends up holding.
    callback_on_mock_put(cam.driver.trigger_mode, lambda value, **_: OnOff.OFF)
    _run(RE, lambda: cam.stage())
    with pytest.raises(GeecsConfigurationError, match="refused its trigger setup"):
        _run(RE, lambda: cam.prepare(info))
    assert (
        _run(RE, lambda: cam.hdf.capture.get_value()) is not True
    )  # no capture opened


def test_an_unclean_end_never_becomes_the_pre_run_state(
    RE: RunEngine, tmp_path: Path
) -> None:
    """A run without a completed unstage (halt, killed worker) leaves the camera armed;
    the next run keeps the original pre-run state and restores live view."""
    cam, _ = _camera(RE, tmp_path)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))  # armed; no unstage follows
    _run(RE, lambda: cam.stage())  # the next run
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    _run(RE, lambda: cam.unstage())
    d = cam.driver
    assert _run(RE, lambda: d.trigger_mode.get_value()) == OnOff.OFF
    assert _run(RE, lambda: d.acquire.get_value()) is True  # live view again


def test_live_view_restarts_only_after_the_stack_is_closed(
    RE: RunEngine, tmp_path: Path
) -> None:
    """A slow writer stop must not let the restored live view append frames (GPT on #1117)."""
    from ophyd_async.core import set_mock_put_proceeds

    cam, _ = _camera(RE, tmp_path)
    _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    _run(RE, lambda: cam.trigger())
    set_mock_put_proceeds(cam.hdf.capture, False)  # the writer's stop hangs

    async def unstage_while_capture_open():
        status = cam.unstage()
        await asyncio.sleep(0.2)
        assert not status.done
        assert await cam.driver.acquire.get_value() is False  # stopped, not restarted
        set_mock_put_proceeds(cam.hdf.capture, True)  # the stack closes
        await status
        assert await cam.driver.acquire.get_value() is True  # live view only now

    _run(RE, unstage_while_capture_open)


# ---- the run lock (geecs-epics run_lock.db + access.acf) ----


def _lock_log(cam: NativeCamera, log: list[str]) -> None:
    for label, signal in (("lock", cam.run_lock.lock), ("owner", cam.run_lock.owner)):
        callback_on_mock_put(
            signal, lambda value, label=label, **_: log.append(f"{label}={value}")
        )


def _locked(RE: RunEngine, cam: NativeCamera) -> bool:
    return _run(RE, lambda: cam.run_lock.lock.get_value())


@BOTH_PATHS
def test_the_lock_is_taken_before_the_camera_is_touched(
    RE: RunEngine, tmp_path: Path, info
) -> None:
    """Ownership starts before the snapshot and the stop: nothing can slip in between."""
    cam, log = _camera(RE, tmp_path)
    _lock_log(cam, log)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(info))
    assert log.index("lock=True") < log.index("acquire=False")
    assert log.index("lock=True") < log.index("capture=True")
    assert _locked(RE, cam)
    owner = _run(RE, lambda: cam.run_lock.owner.get_value())
    # host:pid @HH:MM — who and since when, whole within a stringout's 39 characters.
    assert f":{os.getpid()} @" in owner and len(owner) <= 39
    # Strict prepares every shot: the lock is not written again.
    before = len(log)
    _run(RE, lambda: cam.prepare(info))
    assert not [e for e in log[before:] if e.startswith(("lock", "owner"))]


def test_the_lock_is_released_only_once_the_camera_is_back(
    RE: RunEngine, tmp_path: Path
) -> None:
    cam, log = _camera(RE, tmp_path)
    _lock_log(cam, log)
    _frames_on_software_trigger(cam)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    _run(RE, lambda: cam.trigger())
    _run(RE, lambda: cam.unstage())
    assert not _locked(RE, cam)
    assert _run(RE, lambda: cam.run_lock.owner.get_value()) == ""
    # The live view restarted (the restore's last step) before the release.
    assert log.index("lock=False") > len(log) - 3
    assert log.index("lock=False") > max(
        i for i, e in enumerate(log) if e == "acquire=True"
    )


def test_a_failed_restore_keeps_the_lock(RE: RunEngine, tmp_path: Path) -> None:
    """The camera is not back: the run still owns it."""
    cam, _ = _camera(RE, tmp_path)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))

    def refuse_the_restore(value, **_):
        if value == OnOff.OFF:
            raise RuntimeError("trigger mode put timed out")
        return value

    callback_on_mock_put(cam.driver.trigger_mode, refuse_the_restore)
    with pytest.raises(RuntimeError, match="timed out"):
        _run(RE, lambda: cam.unstage())
    assert _locked(RE, cam)


def test_a_silently_refused_restore_keeps_the_lock(
    RE: RunEngine, tmp_path: Path, monkeypatch
) -> None:
    """A refused put completes as success (#868): the readbacks decide, and the
    saved state stays for the next unstage (GPT review on #1136)."""
    monkeypatch.setattr(native, "READBACK_TIMEOUT_S", 0.1)
    cam, _ = _camera(RE, tmp_path)
    set_mock_value(cam.driver.trigger_mode, OnOff.OFF)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    callback_on_mock_put(cam.driver.trigger_mode, lambda value, **_: OnOff.ON)
    with pytest.raises(GeecsConfigurationError, match="refused its restore"):
        _run(RE, lambda: cam.unstage())
    assert _locked(RE, cam)
    assert cam._session.restore is not None
    # The camera accepts the restore at the next unstage: then it is released.
    callback_on_mock_put(cam.driver.trigger_mode, lambda value, **_: value)
    _run(RE, lambda: cam.unstage())
    assert not _locked(RE, cam)
    assert _run(RE, lambda: cam.driver.trigger_mode.get_value()) == OnOff.OFF


def test_a_failed_snapshot_still_releases_the_lock(
    RE: RunEngine, tmp_path: Path, monkeypatch
) -> None:
    """The snapshot failed before the camera was touched: unstage frees it."""
    cam, log = _camera(RE, tmp_path)

    async def unreadable(*_, **__):
        raise TimeoutError("ImageMode_RBV did not answer")

    monkeypatch.setattr(cam.driver.image_mode, "get_value", unreadable)
    _run(RE, lambda: cam.stage())
    with pytest.raises(TimeoutError):
        _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert _locked(RE, cam) and "acquire=False" not in log
    _run(RE, lambda: cam.unstage())
    assert not _locked(RE, cam)


def test_a_lock_the_ioc_does_not_take_refuses_the_run(
    RE: RunEngine, tmp_path: Path, monkeypatch
) -> None:
    """A refused put can complete as success (#868): the readback decides."""
    monkeypatch.setattr(native, "READBACK_TIMEOUT_S", 0.1)
    cam, log = _camera(RE, tmp_path)
    callback_on_mock_put(cam.run_lock.lock, lambda value, **_: False)
    _run(RE, lambda: cam.stage())
    with pytest.raises(GeecsConfigurationError, match="did not take the run lock"):
        _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    assert "acquire=False" not in log  # the camera was never touched


@pytest.mark.parametrize("window", ["arming", "after arming"])
def test_an_unstage_during_a_prepare_waits_for_it(
    RE: RunEngine, tmp_path: Path, monkeypatch, window: str
) -> None:
    """A sibling's prepare failed fast and the plan unstages while this one is
    still running — mid-arming, or armed with the capture still opening: the
    lock is never released while the camera is not back, and the camera is
    not left free-running into an open capture."""
    cam, log = _camera(RE, tmp_path)
    _lock_log(cam, log)
    set_mock_value(cam.driver.acquire, False)  # idle before the run
    release = asyncio.Event()
    if window == "arming":
        target, attr = cam.driver.image_mode, "get_value"  # the snapshot
    else:
        target, attr = cam.hdf.file_path_exists, "get_value"  # the capture's setup
    original = getattr(target, attr)

    async def slow(*args, **kwargs):
        await release.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(target, attr, slow)
    _run(RE, lambda: cam.stage())

    async def race():
        prepare = asyncio.ensure_future(cam.prepare(STRICT_TRIGGER_INFO))
        await asyncio.sleep(0.05)  # the prepare is parked in its window
        unstage = asyncio.ensure_future(cam.unstage())
        await asyncio.sleep(0.05)
        release.set()
        await prepare
        await unstage

    _run(RE, race)
    released = log.index("lock=False")
    assert released > log.index(f"trigger_mode={OnOff.ON}")
    assert released > log.index(f"trigger_mode={OnOff.OFF}")
    assert not _locked(RE, cam)
    assert _run(RE, lambda: cam.driver.trigger_mode.get_value()) == OnOff.OFF
    assert _run(RE, lambda: cam.driver.acquire.get_value()) is False  # back to idle
    assert (
        _run(RE, lambda: cam.hdf.capture.get_value()) is False
    )  # no capture left open


def _with_delay(RE: RunEngine, cam: NativeCamera, delay_us: float) -> None:
    """Set the camera's private trigger-delay record (mock-connected with the camera)."""
    set_mock_value(cam._trigger_delay, delay_us)


def test_the_stamps_are_timed_from_the_trigger_each_run(
    RE: RunEngine, tmp_path: Path
) -> None:
    """The live exposure and trigger delay (µs) join the stored offset at each run's first prepare.

    The frame's EPICS stamp is taken when the finished frame reaches the
    driver; every reader subtracts ``drain_offset``.  Never accumulated
    across runs: each run starts from the stored offset.
    """
    cam, _ = _camera(RE, tmp_path, drain_offset=0.01)
    set_mock_value(cam.driver.acquire_time, 0.9)
    _with_delay(RE, cam, 400.0)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))  # strict prepares every shot
    config = _run(RE, lambda: cam.read_configuration())
    assert config["adtest_cam1-drain_offset"]["value"] == pytest.approx(0.01 + 0.9004)
    _run(RE, lambda: cam.unstage())

    set_mock_value(cam.driver.acquire_time, 0.001)  # changed between runs
    set_mock_value(cam._trigger_delay, 0.0)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(UNBOUNDED_TRIGGER_INFO))
    config = _run(RE, lambda: cam.read_configuration())
    assert config["adtest_cam1-drain_offset"]["value"] == pytest.approx(0.011)
    _run(RE, lambda: cam.unstage())


def test_a_camera_without_the_delay_record_connects_and_takes_no_delay(
    RE: RunEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """``TriggerDelay_RBV`` is geecs-epics' add-on record: a camera without it still runs."""
    monkeypatch.setattr(native, "STAMP_LAG_READ_S", 0.2)
    cam, _ = _camera(RE, tmp_path, drain_offset=0.02)
    cam._delay_connected = False  # as on a real camera: connected at the first prepare
    set_mock_value(cam.driver.acquire_time, 0.5)

    async def unreachable(*_, **__):
        raise TimeoutError("TriggerDelay_RBV not found")

    monkeypatch.setattr(cam._trigger_delay, "connect", unreachable)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    config = _run(RE, lambda: cam.read_configuration())
    assert config["adtest_cam1-drain_offset"]["value"] == pytest.approx(0.52)
    assert any("no trigger delay readable" in m for m in caplog.messages)
    _run(RE, lambda: cam.unstage())


@pytest.mark.parametrize(
    "exposure, delay", [(math.nan, 0.0), (0.1, -5e5)], ids=["nan", "negative"]
)
def test_an_unusable_exposure_corrects_nothing_and_says_so(
    RE: RunEngine, tmp_path: Path, caplog, exposure, delay
) -> None:
    cam, _ = _camera(RE, tmp_path, drain_offset=0.02)
    set_mock_value(cam.driver.acquire_time, exposure)
    _with_delay(RE, cam, delay)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(STRICT_TRIGGER_INFO))
    config = _run(RE, lambda: cam.read_configuration())
    assert config["adtest_cam1-drain_offset"]["value"] == pytest.approx(0.02)
    assert any("not corrected this run" in m for m in caplog.messages)
    _run(RE, lambda: cam.unstage())


def test_the_stamp_settings_are_read_under_the_run_lock(
    RE: RunEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No other client can change the exposure between the read and the run's end."""
    cam, _ = _camera(RE, tmp_path)
    seen: list[bool] = []
    plain = cam.driver.acquire_time.get_value

    async def read(*args, **kwargs):
        seen.append(bool(await cam.run_lock.lock.get_value()))
        return await plain(*args, **kwargs)

    monkeypatch.setattr(cam.driver.acquire_time, "get_value", read)
    _run(RE, lambda: cam.stage())
    _run(RE, lambda: cam.prepare(UNBOUNDED_TRIGGER_INFO))
    assert seen == [True]
    _run(RE, lambda: cam.unstage())
