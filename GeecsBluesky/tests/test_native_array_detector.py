"""NativeArrayDetector — a native EPICS scope as a GEECS strict or fly detector, on mocks.

The scope runs the camera's path (``NATIVE_DEVICES.md`` §9) over the scope
driver's records (``SCOPE1:``, geecs-epics' scope contract).  Pinned here:
the run lock first, then the scope stopped and set to its trigger
(``Normal`` + ``External``, or ``Free run`` with the source left alone)
*before* the HDF capture starts, armed once per run; a shot is the
writer's count advancing on the edge, never a press; ``unstage`` restores
the operator's settings and only then releases the lock; a value the
driver does not offer is refused before the scope is touched; the stamp
is timed back from the end of the post-trigger window; liveness is the
driver's ``Connected_RBV``; the stream path; the registry builds it; a
free-running scope is refused in a strict run (at bind and in a preset)
and admitted in a fly run; a strict count through the bound plan writes
one frame per fire.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path, PurePosixPath

import pytest

pytest.importorskip("aioca")

from bluesky import RunEngine
from ophyd_async.core import (
    StaticFilenameProvider,
    StaticPathProvider,
    callback_on_mock_put,
    set_mock_value,
)
from ophyd_async.epics.adcore import ADImageMode

from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET, epics_timestamp_to_unix
from geecs_schemas import NativeDevices

from geecs_bluesky.devices import native
from geecs_bluesky.devices.detector import STRICT_TRIGGER_INFO, UNBOUNDED_TRIGGER_INFO
from geecs_bluesky.devices.native import (
    ArrayTriggerSource,
    NativeAreaDetector,
    NativeArrayDetector,
    refuse_free_running,
    scope_liveness_word,
)
from geecs_bluesky.exceptions import (
    GeecsConfigurationError,
    GeecsDeviceDownError,
    GeecsTriggerTimeoutError,
)
from geecs_bluesky.plans.registry import liveness_gate
from tests.ca_mock_helpers import DocCollector, connect_mock

LAYOUT = "/epics/ioc/family/hdf5_layout.xml"
BOTH_PATHS = pytest.mark.parametrize(
    "info", [STRICT_TRIGGER_INFO, UNBOUNDED_TRIGGER_INFO], ids=["strict", "stream"]
)
#: The scope contract's states (geecs-epics docs/scope-contract.md; the sim's).
MODES = ("Free run", "Auto", "Normal")
SOURCES = ("A", "B", "C", "D", "External")
SEC, NSEC = 1161484182, 872442764


def _run(RE: RunEngine, make_awaitable):
    async def call():
        return await make_awaitable()

    return asyncio.run_coroutine_threadsafe(call(), RE._loop).result(timeout=10.0)


@pytest.fixture
def RE() -> RunEngine:
    return RunEngine()


def _offer_choices(signal, choices) -> None:
    """Give a mock enum PV the choices a real IOC reports (the mock has no API for it)."""
    signal._connector.backend.soft_backend.metadata["choices"] = list(choices)


def _scope(
    RE: RunEngine,
    tmp_path: Path,
    source: ArrayTriggerSource = ArrayTriggerSource.EXTERNAL,
    **kwargs,
) -> tuple[NativeArrayDetector, list[str]]:
    """A connected mock scope, free-running at 1 Hz on channel A before the run, and its put log."""
    provider = StaticPathProvider(
        StaticFilenameProvider("U_BCaveICT"),
        PurePosixPath(tmp_path / "Scan001" / "U_BCaveICT"),
    )
    scope = NativeArrayDetector(
        "U_BCaveICT",
        "undulator:u_bcaveict:",
        trigger_source=source,
        path_provider=provider,
        name="u_bcaveict",
        **kwargs,
    )
    connect_mock(RE, scope)
    d, h = scope.driver, scope.hdf
    _offer_choices(d.trigger_mode, MODES)
    _offer_choices(d.trigger_source, SOURCES)
    set_mock_value(d.acquire, True)
    set_mock_value(d.trigger_mode, "Auto")  # the operator's resting state
    set_mock_value(d.trigger_source, "A")
    set_mock_value(d.image_mode, ADImageMode.CONTINUOUS)
    set_mock_value(d.connected, "Connected")
    set_mock_value(d.data_type, "Float32")
    set_mock_value(d.color_mode, "Mono")
    set_mock_value(d.num_channels, 2)
    # The driver's ArraySize*_RBV stay 0 until a capture is published: the
    # stream's shape must come from NumSamples_RBV and NumChannels_RBV.
    set_mock_value(d.array_size_x, 0)
    set_mock_value(d.array_size_y, 0)
    set_mock_value(d.sample_interval, 4.0)  # ns
    set_mock_value(d.num_samples, 3000)
    set_mock_value(d.pre_trigger, 50.0)  # %
    set_mock_value(h.file_path_exists, True)
    set_mock_value(h.xml_file_name, LAYOUT)
    set_mock_value(h.epics_ts_sec, SEC)
    set_mock_value(h.epics_ts_nsec, NSEC)
    log: list[str] = []
    for label, signal in (
        ("lock", scope.run_lock.lock),
        ("acquire", d.acquire),
        ("trigger_mode", d.trigger_mode),
        ("trigger_source", d.trigger_source),
        ("image_mode", d.image_mode),
        ("capture", h.capture),
    ):
        callback_on_mock_put(
            signal, lambda value, label=label, **_: log.append(f"{label}={value}")
        )
    return scope, log


def _edge(scope: NativeArrayDetector, n: int) -> None:
    """The trigger box's edge reaching the scope: its writer has *n* captures."""
    set_mock_value(scope.hdf.num_captured, n)


def _value(RE: RunEngine, signal):
    return _run(RE, lambda: signal.get_value())


def test_the_driver_is_scope1_beside_the_cameras_writer_and_lock(
    RE: RunEngine, tmp_path: Path
) -> None:
    scope, _ = _scope(RE, tmp_path)
    assert isinstance(scope, NativeAreaDetector)
    assert scope.driver.trigger_mode.source.endswith(
        "undulator:u_bcaveict:SCOPE1:TriggerMode_RBV"
    )
    assert scope.driver.trigger_source.source.endswith(
        "undulator:u_bcaveict:SCOPE1:TriggerSource_RBV"
    )
    assert scope.driver.connected.source.endswith(
        "undulator:u_bcaveict:SCOPE1:Connected_RBV"
    )
    assert scope.hdf.capture.source.endswith("undulator:u_bcaveict:HDF1:Capture_RBV")
    assert scope.run_lock.lock.source.endswith("undulator:u_bcaveict:RUN:Lock")
    assert scope.plugin_backed and not scope.native_save and scope.count_zeroed
    assert not hasattr(scope, "press")  # no software trigger exists
    assert scope._column_headers == {
        "u_bcaveict-acq_timestamp": "U_BCaveICT acq_timestamp"
    }


@BOTH_PATHS
def test_external_locks_then_stops_and_sets_normal_external_before_the_capture(
    RE: RunEngine, tmp_path: Path, info
) -> None:
    scope, log = _scope(RE, tmp_path)
    _run(RE, lambda: scope.stage())
    log.clear()  # stage's capture=False is the stock disarm
    _run(RE, lambda: scope.prepare(info))
    capture = log.index("capture=True")
    assert log[0] == "lock=True"
    assert log.index("acquire=False") < log.index("trigger_mode=Normal")
    assert log.index("trigger_mode=Normal") < log.index("trigger_source=External")
    assert log.index("trigger_source=External") < capture
    assert log.index(f"image_mode={ADImageMode.CONTINUOUS}") < capture
    assert log.index("acquire=True") > capture
    if info is STRICT_TRIGGER_INFO:  # strict prepares every shot: untouched after
        before = len(log)
        for _ in range(3):
            _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
        assert [e for e in log[before:] if not e.startswith("capture")] == []
    _run(RE, lambda: scope.unstage())


def test_free_run_sets_free_run_and_leaves_the_source_alone(
    RE: RunEngine, tmp_path: Path
) -> None:
    scope, log = _scope(RE, tmp_path, source=ArrayTriggerSource.FREE_RUN)
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(UNBOUNDED_TRIGGER_INFO))
    assert "trigger_mode=Free run" in log
    assert not [e for e in log if e.startswith("trigger_source")]
    _run(RE, lambda: scope.unstage())
    assert _value(RE, scope.driver.trigger_mode) == "Auto"
    assert _value(RE, scope.driver.trigger_source) == "A"


def test_a_strict_shot_is_the_edges_capture_and_stamps_the_row(
    RE: RunEngine, tmp_path: Path
) -> None:
    scope, _ = _scope(RE, tmp_path)
    _run(RE, lambda: scope.stage())

    async def shots(n):
        out = []
        for shot in range(1, n + 1):
            await scope.prepare(STRICT_TRIGGER_INFO)
            status = scope.trigger()
            await asyncio.sleep(0.05)
            assert not status.done  # waiting for the edge, nothing pressed
            _edge(scope, shot)
            await status
            out.append(await scope.read())
        docs = [doc async for doc in scope.collect_asset_docs()]
        return out, docs

    readings, docs = _run(RE, lambda: shots(3))
    expected = float(epics_timestamp_to_unix(SEC, NSEC)) + LABVIEW_EPOCH_OFFSET
    assert readings[0]["u_bcaveict-acq_timestamp"]["value"] == expected
    datums = [doc for name, doc in docs if name == "stream_datum"]
    assert datums and datums[-1]["indices"]["stop"] == 3
    _run(RE, lambda: scope.unstage())


def test_no_edge_is_the_geecs_timeout_with_the_writers_reason(
    RE: RunEngine, tmp_path: Path
) -> None:
    scope, _ = _scope(RE, tmp_path)
    set_mock_value(scope.hdf.write_message, "Error opening file")
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    with pytest.raises(GeecsTriggerTimeoutError, match="Error opening file"):
        _run(RE, lambda: scope.trigger())
    assert scope.missed_shot
    reading = _run(RE, lambda: scope.read())
    assert math.isnan(reading["u_bcaveict-acq_timestamp"]["value"])
    _run(RE, lambda: scope.unstage())


def test_unstage_restores_the_operators_settings_then_releases_the_lock(
    RE: RunEngine, tmp_path: Path
) -> None:
    scope, log = _scope(RE, tmp_path)
    set_mock_value(scope.driver.image_mode, ADImageMode.SINGLE)
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    log.clear()
    _run(RE, lambda: scope.unstage())
    d = scope.driver
    assert _value(RE, d.trigger_mode) == "Auto"
    assert _value(RE, d.trigger_source) == "A"
    assert _value(RE, d.image_mode) == ADImageMode.SINGLE
    assert _value(RE, d.acquire) is True
    assert _value(RE, scope.hdf.capture) is False
    # Stopped, the stack closed, restored, live again — and only then released.
    assert log.index("capture=False") < log.index("trigger_mode=Auto")
    assert log.index("acquire=True") < log.index("lock=False")
    assert _value(RE, scope.run_lock.owner) == ""


def test_a_silently_refused_restore_keeps_the_lock(
    RE: RunEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(native, "READBACK_TIMEOUT_S", 0.2)
    scope, _ = _scope(RE, tmp_path)
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    # The driver snaps TriggerMode back to Normal (a refused setting's rule);
    # a mock put callback's return value is what the record ends up holding.
    callback_on_mock_put(scope.driver.trigger_mode, lambda value, **_: "Normal")
    with pytest.raises(GeecsConfigurationError, match="refused its restore"):
        _run(RE, lambda: scope.unstage())
    assert _value(RE, scope.run_lock.lock) is True
    assert scope._session.restore is not None
    callback_on_mock_put(scope.driver.trigger_mode, lambda value, **_: value)
    _run(RE, lambda: scope.unstage())
    assert _value(RE, scope.run_lock.lock) is False
    assert _value(RE, scope.driver.trigger_mode) == "Auto"


@pytest.mark.parametrize(
    ("source", "label", "choices"),
    [
        (ArrayTriggerSource.EXTERNAL, "TriggerMode", ("Free run", "Auto")),
        (ArrayTriggerSource.EXTERNAL, "TriggerSource", ("A", "B")),
        (ArrayTriggerSource.FREE_RUN, "TriggerMode", ("Auto", "Normal")),
    ],
)
def test_a_state_the_driver_lacks_is_refused_before_the_scope_is_touched(
    RE: RunEngine, tmp_path: Path, source, label, choices
) -> None:
    scope, log = _scope(RE, tmp_path, source=source)
    signal = (
        scope.driver.trigger_mode
        if label == "TriggerMode"
        else scope.driver.trigger_source
    )
    _offer_choices(signal, choices)
    _run(RE, lambda: scope.stage())
    log.clear()
    with pytest.raises(
        GeecsConfigurationError,
        match=rf"{label} '.*' is not one of this scope's {label} choices.*"
        rf"trigger_source {source.value}",
    ):
        _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    assert log == ["lock=True"]  # the lock, then nothing put on the scope
    assert _value(RE, scope.driver.acquire) is True
    _run(RE, lambda: scope.unstage())
    assert _value(RE, scope.run_lock.lock) is False  # nothing was touched: released


def test_a_refused_trigger_setup_fails_the_prepare(
    RE: RunEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The put completes but the readback stays (#868's class): refused, not run."""
    monkeypatch.setattr(native, "READBACK_TIMEOUT_S", 0.2)
    scope, _ = _scope(RE, tmp_path)
    callback_on_mock_put(scope.driver.trigger_source, lambda value, **_: "A")
    _run(RE, lambda: scope.stage())
    with pytest.raises(GeecsConfigurationError, match="TriggerSource=A"):
        _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    _run(RE, lambda: scope.unstage())


def test_the_stamp_is_timed_back_over_the_post_trigger_window(
    RE: RunEngine, tmp_path: Path
) -> None:
    """3000 samples, 25 % pre-trigger, 800 ns: 2250 × 800 ns = 1.8 ms + half the 2 ms poll."""
    scope, _ = _scope(RE, tmp_path, drain_offset=0.01)
    set_mock_value(scope.driver.sample_interval, 800.0)
    set_mock_value(scope.driver.pre_trigger, 25.0)
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    config = _run(RE, lambda: scope.read_configuration())
    assert config["u_bcaveict-drain_offset"]["value"] == pytest.approx(
        0.01 + 2250 * 800e-9 + native.SCOPE_POLL_S / 2
    )
    _run(RE, lambda: scope.unstage())
    # Never accumulated: the next run starts from the stored offset.
    set_mock_value(scope.driver.num_samples, 1000)
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(UNBOUNDED_TRIGGER_INFO))
    config = _run(RE, lambda: scope.read_configuration())
    assert config["u_bcaveict-drain_offset"]["value"] == pytest.approx(
        0.01 + 750 * 800e-9 + native.SCOPE_POLL_S / 2
    )
    _run(RE, lambda: scope.unstage())


def test_an_unusable_window_corrects_nothing_and_says_so(
    RE: RunEngine, tmp_path: Path, caplog
) -> None:
    scope, _ = _scope(RE, tmp_path, drain_offset=0.02)
    set_mock_value(scope.driver.sample_interval, math.nan)
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    config = _run(RE, lambda: scope.read_configuration())
    assert config["u_bcaveict-drain_offset"]["value"] == pytest.approx(0.02)
    assert any("not corrected this run" in m for m in caplog.messages)
    _run(RE, lambda: scope.unstage())


def test_the_window_is_read_under_the_run_lock(
    RE: RunEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope, _ = _scope(RE, tmp_path)
    seen: list[bool] = []
    plain = scope.driver.sample_interval.get_value

    async def read(*args, **kwargs):
        seen.append(bool(await scope.run_lock.lock.get_value()))
        return await plain(*args, **kwargs)

    monkeypatch.setattr(scope.driver.sample_interval, "get_value", read)
    _run(RE, lambda: scope.stage())
    _run(RE, lambda: scope.prepare(STRICT_TRIGGER_INFO))
    assert seen == [True]
    _run(RE, lambda: scope.unstage())


def test_a_stream_collects_the_captures_written(RE: RunEngine, tmp_path: Path) -> None:
    scope, _ = _scope(RE, tmp_path)
    _run(RE, lambda: scope.stage())

    async def run():
        await scope.prepare(UNBOUNDED_TRIGGER_INFO)
        await scope.kickoff()
        for n in (1, 2, 3):
            _edge(scope, n)
        await scope.complete()
        keys = await scope.describe_collect()
        docs = [doc async for doc in scope.collect_asset_docs()]
        return keys, docs

    keys, docs = _run(RE, run)
    builtins = [name for name, _ in native.BUILTIN_ATTRIBUTES]
    assert list(keys) == ["u_bcaveict", *builtins]
    # (samples, channels), from NumSamples_RBV and NumChannels_RBV although no
    # capture has set ArraySize*_RBV (a scope stopped since its IOC started).
    assert keys["u_bcaveict"]["shape"][-2:] == [3000, 2]
    datums = [doc for name, doc in docs if name == "stream_datum"]
    assert {d["indices"]["stop"] for d in datums} == {3}
    with pytest.raises(GeecsConfigurationError, match="never triggered"):
        _run(RE, lambda: scope.trigger())
    _run(RE, lambda: scope.unstage())


def test_liveness_is_the_drivers_connected_record(
    RE: RunEngine, tmp_path: Path
) -> None:
    scope, _ = _scope(RE, tmp_path)
    assert _value(RE, scope.connected_status) == "Connected"
    set_mock_value(scope.driver.connected, "Disconnected")
    assert _value(RE, scope.connected_status) == "Disconnected"
    assert scope_liveness_word("Connected") == "Connected"
    with pytest.raises(GeecsDeviceDownError, match="U_BCaveICT DISCONNECTED"):
        RE(liveness_gate(object(), [scope]))
    set_mock_value(scope.driver.connected, "Connected")
    RE(liveness_gate(object(), [scope]))


def test_the_run_gate_refuses_a_scope_whose_ioc_never_answers(
    RE: RunEngine, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(native, "LIVENESS_CONNECT_TIMEOUT_S", 0.5)
    scope = NativeArrayDetector(
        "U_BCaveICT",
        "geecs_test_no_such_ioc:",
        trigger_source=ArrayTriggerSource.EXTERNAL,
        path_provider=StaticPathProvider(
            StaticFilenameProvider("U_BCaveICT"), PurePosixPath(tmp_path)
        ),
        name="u_bcaveict",
    )
    with pytest.raises(GeecsDeviceDownError, match="U_BCaveICT DISCONNECTED"):
        RE(liveness_gate(object(), [scope]))


# ------------------------------------------------- strict is trigger-gated only
def test_a_free_running_scope_is_refused_in_a_strict_run(
    RE: RunEngine, tmp_path: Path
) -> None:
    clocked, _ = _scope(RE, tmp_path, source=ArrayTriggerSource.FREE_RUN)
    edged, _ = _scope(RE, tmp_path)
    refuse_free_running([edged])  # an external scope is admitted
    with pytest.raises(
        GeecsConfigurationError, match="U_BCaveICT: trigger_source free_run"
    ):
        refuse_free_running([edged, clocked])


def test_the_bound_count_refuses_free_run_strict_before_the_claim_and_admits_it_fly(
    RE: RunEngine, tmp_path: Path
) -> None:
    from geecs_bluesky.devices.shot_control import ShotControl
    from geecs_bluesky.plans.registry import TriggerProfiles, bind_plans
    from tests.test_strict_plans import WRITES, FakeBox

    box = FakeBox()
    sc = ShotControl(WRITES, experiment="TestExp", name="box", setter_factory=box)
    connect_mock(RE, sc)
    count = bind_plans(TriggerProfiles({"P": sc}, default="P"))["count"]
    scope, _ = _scope(RE, tmp_path, source=ArrayTriggerSource.FREE_RUN)
    col = DocCollector()
    RE.subscribe(col)
    with pytest.raises(GeecsConfigurationError, match="trigger-gated only"):
        RE(count([scope], 2))
    assert box.puts == [] and box.fires == 0 and col.docs["start"] == []

    # Fly: its own clock, every capture in its stream (the tick paces the rows).
    captures = iter(range(1, 100))

    async def clock():
        while True:
            await asyncio.sleep(0.05)
            _edge(scope, next(captures))

    pacer = asyncio.run_coroutine_threadsafe(clock(), RE._loop)
    try:
        RE(count([scope], 2, acquisition="fly", shot_period=0.2))
    finally:
        pacer.cancel()
    assert col.docs["stop"][-1]["exit_status"] == "success"
    assert box.fires == 0
    assert sum(d["stop"] - d["start"] for d in col.datums("u_bcaveict")) > 0


def test_a_strict_count_writes_one_capture_per_fire(
    RE: RunEngine, tmp_path: Path
) -> None:
    """Through the bound count: the box's fire is the scope's edge, one capture per row."""
    from geecs_bluesky.devices.shot_control import ShotControl
    from geecs_bluesky.plans.registry import TriggerProfiles, bind_plans
    from tests.test_shot_table_strict import ClockBox
    from tests.test_strict_plans import WRITES

    box = ClockBox()
    sc = ShotControl(WRITES, experiment="TestExp", name="box", setter_factory=box)
    connect_mock(RE, sc)
    count = bind_plans(TriggerProfiles({"P": sc}, default="P"))["count"]
    scope, log = _scope(RE, tmp_path)

    def fire(n: int) -> bool:
        _edge(scope, n)
        return True

    box.on_fire = fire
    col = DocCollector()
    RE.subscribe(col)
    RE(count([scope], 10))
    rows = [e["data"] for e in col.primary_events()]
    assert box.fires == 10 and len(rows) == 10 and all(r["complete"] for r in rows)
    assert "u_bcaveict_stream" in col.docs["start"][0]["per_shot_streams"]
    assert sum(d["stop"] - d["start"] for d in col.datums("u_bcaveict")) == 10
    assert log.count("trigger_mode=Normal") == 1  # armed once for the run
    assert _value(RE, scope.driver.trigger_mode) == "Auto"  # restored
    assert _value(RE, scope.run_lock.lock) is False


# ------------------------------------------------------------------ registry
def _registry(**devices) -> NativeDevices:
    return NativeDevices.model_validate({"devices": devices})


def test_the_registry_builds_a_scope_at_the_derived_prefix(tmp_path: Path) -> None:
    from tests.test_native_registry import _namespace

    registry = _registry(
        U_BCaveICT={"kind": "array_detector", "trigger_source": "external"},
        U_Clocked={"kind": "array_detector", "trigger_source": "free_run"},
    )
    ns = _namespace(registry, tmp_path, drain_offsets={"u_bcaveict": 0.003})
    scope = ns["U_BCaveICT"]
    assert isinstance(scope, NativeArrayDetector)
    assert scope.trigger_source == ArrayTriggerSource.EXTERNAL
    assert scope.driver.acquire.source == "ca://testexp:u_bcaveict:SCOPE1:Acquire_RBV"
    assert scope.hdf.capture.source == "ca://testexp:u_bcaveict:HDF1:Capture_RBV"
    assert scope._stored_offset == pytest.approx(0.003)
    assert ns["U_Clocked"].trigger_source == ArrayTriggerSource.FREE_RUN
    assert scope not in ns.telemetry()  # Triggerable, no scalars


def test_a_spectrometer_template_refuses_to_open(tmp_path: Path) -> None:
    from tests.test_native_registry import _namespace

    registry = _registry(
        U_Spec={
            "kind": "array_detector",
            "trigger_source": "external",
            "template": "spectrometer_contract",
        }
    )
    with pytest.raises(GeecsConfigurationError, match="'spectrometer_contract'"):
        _namespace(registry, tmp_path)


# -------------------------------------------------------------------- preset
@pytest.mark.parametrize(
    ("source", "acquisition", "refused"),
    [
        ("free_run", None, True),
        ("free_run", "strict", True),
        ("free_run", "fly", False),
        ("external", None, False),
    ],
)
def test_a_preset_says_the_free_run_refusal_first(
    source: str, acquisition: str | None, refused: bool
) -> None:
    from geecs_schemas import Preset

    from geecs_bluesky.qs_client.presets import expand_preset

    kwargs = {"num": 3}
    if acquisition is not None:
        kwargs["acquisition"] = acquisition
    preset = Preset.model_validate(
        {
            "name": "ict",
            "devices": [{"device": "U_BCaveICT", "save_images": True}],
            "plan": {"name": "count", "kwargs": kwargs},
        }
    )
    registry = _registry(
        U_BCaveICT={"kind": "array_detector", "trigger_source": source}
    ).devices
    if refused:
        with pytest.raises(GeecsConfigurationError, match="trigger-gated only"):
            expand_preset(preset, native_devices=registry)
    else:
        expand_preset(preset, native_devices=registry)
