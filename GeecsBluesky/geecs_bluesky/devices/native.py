"""Native EPICS areaDetector detectors as GEECS strict or fly detectors.

:class:`NativeCamera` (geecs-epics' ADAravis cameras) and
:class:`NativeArrayDetector` (a scope behind geecs-epics' scope contract)
on one base, :class:`NativeAreaDetector`: an IOC with the stock
``NDFileHDF5`` plugin, not ophyd-async's ``AravisDetector`` (which starts
an acquisition per shot, clears the writer's layout and lets frames be
skipped).  The contract (``NATIVE_DEVICES.md``):

- **armed once per run** under the IOC's run lock: stopped and its trigger
  set *before* the HDF capture starts; ``unstage`` restores it, then
  releases the lock;
- **a shot is the writer's frame count advancing**: a camera's
  ``Software`` press, or the timing system's edge on its input; a scope's
  ``free_run`` captures on its own clock (fly runs only);
- **never rewound**: a skipped frame is a gap in the stream;
- **the row stamp** is the frame's EPICS timestamp in the LabVIEW epoch,
  the kind's trigger-to-stamp lag added to ``drain_offset``.

A strict shot per row, or a datum-only stream after an unbounded prepare;
a bounded fly prepare is refused.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import math
import os
import socket
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Annotated as A
from typing import Any

from bluesky.protocols import Reading
from event_model import DataKey
from ophyd_async.core import (
    DEFAULT_TIMEOUT,
    AsyncStatus,
    DetectorAcquireLogic,
    DetectorDataLogic,
    DetectorTriggerLogic,
    Device,
    OnOff,
    PathProvider,
    ReadableDataProvider,
    SignalDict,
    SignalR,
    SignalRW,
    StandardDetector,
    StreamableDataProvider,
    StreamResourceDataProvider,
    StreamResourceInfo,
    StrictEnum,
    TriggerInfo,
    TriggerableCommand,
    derived_signal_r,
    set_and_wait_for_value,
    soft_signal_rw,
    wait_for_value,
)
from ophyd_async.epics.adaravis import AravisDriverIO
from ophyd_async.epics.adcore import (
    ADBaseIO,
    ADHDFDataLogic,
    ADImageMode,
    NDArrayDescription,
    NDFileHDF5IO,
)
from ophyd_async.epics.core import PvSuffix, epics_signal_r, epics_signal_rw

from geecs_data_utils.io.scan_stack import (
    ATTRIBUTES_GROUP,
    EPICS_TS_NSEC,
    EPICS_TS_SEC,
    LABVIEW_EPOCH_OFFSET,
    epics_timestamp_to_unix,
)

from geecs_bluesky.devices.ca._view import owner_of
from geecs_bluesky.devices.ca.liveness import down_natives
from geecs_bluesky.devices.detector import (
    ACQ_TIMESTAMP,
    STRICT_TRIGGER_INFO,
    FlyTriggerInfo,
    plugin_reason,
)
from geecs_bluesky.exceptions import GeecsConfigurationError, GeecsTriggerTimeoutError
from geecs_bluesky.native_scope import free_run_refusal, native_refusal
from geecs_bluesky.utils import is_connected

logger = logging.getLogger(__name__)

#: The driver and writer record prefixes under a native camera's PV prefix
#: (the areaDetector / ophyd-async defaults; geecs-epics IOCs use them).
DRIVER_SUFFIX = "cam1:"
HDF_SUFFIX = "HDF1:"
#: A scope's driver records under its PV prefix (geecs-epics' scope
#: contract: the PicoScope driver's own records; the contract's names at the
#: device root are aliases of them).
SCOPE_DRIVER_SUFFIX = "SCOPE1:"
#: The run lock's records under the prefix (geecs-epics run_lock.db).
RUN_LOCK_SUFFIX = "RUN:"
#: Seconds the trigger setup's readbacks get to settle before a refusal is declared.
READBACK_TIMEOUT_S = 2.0
#: Seconds a native detector's IOC gets to connect, then to answer, at the run's liveness gate.
LIVENESS_CONNECT_TIMEOUT_S = 5.0
#: The scope driver's ready poll, seconds (ioc-picoscope ``captureOnce``: it
#: asks the scope every 2 ms and stamps the capture when it answers ready).
SCOPE_POLL_S = 0.002


class NativeTriggerSource(enum.StrEnum):
    """Where a native camera's frame comes from (the registry's ``trigger_source``).

    Not the driver signal's type: an enum-typed signal demands *every* member
    among the PV's choices at connect, and the choices are the camera's own
    (a Basler has no ``Line0``, a FLIR Blackfly's opto input is ``Line0``).
    The signal is a plain string; the first prepare checks the configured
    source against the camera's choices (:class:`NativeTriggerLogic`).
    """

    LINE0 = "Line0"
    LINE1 = "Line1"
    SOFTWARE = "Software"


class ArrayTriggerSource(enum.StrEnum):
    """Where a native array detector's capture comes from (the registry's ``trigger_source``).

    ``EXTERNAL``: an edge at the scope's trigger input (``TriggerMode``
    ``Normal``, ``TriggerSource`` ``External``), wired to a timing-system
    output gated by the trigger box, as a camera's line is.  ``FREE_RUN``:
    the scope captures on its own clock (``TriggerMode`` ``Free run``),
    answering no edge — admitted in fly runs only (:func:`refuse_free_running`).
    """

    EXTERNAL = "external"
    FREE_RUN = "free_run"


class AsynConnect(StrictEnum):
    """The asyn record's ``CNCT`` field: the driver's connection to the camera."""

    DISCONNECT = "Disconnect"
    CONNECT = "Connect"


class NativeDriverIO(AravisDriverIO):
    """ophyd-async's ADAravis driver, its trigger source typed as the camera's own choices."""

    # A string, not an enum: connect must not demand a line this camera lacks.
    trigger_source: A[SignalRW[str], PvSuffix.rbv("TriggerSource")]  # type: ignore[assignment]
    # Processing the command record fires it (verified on the bench camera).
    trigger_software: A[TriggerableCommand, PvSuffix("TriggerSoftware.PROC")]
    asyn_connect: A[SignalR[AsynConnect], PvSuffix("AsynIO.CNCT")]


class ScopeDriverIO(ADBaseIO):
    """A scope driver behind geecs-epics' scope contract (``SCOPE1:``, ADBase plus its own records).

    ``TriggerMode`` and ``TriggerSource`` are strings, not enums: their
    states are the driver's (the contract names ``Free run`` / ``Auto`` /
    ``Normal`` and the channel letters then ``External``; a 4-channel scope
    has more sources than a 2-channel one), checked against the PV's
    choices at the first prepare.  The capture window
    (``SampleInterval_RBV`` in ns, ``NumSamples_RBV``, ``PreTrigger_RBV`` in
    %) times the stamp; ``NumSamples_RBV`` and ``NumChannels_RBV`` are the
    frame's shape (set before any capture, unlike ``ArraySize*_RBV``);
    ``Connected_RBV`` is the driver's verdict on the USB link as of its last
    SDK call (the PicoScope driver never disconnects its asyn port).
    """

    trigger_mode: A[SignalRW[str], PvSuffix.rbv("TriggerMode")]
    trigger_source: A[SignalRW[str], PvSuffix.rbv("TriggerSource")]
    connected: A[SignalR[str], PvSuffix("Connected_RBV")]
    num_channels: A[SignalR[int], PvSuffix("NumChannels_RBV")]
    sample_interval: A[SignalR[float], PvSuffix("SampleInterval_RBV")]
    num_samples: A[SignalR[int], PvSuffix("NumSamples_RBV")]
    pre_trigger: A[SignalR[float], PvSuffix("PreTrigger_RBV")]


class NativeHdfIO(NDFileHDF5IO):
    """The stock HDF writer plus what GEECS reads off it."""

    write_message: A[SignalR[str], PvSuffix("WriteMessage")]
    epics_ts_sec: A[SignalR[int], PvSuffix("EpicsTSSec_RBV")]
    epics_ts_nsec: A[SignalR[int], PvSuffix("EpicsTSNsec_RBV")]


class RunLockIO(Device):
    """The IOC's run lock: ``RUN:Lock`` and ``RUN:Owner``.

    While ``lock`` is set, the IOC's access security refuses acquisition
    writes from anyone but the scan worker (geecs-epics ``access.acf``).
    """

    def __init__(self, prefix: str, name: str = "") -> None:
        self.lock = epics_signal_rw(bool, prefix + "Lock")
        self.owner = epics_signal_rw(str, prefix + "Owner")
        super().__init__(name=name)


def run_owner() -> str:
    """The lock's owner text, ``host:pid @HH:MM`` — who holds the detector, and since when.

    Within a ``stringout``'s 39 characters whatever the host's name (cut to
    22): the override dialog shows it for a stuck-lock judgement.
    """
    return f"{socket.gethostname()[:22]}:{os.getpid()} @{time.strftime('%H:%M')}"


def camera_liveness_word(value: AsynConnect) -> str:
    """The liveness verdict's words: ``Disconnected`` only when the driver lost the camera."""
    return "Disconnected" if value == AsynConnect.DISCONNECT else "Connected"


def scope_liveness_word(value: str) -> str:
    """A scope's verdict: ``Disconnected`` only when its ``Connected_RBV`` says so."""
    return "Disconnected" if value == "Disconnected" else "Connected"


#: Seconds the run's first prepare waits for the settings that time the stamp.
STAMP_LAG_READ_S = 5.0


@dataclass(frozen=True)
class TriggerSetting:
    """One driver setting the run's first prepare puts and ``unstage`` restores.

    ``label`` is the record's name in refusals; the settings are put in
    their order (a camera's trigger mode first: aravis#1045).
    """

    label: str
    signal: SignalRW[Any]
    value: Any


@dataclass
class _Session:
    """Run state shared by the trigger and acquire logics (reset at ``stage``)."""

    programmed: bool = False
    acquiring: bool = False
    #: ``(acquire, *each TriggerSetting's value)`` before the run.
    restore: tuple[Any, ...] | None = None
    #: This session set the run lock and has not released it.
    locked: bool = False
    #: Serialises the detector's whole ``prepare`` with its whole ``unstage``:
    #: an unstage sent mid-prepare (a sibling's prepare failed fast, a halt's
    #: sweep) waits, so the lock is never released while the detector is
    #: armed or its capture opening. Held by ``NativeAreaDetector`` only (not
    #: reentrant).
    guard: asyncio.Lock = field(default_factory=asyncio.Lock)
    fire_pending: bool = False
    missed: bool = False


#: Words a refusal names a setting by, from the setting and the PV's choices.
ChoiceRefusal = Callable[[TriggerSetting, Sequence[str]], str]


class NativeTriggerLogic(DetectorTriggerLogic):
    """The detector's trigger settings, put once per run: a camera's line or press, a scope's edge.

    ``prepare_edge`` runs before the data logic starts the HDF capture, so
    this is where the detector (free-running, or resting in trigger mode) is
    stopped and its trigger set: no frame of its live view can reach the
    stack.
    """

    def __init__(
        self,
        driver: ADBaseIO,
        settings: Sequence[TriggerSetting],
        session: _Session,
        drain_offset: SignalR[float],
        run_lock: RunLockIO,
        refusal: ChoiceRefusal,
    ) -> None:
        self.driver = driver
        self.settings = tuple(settings)
        self.session = session
        self.drain_offset = drain_offset
        self.run_lock = run_lock
        self.refusal = refusal

    def config_sigs(self) -> set[SignalR]:
        """The drain offset rides in every descriptor, as on a GEECS camera."""
        return {self.drain_offset}

    def get_deadtime(self, config_values: SignalDict) -> float:
        """Edge-to-frame latency, the GEECS calibration's quantity."""
        return float(config_values[self.drain_offset])

    async def prepare_edge(self, num: int, livetime: float) -> None:
        """First prepare of the run: remember the detector's state, stop it, set its trigger."""
        if livetime:
            raise ValueError(
                "a native detector's exposure is a device setting, not a per-scan "
                "TriggerInfo livetime"
            )
        if self.session.programmed:
            return
        d = self.driver
        # The run owns the detector from here until it is restored: the IOC
        # refuses acquisition writes from anyone else (panels, Phoebus) while
        # the lock is set. First, before the snapshot, so nothing can change
        # the state being saved or set below.
        await take_run_lock(self.run_lock, self.session)
        await self._refuse_a_choice_the_device_lacks()
        if self.session.restore is None:
            # Captured once and kept until a restore succeeds: a run in this
            # worker that ended without a completed unstage (a halt, a failed
            # restore) must not make the armed state the "pre-run" one. A
            # killed worker's session is gone; take_run_lock names that case.
            self.session.restore = tuple(
                await asyncio.gather(
                    d.acquire.get_value(),
                    *(s.signal.get_value() for s in self.settings),
                )
            )
            logger.debug(
                "%s: before the run: %s; unstage returns it there",
                d.name,
                ", ".join(
                    f"{s.label}={v}"
                    for s, v in zip(self.settings, self.session.restore[1:])
                ),
            )
        await d.acquire.set(False)
        for setting in self.settings:  # in order, each on its own
            await setting.signal.set(setting.value)
        # A refused write completes the CA put anyway (#868's class): wait for
        # the readbacks, or a detector still free-running would fill the
        # stack with live-view frames and every shot would "succeed".
        refused = await unsettled_readbacks(
            [(s.label, s.signal, s.value) for s in self.settings]
        )
        if refused:
            raise GeecsConfigurationError(
                f"{d.name}: the device refused its trigger setup: {', '.join(refused)}"
            )
        self.session.programmed = True

    async def _refuse_a_choice_the_device_lacks(self) -> None:
        """Refuse, before the detector is touched, a value not among its setting's choices.

        The choices are the PV's (a camera's GenICam enumeration, a scope
        driver's states); a PV that reports none is not judged here — the
        readback wait is the backstop.
        """
        for setting in self.settings:
            sig = setting.signal
            choices = (await sig.describe())[sig.name].get("choices") or []
            if choices and setting.value not in choices:
                raise GeecsConfigurationError(self.refusal(setting, choices))

    async def default_trigger_info(self) -> TriggerInfo:
        """One edge-triggered event: the strict shot."""
        return STRICT_TRIGGER_INFO


async def unsettled_readbacks(wanted: Sequence[tuple[str, SignalR, Any]]) -> list[str]:
    """The readbacks that did not reach the wanted values, as ``name=got (wanted x)``.

    A refused GenICam (or driver) write completes the CA put anyway (#868's
    class), and the ``_RBV`` records update through asyn callbacks that can
    lag the put's completion: waited for, never read once.
    """

    async def settled(name: str, sig: SignalR, want: Any) -> str | None:
        try:
            await wait_for_value(sig, want, timeout=READBACK_TIMEOUT_S)
        except TimeoutError:
            return f"{name}={await sig.get_value()} (wanted {want})"
        return None

    results = await asyncio.gather(*(settled(n, sig, want) for n, sig, want in wanted))
    return [r for r in results if r]


async def take_run_lock(run_lock: RunLockIO, session: _Session) -> None:
    """Set the IOC's run lock and its owner, and wait for the lock's readback.

    Waited for, not trusted: a refused CA put can complete as success
    (#868), and a run must not go on believing the detector is protected.

    A lock already set that this session did not take means a run in
    another process never released the detector (a killed or restarted
    worker). The run takes it over, but says so, naming the previous owner:
    the state saved next is the one that run left, not the operator's.
    (This session's own lock, kept by a failed restore, is not that case:
    ``session.restore`` still holds the true pre-run state.)
    """
    if not session.locked and await run_lock.lock.get_value():
        logger.warning(
            "%s: the run lock was already held (owner %r) — a previous run did "
            "not release the detector; the state it left becomes this run's "
            "pre-run state",
            run_lock.name,
            await run_lock.owner.get_value(),
        )
    await run_lock.owner.set(run_owner())
    await run_lock.lock.set(True)
    session.locked = True
    try:
        await wait_for_value(run_lock.lock, True, timeout=READBACK_TIMEOUT_S)
    except TimeoutError as exc:
        raise GeecsConfigurationError(
            f"{run_lock.name}: the IOC did not take the run lock "
            "(RUN:Lock stayed Free) — is the detector's IOC on the run-lock chain?"
        ) from exc


async def release_run_lock(run_lock: RunLockIO, session: _Session) -> None:
    """Clear the IOC's run lock (only ever after the detector is back)."""
    await run_lock.lock.set(False)
    await run_lock.owner.set("")
    session.locked = False


class NativeAcquireLogic(DetectorAcquireLogic):
    """Acquisition runs for the whole run; a camera's software trigger is pressed per shot."""

    def __init__(
        self,
        driver: ADBaseIO,
        settings: Sequence[TriggerSetting],
        session: _Session,
        run_lock: RunLockIO,
        press: Callable[[], Any] | None = None,
    ) -> None:
        self.driver = driver
        self.settings = tuple(settings)
        self.session = session
        self.run_lock = run_lock
        #: The software trigger's press (a camera's ``TriggerSoftware``), or none.
        self.press = press

    async def ensure_ready(self) -> None:
        """At ``stage``: a fresh run state (a held pre-run state is kept); the detector is not touched."""
        self.session.programmed = False
        self.session.acquiring = False
        self.session.fire_pending = False
        self.session.missed = False

    async def start_acquiring(self) -> None:
        """Start the detector once (its readback, not the put: a Continuous acquire never completes), then fire if asked."""
        if not self.session.acquiring:
            # A Continuous acquire's put never completes: wait on the readback.
            await set_and_wait_for_value(
                self.driver.acquire,
                True,
                timeout=DEFAULT_TIMEOUT,
                wait_for_set_completion=False,
            )
            self.session.acquiring = True
        if self.session.fire_pending:
            self.session.fire_pending = False
            if self.press is not None:
                await self.press()

    async def wait_for_idle(self) -> None:
        """Nothing to wait for: the frame count is the shot, the detector keeps running."""

    async def ensure_stopped(self) -> None:
        """At ``unstage``: the detector back to its pre-run state (live view between scans)."""
        restore = self.session.restore
        self.session.programmed = False
        self.session.acquiring = False
        if restore is None:
            # Nothing to restore: the detector was never touched (a failed
            # snapshot, a refused setting). A lock this session took is
            # released all the same — the detector is as it was.
            if self.session.locked:
                await release_run_lock(self.run_lock, self.session)
            return
        acquire, *values = restore
        d = self.driver
        await d.acquire.set(False)
        for setting, value in zip(self.settings, values):
            await setting.signal.set(value)
        # Checked like the arming: a silently refused restore must keep the
        # saved state and the lock, not hand back a detector still armed.
        refused = await unsettled_readbacks(
            [(s.label, s.signal, v) for s, v in zip(self.settings, values)]
        )
        if refused:
            raise GeecsConfigurationError(
                f"{d.name}: the device refused its restore: {', '.join(refused)} — "
                "the run lock stays set until it is back"
            )
        if acquire:
            await set_and_wait_for_value(
                d.acquire, True, timeout=DEFAULT_TIMEOUT, wait_for_set_completion=False
            )
        self.session.restore = None  # only once the detector is back
        # The run's ownership ends only with the detector back; a failed
        # restore (raised above) leaves the lock set: it is not.
        if self.session.locked:
            await release_run_lock(self.run_lock, self.session)


#: The per-frame attributes NDFileHDF5 writes into every stack whatever the
#: layout lists — the frame's EPICS stamp pair (the join's clock) and its
#: unique id (the counter audit's) — with their dtypes in the written file.
BUILTIN_ATTRIBUTES: tuple[tuple[str, str], ...] = (
    (EPICS_TS_SEC, "<u4"),
    (EPICS_TS_NSEC, "<u4"),
    ("NDArrayUniqueId", "<i4"),
)
#: NDFileHDF5's chunk length for an NDAttribute dataset (the stock logic's).
NDATTRIBUTE_CHUNK = 16384
HDF5_MIMETYPE = "application/x-hdf5"


@dataclass
class NativeHdfDataLogic(ADHDFDataLogic):
    """The stock HDF data logic, keeping the IOC's layout and SWMR off.

    The stock prepare clears ``XMLFileName`` (the IOC's GEECS layout, which
    writes ``/entry`` ``finalized`` on close) and switches SWMR on (a SWMR
    file cannot take that attribute at close, and GEECS never writes SWMR
    across SMB).  Both are put back after it returns — before the first
    frame, because the writer opens the file lazily at the first frame and
    a triggered camera sends none before the first trigger.
    """

    async def prepare_unbounded(self, datakey_name: str) -> StreamableDataProvider:
        """The stock prepare, then the IOC's layout and SWMR off restored.

        The stream also declares the writer's built-in per-frame attributes
        (:data:`BUILTIN_ATTRIBUTES`), under their bare names: the stock logic
        declares only the attributes an inline XML lists, and without the
        EPICS stamp pair a reader of the run in Tiled cannot time the
        camera's frames (the live s-file reads them from the stack itself).
        """
        layout = await self.writer.xml_file_name.get_value()
        provider = await super().prepare_unbounded(datakey_name)
        await asyncio.gather(
            self.writer.xml_file_name.set(layout),
            self.writer.swmr_mode.set(False),
        )
        if not isinstance(provider, StreamResourceDataProvider):
            return provider
        declared = {resource.data_key for resource in provider.resources}
        builtins = [
            StreamResourceInfo(
                data_key=name,
                shape=(),
                chunk_shape=(NDATTRIBUTE_CHUNK,),
                dtype_numpy=dtype,
                parameters={"dataset": f"{ATTRIBUTES_GROUP}/{name}"},
            )
            for name, dtype in BUILTIN_ATTRIBUTES
            if name not in declared
        ]
        return StreamResourceDataProvider(
            uri=provider.uri,
            resources=[*provider.resources, *builtins],
            mimetype=HDF5_MIMETYPE,
            collections_written_signal=provider.collections_written_signal,
            flush_signal=provider.flush_signal,
        )


class _StampProvider(ReadableDataProvider):
    """``<name>-acq_timestamp``: the frame's EPICS timestamp in the LabVIEW epoch."""

    def __init__(self, key: str, hdf: NativeHdfIO, session: _Session) -> None:
        self._key = key
        self._hdf = hdf
        self._session = session

    async def make_datakeys(self) -> dict[str, DataKey]:
        return {
            self._key: DataKey(
                source=self._hdf.epics_ts_sec.source,
                dtype="number",
                shape=[],
                units="s",
            )
        }

    async def make_readings(self) -> dict[str, Reading]:
        if self._session.missed:
            value = math.nan
        else:
            sec, nsec = await asyncio.gather(
                self._hdf.epics_ts_sec.get_value(), self._hdf.epics_ts_nsec.get_value()
            )
            value = float(epics_timestamp_to_unix(sec, nsec)) + LABVIEW_EPOCH_OFFSET
        return {
            self._key: Reading(value=value, timestamp=time.time(), alarm_severity=0)
        }


class _StampDataLogic(DetectorDataLogic):
    def __init__(self, hdf: NativeHdfIO, session: _Session) -> None:
        self._hdf = hdf
        self._session = session

    async def prepare_single(self, datakey_name: str) -> ReadableDataProvider:
        return _StampProvider(
            f"{datakey_name}-{ACQ_TIMESTAMP}", self._hdf, self._session
        )


class NativeAreaDetector(StandardDetector):
    """The base of the native areaDetector kinds: the run lock, the stack, the stamp, the stream.

    A kind gives its driver, its frame's shape records, its trigger settings (:class:`TriggerSetting`,
    put at the run's first prepare and restored at ``unstage``), the record
    its liveness is read from, and the lag from the trigger to the frame's
    EPICS stamp (:meth:`_stamp_lag`).  Everything else — the run lock, the
    HDF writer kept on the IOC's layout, the strict shot as the writer's
    count advancing, the datum-only stream, the refusals — is this class's.

    Parameters
    ----------
    device :
        The device name (the registry key; namespace binding and stack folder).
    prefix :
        The device's PV prefix, ``<experiment>:<device>:`` (geecs-epics
        decision 5); the writer is ``HDF1:`` and the run lock ``RUN:`` under it.
    driver :
        The kind's driver records.
    path_provider :
        Where the writer puts the stack, as the IOC host sees it
        (``hdf_plugin.PluginPathProvider`` with POSIX paths).
    name :
        ophyd-async device name (event keys ``<name>``, ``<name>-acq_timestamp``).
    drain_offset :
        The calibration's edge-to-frame latency, seconds (the stamp lag
        measured each run is added to it).
    """

    #: Strict reads these off every detector (``plans/strict.py``).
    plugin_backed = True
    native_save = False
    #: The stock writer zeroes its count at each capture start: nothing to zero.
    count_zeroed = True
    #: The kind's word in refusals ("camera", "scope").
    noun = "detector"

    def __init__(
        self,
        device: str,
        prefix: str,
        *,
        driver: ADBaseIO,
        settings: Sequence[TriggerSetting],
        liveness: SignalR[Any],
        liveness_rule: Callable[[Any], str],
        frame_shape: Sequence[SignalR[int]],
        path_provider: PathProvider,
        name: str = "",
        drain_offset: float = 0.0,
        press: Callable[[], Any] | None = None,
    ) -> None:
        self._geecs_device_name = device
        self.driver = driver
        self.hdf = NativeHdfIO(prefix + HDF_SUFFIX)
        self.run_lock = RunLockIO(prefix + RUN_LOCK_SUFFIX)
        self.drain_offset = soft_signal_rw(float, float(drain_offset), units="s")
        #: The stored offset; each run's lag is added to this, never to the last run's.
        self._stored_offset = float(drain_offset)
        #: The liveness record (a driver child, held here in a tuple so the
        #: detector does not adopt it) and the rule that words its value.
        self._liveness = (liveness, liveness_rule)
        self.connected_status = derived_signal_r(liveness_rule, value=liveness)
        self._session = _Session()
        self._native_acquire = NativeAcquireLogic(
            driver, settings, self._session, self.run_lock, press=press
        )
        self.add_detector_logics(
            NativeTriggerLogic(
                driver,
                settings,
                self._session,
                self.drain_offset,
                self.run_lock,
                self._choice_refusal,
            ),
            self._native_acquire,
            NativeHdfDataLogic(
                array_description=NDArrayDescription(
                    shape_signals=list(frame_shape),
                    data_type_signal=driver.data_type,
                    color_mode_signal=driver.color_mode,
                ),
                path_provider=path_provider,
                driver=driver,
                writer=self.hdf,
            ),
            _StampDataLogic(self.hdf, self._session),
        )
        super().__init__(name=name)
        self._column_headers = {
            f"{self.name}-{ACQ_TIMESTAMP}": f"{device} {ACQ_TIMESTAMP}"
        }

    def _choice_refusal(self, setting: TriggerSetting, choices: Sequence[str]) -> str:
        """The refusal of a setting value the device does not offer."""
        return (
            f"{self.driver.name}: {setting.label} {setting.value!r} is not one of "
            f"this {self.noun}'s {setting.label} choices ({', '.join(choices)})"
        )

    @AsyncStatus.wrap
    async def unstage(self) -> None:
        """Stop the detector, then close the stack, then restore the detector — in that order.

        The stock ``unstage`` gathers the writer's stop and the acquire
        logic's restore concurrently: a slow writer stop would let the
        restored live view append frames after the last shot (GPT review on
        #1117).  If the writer's stop fails the restore is skipped (the
        detector stays stopped, its pre-run state kept for the next run) and
        the error raised.
        """
        async with self._session.guard:  # after any prepare still in flight
            if self._session.restore is not None:
                await self.driver.acquire.set(False)  # no frame reaches the writer now
            await asyncio.gather(*(logic.stop() for logic in self._data_logics))
            await self._native_acquire.ensure_stopped()

    @property
    def missed_shot(self) -> bool:
        """Whether the last awaited shot's frame never arrived."""
        return self._session.missed

    async def plugin_reasons(self) -> list[str]:
        """The writer's non-empty ``WriteMessage`` (``detector.plugin_reason``, bounded)."""
        reason = await plugin_reason(self.hdf)
        return [reason] if reason else []

    async def liveness_word(self) -> str:
        """The detector's liveness word from its IOC: connect if needed, read, bounded."""
        source, rule = self._liveness
        if not is_connected(source):
            await source.connect(timeout=LIVENESS_CONNECT_TIMEOUT_S)
        value = await asyncio.wait_for(source.get_value(), LIVENESS_CONNECT_TIMEOUT_S)
        return rule(value)

    @AsyncStatus.wrap
    async def prepare(self, value: TriggerInfo) -> None:
        """The stock prepare: a strict shot or an unbounded stream; a failure carries the writer's reason.

        A bounded fly prepare (a counted batch) is refused before the
        detector is touched: its quota would need a rewind the writer lacks.
        """
        if isinstance(value, FlyTriggerInfo) and value.number_of_events != 0:
            raise GeecsConfigurationError(
                f"{self._geecs_device_name} is a native EPICS {self.noun}: strict "
                "scans or an unbounded stream only for now (no counted batch)"
            )
        try:
            async with self._session.guard:  # whole, so an unstage waits for it
                first = not self._session.programmed
                await super().prepare(value)
                if first:
                    # After the stock prepare: the run lock is held (the
                    # trigger logic takes it first), so no other client can
                    # change the settings between this read and the run's
                    # end; the stream's descriptor is declared later, at the
                    # first collect that finds a frame.
                    await self._set_stamp_lag()
        except Exception as exc:
            for reason in await self.plugin_reasons():
                exc.add_note(reason)
            raise

    async def _set_stamp_lag(self) -> None:
        """Put the kind's trigger-to-stamp lag (:meth:`_stamp_lag`) into ``drain_offset``.

        Called under the run lock (after the run's first stock prepare), so
        the settings read are the run's, and added to the stored offset, so
        every reader of the run, which subtracts ``drain_offset``, times the
        frame from its trigger.  An unreadable or unusable lag adds nothing,
        with a WARNING.
        """
        (result,) = await asyncio.gather(self._stamp_lag(), return_exceptions=True)
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, BaseException):  # any unreadable setting: no correction
            await self._no_stamp_lag(f"{type(result).__name__}: {result}")
            return
        lag, how = result
        if not (math.isfinite(lag) and lag >= 0):
            await self._no_stamp_lag(f"{how} gives {lag!r} s")
            return
        await self.drain_offset.set(self._stored_offset + lag)
        logger.info(
            "%s: stamps timed from the trigger: %s subtracted",
            self._geecs_device_name,
            how,
        )

    async def _stamp_lag(self) -> tuple[float, str]:
        """The lag from the trigger to the frame's EPICS stamp, seconds, and how it is made up."""
        raise NotImplementedError

    async def _no_stamp_lag(self, why: str) -> None:
        """The stored offset alone, with the WARNING that the stamps are not corrected."""
        logger.warning(
            "%s: the trigger-to-stamp lag is unusable (%s) — its stamps are not "
            "corrected this run",
            self._geecs_device_name,
            why,
        )
        await self.drain_offset.set(self._stored_offset)

    def _frame_timeout(self) -> float:
        """The frame wait's budget: the prepared ``TriggerInfo.exposure_timeout``."""
        ctx = self._prepare_ctx
        return (ctx.trigger_info if ctx else STRICT_TRIGGER_INFO).exposure_timeout

    def _streams(self) -> bool:
        """Whether the detector is prepared as a stream (unbounded) rather than for strict shots."""
        ctx = self._prepare_ctx
        return ctx is not None and ctx.trigger_info.number_of_events == 0

    def _presses_per_shot(self) -> bool:
        """Whether ``trigger()`` presses a software trigger (a kind with one says so)."""
        return False

    def trigger(self) -> AsyncStatus:
        """Wait for one more frame in the stack (pressing the software trigger if that is the source)."""
        if self._streams():
            return AsyncStatus(self._refuse_trigger_on_a_stream())
        self._session.missed = False
        self._session.fire_pending = self._presses_per_shot()
        return AsyncStatus(self._translate_count_timeout(super().trigger()))

    async def _translate_count_timeout(self, status: AsyncStatus) -> None:
        try:
            await status
        except TimeoutError as exc:
            self._session.missed = True
            reasons = await self.plugin_reasons()
            timeout = self._frame_timeout()
            raise GeecsTriggerTimeoutError(
                self._geecs_device_name,
                timeout,
                f"{self._geecs_device_name}: no frame written within "
                f"{timeout:.1f}s" + "".join(f"; {r}" for r in reasons),
            ) from exc

    async def _refuse_trigger_on_a_stream(self) -> None:
        raise GeecsConfigurationError(
            f"{self._geecs_device_name}: prepared as a stream (unbounded) — its "
            "shots are collected, never triggered"
        )

    @AsyncStatus.wrap
    async def kickoff(self) -> None:
        """Start the stream; only after an unbounded prepare.

        A frame landing after the prepare (which starts the detector) — an
        edge while the box idles, before or during the kickoff — would make
        the stock kickoff raise ("only prepared up to …"); the stream's
        datums cover it anyway (from frame 0).  So the prepare context's
        baseline is set past any count the stock check can read: no second
        read has to agree with a first.  Nothing else reads that baseline
        on a stream (``trigger()`` is refused; the next prepare rebuilds it).
        """
        ctx = self._prepare_ctx
        if ctx is None or not self._streams():
            raise GeecsConfigurationError(
                f"{self._geecs_device_name} is a native EPICS {self.noun}: kickoff "
                "needs an unbounded prepare (the stream path)"
            )
        ctx.collections_written = sys.maxsize
        await super().kickoff()


class NativeCamera(NativeAreaDetector):
    """A native EPICS camera as a GEECS strict detector (module docstring).

    Parameters
    ----------
    device, prefix, path_provider, name, drain_offset :
        As :class:`NativeAreaDetector`; the driver is ``cam1:`` under the prefix.
    trigger_source :
        ``Line0`` / ``Line1`` (the timing system's edge on that input) or
        ``Software`` (pressed per shot).
    """

    noun = "camera"

    def __init__(
        self,
        device: str,
        prefix: str,
        *,
        trigger_source: NativeTriggerSource,
        path_provider: PathProvider,
        name: str = "",
        drain_offset: float = 0.0,
    ) -> None:
        self._source = NativeTriggerSource(trigger_source)
        driver = NativeDriverIO(prefix + DRIVER_SUFFIX)
        # GenICam's TriggerDelay (µs) from geecs-epics' trigger_delay.db, not
        # a stock record: private, so connecting the camera never needs it.
        self._trigger_delay = epics_signal_r(
            float, prefix + DRIVER_SUFFIX + "TriggerDelay_RBV"
        )
        self._delay_connected = False
        super().__init__(
            device,
            prefix,
            driver=driver,
            settings=[
                # Trigger mode first and on its own: the Aravis firmware race
                # ophyd-async's AravisTriggerLogic documents (aravis#1045).
                TriggerSetting("TriggerMode", driver.trigger_mode, OnOff.ON),
                TriggerSetting("TriggerSource", driver.trigger_source, self._source),
                TriggerSetting("ImageMode", driver.image_mode, ADImageMode.CONTINUOUS),
            ],
            liveness=driver.asyn_connect,
            liveness_rule=camera_liveness_word,
            # The camera's geometry, set by ADAravis from the camera itself.
            frame_shape=[driver.array_size_z, driver.array_size_y, driver.array_size_x],
            path_provider=path_provider,
            name=name,
            drain_offset=drain_offset,
            press=driver.trigger_software.trigger,
        )

    def _choice_refusal(self, setting: TriggerSetting, choices: Sequence[str]) -> str:
        if setting.label != "TriggerSource":
            return super()._choice_refusal(setting, choices)
        return (
            f"{self.driver.name}: trigger_source {self._source.name.lower()} "
            f"({self._source.value!r}) is not one of this camera's TriggerSource "
            f"choices ({', '.join(choices)}) — set its native_devices.yaml "
            "entry to the line it is wired on"
        )

    async def connect(
        self,
        mock: bool | Any = False,
        timeout: float = DEFAULT_TIMEOUT,
        force_reconnect: bool = False,
    ) -> None:
        """The stock connect; in mock mode the private trigger-delay record too.

        A real connect never needs that record (a camera without geecs-epics'
        ``trigger_delay.db`` must still run): the run's first prepare connects
        it, bounded.  A mock connect has no such camera, so it joins here.
        """
        await super().connect(
            mock=mock, timeout=timeout, force_reconnect=force_reconnect
        )
        if mock:
            await self._trigger_delay.connect(mock=True)
            self._delay_connected = True

    @property
    def trigger_source(self) -> NativeTriggerSource:
        """``Line0``, ``Line1`` or ``Software`` (the registry's choice)."""
        return self._source

    def _presses_per_shot(self) -> bool:
        return self._source == NativeTriggerSource.SOFTWARE

    async def _stamp_lag(self) -> tuple[float, str]:
        """The camera's exposure plus its trigger delay.

        The frame's EPICS timestamp is taken when the driver receives the
        finished frame (ADAravis ``updateTimeStamp``): after the trigger
        delay and the exposure, as a LabVIEW camera's driver already
        corrects.  A camera without the delay record takes none.
        """
        exposure = float(
            await asyncio.wait_for(
                self.driver.acquire_time.get_value(), STAMP_LAG_READ_S
            )
        )
        delay_us = await self._read_trigger_delay()
        return (
            exposure + delay_us * 1e-6,
            f"exposure {exposure:.6g} s + trigger delay {delay_us:.6g} us",
        )

    async def _read_trigger_delay(self) -> float:
        """The trigger delay, µs; ``0.0`` with a WARNING on a camera without the record."""

        async def read() -> float:
            if not self._delay_connected:
                await self._trigger_delay.connect(timeout=STAMP_LAG_READ_S)
                self._delay_connected = True
            return float(
                await asyncio.wait_for(
                    self._trigger_delay.get_value(), STAMP_LAG_READ_S
                )
            )

        (delay,) = await asyncio.gather(read(), return_exceptions=True)
        if isinstance(delay, asyncio.CancelledError):
            raise delay
        if isinstance(delay, BaseException):
            logger.warning(
                "%s: no trigger delay readable (%s: %s) — taken as 0 this run",
                self._geecs_device_name,
                type(delay).__name__,
                delay,
            )
            return 0.0
        return delay

    async def press(self) -> None:
        """Press ``TriggerSoftware`` once, outside ``trigger()``: the fire of a stream run.

        Refused on a hardware-source camera (its shot is the timing system's
        edge; a press would be a stray frame) and unless the camera is
        prepared as a stream and acquiring: before the Acquire readback (mid
        prepare, a failed prepare, after unstage) the press is lost or lands
        on the live view, and on a strict camera it writes a frame outside any
        row and shifts every later one.
        """
        if self._source != NativeTriggerSource.SOFTWARE:
            raise GeecsConfigurationError(
                f"{self._geecs_device_name}: trigger_source is "
                f"{self._source.name.lower()} ({self._source.value!r}) — only a "
                "Software-source native camera is pressed"
            )
        if not self._streams():
            raise GeecsConfigurationError(
                f"{self._geecs_device_name}: press() needs an unbounded prepare "
                "(the stream path); a strict shot presses inside trigger()"
            )
        if not self._session.acquiring:
            raise GeecsConfigurationError(
                f"{self._geecs_device_name}: press() before the camera is "
                "acquiring would be lost"
            )
        await self.driver.trigger_software.trigger()


class NativeArrayDetector(NativeAreaDetector):
    """A native EPICS scope as a GEECS strict or fly detector (``NATIVE_DEVICES.md`` §9).

    The camera's path over the scope driver's records (``SCOPE1:``, geecs-epics'
    scope contract): one capture of every channel per frame, written by the
    IOC's own ``HDF1`` to the run's stack, a shot the writer's count
    advancing.  No software trigger exists: ``external`` waits for the edge
    at the scope's trigger input (``TriggerMode`` ``Normal``,
    ``TriggerSource`` ``External``), ``free_run`` captures on the scope's own
    clock (``TriggerMode`` ``Free run``, the source left alone) and is
    admitted in fly runs only (:func:`refuse_free_running`).  The run's first
    prepare puts the mode and source and ``unstage`` restores them; the
    operator's resting state is not pinned by the IOC.

    Parameters
    ----------
    device, prefix, path_provider, name, drain_offset :
        As :class:`NativeAreaDetector`; the driver is ``SCOPE1:`` under the prefix.
    trigger_source :
        ``external`` or ``free_run`` (the registry's choice).
    """

    noun = "scope"

    def __init__(
        self,
        device: str,
        prefix: str,
        *,
        trigger_source: ArrayTriggerSource,
        path_provider: PathProvider,
        name: str = "",
        drain_offset: float = 0.0,
    ) -> None:
        self._source = ArrayTriggerSource(trigger_source)
        driver = ScopeDriverIO(prefix + SCOPE_DRIVER_SUFFIX)
        if self._source == ArrayTriggerSource.EXTERNAL:
            trigger = [
                TriggerSetting("TriggerMode", driver.trigger_mode, "Normal"),
                TriggerSetting("TriggerSource", driver.trigger_source, "External"),
            ]
        else:
            trigger = [TriggerSetting("TriggerMode", driver.trigger_mode, "Free run")]
        super().__init__(
            device,
            prefix,
            driver=driver,
            settings=[
                *trigger,
                TriggerSetting("ImageMode", driver.image_mode, ADImageMode.CONTINUOUS),
            ],
            liveness=driver.connected,
            liveness_rule=scope_liveness_word,
            # (samples, channels): the driver's [channels, samples], slowest first.
            # Not ArraySize*_RBV: the PicoScope driver sets those only when it
            # publishes a capture, so a scope stopped since its IOC started, or
            # resized while stopped, would declare a stale or empty shape;
            # these two are set before any capture and locked for the run.
            frame_shape=[driver.num_samples, driver.num_channels],
            path_provider=path_provider,
            name=name,
            drain_offset=drain_offset,
        )

    @property
    def trigger_source(self) -> ArrayTriggerSource:
        """``external`` or ``free_run`` (the registry's choice)."""
        return self._source

    def _choice_refusal(self, setting: TriggerSetting, choices: Sequence[str]) -> str:
        return (
            super()._choice_refusal(setting, choices)
            + f" — trigger_source {self._source.value} needs {setting.label} "
            f"{setting.value!r}, as geecs-epics' scope contract names it"
        )

    async def _stamp_lag(self) -> tuple[float, str]:
        """The capture's post-trigger window plus the driver's ready poll.

        The scope driver stamps the capture when the scope reports it ready
        (ioc-picoscope ``captureOnce``), after the post-trigger samples are
        taken: ``(NumSamples - floor(NumSamples × PreTrigger / 100)) ×
        SampleInterval``, then up to one :data:`SCOPE_POLL_S` poll (half of
        it on average, the value added).
        """
        d = self.driver
        interval_ns, samples, pre_pct = await asyncio.wait_for(
            asyncio.gather(
                d.sample_interval.get_value(),
                d.num_samples.get_value(),
                d.pre_trigger.get_value(),
            ),
            STAMP_LAG_READ_S,
        )
        post = int(samples) - int(int(samples) * float(pre_pct) / 100.0)
        window = post * float(interval_ns) * 1e-9
        return (
            window + SCOPE_POLL_S / 2,
            f"post-trigger window {post} x {float(interval_ns):.6g} ns + "
            f"half the {SCOPE_POLL_S * 1e3:g} ms ready poll",
        )


def native_detectors(devices: Iterable[Any]) -> list[NativeAreaDetector]:
    """The native detectors (cameras, scopes) among *devices* (a ``.scalars`` view counts as its owner)."""
    return [d for d in map(owner_of, devices) if isinstance(d, NativeAreaDetector)]


async def _detector_down(det: NativeAreaDetector) -> bool:
    return await det.liveness_word() == "Disconnected"


def down_native_detectors(devices: Iterable[Any]):
    """Plan: the native detectors among *devices* whose IOC reports or is down.

    Judged here, not by the gateway's fail-open rule: the word comes from the
    IOC's own record (a camera's ``AsynIO.CNCT``, a scope's
    ``Connected_RBV``), so a read that fails (an IOC that never answered, or
    died after an earlier run's connect — the channel stays cached in a
    long-lived worker) means the IOC is down
    (:func:`~geecs_bluesky.devices.ca.liveness.down_natives`).  Bounded by
    ``LIVENESS_CONNECT_TIMEOUT_S`` for the connect, then the read;
    ``connect_on_demand`` would connect only the derived
    ``connected_status``, never this source.

    Returns
    -------
    list of str
        The GEECS names of the detectors reported ``Disconnected`` or unreachable.
    """
    return (yield from down_natives(native_detectors(devices), _detector_down))


def refuse_native_detectors(devices: Iterable[Any], why: str) -> None:
    """Refuse a run shape a native detector cannot take part in yet, before anything moves.

    Raises
    ------
    GeecsConfigurationError
        Naming every native detector among *devices* and *why*.
    """
    if found := native_detectors(devices):
        raise GeecsConfigurationError(
            native_refusal((c._geecs_device_name for c in found), why)
        )


def refuse_free_running(devices: Iterable[Any]) -> None:
    """Refuse a strict run any free-running array detector, before anything moves.

    Strict runs are trigger-gated only: a row is a fire of the trigger box,
    and a capture on the scope's own clock answers no fire.  Fly runs admit
    it (each capture joined by its stamp).

    Raises
    ------
    GeecsConfigurationError
        Naming every ``free_run`` array detector among *devices*.
    """
    found = [
        d
        for d in native_detectors(devices)
        if isinstance(d, NativeArrayDetector)
        and d.trigger_source == ArrayTriggerSource.FREE_RUN
    ]
    if found:
        raise GeecsConfigurationError(
            free_run_refusal(d._geecs_device_name for d in found)
        )
