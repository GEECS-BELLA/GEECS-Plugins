"""The on-demand (strict) policy over the shot-table layout: one slot per fire.

A strict ``count`` / ``sweep`` writes ``primary`` as the **shot table** —
one event per fire, refires included, carrying the shot's facts and no
device data — and every per-shot device in its own ``<device>_stream``
(:class:`~geecs_bluesky.plans.streams.DeviceStreams`).  The start document
says so (``layout: "shot-table/1"``, :func:`start_keys`).  The slot's
steps are :class:`OnDemand`'s.

``complete`` is the plan's decision to stop refiring; which record is
which shot's is the join's (``geecs_data_utils.shot_table``); for a
required stamped device the row names the record that answered its fire
(``<device>-answered``), which the join takes on a row no witness times.
The slot is
not rewindable: a resume replays nothing.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Sequence
from typing import Any, Callable

import bluesky.plan_stubs as bps
from bluesky.preprocessors import rewindable_wrapper
from bluesky.utils import FailedStatus, separate_devices
from geecs_data_utils.shot_table import (
    ANSWERED_SUFFIX,
    LAYOUT_KEY,
    SHOT_TABLE_LAYOUT,
    STREAM_META_KEY,
    SYNCHRONOUS,
)

from geecs_bluesky.devices.ca._view import ScalarsView, owner_of
from geecs_bluesky.devices.detector import DEFAULT_SHOT_TIMEOUT
from geecs_bluesky.devices.native import (
    NativeAreaDetector,
    NativeCamera,
    NativeTriggerSource,
    down_native_detectors,
)
from geecs_bluesky.devices.scan_mode import ANNOUNCE
from geecs_bluesky.log_markers import AUTO_PAUSE_LOG_PREFIX
from geecs_bluesky.shot_gate import ShotGate
from geecs_bluesky.plans.shot_gate import (
    LapseClock,
    fire_gated,
    hold_for_permission,
    pause_on_lapses,
)
from geecs_bluesky.plans.streams import DeviceStreams
from geecs_bluesky.plans.strict import (
    BinCounter,
    _confirmed_down,
    _log_non_frame_failure,
    geecs_name,
    name_failed_status,
    plugin_reasons,
)

logger = logging.getLogger(__name__)

#: Seconds between progress reads while a slot waits.
POLL_S = 0.02
#: How long the witness may trail the devices that already reported, seconds
#: (its IOC polls the counter; ~25 ms measured).
WITNESS_GRACE_S = 0.25
#: Exhausted slots in a row that pause the run.
EXHAUSTED_PAUSE = 2
#: What an incomplete row leads to (:meth:`OnDemand._missed`).
_REFIRE, _PAUSED, _EXHAUSTED = "refire", "paused", "exhausted"
#: Seconds one counter read may take; a read that fails or outlasts it is
#: no reading (the device did not report), never a failed run.
READ_TIMEOUT_S = 1.0
#: Fires in a row on which a gateway plugin camera counted more than one
#: frame that pause the run (:meth:`OnDemand._free_running`).
FREE_RUNNING_PAUSE = 2


async def _bounded(read: Any, failed: Any) -> Any:
    """``await read()`` within :data:`READ_TIMEOUT_S`; *failed* when it raises or outlasts it."""
    (result,) = await asyncio.gather(
        asyncio.wait_for(read(), READ_TIMEOUT_S), return_exceptions=True
    )
    if isinstance(result, asyncio.CancelledError):
        raise result
    if isinstance(result, BaseException):
        logger.debug("counter read failed: %r", result)
        return failed
    return result


class _Progress:
    """One per-shot device's progress counter: its frame counts, or its stamp."""

    def __init__(self, obj: Any, framed: bool) -> None:
        self.owner = owner_of(obj)
        self.name = self.owner.name
        self.framed = framed
        acquire = getattr(self.owner, "_acquire", None)
        self.timeout = float(getattr(acquire, "shot_timeout", DEFAULT_SHOT_TIMEOUT))

    async def read(self) -> tuple[float, ...]:
        if self.framed:
            ctx = self.owner._prepare_ctx
            providers = ctx.streamable_data_providers if ctx else ()
            return tuple(
                [
                    float(await p.collections_written_signal.get_value())
                    for p in providers
                ]
            )
        last = self.owner.last_acq_timestamp
        return (math.nan if last is None else float(last),)

    async def read_safe(self) -> tuple[float, ...]:
        """:meth:`read`, bounded; ``()`` when it fails."""
        return await _bounded(self.read, ())

    def moved(self, base: tuple[float, ...], now: tuple[float, ...]) -> bool:
        if not base or len(now) != len(base):
            return False  # an unreadable counter, either side: no evidence
        if self.framed:
            return all(n > b for n, b in zip(now, base, strict=True))
        return not math.isnan(now[0]) and now[0] != base[0]

    @staticmethod
    def recorded(base: tuple[float, ...]) -> float:
        return min(base) if base else math.nan

    def answered(self, base: tuple[float, ...], now: tuple[float, ...]) -> float:
        """The stamp a stamped device answered the fire with; ``NaN`` when it did not."""
        return now[0] if not self.framed and self.moved(base, now) else math.nan


# The waits poll to a deadline and are never cancelled from outside: an
# outer ``asyncio.wait_for`` cancelling an inner one can lose the
# cancellation on Python 3.11 (the inner read finishing at that instant),
# and the poller would then run forever.


async def _until_moved(p: _Progress, base: tuple[float, ...], deadline: float) -> None:
    loop = asyncio.get_running_loop()
    while loop.time() < deadline:
        if p.moved(base, await p.read_safe()):
            return
        await asyncio.sleep(POLL_S)


async def _until_counted(witness: Any, base: Any, deadline: float) -> None:
    loop = asyncio.get_running_loop()
    while loop.time() < deadline:
        if await _bounded(witness.counts.get_value, None) not in (None, base):
            return
        await asyncio.sleep(POLL_S)


class SlotColumns:
    """The shot table's own columns of one row (a plain Readable, like ``bin_number``)."""

    name = "shot"
    parent = None

    def __init__(
        self,
        required: Sequence[str],
        *,
        scan_mode: bool,
        fly: bool = False,
        gated: bool = False,
        answered: Sequence[str] = (),
    ) -> None:
        self._required = list(required)
        self._answered = list(answered)
        self._scan_mode = scan_mode
        self._fly = fly
        self._gated = gated
        self.shot_index = 0
        self.values: dict[str, Any] = {}
        self.reset(1, {})

    def reset(self, attempt: int, baselines: dict[str, float]) -> None:
        """A new row: its attempt, its baselines, every flag and answer cleared.

        *answered* names the required stamped devices of a strict run: each
        gets a ``<device>-answered`` column, ``NaN`` until the slot's
        verdict writes the stamp the device answered the fire with.

        A fly row has no fire and no hardware witness: no ``fire_stamp``,
        ``unwitnessed`` or ``witness_late`` (an ``unwitnessed`` column would
        make the reader time the row by a fire it does not have), and no
        ``extra_frames`` (free-running is legitimate there).
        """
        fired = (
            {}
            if self._fly
            else {
                "fire_stamp": math.nan,
                "slowest_device": "",
                "slowest_s": math.nan,
                "after_pause": False,
            }
        )
        witness = {} if self._fly else {"unwitnessed": False, "witness_late": False}
        extra = {} if self._fly else {"extra_frames": ""}
        self.values = {
            "attempt": attempt,
            **fired,
            "complete": False,
            "missing": "",
            **extra,
            **witness,
            "interrupted": False,
            **{f"{n}-baseline": baselines.get(n, math.nan) for n in self._required},
            **{f"{n}{ANSWERED_SUFFIX}": math.nan for n in self._answered},
        }
        if self._scan_mode:
            self.values["announce_stamp"] = math.nan
        if self._gated:
            self.values["gate_hold_s"] = math.nan

    def read(self) -> dict[str, Any]:
        """The row's columns as Bluesky readings."""
        now = time.time()
        data = {"shot_index": self.shot_index, **self.values}
        return {k: {"value": v, "timestamp": now} for k, v in data.items()}

    def describe(self) -> dict[str, Any]:
        """The data keys, fixed for the run."""
        dtypes = {bool: "boolean", int: "integer", float: "number", str: "string"}
        data = {"shot_index": 0, **self.values}
        return {
            k: {"source": f"plan:{k}", "dtype": dtypes[type(v)], "shape": []}
            for k, v in data.items()
        }


def start_keys(streams: DeviceStreams, required: Sequence[Any], witnessed: bool):
    """The shot-table start-document keys of a strict run."""
    return {
        LAYOUT_KEY: SHOT_TABLE_LAYOUT,
        "per_shot_streams": streams.names,
        "required": [owner_of(d).name for d in required],
        "shot_clock_column": "witness_stamp" if witnessed else "fire_stamp",
        STREAM_META_KEY: {
            name: {"sync_class": SYNCHRONOUS, "stale_after": None}
            for name in streams.names
        },
    }


class OnDemand:
    """The slot of one strict run; one instance per run.

    One slot (:meth:`take_reading`):

    1. throttle to ``shot_period``; under a shot gate, hold for its
       permission — one fresh ``safe`` per fire, a long hold pauses the run
       (``gate_hold_s``; :mod:`geecs_bluesky.plans.shot_gate`); read
       ``ShotControl.pause_count``;
    2. read every per-shot device's progress counter (a framed stream's frame
       count, a stamped device's ``acq_timestamp`` monitor) and the witness
       count — before the fire, in ARMED, so no edge is in flight; the
       required devices' reads are recorded in the row (``<device>-baseline``);
    3. fire: the announce under scan mode (``announce_stamp``), the
       SINGLESHOT put (``fire_stamp``; at the announce under a box-less
       profile), then a press of every Software-source native camera;
    4. wait, bounded by the devices' shot timeout, for every required counter
       to advance (with no required device, for the witness count);
    5. re-read every counter: the wait's return is never the verdict, so a
       pause or suspension that cut into the slot (``pause_count`` moved;
       ``interrupted``) costs nothing — a counter that advanced counts; a
       required stamped device's re-read stamp, when it moved from the
       baseline, is recorded in the row (``<device>-answered``, else
       ``NaN``): the record that answered this fire, which the join takes
       by that stamp on a row no witness times.  It is the latest stamp at the re-read, so of two
       records landing within one wait the row names the later, and a
       record landing after the shot timeout answers the refire's row;
    6. the witness: only when neither the witness nor any per-shot device
       advanced is the fire reported as not fired — the row is kept and the
       run pauses with the reason; a witness that stayed put while devices
       advanced is ``witness_late``; a gateway plugin camera that counted
       more than one frame since the previous fire is in ``extra_frames``
       (:meth:`_free_running`);
    7. the row: ``create``, read, and before ``save`` compare
       ``pause_count`` once more — a pause inside the bundle means ``drop``
       and read again, never a saved short row;
    8. collect every stream, each a contingency;
    9. a required device that did not report: refire (a new row, ``attempt``
       + 1) up to ``max_refires``; exhausted, the row is flagged
       (``complete`` false) and the scan continues — two exhausted slots in
       a row pause the run.  A required device whose liveness reads down
       pauses the run with the reason.  Non-required devices are never waited
       on and never refire anything.

    Parameters
    ----------
    shot_control :
        The trigger box (``ShotControl``).
    streams :
        The run's per-shot devices and their streams.
    required :
        The listed per-shot devices whose acquisition makes a shot complete.
    witness :
        The run's witness when it is read, else ``None`` (rows ``unwitnessed``).
    max_refires, shot_period, scan_mode :
        Extra shots after an incomplete one; the rep-rate throttle,
        seconds; the run's ``ScanModeControl`` under a scan-mode profile.
    gate :
        The worker's :class:`~geecs_bluesky.shot_gate.ShotGate`, or
        ``None``.  Ignored under a box-less profile: the gate governs the
        SINGLESHOT put, and such a run issues none.
    """

    #: How an incomplete row's log line ends, and what a pause for exhausted
    #: rows adds to its reason (:meth:`_missed`).
    AGAIN = "taking another shot"
    EXHAUSTED_HINT = ""
    #: Whether a gateway plugin camera's frames per fire are checked.
    FRAME_CHECK = True

    def __init__(
        self,
        shot_control: Any,
        streams: DeviceStreams,
        required: Sequence[Any],
        *,
        witness: Any | None = None,
        max_refires: int = 2,
        shot_period: float | None = None,
        scan_mode: Any | None = None,
        gate: ShotGate | None = None,
    ) -> None:
        if shot_period is not None and shot_period <= 0:
            raise ValueError(f"shot_period must be positive seconds, got {shot_period}")
        self.sc = shot_control
        self.streams = streams
        framed = {id(d) for d in streams.framed}
        self.progress = {id(d): _Progress(d, id(d) in framed) for d in streams.devices}
        self.required = [self.progress[id(d)] for d in required]
        self.witness = witness
        self.attempts = max_refires + 1
        self.shot_period = shot_period
        self.scan_mode = scan_mode
        self.boxless = bool(getattr(shot_control, "boxless", False))
        self.gate = None if self.boxless else gate
        self.presses = [
            d
            for d in streams.natives
            if isinstance(d, NativeCamera)
            and d.trigger_source == NativeTriggerSource.SOFTWARE
        ]
        self.columns = SlotColumns(
            [p.name for p in self.required],
            scan_mode=scan_mode is not None,
            gated=self.gate is not None,
            answered=[p.name for p in self.required if not p.framed],
        )
        self._last_fire: float | None = None
        #: ``ShotControl.pause_count`` at the last fire (``after_pause``).
        self._fired_pauses: int | None = None
        self._exhausted = 0
        self._reported_down: set[str] = set()
        self._refused_press: set[str] = set()
        #: The gateway plugin cameras the free-running check reads (a
        #: native detector arms its own trigger mode); none in a fly run.
        self.checked = (
            [self.progress[id(d)] for d in streams.plugin] if self.FRAME_CHECK else []
        )
        self._frames_at: dict[str, tuple[float, ...]] = {}
        self._excess_streak: dict[str, int] = {}
        self._unreadable: set[str] = set()
        self._free_runners: set[str] = set()

    # ------------------------------------------------------------------ plans
    def _counters(self):
        """Plan: every per-shot counter, and the witness count (``None`` without one).

        A snapshot is used only whole: an immediate pause that cuts the read
        resumes this (non-rewindable) plan past it with some counters
        unread, so the snapshot is taken again, every counter in one pass.
        The reads run together, so a device that stopped answering costs one
        :data:`READ_TIMEOUT_S` per snapshot, not one each; a non-required
        device already logged down is not read again (``()``: no reading).
        """
        keys = [p.name for p in self.progress.values()]
        if self.witness is not None:
            keys.append("")
        while True:
            out: dict[str, Any] = {}

            async def read(out: dict[str, Any] = out) -> None:
                live = [
                    p
                    for p in self.progress.values()
                    if p.name not in self._reported_down
                ]
                counts = await asyncio.gather(*(p.read_safe() for p in live))
                out.update({p.name: () for p in self.progress.values()})
                out.update({p.name: c for p, c in zip(live, counts, strict=True)})
                if self.witness is not None:
                    out[""] = await _bounded(self.witness.counts.get_value, None)

            yield from bps.wait_for([read])
            if all(k in out for k in keys):
                return out
            logger.info("a pause cut the counter snapshot: taking it again")

    def _wait(self, base: dict[str, Any]):
        """Plan: until every required counter advanced (or the witness, with none required).

        Records the row's ``slowest_device`` — the required device the
        worker saw deliver last (or never: it waited its whole timeout) —
        and ``slowest_s``, seconds from the fire until the worker saw that
        record (its counter read included, so a slow read counts): what
        held the wait.  The rest of the row's cycle (the reads, the row,
        the collects) is the worker's own.
        """
        required, witness = self.required, self.witness
        arrivals: dict[str, float] = {}

        async def arrive(p: _Progress, deadline: float) -> None:
            await _until_moved(p, base[p.name], deadline)
            arrivals[p.name] = time.time()

        async def wait() -> None:
            loop = asyncio.get_running_loop()
            if required:
                deadline = loop.time() + max(p.timeout for p in required)
                await asyncio.gather(*(arrive(p, deadline) for p in required))
            if witness is not None and base[""] is not None:
                grace = WITNESS_GRACE_S if required else DEFAULT_SHOT_TIMEOUT
                await _until_counted(witness, base[""], loop.time() + grace)

        if required or witness is not None:
            yield from bps.wait_for([wait])
        self._record_slowest(arrivals)

    def _record_slowest(self, arrivals: dict[str, float]) -> None:
        """The row's ``slowest_device`` / ``slowest_s`` from each required device's arrival."""
        values = self.columns.values
        fired = values.get("fire_stamp", math.nan)
        if not arrivals or "slowest_device" not in values or math.isnan(fired):
            return
        name, at = max(arrivals.items(), key=lambda kv: kv[1])
        owner = next(p.owner for p in self.required if p.name == name)
        values["slowest_device"] = geecs_name(owner)
        values["slowest_s"] = max(0.0, at - fired)

    def _throttle(self):
        if self.shot_period is not None and self._last_fire is not None:
            remaining = self.shot_period - (time.monotonic() - self._last_fire)
            if remaining > 0:
                yield from bps.sleep(remaining)

    def _fire(self):
        """Announce and fire; ``False`` when the shot gate's permission lapsed first."""
        values = self.columns.values
        self._last_fire = time.monotonic()
        try:
            if self.scan_mode is not None:
                values["announce_stamp"] = time.time()
                yield from bps.mv(self.scan_mode, ANNOUNCE)
            if self.boxless:
                values["fire_stamp"] = values["announce_stamp"]
            else:
                values["fire_stamp"] = time.time()
                if not (yield from fire_gated(self.sc, self.gate)):
                    return False
        except FailedStatus as exc:
            _log_non_frame_failure(exc)
            raise
        if self.presses:
            yield from bps.wait_for([self._press])
        return True

    async def _press(self) -> None:
        """Press every Software-source native; a refused press is logged once per camera.

        A native the run logged down (not required) is not pressed: each try
        would wait out a CA timeout, the rule its reads and collects follow.
        """
        live = [cam for cam in self.presses if cam.name not in self._reported_down]
        results = await asyncio.gather(
            *(cam.press() for cam in live), return_exceptions=True
        )
        for cam, result in zip(live, results, strict=True):
            if isinstance(result, asyncio.CancelledError):
                raise result
            name = geecs_name(cam)
            if isinstance(result, BaseException) and name not in self._refused_press:
                self._refused_press.add(name)
                logger.warning(
                    "%s: the press failed (%s: %s) — its stream gaps for this "
                    "fire (logged once)",
                    name,
                    type(result).__name__,
                    result,
                )

    def _write_row(self, readers: Sequence[Any], name: str):
        """Plan: one event; a pause inside the bundle drops it and reads again."""
        while True:
            mark = self.sc.pause_count
            yield from bps.create(name)
            try:
                for obj in readers:
                    yield from bps.read(obj)
            except BaseException:
                yield from bps.drop()
                raise
            if self.sc.pause_count == mark:
                yield from bps.save()
                return
            self.columns.values["interrupted"] = True
            yield from bps.drop()

    def _down(self, quiet: Sequence[_Progress]):
        """Plan: the GEECS names of the *quiet* devices whose liveness reads down."""
        down: list[str] = []
        for p in quiet:
            if isinstance(p.owner, NativeAreaDetector):
                down += yield from down_native_detectors([p.owner])
            elif (yield from _confirmed_down([p.owner], geecs_name(p.owner))):
                down.append(geecs_name(p.owner))
        return down

    def _moved(self, p: _Progress, base: dict[str, Any], now: dict[str, Any]) -> bool:
        """Whether *p* recorded in this slot: its counter moved from *base* to *now*."""
        return p.moved(base[p.name], now[p.name])

    def _settled(self, base: dict[str, Any]) -> None:
        """The slot's counters are judged (a hook: the strict slot keeps nothing)."""

    def restart(self) -> None:
        """A step's motors just moved (a hook: the strict slot keeps nothing across shots)."""

    def _pause(self, reason: str):
        logger.error("%s: %s", AUTO_PAUSE_LOG_PREFIX, reason)
        yield from bps.pause()

    def _verdict(
        self, base: dict[str, Any], now: dict[str, Any]
    ) -> tuple[list[_Progress], bool]:
        """Set the row's flags from the counters: the required devices that missed, and fired."""
        values = self.columns.values
        moved = {p.name for p in self.progress.values() if self._moved(p, base, now)}
        missing = [p for p in self.required if p.name not in moved]
        values["missing"] = ",".join(p.name for p in missing)
        values["complete"] = not missing
        for p in self.required:
            if not p.framed:
                values[f"{p.name}{ANSWERED_SUFFIX}"] = p.answered(
                    base[p.name], now[p.name]
                )
        if self.witness is None:
            values["unwitnessed"] = True
        elif None in (now[""], base[""]):
            pass  # the witness did not answer: no evidence either way
        elif now[""] == base[""]:
            if not moved:
                return missing, False
            values["witness_late"] = True
        return missing, True

    def _baseline_and_fire(self, attempt: int):
        """Hold for the gate, read the baseline, fire; return ``(pause mark, baseline)``.

        A permission that lapses before the fire — during the counter read,
        or the announce (``fire_gated``'s last check) — holds again, and the
        counters are read again after it: the baseline is always taken after
        the last hold, so nothing a device records during a hold counts as
        this fire's.
        """
        held = 0.0
        lapses = LapseClock(lambda: self.sc.pause_count)
        while True:
            held += yield from hold_for_permission(self.gate, pause=self._pause)
            mark = self.sc.pause_count
            base = yield from self._counters()
            if self.gate is not None and not self.gate.permits():
                yield from pause_on_lapses(self.gate, lapses, self._pause)
                continue
            self.columns.shot_index += 1
            self.columns.reset(
                attempt,
                {p.name: _Progress.recorded(base[p.name]) for p in self.required},
            )
            if self.gate is not None:
                self.columns.values["gate_hold_s"] = held
            # A pause since the previous fire (its slot's own, a gate hold's,
            # a resume): the time between the two fires is no shot period.
            if "after_pause" in self.columns.values:  # a fly row has none
                self.columns.values["after_pause"] = (
                    self._fired_pauses is not None
                    and self.sc.pause_count != self._fired_pauses
                )
            if (yield from self._fire()):
                self._fired_pauses = self.sc.pause_count
                return mark, base
            self.columns.shot_index -= 1  # nothing fired: no row
            yield from pause_on_lapses(self.gate, lapses, self._pause)

    def _slot(self, readers: Sequence[Any], name: str):
        # ``attempt`` counts the shot's fires (the row's column); ``spent``
        # only the incomplete ones the budget pays for — a fire a pause
        # followed (nothing saw it, or a required device is down) costs no
        # refire, so a pause never loses a shot.
        attempt = spent = 0
        while True:
            attempt += 1
            yield from self._throttle()
            mark, base = yield from self._baseline_and_fire(attempt)
            yield from self._wait(base)
            now = yield from self._counters()
            self.columns.values["interrupted"] = self.sc.pause_count != mark
            missing, fired = self._verdict(base, now)
            free_running = self._free_running(base, now)
            yield from self._write_row(readers, name)
            yield from self.streams.collect(down=self._reported_down)
            yield from self._report_quiet_optional(base, now)
            self._settled(base)
            if free_running:
                yield from self._pause(free_running)
            if not fired:
                yield from self._pause(
                    "the fire was not seen: neither the witness nor any per-shot "
                    "device advanced — check the trigger box, then resume (the "
                    "step fires again)"
                )
                continue
            if not missing:
                self._exhausted = 0
                return None
            outcome = yield from self._missed(missing, spent + 1)
            if outcome == _PAUSED:
                continue
            spent += 1
            if outcome == _EXHAUSTED:
                return None

    def _free_running(self, base: dict[str, Any], now: dict[str, Any]) -> str:
        """Flag the row's gateway plugin cameras that counted more than one frame.

        Frames since the previous fire's re-read (this fire's own baseline
        at the first), the most any of the camera's plugins counted.  One
        fire may hold two — a missed shot's late frame landing before the
        refire's — so one excess is only on the row (``extra_frames``,
        ``name=frames``); :data:`FREE_RUNNING_PAUSE` fires in a row mean the
        camera is not waiting for the trigger, and the returned pause reason
        names each such camera — a **required** one only.  A camera that is
        not required may free-run on purpose (a steady-state monitor
        recorded beside the shots): its excess stays on the row, the join
        keeps one frame per row and the rest stay in its stack as extras, and
        a streak is logged once (WARNING), never a pause.  An unreadable
        count is named once (WARNING) and is no evidence: the camera's next
        fire measures from its own baseline, and the streak neither grows nor
        resets.  ``""``: nothing to pause for.
        """
        if not self.checked:
            return ""
        required = {id(p) for p in self.required}
        flagged: list[str] = []
        streaks: list[str] = []
        for p in self.checked:
            if p.name in self._reported_down:
                continue
            frames = self._frames_since(p, base, now)
            if frames is None:
                continue
            if frames <= 1:
                self._excess_streak[p.name] = 0
                continue
            flagged.append(f"{p.name}={frames}")
            streak = self._excess_streak.get(p.name, 0) + 1
            self._excess_streak[p.name] = streak
            if streak < FREE_RUNNING_PAUSE:
                continue
            self._excess_streak[p.name] = 0
            if id(p) in required:
                streaks.append(f"{geecs_name(p.owner)} ({frames} frames this fire)")
            elif p.name not in self._free_runners:
                self._free_runners.add(p.name)
                logger.warning(
                    "%s (not required) counts more than one frame per fire — "
                    "free-running; recorded, one frame per row kept (logged once)",
                    geecs_name(p.owner),
                )
        self.columns.values["extra_frames"] = ",".join(flagged)
        if not streaks:
            return ""
        return (
            f"more than one frame per fire, {FREE_RUNNING_PAUSE} fires in a row, "
            f"from {', '.join(streaks)} — the camera is not waiting for the "
            "trigger (free-running?): put it in trigger mode, then resume"
        )

    def _frames_since(
        self, p: _Progress, base: dict[str, Any], now: dict[str, Any]
    ) -> int | None:
        """Frames *p* counted since its previous fire's re-read; ``None``: no evidence."""
        prev = self._frames_at.get(p.name, base[p.name])
        cur = now[p.name]
        if cur:
            self._frames_at[p.name] = cur
        else:
            # No frames inferred across a gap: the next fire measures from
            # its own baseline; the streak neither grows nor resets.
            self._frames_at.pop(p.name, None)
        if not cur or not prev or len(cur) != len(prev):
            if not cur and p.name not in self._unreadable:
                self._unreadable.add(p.name)
                logger.warning(
                    "%s: frame count unreadable — the free-running check "
                    "skips it while it is (logged once)",
                    geecs_name(p.owner),
                )
            return None
        return int(max(c - b for c, b in zip(cur, prev, strict=True)))

    def _missed(self, missing: Sequence[_Progress], n: int):
        """Plan: after an incomplete row, its *n*-th paid attempt: refire, paused or exhausted."""
        labels = [geecs_name(p.owner) for p in missing]
        # A plugin refusing the frames says so only in its WriteMessage.
        reasons = yield from plugin_reasons([p.owner for p in missing])
        described = ", ".join(
            f"{label} ({reason})" if reason else label
            for label, reason in zip(labels, reasons, strict=True)
        )
        down = yield from self._down(missing)
        if down:
            yield from self._pause(
                f"required device(s) {', '.join(down)} report down — check them, "
                "then resume (the step fires again)"
            )
            return _PAUSED
        if n < self.attempts:
            logger.warning(
                "shot %d of %d incomplete: no record from %s — row kept, %s",
                n,
                self.attempts,
                described,
                self.AGAIN,
            )
            return _REFIRE
        self._exhausted += 1
        cause = (
            "a file plugin refused what its camera pushed — see its message"
            if any(reasons)
            else "known camera frame-drop intermittency, ~1% observed — or a "
            "device that stopped acquiring"
        )
        logger.warning(
            "no complete shot after %d attempt(s): no record from %s — the last "
            "row is flagged incomplete and the scan continues (%s)",
            self.attempts,
            described,
            cause,
        )
        if self._exhausted >= EXHAUSTED_PAUSE:
            self._exhausted = 0
            yield from self._pause(
                f"{EXHAUSTED_PAUSE} shots in a row exhausted their refires (no "
                f"record from {', '.join(labels)}){self.EXHAUSTED_HINT}"
            )
        return _EXHAUSTED

    def _report_quiet_optional(self, base: dict[str, Any], now: dict[str, Any]):
        """Plan: a non-required device that did not report and reads down is logged once."""
        required = {id(p) for p in self.required}
        quiet = [
            p
            for p in self.progress.values()
            if id(p) not in required
            and p.name not in self._reported_down
            and not self._moved(p, base, now)
        ]
        if not quiet:
            return
        down = yield from self._down(quiet)
        self._reported_down.update(p.name for p in quiet if geecs_name(p.owner) in down)
        for name in down:
            logger.warning(
                "%s (not required) reports down — its stream gaps; the run "
                "continues (logged once)",
                name,
            )

    def take_reading(self, devices: Sequence[Any], name: str = "primary"):
        """Plan: one slot over the row readers *devices* (conditions, motors, extras)."""
        readers = separate_devices([*devices, self.columns])
        # A scalars view beside its owner's own scanned child: one column copy.
        views = [d for d in readers if isinstance(d, ScalarsView)]
        readers = [d for d in readers if not any(v.covers(d) for v in views)]
        return (yield from rewindable_wrapper(self._slot(readers, name), False))


def on_demand_per_shot(run: OnDemand, *, scan_mode: Any | None = None) -> Callable:
    """``bp.count(..., per_shot=on_demand_per_shot(run))``: a count is one bin."""
    bins = BinCounter()
    bins.value = 1
    extras = [bins] if scan_mode is None else [bins, scan_mode]

    def per_shot(detectors: Sequence[Any], take_reading_: Any = None):
        return (yield from name_failed_status(run.take_reading([*detectors, *extras])))

    per_shot.__name__ = per_shot.__qualname__ = "on_demand_per_shot"
    return per_shot


def on_demand_per_step(
    run: OnDemand, *, shots_per_step: int = 1, scan_mode: Any | None = None
) -> Callable:
    """``scan_nd(..., per_step=on_demand_per_step(run))``: *shots_per_step* slots per position."""
    if shots_per_step < 1:
        raise ValueError(f"shots_per_step must be >= 1, got {shots_per_step}")
    bins = BinCounter()
    extras = [bins] if scan_mode is None else [bins, scan_mode]

    def one_step(detectors: Sequence[Any], step: Any, pos_cache: Any):
        motors = list(step.keys())
        yield from bps.move_per_step(step, pos_cache)
        run.restart()
        bins.advance()
        for _ in range(shots_per_step):
            # A checkpoint per shot: a deferred pause lands between shots.
            yield from bps.checkpoint()
            yield from run.take_reading([*detectors, *motors, *extras])

    def per_step(
        detectors: Sequence[Any], step: Any, pos_cache: Any, take_reading_: Any = None
    ):
        return (yield from name_failed_status(one_step(detectors, step, pos_cache)))

    per_step.__name__ = per_step.__qualname__ = "on_demand_per_step"
    # A random-order sweep names each step's bin through it (BinCounter.assign).
    per_step.bins = bins  # type: ignore[attr-defined]
    return per_step


__all__ = [
    "OnDemand",
    "SlotColumns",
    "on_demand_per_shot",
    "on_demand_per_step",
    "start_keys",
]
