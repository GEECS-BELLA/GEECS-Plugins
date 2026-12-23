"""A manager that runs scans in memory — for tests, and for ``geecs-scanner --demo``.

:class:`DemoQueueClient` implements the :class:`~geecs_bluesky.qs_client.QueueClient`
protocol over a list.  A submitted item starts when the queue is idle,
advances one shot per :meth:`step` (a background thread calls it every
``period`` seconds; tests pass ``period=0`` and step by hand), pauses at a
step boundary, stops gracefully, finishes into the history with the
manager's ``result`` shape — and emits the same bluesky documents the real
worker would (start / descriptor / event / stop) into a
:class:`~geecs_scanner.service.streams.StreamCache`, so the SSE stream
and the page behave exactly as they will against the worker.

:class:`DemoResolver` holds three real :class:`geecs_schemas.Preset`
documents, a scan-variable catalog, trigger profiles and optimizer-config
names.

:func:`demo_preflight` validates by the real :func:`expand_preset` and
returns one fixed operator question, so the acknowledgement loop can be
exercised without a CA gateway.

Nothing here is a default in code for a deployment: the demo is chosen by
a flag, and every name in it is sample content.
"""

from __future__ import annotations

import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

from geecs_scanner.service.streams import StreamCache

_DEMO_DEVICES = [
    "UC_ALineEBeam3",
    "UC_TC_Phosphor",
    "UC_UndulatorRad2",
    "U_ICT",
    "U_HP_Daq",
    "U_S1H",
    "U_Hexapod",
]
#: The demo devices with a shot stamp (per-shot devices); the rest are
#: conditions, never ``required`` (``expand_preset``'s ``device_tree``).
_DEMO_TRIGGERED = {"UC_ALineEBeam3", "UC_TC_Phosphor", "UC_UndulatorRad2", "U_ICT"}

#: Queue items that open no run — the worker's own tuple.
from geecs_bluesky.plan_names import NON_SCAN_PLAN_NAMES as _NON_RUN_PLANS  # noqa: E402


def _nonrun_report(item: dict) -> str:
    """The one-line result the fake worker writes for a non-run item."""
    name, args, kwargs = item["name"], item["args"], item["kwargs"]
    if name == "mv":
        pairs = ", ".join(
            f"{args[i]} = {args[i + 1]}" for i in range(0, len(args) - 1, 2)
        )
        return f"moved {pairs}"
    if name == "apply_setup":
        return f"setup {args[0]!r} applied" if args else "setup applied"
    n = len(args[0]) if args and isinstance(args[0], list) else 0
    if name == "check_shot_sync":
        return f"{n} devices in tolerance (spread 0.008 s)"
    return f"offsets measured over {n} devices" + (
        " and written to shot_offsets.yaml" if kwargs.get("write") else " (not written)"
    )


def demo_presets() -> list[Any]:
    """Three presets in the real schema."""
    from geecs_schemas import Preset

    return [
        Preset.model_validate(
            {
                "name": "jet_pressure_sweep",
                "description": "Jet pressure 2–5 psi, ALine3 + phosphor, 10 shots/step",
                "trigger_profile": "standard_1hz",
                "devices": [
                    {
                        "device": "UC_ALineEBeam3",
                        "save_images": True,
                        "required": True,
                    },
                    {
                        "device": "UC_TC_Phosphor",
                        "save_images": True,
                        "required": False,
                    },
                    {"device": "U_ICT", "save_images": False, "required": True},
                ],
                "plan": {
                    "name": "sweep",
                    "kwargs": {
                        "shots_per_step": 10,
                        "acquisition": "strict",
                        "sweep": {
                            "trajectory": {
                                "kind": "axes",
                                "axes": [
                                    {
                                        "kind": "range",
                                        "axis": "Jet pressure",
                                        "start": 2,
                                        "stop": 5,
                                        "num": 7,
                                    }
                                ],
                            }
                        },
                    },
                },
            }
        ),
        Preset.model_validate(
            {
                "name": "eb_align_1hz",
                "description": "Alignment count, cameras only",
                "trigger_profile": "standard_1hz",
                "devices": [
                    {
                        "device": "UC_ALineEBeam3",
                        "save_images": True,
                        "required": True,
                    },
                    {
                        "device": "UC_UndulatorRad2",
                        "save_images": True,
                        "required": True,
                    },
                ],
                "plan": {
                    "name": "count",
                    "args": [],
                    "kwargs": {"num": 20, "acquisition": "strict"},
                },
            }
        ),
        Preset.model_validate(
            {
                "name": "background_dark",
                "description": "Darks with the shutter closed",
                "trigger_profile": "no_gas",
                "devices": [
                    {
                        "device": "UC_ALineEBeam3",
                        "save_images": True,
                        "required": True,
                    },
                ],
                "plan": {
                    "name": "count",
                    "args": [],
                    "kwargs": {"num": 50, "acquisition": "strict"},
                },
            }
        ),
    ]


class DemoPresets:
    """The configurator, in memory: a save lands in the demo resolver's presets (no commit)."""

    def __init__(self, resolver: "DemoResolver") -> None:
        self._resolver = resolver
        self.saves: list[tuple[str, str]] = []  # (name, operator)

    def save(self, name: str, document: dict[str, Any], *, operator: str, overwrite: bool) -> Any:  # fmt: skip
        """Keep the document under its name (one there only with *overwrite*); the path is where the configurator would commit it."""
        from geecs_schemas import Preset

        from geecs_scanner.service.preset_saver import SavedPreset, exists_refusal

        if name in self._resolver._presets and not overwrite:
            raise exists_refusal(name)
        self._resolver._presets[name] = Preset.model_validate(document)
        self.saves.append((name, operator))
        return SavedPreset(path=f"demo/presets/{name}.yaml", commit=None, message=f"preset {name!r} kept in memory (demo: the configurator would commit it)")  # fmt: skip


class DemoInterlocks:
    """The interlock server, in memory: sample configurations, a switch kept until the process ends.

    *refuse* names configurations the server refuses (its 409, the old
    interlocks kept); *down* makes every request fail as an unreachable
    server does.
    """

    enabled = True

    def __init__(
        self,
        saved: Optional[list[str]] = None,
        running: Optional[str] = "standard",
        *,
        refuse: Optional[set[str]] = None,
        down: bool = False,
    ) -> None:
        self.saved = sorted(saved if saved is not None else ["standard", "laser_only", "gas_jet"])  # fmt: skip
        self.running = running
        self.refuse = set(refuse or ())
        self.down = down
        self.switches: list[tuple[str, str]] = []  # (config, operator)

    def _check(self) -> None:
        from geecs_scanner.service.errors import ScannerError

        if self.down:
            raise ScannerError("peer_unreachable", "the interlock server did not answer (demo: down)")  # fmt: skip

    def configs(self) -> Any:
        """The running and saved configurations."""
        from geecs_scanner.service.interlocks import InterlockConfigs

        self._check()
        return InterlockConfigs(running=self.running, saved=list(self.saved))

    def switch(self, name: str, *, operator: str) -> str:
        """Run *name*; refused (the old interlocks kept) for an unknown or refused name."""
        from geecs_scanner.service.errors import ScannerError

        self._check()
        if name not in self.saved or name in self.refuse:
            raise ScannerError("policy_refusal", f"the interlock server refused to switch to {name!r} and keeps its current interlocks: no valid configuration {name!r}")  # fmt: skip
        self.running = name
        self.switches.append((name, operator))
        return f"now running {name!r} (demo)"


class DemoResolver:
    """An in-memory stand-in for ``ConfigsRepoResolver``."""

    def __init__(self) -> None:
        self._presets = {p.name: p for p in demo_presets()}
        #: What :meth:`environment_inputs` answers (tests edit it to stand for a saved file).
        self.inputs: dict[str, str] = {}

    def list_presets(self) -> list[str]:
        """Preset names."""
        return sorted(self._presets)

    def environment_inputs(self) -> dict[str, str]:
        """The open-time inputs' digests, as ``ConfigsRepoResolver.environment_inputs`` answers."""
        return dict(self.inputs)

    def resolve_preset(self, name: str) -> Any:
        """One preset, or ``KeyError``."""
        return self._presets[name]

    def list_trigger_profiles(self) -> list[str]:
        """Trigger-profile names."""
        return ["standard_1hz", "no_gas", "hexapod_slow"]

    def list_optimizer_configs(self) -> list[str]:
        """Available demonstration optimizers."""
        return ["xopt_beam_charge"]

    def optimizer_config_listing(self) -> tuple[list[str], dict[str, str]]:
        """Available demo names, with no unavailable documents."""
        return self.list_optimizer_configs(), {}

    def resolve_optimizer_config(self, name: str):
        """A scalar-only example with no analysis dependency."""
        from geecs_schemas import OptimizerConfig

        if name not in self.list_optimizer_configs():
            raise KeyError(name)
        return OptimizerConfig(
            vocs={
                "variables": {"U_S1H:Current": [-1, 1]},
                "objectives": {"charge": "MAXIMIZE"},
            },
            measurements={"charge": {"signal": "U_BCaveICT:Python Results.Charge"}},
            generator={"name": "random"},
            run={"shots_per_step": 5, "max_iterations": 10},
        )

    def setups(self) -> dict[str, Any]:
        """Four setups: one nesting another, one writing a hazard role, one in a loop."""
        from geecs_schemas import Setup

        docs = [
            {
                "name": "shutters_closed",
                "description": "Both shutters closed, and confirmed",
                "steps": [
                    {
                        "do": "set",
                        "device": "U_148_PLC",
                        "variable": "shutter1",
                        "value": "off",
                    },
                    {
                        "do": "set",
                        "device": "U_148_PLC",
                        "variable": "shutter2",
                        "value": "off",
                    },
                    {"do": "wait", "seconds": 2},
                    {
                        "do": "check",
                        "device": "U_148_PLC",
                        "variable": "shutter1",
                        "expected": "off",
                    },
                ],
                "captured": {
                    "by": "demo",
                    "at": "2026-11-01T09:00:00-07:00",
                    "readbacks": [
                        {"device": "U_148_PLC", "variable": "shutter1"},
                        {"device": "U_148_PLC", "variable": "shutter2"},
                    ],
                },
            },
            {
                "name": "low_power",
                "description": "Steering zeroed, jet low, shutters closed",
                "steps": [
                    {
                        "do": "set",
                        "device": "U_S1H",
                        "variable": "current",
                        "value": 0.0,
                    },
                    {
                        "do": "set",
                        "device": "U_HP_Daq",
                        "variable": "Jet pressure",
                        "value": 2.0,
                    },
                    {"do": "apply", "setup": "shutters_closed"},
                ],
            },
            {"name": "loop_a", "steps": [{"do": "apply", "setup": "loop_b"}]},
            {"name": "loop_b", "steps": [{"do": "apply", "setup": "loop_a"}]},
        ]
        return {d["name"]: Setup.model_validate(d) for d in docs}

    def setup_repo_path(self, name: str) -> str:
        """Where the real resolver would say the file is."""
        return f"scanner_configs/experiments/Demo/setups/{name}.yaml"

    def resolve_native_devices(self) -> Any:
        """No native devices in the demo."""
        from geecs_schemas import NativeDevices

        return NativeDevices()

    @property
    def shot_offsets_path(self) -> Path:
        """Where the real resolver would keep the calibration."""
        return Path("demo") / "shot_offsets.yaml"

    def resolve_shot_offsets(self) -> Any:
        """A stored calibration over three demo devices."""
        from geecs_schemas import DeviceOffset, ShotOffsets

        return ShotOffsets(
            reference="uc_alineebeam3",
            devices={
                "uc_alineebeam3": DeviceOffset(offset_s=0.0, scatter_s=0.004, shots=10),
                "uc_tc_phosphor": DeviceOffset(
                    offset_s=0.031, scatter_s=0.006, shots=10
                ),
                "u_ict": DeviceOffset(offset_s=-0.012, scatter_s=0.003, shots=10),
            },
            measured_at="2026-09-12T15:02:00",
            trigger_profile="standard_1hz",
            trigger_rate_hz=1.0,
            description="demo calibration",
        )

    def scan_variable_catalog(self) -> Any:
        """A catalog with three entries."""
        from geecs_schemas import ScanVariables

        return ScanVariables.model_validate(
            {
                "variables": {
                    "Jet pressure": {
                        "target": "U_HP_Daq:Jet pressure",
                        "kind": "setpoint",
                    },
                    "S1H current": {"target": "U_S1H:current", "kind": "setpoint"},
                    "Hexapod X": {"target": "U_Hexapod:xpos", "kind": "motor"},
                }
            }
        )


def demo_preflight(
    preset: Any,
    experiment: str,
    *,
    client: Any = None,
    catalog: Any = None,
    resolver: Any = None,
    trigger_profile: Any = None,
) -> Any:
    """Validate by the real expansion; ask one fixed question (an inline trigger profile changes nothing here)."""
    from geecs_bluesky.qs_client import (
        PreflightQuestion,
        PreflightReport,
        expand_preset,
    )

    report = PreflightReport()
    try:
        expand_preset(preset, catalog=catalog, resolver=resolver or DemoResolver())
        report.passed("validate")
    except Exception as exc:  # noqa: BLE001 — the refusal text is the message
        report.refusal = str(exc)
        return report
    report.passed("worker_ready", "demo manager")
    report.questions.append(
        PreflightQuestion(
            check="gateway_liveness",
            title="UC_TC_Phosphor reports Disconnected on the gateway",
            message="One CA read, 0.8 s ago. Its frames would be missing rows in the s-file.",
        )
    )
    return report


class DemoQueueClient:
    """A fake RE Manager: a queue, a running item, a history, documents out.

    Parameters
    ----------
    streams : StreamCache, optional
        Where the documents and console lines go.
    period : float
        Seconds between shots when self-driving; ``0`` means step by hand.
    first_scan : int
        The scan number the first run claims.
    user : str
        What the fake manager records as the submitting user — the real
        client stamps the identity ``make_queue_client`` was built with.
    """

    info_addr: Optional[str] = "demo"
    doc_addr: Optional[str] = "demo"

    def __init__(
        self,
        streams: Optional[StreamCache] = None,
        *,
        period: float = 0.0,
        first_scan: int = 46,
        clock: Callable[[], float] = time.time,
        user: str = "geecs-scanner demo",
    ) -> None:
        self.streams = streams or StreamCache()
        self.streams.mark_available(True, "demo")
        self._clock = clock
        self._lock = threading.RLock()
        self._queue: list[dict] = []
        self._history: list[dict] = []
        self._running: Optional[dict] = None
        self._re_state = "idle"
        self._pause_requested = False
        self._shots = 0
        self._total = 0
        self._per_step = 1
        self._scan_number = first_scan
        self._run_uid = ""
        self._desc_uid = ""
        self._nonrun: Optional[str] = None
        # The manager's queue stops after a failed item (see :meth:`fail`);
        # only a queue start, or an add (which starts it), lets it go on.
        self._queue_stopped = False
        self._user = user
        # Every demo run claims a folder under one temporary root and writes
        # a scan.log there the way the worker does, so the page's scan.log
        # tail has something to show.  Sample content in a temp dir — never
        # the data tree.
        self._tmp = tempfile.TemporaryDirectory(prefix="geecs-scanner-demo-")
        self._root = Path(self._tmp.name)  # removed with this instance
        self._log: Optional[Path] = None
        if period > 0:
            threading.Thread(
                target=self._drive, args=(period,), name="demo-manager", daemon=True
            ).start()

    # ---------------------------------------------------------- protocol

    def status(self) -> Any:
        """A connected snapshot of the fake manager."""
        from geecs_bluesky.qs_client import QueueStatus

        with self._lock:
            return QueueStatus(
                connected=True,
                re_state=self._re_state,
                manager_state="idle" if self._running is None else "executing_queue",
                worker_exists=True,
                items_in_queue=len(self._queue),
                running_item_uid=self._running["item_uid"] if self._running else None,
                worker_environment_state="idle"
                if self._running is None
                else "executing_plan",
            )

    #: How many environment reopens the demo manager went through (tests read it).
    reopens = 0

    def environment_close(self, *, timeout: float = 0.0) -> tuple[bool, str]:
        """Nothing to close in memory: done."""
        return True, "environment close: done"

    def environment_open(self, *, timeout: float = 0.0) -> tuple[bool, str]:
        """Nothing to open in memory: counted, done."""
        self.reopens += 1
        return True, "environment open: done"

    def queue_start(self) -> tuple[bool, str]:
        """Start the queue: the next waiting item, if any, runs."""
        with self._lock:
            self._queue_stopped = False
            if self._running is None and self._queue:
                self._start_next()
        return True, "queue started"

    def readiness(self, expected_plans: str | Sequence[str] | None = None) -> Any:
        """Always ready."""
        from geecs_bluesky.qs_client import readiness_verdict

        return readiness_verdict(
            self.status(), self.allowed_plan_names(), expected_plans
        )

    def allowed_plan_names(self) -> list[str]:
        """The real plan list."""
        from geecs_bluesky.plan_names import GEECS_PLAN_NAMES

        return list(GEECS_PLAN_NAMES)

    def allowed_device_names(self) -> list[str]:
        """The demo devices and their common children."""
        names: list[str] = []
        for d in _DEMO_DEVICES:
            names += [
                d,
                f"{d}.scalars",
                f"{d}.current",
                f"{d}.xpos",
                f"{d}.ypos",
                f"{d}.jet_pressure",
            ]
            if d in _DEMO_TRIGGERED:
                names.append(f"{d}.acq_timestamp")
        return names

    def submit_plan(
        self,
        name: str,
        *,
        args: Sequence[Any] = (),
        kwargs: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        append: bool = False,
    ) -> Any:
        """Queue an item and start the queue if idle."""
        from geecs_bluesky.qs_client import SubmitResult

        if name not in self.allowed_plan_names():
            return SubmitResult(ok=False, message=f"plan {name!r} is not allowed")
        item = {
            "name": name,
            "args": list(args),
            "kwargs": dict(kwargs or {}),
            "item_type": "plan",
            "user": self._user,
            "item_uid": uuid.uuid4().hex[:12],
        }
        with self._lock:
            # The real client's guard (client._submit_item): an item already
            # WAITING refuses the add unless the caller clears it first — the
            # failed-item-at-front trap. The running item does not count; an
            # append behind a started (running) queue is let through.
            appending = append and self._running is not None
            if self._queue and not (clear_pending or appending):
                return SubmitResult(
                    ok=False,
                    message=(
                        f"{len(self._queue)} item(s) already queued (a failed item "
                        "returns to the queue front) — clear before resubmitting"
                    ),
                    pending_items=[dict(i) for i in self._queue],
                )
            if clear_pending and not appending:
                self._queue.clear()
            self._queue.append(item)
            self.streams.push_console_line(
                f"queue: added {name} ({item['item_uid']}) by {self._user}"
            )
            self._queue_stopped = False  # the client starts the queue after an add
            if self._running is None:
                self._start_next()
        return SubmitResult(ok=True, message="queued", item_uid=item["item_uid"])

    def submit_preset(
        self,
        preset: Any,
        *,
        catalog: Optional[Mapping[str, Any]] = None,
        md: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        resolver: Any | None = None,
        append: bool = False,
    ) -> Any:
        """Expand with the real expansion, then queue."""
        from geecs_bluesky.qs_client import expand_against_tree

        item = expand_against_tree(
            preset, self.allowed_device_names, catalog=catalog, md=md, resolver=resolver
        )
        return self.submit_plan(
            item.name,
            args=item.args,
            kwargs=item.kwargs,
            clear_pending=clear_pending,
            append=append,
        )

    def request_pause(self) -> tuple[bool, str]:
        """Pause at the next step boundary."""
        with self._lock:
            if self._running is None:
                return False, "nothing is running"
            self._pause_requested = True
            self.streams.push_console_line(
                "request_pause (deferred): pausing at the next step boundary"
            )
            return True, "pause requested"

    def request_resume(self) -> tuple[bool, str]:
        """Resume a paused plan."""
        with self._lock:
            if self._re_state != "paused":
                return False, "not paused"
            self._re_state = "running"
            self._pause_requested = False
            self.streams.push_console_line("resumed")
            return True, "resumed"

    def stop_scan(self) -> tuple[bool, str]:
        """Stop the running plan gracefully, and the queue with it.

        The real client stops the queue before ``re_stop``, so the manager
        goes idle with what waits still waiting (a stopped item is history,
        never returned to the front) until a queue start or an add.
        """
        with self._lock:
            if self._running is None:
                return False, "nothing is running"
            self.streams.push_console_line("stop_scan: stopping after the current shot")
            self._queue_stopped = True
            self._finish("stopped", "stopped by operator")
            return True, "stopped"

    def fail(self, msg: str = "plan failed") -> None:
        """Fail the running item the way the manager handles a failed plan.

        The item goes to the history as ``failed``, a copy returns to the
        front of the queue and the queue stops, so whatever waits behind it
        stays waiting until a queue start (or an add, which starts it).
        """
        with self._lock:
            if self._running is None:
                return
            item = {k: v for k, v in self._running.items() if k != "result"}
            self._queue_stopped = True
            self._finish("failed", msg)
            self._queue.insert(0, item)
            self.streams.push_console_line(
                f"queue stopped: {item['name']} ({item['item_uid']}) returned to the front"
            )

    def queue_items(self) -> list[dict]:
        """Waiting items, front first."""
        with self._lock:
            return [dict(i) for i in self._queue]

    def history_items(self) -> list[dict]:
        """Finished items, oldest first."""
        with self._lock:
            return [dict(i) for i in self._history]

    def running_item(self) -> Optional[dict]:
        """The running item, or ``None``."""
        with self._lock:
            return dict(self._running) if self._running else None

    def remove_item(self, uid: str) -> tuple[bool, str]:
        """Drop one waiting item; a uid not waiting is refused."""
        with self._lock:
            if not any(i["item_uid"] == uid for i in self._queue):
                return False, f"{uid} is not waiting in the queue"
            self._queue = [i for i in self._queue if i["item_uid"] != uid]
            self.streams.push_console_line(f"item_remove: {uid}")
            return True, "removed"

    def clear_queue(self) -> tuple[bool, str]:
        """Drop every waiting item."""
        with self._lock:
            n = len(self._queue)
            self._queue.clear()
            self.streams.push_console_line(f"clear_queue: {n} item(s) removed")
            return True, f"{n} item(s) removed"

    def close(self) -> None:
        """Nothing to release."""

    # ---------------------------------------------------------- simulation

    def step(self) -> None:
        """Advance one shot (or start the next item when idle)."""
        with self._lock:
            if self._running is None:
                if self._queue and not self._queue_stopped:
                    self._start_next()
                return
            if self._re_state != "running":
                return
            if self._nonrun is not None:
                self._finish("completed", self._nonrun)
                return
            self._shots += 1
            step_now = (self._shots - 1) // self._per_step + 1
            self.streams.on_document(
                "event",
                {
                    "descriptor": self._desc_uid,
                    "seq_num": self._shots,
                    "time": self._clock(),
                    # A sweep's rows carry its motor's readback and the bin.
                    "data": {"bin_number": step_now, "demo_axis": 0.5 * step_now}
                    if self._running["name"] == "sweep"
                    else {},
                },
            )
            boundary = self._shots % self._per_step == 0
            if self._per_step == self._total:
                # A count has no steps; the worker's scan.log narrates each shot.
                self._scan_log(f"shot {self._shots}/{self._total} acquired")
            if boundary:
                step = self._shots // self._per_step
                if self._running["name"] == "optimize":
                    value = 1.0 - 1.0 / (step + 1)
                    self.streams.on_document(
                        "event",
                        {
                            "descriptor": self._desc_uid + "-opt",
                            "seq_num": step,
                            "data": {
                                "iteration": step,
                                "output:charge": value,
                                "best:charge": value,
                                "best:U_S1H:Current": 0.25,
                                "best_move:U_S1H:Current": 0.25,
                                "proposal:U_S1H:Current": 0.25,
                                "measured:U_S1H:Current": 0.25,
                                "n_valid_shots:charge": self._per_step,
                            },
                        },
                    )
                self.streams.push_console_line(
                    f"step {step}/{max(1, self._total // self._per_step)} · {self._per_step} shots"
                )
                self._scan_log(
                    f"step {step}/{max(1, self._total // self._per_step)}: "
                    f"{self._per_step} shots, {self._per_step} frames each device"
                )
            if self._shots >= self._total:
                self._finish("completed", "")
            elif boundary and self._pause_requested:
                # The manager's word, not a document: re_state says paused;
                # the progress picture keeps saying running, as on the worker.
                self._re_state = "paused"
                self._pause_requested = False
                self.streams.push_console_line("paused at step boundary")

    def _drive(self, period: float) -> None:
        while True:
            time.sleep(period)
            try:  # noqa: SIM105 — keeps the except comment
                self.step()
            except Exception:  # noqa: BLE001 — a demo thread never dies loudly
                pass

    def _start_next(self) -> None:
        from geecs_scanner.service.summaries import summarize_item

        item = self._queue.pop(0)
        self._running = item
        self._re_state = "running"
        self._pause_requested = False
        summary = summarize_item(item)
        if item["name"] in _NON_RUN_PLANS:
            # A move, an action or a calibration opens no run: no scan number
            # is claimed, no document is emitted; the item finishes on the
            # next step with the worker's one-line report in its result.
            self._nonrun = _nonrun_report(item)
            self._shots, self._total, self._per_step = 0, 1, 1
            self.streams.push_console_line(
                f"queue: running {summary.text} · submitted by {item['user']}"
            )
            return
        self._nonrun = None
        self._scan_number += 1
        folder = self._root / f"Scan{self._scan_number:03d}"
        folder.mkdir(exist_ok=True)
        self._log = folder / "scan.log"
        today = time.localtime(self._clock())
        self._per_step = summary.shots_per_step or 1
        self._total = summary.planned_shots or self._per_step
        self._shots = 0
        self._run_uid = uuid.uuid4().hex
        self._desc_uid = uuid.uuid4().hex
        md = (
            item["kwargs"].get("md")
            if isinstance(item["kwargs"].get("md"), dict)
            else {}
        )
        # A count's total is its num: num_points × 1, the way the worker's
        # start document spells it; a stepped plan is steps × shots_per_step.
        is_count = item["name"] == "count"
        self.streams.on_document(
            "start",
            {
                "uid": self._run_uid,
                "scan_number": self._scan_number,
                "scan_folder": str(folder),
                "scan_tag": {
                    "year": today.tm_year,
                    "month": today.tm_mon,
                    "day": today.tm_mday,
                    "number": self._scan_number,
                },
                "plan_name": item["name"],
                "optimizer_config": item["kwargs"].get("optimizer_config"),
                "max_iterations": item["kwargs"].get("max_iterations"),
                "optimization_objectives": ["charge"]
                if item["name"] == "optimize"
                else [],
                "optimization_move_targets": ["U_S1H:Current"]
                if item["name"] == "optimize"
                else [],
                "num_points": self._total if is_count else summary.steps,
                "shots_per_step": 1 if is_count else self._per_step,
                "time": self._clock(),
                "geecs": dict(md.get("geecs") or {}),
                "motors": ["demo_axis"] if item["name"] == "sweep" else [],
                "geecs_scalar_headers": {"demo_axis": "Demo Axis Position"},
            },
        )
        self.streams.on_document(
            "descriptor",
            {
                "uid": self._desc_uid,
                "run_start": self._run_uid,
                "name": "primary",
                "data_keys": {"demo_axis": {}, "bin_number": {}},
            },
        )
        if item["name"] == "optimize":
            self.streams.on_document(
                "descriptor",
                {
                    "uid": self._desc_uid + "-opt",
                    "run_start": self._run_uid,
                    "name": "optimization",
                },
            )
        self.streams.push_console_line(
            f"Scan {self._scan_number:03d} claimed · {summary.text} · submitted by {item['user']}"
        )
        self._scan_log(f"scan Scan{self._scan_number:03d}: starting (dir={folder})")
        self._scan_log(f"plan {summary.text}")

    def _scan_log(self, text: str) -> None:
        """Append one line to the current run's scan.log, in the worker's shape."""
        if self._log is None:
            return
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._clock()))
        with self._log.open("a", encoding="utf-8") as fh:
            fh.write(
                f"{stamp}.000 INFO geecs_bluesky.demo [demo-manager] "
                f"scan=Scan{self._scan_number:03d} - {text}\n"
            )

    def _finish(self, exit_status: str, msg: str) -> None:
        item = self._running
        assert item is not None
        if self._nonrun is not None:
            item = dict(item)
            item["result"] = {
                "exit_status": exit_status,
                "msg": msg,
                "time_start": self._clock(),
                "time_stop": self._clock(),
                "scan_ids": [],
                "run_uids": [],
            }
            self._history.append(item)
            self._running = None
            self._nonrun = None
            self._re_state = "idle"
            self.streams.push_console_line(f"{item['name']} {exit_status}: {msg}")
            if self._queue and not self._queue_stopped:
                self._start_next()
            return
        # RunEngine.stop() marks the run SUCCESSFUL (bluesky: "mark it as
        # successful (not aborted)"); only abort/halt write "abort"/"fail".
        # The manager's history says "stopped"; the documents say success.
        self.streams.on_document(
            "stop",
            {
                "run_start": self._run_uid,
                "exit_status": "success"
                if exit_status in ("completed", "stopped")
                else "abort",
                "reason": msg,
                "time": self._clock(),
            },
        )
        item = dict(item)
        item["result"] = {
            "exit_status": exit_status,
            "msg": msg,
            "time_start": self._clock(),
            "time_stop": self._clock(),
            "scan_ids": [self._scan_number],
            "run_uids": [self._run_uid],
        }
        self._history.append(item)
        self._running = None
        self._re_state = "idle"
        self.streams.push_console_line(
            f"Scan {self._scan_number:03d} {exit_status} after {self._shots} shots"
        )
        self._scan_log(f"finished ({exit_status}) after {self._shots} shots")
        # A completed item lets the started queue go on: the next waiting
        # item starts at once. A failed or stopped one stopped the queue.
        if self._queue and not self._queue_stopped:
            self._start_next()


class DemoLoggedVariables:
    """The demo devices' variables, most of them logged (the scan-log picker)."""

    def logged_variables(self) -> Any:
        """A fixed list through the same builder the DB source uses."""
        from geecs_scanner.service.models import LoggedVariablesOut
        from geecs_scanner.service.scan_log_list import build_logged_variables

        everything = {
            "U_Hexapod": ["xpos", "ypos", "zpos", "state"],
            "U_S1H": ["current", "readback"],
            "U_HP_Daq": ["Jet pressure", "Gain"],
            "UC_Cam": ["MeanCounts", "exposure"],
        }
        logged = {
            "U_Hexapod": ["xpos", "ypos", "zpos"],
            "U_S1H": ["current", "readback"],
            "U_HP_Daq": ["Jet pressure"],
            "UC_Cam": ["MeanCounts"],
        }
        return LoggedVariablesOut(
            items=build_logged_variables(everything, logged), source="demo"
        )


class DemoSettables:
    """A fixed alias-first list over the demo devices (mirrors the demo catalog)."""

    def settables(self) -> Any:
        """Two aliased and two unaliased numeric settables; a string and a read-only row are dropped."""
        from geecs_scanner.service.models import SettablesOut
        from geecs_scanner.service.settables import build_settables

        def row(
            name, alias="", units="", lo=None, hi=None, settable=True, vartype="numeric"
        ):
            return {
                "name": name,
                "alias": alias,
                "units": units,
                "min": lo,
                "max": hi,
                "settable": settable,
                "variabletype": vartype,
                "choices": None,
            }

        rows = {  # the same DB row shape the real source reads, through the same sort
            "U_Hexapod": [
                row("xpos", "Hexapod X", "mm", -10, 10),
                row("ypos", "", "mm"),
                row("state", vartype="string"),
            ],
            "U_S1H": [
                row("current", "S1H current", "A", -5, 5),
                row("readback", settable=False),
            ],
            "U_HP_Daq": [row("Jet pressure", "", "psi")],
        }
        return SettablesOut(items=build_settables(rows), source="demo")


class DemoDeviceSources:
    """The device list's sources in the demo: a stage, a supply and an unplugged supply on native IOCs, a PLC and a jet in the DB."""

    def resolve_native_devices(self) -> Any:
        """The registry: a one-axis stage and two supplies."""
        from geecs_schemas import NativeDevices

        supply = {"kind": "setpoint_device", "settables": {"current": {}}}
        stage = {"kind": "epics_motor", "axes": ["m1"]}
        return NativeDevices.model_validate(
            {"devices": {"U_Stage": stage, "U_S1H": supply, "U_S2H": supply}}
        )

    def resolve_panel_devices(self) -> Any:
        """What the operators call the stage and its axis."""
        from geecs_schemas import PanelDevices

        stage = {"family": "motor_record", "description": "Jet stage.", "aliases": {"m1": "Jet_Z (mm)"}}  # fmt: skip
        return PanelDevices.model_validate({"devices": {"U_Stage": stage}})

    def get_experiment_device_variables(self, experiment: str) -> Any:
        """A number with limits, a choice, a text and a read-only number, in the DB's row shape."""

        def row(name, kind, settable=True, choices=None, **meta):
            return {"name": name, "variabletype": kind, "settable": settable, "choices": choices, **meta}  # fmt: skip

        return {
            "U_148_PLC": [row("shutter1", "choice", choices="off,on")],
            "U_HP_Daq": [
                row("Jet pressure", "numeric", units="psi", min=0.0, max=100.0),
                row("Gas", "string"),
                row("Gauge", "numeric", settable=False, units="torr"),
            ],
        }

    def get_subscribed_variables(self, experiment: str) -> Any:
        """The one read-only variable the gateway serves."""
        return {"U_HP_Daq": ["Gauge"]}

    def get_experiment_device_types(self, experiment: str) -> Any:
        """Each DB device's type."""
        return {"U_148_PLC": "PLC", "U_HP_Daq": "DAQ"}

    def read_ctrl(self, pvs: Any) -> list[Any]:
        """Every PV answers, U_S2H's marked INVALID (COMM): its supply is unplugged; an output's states are off and on."""

        class Reading(float):
            enums: tuple[str, ...] = ()
            units, lower_ctrl_limit, upper_ctrl_limit = "", -5.0, 5.0
            severity = status = 0

        answers = []
        for pv in pvs:
            answers.append(Reading(1.0))
            if pv.endswith("enable_output"):
                answers[-1].enums = ("off", "on")
            if "u_s2h" in pv:
                answers[-1].severity, answers[-1].status = 3, 9
        return answers


def demo_device_list() -> Any:
    """The real device list over :class:`DemoDeviceSources`."""
    from geecs_scanner.service.device_list import DeviceList
    from geecs_scanner.service.settables import DbSettables

    demo = DemoDeviceSources()
    roster = DbSettables("Demo", db=demo)
    return DeviceList("Demo", demo, roster, db=demo, read_ctrl=demo.read_ctrl)


class DemoGateway:
    """A gateway that restarts at once; ``restarts`` counts them (tests read it)."""

    restarts = 0

    def restart(self) -> tuple[bool, str]:
        """Counted, done."""
        self.restarts += 1
        return True, "the CA gateway restarted (0 s)"


class DemoReadback:
    """The last value the fake manager moved a variable to (0 before any move), stamped now."""

    def __init__(
        self, manager: DemoQueueClient, *, clock: Callable[[], float] = time.time
    ) -> None:
        self._manager = manager
        self._clock = clock

    async def read(
        self, device: str, variable: str, *, units: str = "", word: bool = False
    ) -> Any:
        """The value of the last finished ``mv`` naming this variable, else 0 (``"off"`` as a word)."""
        from geecs_bluesky.qs_client.presets import scan_variable_reference

        from geecs_scanner.service.models import ReadbackOut

        reference = scan_variable_reference(f"{device}:{variable}", {})
        value = 0.0
        for item in self._manager.history_items():  # oldest first
            args = list(getattr(item, "args", None) or item.get("args") or [])
            if getattr(item, "name", None) == "mv" or item.get("name") == "mv":
                for i in range(0, len(args) - 1, 2):
                    if args[i] == reference:
                        value = float(args[i + 1])
        now = self._clock()
        if word:
            return ReadbackOut(variable=f"{device}:{variable}", pv=f"demo:{reference}", ok=True, text="off", units=units, timestamp=now, age_s=0.0)  # fmt: skip
        return ReadbackOut(
            variable=f"{device}:{variable}",
            pv=f"demo:{reference}",
            ok=True,
            value=value,
            units=units,
            timestamp=now,
            age_s=0.0,
        )
