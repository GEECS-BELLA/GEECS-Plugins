"""Queueserver manager client: any GEECS client as a peer of the RE Manager.

Clients submit scans to the bluesky-queueserver RE Manager (the GEECS
worker, ``GeecsBluesky/qserver/``) as queue items.  This module is the
one place that speaks ``bluesky-queueserver-api``:

- :class:`QueueClient` — the one protocol clients depend on;
- :class:`ZmqQueueClient` — the real client (0MQ control socket; lazy
  imports keep the module import-safe offline and without the extra);
- :class:`StubQueueClient` — the offline/test default: every verb refuses
  with a clear message;
- :func:`read_qserver_config` / :func:`make_queue_client` — the
  ``[qserver]`` config section and the factory (stub when unconfigured).

Every method **blocks** (0MQ request/reply with a short timeout).
:meth:`QueueClient.status` is cheap and bounded and safe to poll from a
background thread; dispatch submit/stop calls off any UI thread.

A client submits a **plan item**: a name from
:data:`~geecs_bluesky.plan_names.GEECS_PLAN_NAMES` with namespace devices
by name (:meth:`QueueClient.submit_plan`), or a saved preset expanded
into one (:meth:`QueueClient.submit_preset`).  On plan failure the
manager returns the failed item to the **front** of the queue, so the
submit verbs surface the queue's front items (``pending_items``): cleared on
``clear_pending=True``, added behind on ``append=True`` in a started queue.
"""

from __future__ import annotations


import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, TYPE_CHECKING, runtime_checkable

from geecs_bluesky.plan_names import GEECS_PLAN_NAMES

if TYPE_CHECKING:
    from geecs_bluesky.config_resolver import ConfigsRepoResolver

logger = logging.getLogger(__name__)

#: The shared GEECS user config (the permanent fleet contract path).
_USER_CONFIG_PATH = Path("~/.config/geecs_python_api/config.ini")

#: The manager's default 0MQ control / console-info ports and the document
#: stream's default out port (see GeecsBluesky/qserver/deploy/DEPLOYMENT.md,
#: "Network ports").
_CONTROL_PORT = 60615
_INFO_PORT = 60625
_DOC_PORT = 5568

#: Per-process overrides of the three addresses, in field order. config.ini is
#: one file per account, shared by every experiment instance on a host; an
#: instance's units carry these keys (deploy/experiments.env.example). Names
#: of their own, never site.env's: the main units read site.env too, and its
#: ``QS_CONTROL_ADDR`` is the readiness unit's key alone.
_ENV_KEYS = ("QS_CLIENT_CONTROL_ADDR", "QS_CLIENT_INFO_ADDR", "QS_CLIENT_DOC_ADDR")

#: Bound on one control-socket round trip (seconds). Chosen above the api's
#: 2 s default recv timeout so a wedged manager degrades to "disconnected"
#: instead of stacking retries.
_RECV_TIMEOUT_S = 2.0

#: How long a stop-while-running may wait for the deferred pause to land
#: before giving up. The pause waits out an in-flight blocking move (the
#: engine's pause-latency floor), so this must cover the slowest move.
_STOP_PAUSE_TIMEOUT_S = 120.0

#: How long the environment verbs wait for the manager to settle (seconds):
#: a close is quick; an open imports the startup profile and builds the
#: device namespace from the GEECS DB (the readiness unit's budget).
ENVIRONMENT_CLOSE_TIMEOUT_S = 120.0
ENVIRONMENT_OPEN_TIMEOUT_S = 600.0
#: Poll interval while the close waits.
_ENVIRONMENT_POLL_S = 1.0


@dataclass(frozen=True)
class QserverConfig:
    """Client-side addresses for one GEECS RE Manager."""

    control_addr: str
    info_addr: str
    doc_addr: str


def read_qserver_config() -> Optional[QserverConfig]:
    """The manager's addresses: the environment's, else config.ini's ``[qserver]``.

    ``QS_CLIENT_CONTROL_ADDR`` / ``QS_CLIENT_INFO_ADDR`` /
    ``QS_CLIENT_DOC_ADDR`` each override
    their field — how an experiment instance's scanner reaches its own
    manager while config.ini (one per account) names the main one.  With
    no config.ini ``[qserver]``, all three must be set.

    config.ini keys: ``host`` (required — the worker machine) plus optional
    full overrides ``control_addr`` (``tcp://host:60615``), ``info_addr``
    (``tcp://host:60625``), and ``doc_addr`` (``host:5568``).  Defaults are
    derived from ``host`` with the deployment-standard ports.

    Returns
    -------
    QserverConfig or None
        ``None`` when neither source names a manager — clients then run
        with the stub client (submission disabled, everything else works).
    """
    env = [os.environ.get(key, "").strip() for key in _ENV_KEYS]
    from_file = _read_qserver_section()
    if from_file is None:
        if all(env):
            return QserverConfig(*env)
        if any(env):
            logger.warning(
                "%s set without the others and no config.ini [qserver] — "
                "set all three, or none",
                ", ".join(k for k, v in zip(_ENV_KEYS, env) if v),
            )
        return None
    control, info, doc = (
        override or default
        for override, default in zip(
            env, (from_file.control_addr, from_file.info_addr, from_file.doc_addr)
        )
    )
    return QserverConfig(control_addr=control, info_addr=info, doc_addr=doc)


def _read_qserver_section() -> Optional[QserverConfig]:
    """config.ini's ``[qserver]`` alone; ``None`` when absent or empty."""
    import configparser

    path = _USER_CONFIG_PATH.expanduser()
    if not path.exists():
        return None
    parser = configparser.ConfigParser()
    try:
        parser.read(path)
    except (OSError, configparser.Error) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None
    if not parser.has_section("qserver"):
        return None
    host = parser.get("qserver", "host", fallback="").strip()
    control = parser.get("qserver", "control_addr", fallback="").strip()
    info = parser.get("qserver", "info_addr", fallback="").strip()
    doc = parser.get("qserver", "doc_addr", fallback="").strip()
    if not host and not control:
        logger.warning("[qserver] section present but no host/control_addr set")
        return None
    return QserverConfig(
        control_addr=control or f"tcp://{host}:{_CONTROL_PORT}",
        info_addr=info or f"tcp://{host}:{_INFO_PORT}",
        doc_addr=doc or f"{host}:{_DOC_PORT}",
    )


@dataclass(frozen=True)
class QueueStatus:
    """One poll's snapshot of the manager, client-shaped.

    ``connected=False`` means the manager did not answer — every other
    field is then meaningless and ``detail`` says why.  ``re_state`` is the
    worker RunEngine state string (``idle`` / ``running`` / ``paused`` /
    ``None`` while the worker environment is closed).
    """

    connected: bool = False
    re_state: Optional[str] = None
    manager_state: Optional[str] = None
    worker_exists: bool = False
    items_in_queue: int = 0
    running_item_uid: Optional[str] = None
    detail: str = ""
    #: The manager's ``worker_environment_state`` (``closed`` /
    #: ``initializing`` / ``idle`` / ``executing_plan`` / ``closing`` …) —
    #: read by the readiness verdict to tell "still opening" from "closed".
    worker_environment_state: Optional[str] = None


def queue_status_from_manager(raw: Mapping[str, Any]) -> QueueStatus:
    """Map the manager's raw ``status`` payload to a :class:`QueueStatus`.

    The one mapping for every transport (``REManagerAPI`` in
    :class:`ZmqQueueClient`, ``zmq_single_request`` in the readiness entry
    point), so the fields the readiness verdict reads cannot drift.
    """
    return QueueStatus(
        connected=True,
        re_state=raw.get("re_state"),
        manager_state=raw.get("manager_state"),
        worker_exists=bool(raw.get("worker_environment_exists")),
        items_in_queue=int(raw.get("items_in_queue") or 0),
        running_item_uid=raw.get("running_item_uid") or None,
        detail="",
        worker_environment_state=raw.get("worker_environment_state"),
    )


@dataclass(frozen=True)
class ReadinessVerdict:
    """Whether the manager can run the GEECS plans — the ONE definition.

    ``state`` is one of ``ready``, ``unreachable``, ``environment_opening``,
    ``environment_closed``, ``plans_unknown``, ``plans_empty``,
    ``plan_missing``; ``detail`` is the operator-facing sentence, naming
    the recovery gesture where there is one.  ``ready`` is true only for
    ``state == "ready"``.
    """

    ready: bool
    state: str
    detail: str
    allowed_plans: tuple[str, ...] = ()


#: Manager / worker-environment states in which the environment is being
#: created: not ready *yet*, and not a state any recovery gesture should
#: interrupt (restarting the readiness unit kills the open in flight).
_OPENING_MANAGER_STATE = "creating_environment"
#: The manager with its queue started — taking the first item or running
#: one: ``queue_start`` answers busy, an added item waits behind and runs
#: on its own.
_QUEUE_STARTED_MANAGER_STATES = ("starting_queue", "executing_queue")
_OPENING_ENV_STATE = "initializing"


def readiness_verdict(
    status: QueueStatus,
    plans_allowed: Mapping[str, Any] | Sequence[str] | None,
    expected_plans: str | Sequence[str] | None = None,
) -> ReadinessVerdict:
    """Pure readiness verdict over a status snapshot and a plan list.

    Ready ⇔ the manager answered ∧ its worker environment exists ∧ the
    plan list was answered ∧ it is non-empty ∧ every expected plan is in
    it.  An **unanswered** plan list (``None``) is ``plans_unknown`` —
    never ready: a manager that answers ``status`` but not
    ``plans_allowed`` cannot be trusted to run anything.  An environment
    that is being *created* (``manager_state == "creating_environment"``,
    or one that exists but is still ``initializing``) is
    ``environment_opening`` — not ready yet, but the "closed" recovery
    advice would be wrong: the readiness unit (or a hand ``environment
    open``) is already importing the startup profile, which takes minutes
    with the optimize stack, and restarting the unit would kill that open.
    Shared by the ``worker_ready`` pre-submit check and the
    ``geecs-qserver-ready`` service-start assertion (and any probe
    script) so "ready" is defined exactly once.

    Parameters
    ----------
    status :
        A :class:`QueueStatus` (``connected=False`` → unreachable).
    plans_allowed :
        The manager's ``plans_allowed`` mapping (or just its names), or
        ``None`` when the list could not be read.
    expected_plans :
        Plan name(s) that must be present; ``None`` requires only a
        non-empty list.

    Returns
    -------
    ReadinessVerdict
        The verdict, with ``allowed_plans`` sorted when the list answered.
    """
    if not status.connected:
        return ReadinessVerdict(
            False,
            "unreachable",
            f"manager unreachable ({status.detail or 'no answer'})",
        )
    if status.manager_state == _OPENING_MANAGER_STATE or (
        status.worker_exists and status.worker_environment_state == _OPENING_ENV_STATE
    ):
        return ReadinessVerdict(
            False,
            "environment_opening",
            "The queueserver worker environment is being opened (the readiness "
            "unit after a manager start, or a hand `environment open`) — the "
            "startup profile is still importing, which takes minutes with the "
            "optimize stack. Retry shortly; do not restart geecs-qserver-ready "
            "meanwhile, that would kill the open in flight.",
        )
    if not status.worker_exists:
        return ReadinessVerdict(
            False,
            "environment_closed",
            "The queueserver worker environment is closed: the RE Manager answers "
            "but knows no plans, so every submission would be refused as 'not in "
            "the list of allowed plans'. Open it on the worker host — `systemctl "
            "restart geecs-qserver-ready` (the readiness unit) or `qserver "
            "environment open` — then resubmit.",
        )
    if plans_allowed is None:
        return ReadinessVerdict(
            False,
            "plans_unknown",
            "The RE Manager answered but its allowed-plans list could not be read — "
            "readiness cannot be confirmed; check the manager journal.",
        )
    allowed = tuple(sorted(plans_allowed))
    if not allowed:
        return ReadinessVerdict(
            False,
            "plans_empty",
            "The RE Manager lists no allowed plans although its worker environment "
            "exists — its download of the plan list from the worker timed out "
            "(GEECS-Plugins#838), the startup profile registered nothing (import "
            "error?), or the permissions file allows nothing. On the worker host "
            "`systemctl restart geecs-qserver-ready` restores the lists from the "
            "worker's on-disk copy (`permissions_reload`, restore_plans_devices) "
            "without restarting the manager; see GeecsBluesky/qserver/README.md, "
            "Troubleshooting.",
            allowed,
        )
    expected = (
        [expected_plans]
        if isinstance(expected_plans, str)
        else list(expected_plans or ())
    )
    missing = [name for name in expected if name not in allowed]
    if missing:
        return ReadinessVerdict(
            False,
            "plan_missing",
            f"The RE Manager does not list {', '.join(missing)} among the plans this "
            f"client may submit (listed: {', '.join(allowed)}). The worker's startup "
            "profile did not register it, or the permissions file excludes it — see "
            "GeecsBluesky/qserver/README.md, Troubleshooting.",
            allowed,
        )
    return ReadinessVerdict(True, "ready", "", allowed)


def readiness_from_reads(
    status: QueueStatus,
    read_plans: Callable[[], Mapping[str, Any] | Sequence[str] | None],
    expected_plans: str | Sequence[str] | None = None,
) -> ReadinessVerdict:
    """:func:`readiness_verdict` over a status snapshot and a *deferred* plan read.

    The one assembly of "status → plan list only if the environment exists
    → verdict", shared by :meth:`ZmqQueueClient.readiness`, the
    ``worker_ready`` pre-submit check and ``geecs-qserver-ensure-ready``
    (each brings its own transport; none re-derives the sequence).  The
    plan list is read only when the manager answered and its environment
    exists (a closed manager knows no plans — the read would be a wasted
    round trip); a read that raises or returns ``None`` is
    ``plans_unknown``.

    Parameters
    ----------
    status :
        The status snapshot already read.
    read_plans :
        Zero-argument callable returning the ``plans_allowed`` mapping (or
        its names), or ``None`` when unanswered; exceptions are caught
        and logged.
    expected_plans :
        As for :func:`readiness_verdict`.
    """
    plans: Mapping[str, Any] | Sequence[str] | None = None
    if status.connected and status.worker_exists:
        try:
            plans = read_plans()
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            logger.warning("plans_allowed read failed: %s", exc)
            plans = None
    return readiness_verdict(status, plans, expected_plans)


@dataclass(frozen=True)
class SubmitResult:
    """Outcome of a queue submission attempt.

    ``ok=False`` with non-empty ``pending_items`` means the queue already
    held items (typically a failed item returned to the front) and
    nothing was submitted: the caller surfaces them and
    retries with ``clear_pending=True`` once the operator agrees.
    """

    ok: bool
    message: str = ""
    item_uid: Optional[str] = None
    pending_items: list[dict] = field(default_factory=list)


@runtime_checkable
class QueueClient(Protocol):
    """What a GEECS client needs from a RE Manager (all methods block).

    The one client protocol.  ``info_addr`` / ``doc_addr`` carry the manager's
    console-output and document stream addresses (``None`` when
    unconfigured) so stream consumers build from the same configuration.
    """

    info_addr: Optional[str]
    doc_addr: Optional[str]

    def status(self) -> QueueStatus:
        """Return the manager snapshot. Never raises."""
        ...

    def submit_plan(
        self,
        name: str,
        *,
        args: Sequence[Any] = (),
        kwargs: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        append: bool = False,
    ) -> SubmitResult:
        """Queue the plan *name* with *args* / *kwargs* and start the queue.

        Devices are named (``"UC_Amp4_IR_input"``, ``"U_S1H.current"``):
        the manager resolves them against the worker namespace.  *name*
        must be one of :data:`~geecs_bluesky.plan_names.GEECS_PLAN_NAMES`.
        *append* adds behind waiting items while the queue is started; in a
        stopped queue waiting items still refuse (``pending_items``).
        """
        ...

    def submit_preset(
        self,
        preset: Any,
        *,
        catalog: Optional[Mapping[str, Any]] = None,
        md: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        resolver: ConfigsRepoResolver | None = None,
        append: bool = False,
    ) -> SubmitResult:
        """Expand a :class:`geecs_schemas.Preset` and queue it (:func:`~.presets.expand_preset`).

        *md* is extra run metadata — the client-stamped ``SubmissionRecord``
        JSON under ``{"geecs": {"submission": ...}}``. Optimize presets require
        *resolver* to resolve their config defaults and required devices.
        """
        ...

    def request_pause(self) -> tuple[bool, str]:
        """Deferred-pause the running plan. Returns ``(ok, message)``."""
        ...

    def request_resume(self) -> tuple[bool, str]:
        """Resume a paused plan. Returns ``(ok, message)``."""
        ...

    def stop_scan(self) -> tuple[bool, str]:
        """Gracefully stop: from paused directly, from running via pause."""
        ...

    def queue_items(self) -> list[dict]:
        """Return the queued items (front first); raises on failure."""
        ...

    def history_items(self) -> list[dict]:
        """Return the manager's item history; raises on failure."""
        ...

    def running_item(self) -> Optional[dict]:
        """Return the currently running item (``None`` when idle); raises on failure.

        The item dict carries the manager's shape — notably ``user`` (the
        submitted-as identity), the basis of client-side ownership
        etiquette (a client should not stop another client's scan without
        an explicit force).
        """
        ...

    def clear_queue(self) -> tuple[bool, str]:
        """Remove every queued item. Returns ``(ok, message)``.

        The explicit recovery verb for the failed-item-at-front trap —
        deliberately separate from submission (``submit_scan`` never
        clears implicitly; see ``clear_pending``).
        """
        ...

    def remove_item(self, uid: str) -> tuple[bool, str]:
        """Remove one WAITING item by uid; the running item is never removed.

        A uid that is not waiting is refused (``(False, message)``); a
        manager failure raises, like the reads.
        """
        ...

    def environment_close(
        self, *, timeout: float = ENVIRONMENT_CLOSE_TIMEOUT_S
    ) -> tuple[bool, str]:
        """Close the worker environment and wait until it is closed; ``(ok, message)``.

        No idle check of its own: the caller decides when a close is safe
        (the scanner's reopen holds its lock and requires idle and empty).
        """
        ...

    def environment_open(
        self, *, timeout: float = ENVIRONMENT_OPEN_TIMEOUT_S
    ) -> tuple[bool, str]:
        """Open the worker environment and wait until the manager is ready; ``(ok, message)``.

        Ready is :func:`readiness_verdict`'s: the plan list too, not the
        environment alone. An open that settles back to closed (the startup
        profile failed to import) is ``(False, ...)`` naming the worker's journal.
        """
        ...

    def queue_start(self) -> tuple[bool, str]:
        """Start the queue (its waiting items run in order); ``(ok, message)``."""
        ...

    def allowed_plan_names(self) -> list[str]:
        """Return the plan names the manager will accept from this client.

        Empty while the worker environment is closed (the manager knows
        no plans until it opens); raises on failure.
        """
        ...

    def allowed_device_names(self) -> list[str]:
        """Return every device reference the manager resolves (``U_S1H``, ``U_S1H.current``).

        The worker namespace's device tree flattened to dotted names; empty
        while the environment is closed; raises on failure.
        """
        ...

    def close(self) -> None:
        """Release the manager connection (idempotent; no-op when unopened)."""
        ...

    def readiness(
        self, expected_plans: str | Sequence[str] | None = None
    ) -> ReadinessVerdict:
        """:func:`readiness_verdict` over a live ``status()`` + plan list.

        Never raises: an unreadable plan list yields ``plans_unknown``.
        """
        ...


_STUB_MESSAGE = (
    "no queueserver configured — add a [qserver] section (host = <worker>) "
    "to ~/.config/geecs_python_api/config.ini"
)


class StubQueueClient:
    """The offline default: disconnected status, every verb refuses clearly."""

    info_addr: Optional[str] = None
    doc_addr: Optional[str] = None

    def status(self) -> QueueStatus:
        """Return a disconnected snapshot naming the missing config."""
        return QueueStatus(connected=False, detail=_STUB_MESSAGE)

    def submit_plan(
        self,
        name: str,
        *,
        args: Sequence[Any] = (),
        kwargs: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        append: bool = False,
    ) -> SubmitResult:
        """Refuse with the missing-config message."""
        return SubmitResult(ok=False, message=_STUB_MESSAGE)

    def submit_preset(
        self,
        preset: Any,
        *,
        catalog: Optional[Mapping[str, Any]] = None,
        md: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        resolver: ConfigsRepoResolver | None = None,
        append: bool = False,
    ) -> SubmitResult:
        """Refuse with the missing-config message."""
        return SubmitResult(ok=False, message=_STUB_MESSAGE)

    def request_pause(self) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def request_resume(self) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def stop_scan(self) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def queue_items(self) -> list[dict]:
        """Refuse with the missing-config message."""
        raise RuntimeError(_STUB_MESSAGE)

    def history_items(self) -> list[dict]:
        """Refuse with the missing-config message."""
        raise RuntimeError(_STUB_MESSAGE)

    def running_item(self) -> Optional[dict]:
        """Refuse with the missing-config message."""
        raise RuntimeError(_STUB_MESSAGE)

    def remove_item(self, uid: str) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def clear_queue(self) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def environment_close(
        self, *, timeout: float = ENVIRONMENT_CLOSE_TIMEOUT_S
    ) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def environment_open(
        self, *, timeout: float = ENVIRONMENT_OPEN_TIMEOUT_S
    ) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def queue_start(self) -> tuple[bool, str]:
        """Refuse with the missing-config message."""
        return False, _STUB_MESSAGE

    def allowed_plan_names(self) -> list[str]:
        """Refuse with the missing-config message."""
        raise RuntimeError(_STUB_MESSAGE)

    def allowed_device_names(self) -> list[str]:
        """Refuse with the missing-config message."""
        raise RuntimeError(_STUB_MESSAGE)

    def close(self) -> None:
        """Nothing to release."""

    def readiness(
        self, expected_plans: str | Sequence[str] | None = None
    ) -> ReadinessVerdict:
        """Unreachable, naming the missing config."""
        return readiness_verdict(self.status(), None, expected_plans)


class ZmqQueueClient:
    """The real manager client over the 0MQ control socket.

    One :class:`bluesky_queueserver_api.zmq.REManagerAPI` is created lazily
    on first use and reused (it is thread-safe for this usage: a status
    poller plus one-at-a-time verb calls).  All ``bluesky_queueserver_api``
    imports live inside methods — the module must import without the
    ``qs-client`` extra installed.

    Parameters
    ----------
    config : QserverConfig
        The manager addresses (see :func:`read_qserver_config`).
    user : str
        Submitted-as identity recorded by the manager on every queue item.
    """

    def __init__(self, config: QserverConfig, *, user: str = "geecs-qs-client") -> None:
        self._config = config
        self._user = user
        self._api: Any = None
        # A status poller's first call and an early worker-thread verb can
        # race the lazy init; without the lock the loser's REManagerAPI (and
        # its zmq receive thread) would leak for the process lifetime.
        self._api_lock = threading.Lock()

    @property
    def info_addr(self) -> Optional[str]:
        """The manager's console-output stream address."""
        return self._config.info_addr

    @property
    def doc_addr(self) -> Optional[str]:
        """The document stream's out-port address."""
        return self._config.doc_addr

    # -- plumbing -----------------------------------------------------------

    def _manager(self) -> Any:
        """Return the cached ``REManagerAPI``, creating it on first use."""
        with self._api_lock:
            if self._api is None:
                from bluesky_queueserver_api.zmq import REManagerAPI

                self._api = REManagerAPI(
                    zmq_control_addr=self._config.control_addr,
                    zmq_info_addr=self._config.info_addr,
                    timeout_recv=_RECV_TIMEOUT_S,
                )
            return self._api

    # -- protocol -----------------------------------------------------------

    def status(self) -> QueueStatus:
        """Return the manager snapshot; a failed request reads as disconnected."""
        try:
            raw = self._manager().status()
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            return QueueStatus(connected=False, detail=str(exc))
        return queue_status_from_manager(raw)

    def _submit_item(
        self,
        plan_name: str,
        args: list,
        *,
        clear_pending: bool,
        kwargs: Optional[dict] = None,
        append: bool = False,
    ) -> SubmitResult:
        """Shared add-and-start with the failed-item-at-front guard.

        The add and the start are separate manager calls with separate
        failure handling: a start failure after a
        successful add must never report plain "failed" while the item
        sits queued and runs later on its own — the item is best-effort
        removed, and when even that fails the message says exactly what
        remains queued.  The one start refusal that is not a failure: the
        manager's queue is already started (``starting_queue`` or
        ``executing_queue``), so the item waits behind the running one and
        the add is the success.
        """
        from bluesky_queueserver_api import BPlan

        api = self._manager()
        try:
            queue = api.queue_get()
            pending = list(queue.get("items") or [])
            # Behind a started queue nothing failed sits at the front; a
            # stopped queue keeps the refusal.  The state is a second request,
            # so a plan failing in between leaves the same window the busy
            # start below has.
            appending = (
                append
                and bool(pending)
                and self.status().manager_state in _QUEUE_STARTED_MANAGER_STATES
            )
            if pending and not (clear_pending or appending):
                return SubmitResult(
                    ok=False,
                    message=(
                        f"{len(pending)} item(s) already queued (a failed "
                        "item returns to the queue front) — clear before "
                        "resubmitting"
                    ),
                    pending_items=pending,
                )
            if pending and not appending:
                api.queue_clear()
            item = BPlan(plan_name, *args, **(kwargs or {}))
            response = api.item_add(item, user=self._user)
            item_uid = (response.get("item") or {}).get("item_uid")
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            return SubmitResult(ok=False, message=str(exc))
        try:
            api.queue_start()
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            # A started queue answers "RE Manager is busy": the item waits
            # behind the running one — the queued-next the caller asked for,
            # not a refusal.  Only a queue that is genuinely stopped
            # gets the item removed again.  The state is a second request: a
            # plan that ends in between lands on the removal path below,
            # whose messages still say what remains queued.
            if self.status().manager_state in _QUEUE_STARTED_MANAGER_STATES:
                return SubmitResult(
                    ok=True, message="queued behind the running item", item_uid=item_uid
                )
            try:
                if item_uid:
                    api.item_remove(uid=item_uid)
                removed = bool(item_uid)
            except Exception:  # noqa: BLE001 — manager call, error reply
                removed = False
            if removed:
                return SubmitResult(
                    ok=False,
                    message=(
                        f"queue start refused ({exc}) — the item was "
                        "removed again; nothing will run"
                    ),
                )
            return SubmitResult(
                ok=False,
                message=(
                    f"queue start refused ({exc}) and the item could NOT "
                    f"be removed — {plan_name} (uid {item_uid}) REMAINS "
                    "queued and will run when the queue next starts; "
                    "clear the queue if that is not intended"
                ),
                item_uid=item_uid,
            )
        return SubmitResult(ok=True, message="queued", item_uid=item_uid)

    def submit_plan(
        self,
        name: str,
        *,
        args: Sequence[Any] = (),
        kwargs: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        append: bool = False,
    ) -> SubmitResult:
        """Queue one plan item; refuse a name the worker does not register."""
        if name not in GEECS_PLAN_NAMES:
            return SubmitResult(
                ok=False,
                message=(
                    f"{name!r} is not a plan the worker registers "
                    f"({', '.join(GEECS_PLAN_NAMES)})"
                ),
            )
        return self._submit_item(
            name,
            list(args),
            kwargs=dict(kwargs or {}),
            clear_pending=clear_pending,
            append=append,
        )

    def submit_preset(
        self,
        preset: Any,
        *,
        catalog: Optional[Mapping[str, Any]] = None,
        md: Optional[Mapping[str, Any]] = None,
        clear_pending: bool = False,
        resolver: ConfigsRepoResolver | None = None,
        append: bool = False,
    ) -> SubmitResult:
        """Expand the preset and queue it; an expansion refusal is the message."""
        from geecs_bluesky.exceptions import GeecsConfigurationError
        from geecs_bluesky.qs_client.presets import expand_against_tree

        try:
            item = expand_against_tree(
                preset,
                self.allowed_device_names,
                catalog=catalog,
                md=md,
                resolver=resolver,
            )
        except GeecsConfigurationError as exc:
            return SubmitResult(ok=False, message=str(exc))
        if item.left_out:
            logger.warning(
                "%s not in the worker's device tree and not required — left out of this scan",
                ", ".join(item.left_out),
            )
        return self.submit_plan(
            item.name,
            args=item.args,
            kwargs=item.kwargs,
            clear_pending=clear_pending,
            append=append,
        )

    def request_pause(self) -> tuple[bool, str]:
        """Deferred pause (the stock verb; hard pause replays — never default it)."""
        try:
            self._manager().re_pause(option="deferred")
            return True, "pause requested"
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            return False, str(exc)

    def request_resume(self) -> tuple[bool, str]:
        """Resume from the paused state (replays nothing on the deferred verb)."""
        try:
            self._manager().re_resume()
            return True, "resumed"
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            return False, str(exc)

    def stop_scan(self) -> tuple[bool, str]:
        """Gracefully stop the current plan, preserving partial data.

        From ``paused``: ``re_stop`` directly (the live-verified
        stop-from-paused path).  From ``running``:
        the manager only accepts stop while paused, so this sequences
        deferred-pause → wait for ``paused`` → ``re_stop``.  The wait is
        bounded but long (a deferred pause waits out an in-flight blocking
        move; a shot gate's hold passes a checkpoint every second, so it
        lands there).  Also stops the queue so no follow-on item auto-starts.
        """
        api = self._manager()
        try:
            api.queue_stop()
        except Exception:  # queue may be empty/stopped already — irrelevant  # noqa: BLE001 — manager call, error reply
            logger.debug("queue_stop refused (ignored)", exc_info=True)
        try:
            state = self.status()
            if not state.connected:
                return False, f"manager unreachable: {state.detail}"
            if state.re_state == "paused":
                api.re_stop()
                return True, "stop requested (from paused)"
            if state.re_state != "running":
                return False, f"nothing to stop (RE state: {state.re_state})"
            api.re_pause(option="deferred")
            deadline = time.monotonic() + _STOP_PAUSE_TIMEOUT_S
            while time.monotonic() < deadline:
                st = self.status()
                if st.connected and st.re_state == "paused":
                    api.re_stop()
                    return True, "stop requested (paused, then stopped)"
                if st.connected and st.re_state == "idle":
                    # The plan finished on its own while we waited.
                    return True, "scan already finished"
                time.sleep(0.5)
            return False, (
                "pause did not land within "
                f"{_STOP_PAUSE_TIMEOUT_S:.0f} s — scan still running"
            )
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            return False, str(exc)

    def queue_items(self) -> list[dict]:
        """Return the queued items, front first (read-only; raises on failure)."""
        return list(self._manager().queue_get().get("items") or [])

    def history_items(self) -> list[dict]:
        """Return the manager's item history (read-only; raises on failure)."""
        return list(self._manager().history_get().get("items") or [])

    def running_item(self) -> Optional[dict]:
        """Return the running item from ``queue_get`` (read-only; raises on failure).

        The manager reports the in-flight item beside the queue —
        ``running_item`` is ``{}`` while idle, mapped to ``None`` here.
        """
        raw = self._manager().queue_get().get("running_item") or None
        return dict(raw) if raw else None

    def remove_item(self, uid: str) -> tuple[bool, str]:
        """Remove one waiting item; a uid not waiting (the running one) is refused.

        A refusal is ``(False, message)``; a manager failure raises.
        """
        api = self._manager()
        waiting = [i.get("item_uid") for i in api.queue_get().get("items") or []]
        if uid not in waiting:
            return False, f"{uid} is not waiting in the queue"
        api.item_remove(uid=uid)
        return True, "removed"

    def clear_queue(self) -> tuple[bool, str]:
        """Remove every queued item (the explicit recovery verb)."""
        return self._call_verb("queue_clear", "queue cleared")

    def _call_verb(self, verb: str, done: str) -> tuple[bool, str]:
        """One argument-less manager verb by name: ``(True, done)``, or ``(False, the error)``."""
        try:
            getattr(self._manager(), verb)()
        except Exception as exc:  # noqa: BLE001 — manager call, error reply
            return False, str(exc)
        return True, done

    #: The pause between polls while an environment verb waits (a seam tests set to 0).
    _environment_poll_s = _ENVIRONMENT_POLL_S

    def _wait(
        self, settled: Callable[[QueueStatus], Optional[str]], timeout: float, what: str
    ) -> tuple[bool, str]:
        """Poll ``status`` until *settled* answers ``""`` (done) or a reason (failed), or the deadline."""
        deadline = time.monotonic() + timeout
        last = QueueStatus()
        while True:
            last = self.status()
            if last.connected:
                verdict = settled(last)
                if verdict is not None:
                    return (verdict == "", verdict or f"{what}: done")
            if time.monotonic() >= deadline:
                return False, (
                    f"{what}: not settled within {timeout:.0f} s "
                    f"(manager_state={last.manager_state!r}, "
                    f"worker_environment_state={last.worker_environment_state!r}"
                    f"{', ' + last.detail if last.detail else ''})"
                )
            time.sleep(self._environment_poll_s)

    def environment_close(
        self, *, timeout: float = ENVIRONMENT_CLOSE_TIMEOUT_S
    ) -> tuple[bool, str]:
        """Close the worker environment, then wait for the manager idle with none."""
        ok, why = self._call_verb("environment_close", "")
        if not ok:
            return False, f"environment close refused: {why}"

        def closed(st: QueueStatus) -> Optional[str]:
            return "" if not st.worker_exists and st.manager_state == "idle" else None

        return self._wait(closed, timeout, "environment close")

    def environment_open(
        self, *, timeout: float = ENVIRONMENT_OPEN_TIMEOUT_S
    ) -> tuple[bool, str]:
        """Open the worker environment and wait until the manager is ready: the readiness unit's own rule.

        :func:`~geecs_bluesky.qs_client.ready.ensure_ready` over the
        readiness unit's own transport to this client's control address (one
        bounded request per call, the restore given its longer budget): open
        when closed, wait the open out (one that collapses names the startup
        profile), then the plan list settled and, if its download timed out,
        restored once from the worker's copy on disk (GEECS-Plugins#838). An
        environment that reads up with an empty plan list would refuse every
        submission.

        Then the lists are loaded from that copy whatever the rule found: a
        manager that had an environment before keeps its old lists until its
        download lands (for good when it times out), and the old plan list
        already satisfies the rule, so a device added since would be missing.
        """
        from geecs_bluesky.qs_client import ready

        try:
            request = ready.zmq_request(self._config.control_addr)
            ready.ensure_ready(request, timeout_s=timeout, log=logger.info)
        except ready.NotReady as exc:
            return False, str(exc)
        try:
            ready.restore_lists(request)
        except ready.NotReady as exc:
            return False, f"the environment is open, but its plan and device lists could not be loaded, so they may be the previous ones: {exc}"  # fmt: skip
        return True, "environment open: ready"

    def queue_start(self) -> tuple[bool, str]:
        """Start the queue."""
        return self._call_verb("queue_start", "queue started")

    def allowed_plan_names(self) -> list[str]:
        """The manager's ``plans_allowed`` for this client's user group.

        The manager serves the list from the worker environment: closed
        environment → empty list, and every ``queue add`` then fails with
        "Plan ... is not in the list of allowed plans" whatever the name.
        ``submit_preflight``'s ``worker_ready`` check reads this
        so that failure is named before queueing.
        """
        api = self._manager()
        response = api.plans_allowed()
        return sorted((response.get("plans_allowed") or {}).keys())

    def allowed_device_names(self) -> list[str]:
        """The manager's ``devices_allowed`` tree as sorted dotted names.

        The manager does not refuse an unknown device string in a queue
        item (it reaches the plan as a string), so the pre-submit preflight
        checks every reference here.
        """
        api = self._manager()
        response = api.devices_allowed()
        return sorted(flatten_device_tree(response.get("devices_allowed") or {}))

    def readiness(
        self, expected_plans: str | Sequence[str] | None = None
    ) -> ReadinessVerdict:
        """The shared verdict over one status poll and one plan-list read."""
        return readiness_from_reads(
            self.status(), self.allowed_plan_names, expected_plans
        )

    def close(self) -> None:
        """Close the cached ``REManagerAPI`` (and its zmq thread), if any."""
        with self._api_lock:
            api, self._api = self._api, None
        if api is not None:
            try:
                api.close()
            except Exception as exc:  # noqa: BLE001 — best-effort release
                logger.debug("REManagerAPI close failed: %s", exc)


def flatten_device_tree(tree: Mapping[str, Any], prefix: str = "") -> list[str]:
    """``{name: {"components": {...}}}`` → every dotted reference in the tree."""
    names: list[str] = []
    for name, info in tree.items():
        full = f"{prefix}{name}"
        names.append(full)
        components = (info or {}).get("components") or {}
        names.extend(flatten_device_tree(components, prefix=full + "."))
    return names


def make_queue_client(
    experiment: str = "", *, user: str = "geecs-qs-client"
) -> QueueClient:
    """Build the configured client, or the stub when no ``[qserver]`` exists.

    Parameters
    ----------
    experiment : str, optional
        The selected experiment.  Currently informational — one manager
        serves one experiment by deployment contract (``QS_EXPERIMENT``),
        and the ``[qserver]`` config names that manager; a mismatch
        surfaces as the worker refusing the request's names at validation.
    user : str
        Submitted-as identity the manager records on every queue item
        (e.g. ``"geecs-scanner"``, ``"osprey-htu-assistant"``).

    Returns
    -------
    QueueClient
        Ready to use; unconfigured installs get the stub client (every
        verb refuses with the missing-config message, stream addresses
        ``None``).
    """
    config = read_qserver_config()
    if config is None:
        return StubQueueClient()
    return ZmqQueueClient(config, user=user)
