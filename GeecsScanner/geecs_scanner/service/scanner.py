"""The scanner's verbs, over an injected queue client and configs resolver.

Every method blocks (the client is 0MQ request/reply).  The **verbs**
(submit, pause, resume, stop, clear) hold one lock — one write at a time —
and the reads do not: the client is documented thread-safe for "a status
poller plus one-at-a-time verb calls", and a graceful stop can take up to
two minutes (deferred pause, then stop), during which every page's status
poll must keep answering.  The web layer runs these on FastAPI's
threadpool; tests call them directly with the demo backend.  Nothing here
knows about HTTP.

Policy the service enforces — the operator's, not an agent's (GEECS-MCP's
shot cap and "refuse if anything is queued" are agent posture and are
deliberately not here):

- **Preflight before queue.**  ``submit`` runs the same preflight the
  ``preflight`` verb exposes; a refusal is ``invalid_request``, a question
  the operator has not acknowledged is ``policy_refusal`` carrying
  ``needs_acknowledgement``, and each acknowledged check is stamped
  ``continued`` into the ``SubmissionRecord`` that rides with the run.
- **Idle-only items** (a manual move, an action, a calibration) refuse
  while a plan runs **or anything waits**: the queue is started, so an
  item added behind a running or waiting scan would run by itself the
  moment that scan ends.  The check and the add happen under the one lock.
- **Append behind a started queue only.**  ``append`` adds behind the
  waiting items while the queue is started; while it is stopped a failed
  item may sit at its front and an add would restart the queue and re-run
  it, so waiting items still refuse (``pending_items``).  ``remove_queued``
  removes one waiting item, never the running one; ``start_queue`` runs
  what waits in a stopped queue, front first.
- **Ownership** (who may stop whose scan) arrives with the operator
  registry (arc PR 5); until then every verb acts and ``force`` is
  recorded but changes nothing.
- **Pause is the manager's word.** ``StatusOut.re_state`` says ``paused``;
  the progress picture only says it after a failed-move line, until the
  next row proves the resume.
"""

from __future__ import annotations


import logging
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Optional

from geecs_schemas import PreflightCheckResult, PreflightOutcome

from geecs_scanner.service.errors import ScannerError
from geecs_scanner.service.trajectory import TrajectoryOut
from geecs_scanner.service.models import (
    CalibrationDeviceOut,
    CalibrationIn,
    CalibrationOut,
    ConfigListOut,
    ConsoleLine,
    HealthOut,
    InterlocksOut,
    ScanTypesOut,
    InterlocksSwitchIn,
    ItemOut,
    MoveIn,
    OptimizationOut,
    OptimizerConfigOut,
    SetBestIn,
    PlanCallOut,
    PreflightOut,
    PreflightQuestionOut,
    ProgressOut,
    QueueOut,
    QueueRow,
    LoggedVariablesOut,
    ReadbackOut,
    ReopenIn,
    ReopenOut,
    SavePresetIn,
    SavePresetOut,
    SetupApplyIn,
    SetupDetailOut,
    SetupDiffOut,
    SetupDiffRow,
    SetupOut,
    ScanLogListIn,
    ScanLogListOut,
    ScanLogOut,
    ScanVariableOut,
    SettablesOut,
    StatusOut,
    SubmitIn,
    SubmitOut,
    ShotGateOut,
    TiledWriterOut,
    TriggerProfilePreflightIn,
    VerbIn,
    VerbOut,
)
from geecs_scanner.service.streams import StreamCache
from geecs_scanner.service.summaries import exit_word, summarize_item
from geecs_scanner.service import verdicts

logger = logging.getLogger("geecs_scanner.service")

#: The config kinds ``list_configs`` answers, and the resolver call each maps to.
CONFIG_KINDS: dict[str, str] = {
    "presets": "list_presets",
    "trigger_profiles": "list_trigger_profiles",
    "optimizer_configs": "list_optimizer_configs",
    "scan_variables": "scan_variable_catalog",
    "setups": "setups",
}

#: A preflight callable: ``(preset, experiment, client=, catalog=) -> PreflightReport``.
PreflightFn = Callable[..., Any]


def _default_preflight() -> PreflightFn:
    from geecs_bluesky.qs_client import run_submit_preflight

    return run_submit_preflight


class ScannerService:
    """The verbs, over one client, one resolver and one stream cache.

    Parameters
    ----------
    client : QueueClient
        The manager client (``geecs_bluesky.qs_client``), or a double.
    resolver : ConfigsRepoResolver-like
        Lists and resolves the experiment's configs.
    experiment : str
        The experiment this service serves (a site value, injected).
    identity : str
        What the manager records as ``user`` on every queue item.
    streams : StreamCache, optional
        The latest-run picture; a fresh unstarted cache when omitted.
    preflight : callable, optional
        The pre-submit checks; defaults to
        :func:`geecs_bluesky.qs_client.run_submit_preflight`.  The demo
        backend injects a fast one.
    portal_url : str, optional
        The Data Portal's base URL, for the run-page links; empty hides them.
    configurator_browser_url : str, optional
        The configurator as the browser reaches it: "Edit preset…" opens its
        embedded editor; empty hides the button.
    settables : SettablesSource, optional
        The movable panel's list of numeric settables; defaults to the
        GEECS DB beside the native device registry
        (:class:`~geecs_scanner.service.settables.DbSettables` over
        :class:`~geecs_scanner.service.native_settables.NativeSettables`).
    readback : ReadbackSource, optional
        Where a variable's live value comes from; defaults to the CA
        gateway, or a native axis's own IOC
        (:class:`~geecs_scanner.service.readback.CaReadback`).
    device_types : DbDeviceTypes-like, optional
        Each DB device's device type, the family a setup's hazard rules
        name (``by_device()``); defaults to the GEECS DB
        (:class:`~geecs_scanner.service.settables.DbDeviceTypes`).
    heartbeat_path : Path, optional
        The Tiled writer's ``heartbeat.json``; defaults to the one under
        ``GEECS_TILED_WRITER_STATE`` (the units' shared state directory).
        Read for the chip and ``/health`` only — never to gate a submit.
    shot_gates : ShotGateWatches, optional
        The read-only gate readers behind the "shot gate" chip
        (:mod:`~geecs_scanner.service.shot_gate`); default: one set for the
        process, started only when a profile names a gate.  The worker
        enforces the gate; this only shows it.
    interlocks : InterlockServer, optional
        The interlock server whose configuration the form's choice switches
        (:mod:`~geecs_scanner.service.interlocks`); default: none
        configured, the choice hidden.
    environment_stamp_path : Path, optional
        The worker's environment stamp (:mod:`geecs_bluesky.environment_stamp`:
        what it loaded at environment open), on this host. With it a submit
        reopens the environment first when the scan's configs changed since
        and nothing runs or waits, and the preflight judges
        ``worker_configs``; default: none, the check skipped.
    """

    def __init__(
        self,
        client: Any,
        resolver: Any,
        *,
        experiment: str,
        identity: str,
        streams: Optional[StreamCache] = None,
        preflight: Optional[PreflightFn] = None,
        version: str = "",
        portal_url: str = "",
        configurator_browser_url: str = "",
        settables: Any = None,
        readback: Any = None,
        heartbeat_path: Optional[Path] = None,
        scan_log_list: Any = None,
        logged_variables: Any = None,
        presets: Any = None,
        device_types: Any = None,
        shot_gates: Any = None,
        interlocks: Any = None,
        environment_stamp_path: Optional[Path] = None,
        scan_types: Any = None,
        gateway: Any = None,
    ) -> None:
        self.client = client
        self.resolver = resolver
        self.experiment = experiment
        self.identity = identity
        self.streams = streams or StreamCache()
        self.version = version
        #: Where the Data Portal answers (a site value, injected); "" hides the links.
        self.portal_url = portal_url.rstrip("/")
        #: The configurator as the browser reaches it (a site value): the preset panel's embedded editor; "" hides it.
        self.configurator_browser_url = configurator_browser_url.rstrip("/")
        self._preflight = preflight
        self._settables = settables
        self._readback = readback
        self._heartbeat_path = heartbeat_path
        if shot_gates is None:
            from geecs_scanner.service.shot_gate import ShotGateWatches

            shot_gates = ShotGateWatches()
        self._shot_gates = shot_gates
        self._scan_log_list = scan_log_list
        self._logged_variables = logged_variables
        #: The DB's device types (a setup's hazard confirms by family); see :meth:`_db_families`.
        self._device_types = device_types
        if presets is None:
            from geecs_scanner.service.preset_saver import NoConfigurator

            presets = NoConfigurator()
        #: Where "Save as preset" goes (the configurator; :mod:`.preset_saver`).
        self._presets = presets
        if interlocks is None:
            from geecs_scanner.service.interlocks import NoInterlockServer

            interlocks = NoInterlockServer()
        #: The interlock server the form's choice switches (:mod:`.interlocks`).
        self._interlocks = interlocks
        if scan_types is None:
            from geecs_scanner.service.scan_types import NoScanTypes

            scan_types = NoScanTypes()
        #: The form's scan types and the post of a typed run that ended (:mod:`.scan_types`).
        self._scan_types = scan_types
        self.streams.add_run_end_listener(scan_types.on_run_end)
        #: The CA gateway a reopen may restart (:mod:`.gateway`); built on first use.
        self._gateway = gateway
        self._stamp_path = environment_stamp_path
        self._lock = threading.Lock()
        #: Set while :meth:`reopen_environment` closes and reopens the environment.
        self._reopening = threading.Event()
        #: Counts reopens begun: a submit whose preflight straddled one is refused (it was judged on the old configs).
        self._reopen_generation = 0

    # ----------------------------------------------------- settables + readback

    def settables(self) -> SettablesOut:
        """Every numeric settable of the experiment, alias-first (the movable panel's list)."""
        return self._settables_source().settables()

    def _settables_source(self) -> Any:
        """The injected list, else the DB's beside the native registry's (built once, no I/O)."""
        if self._settables is None:
            from geecs_scanner.service.native_settables import NativeSettables
            from geecs_scanner.service.settables import DbSettables

            self._settables = DbSettables(
                self.experiment, native=NativeSettables(self.resolver, self.experiment)
            )
        return self._settables

    def _readback_source(self) -> Any:
        """The injected readback, else the CA one, told the native axes by the list's registry source."""
        if self._readback is None:
            from geecs_scanner.service.readback import CaReadback

            native = getattr(self._settables_source(), "native", None)
            self._readback = CaReadback(self.experiment, native=native)
        return self._readback

    # ------------------------------------------------------------ scan-log list

    def _scan_log(self) -> Any:
        # In memory unless the process injects the file store (__main__):
        # a service built in a test never reads or writes a home directory.
        if self._scan_log_list is None:
            from geecs_scanner.service.scan_log_list import MemoryListStore, ScanLogList

            self._scan_log_list = ScanLogList(MemoryListStore())
        return self._scan_log_list

    def scan_log_list(self) -> ScanLogListOut:
        """The shared scan-log list and its version."""
        return self._scan_log().get()

    def save_scan_log_list(self, body: ScanLogListIn) -> ScanLogListOut:
        """Replace the list; a stale *version* is a ``conflict`` carrying the current one."""
        return self._scan_log().put(body.variables, body.version)

    def logged_variables(self) -> LoggedVariablesOut:
        """Every variable of the experiment with its ``get='yes'`` flag (the picker)."""
        if self._logged_variables is None:
            from geecs_scanner.service.scan_log_list import DbLoggedVariables

            self._logged_variables = DbLoggedVariables(self.experiment)
        return self._logged_variables.logged_variables()

    async def readback(
        self, variable: str, *, units: str = "", word: bool = False
    ) -> ReadbackOut:
        """The live value of one ``Device:Variable`` — the readback, not the setpoint (``word``: as text, an enum's state).

        The service's one ``async`` method: it runs on the web app's event
        loop with ``/api/events``, so it takes no lock and reads no DB —
        *units* come from the caller (the page has them from ``/api/settables``).
        """
        from geecs_scanner.service.readback import parse_device_variable

        device, var = parse_device_variable(variable)
        return await self._readback_source().read(device, var, units=units, word=word)

    # ------------------------------------------------------------- reads

    def tiled_writer(self) -> TiledWriterOut:
        """The Tiled writer's heartbeat as a kit word — shown on the page, never a gate.

        One small file read, no lock, no manager call; a heartbeat that is
        missing or unreadable is ``degraded`` (runs keep spooling).
        """
        from geecs_scanner.service.writer_status import (
            default_heartbeat_path,
            read_writer_status,
        )

        if self._heartbeat_path is None:
            self._heartbeat_path = default_heartbeat_path()
        return read_writer_status(self._heartbeat_path)

    def shot_gate(self, trigger_profile: Optional[str] = None) -> ShotGateOut:
        """The gate of the profile the form submits under (empty: the default), for the chip.

        Reads the profile from the configs (no client lock, no manager
        call); a profile naming no gate, or none to tell, answers
        ``enabled: false`` with the reason, and an unreadable one
        ``unknown`` (it may name a gate) — never an error, since the page
        polls this.  Nothing here gates a submit: the worker holds every
        fire under a gated profile.
        """
        from geecs_core.exceptions import GeecsError

        from geecs_scanner.service.shot_gate import disabled, profile_gate, unreadable

        if not hasattr(self.resolver, "resolve_trigger_profile"):
            return disabled("this scanner reads no trigger profiles")
        try:
            name, spec = profile_gate(self.resolver, trigger_profile)
        except (GeecsError, ValueError, OSError) as exc:
            # A missing, malformed or invalid profile: shown as unknown, never
            # hidden — it may name a gate, and the worker will not load it.
            return unreadable(trigger_profile or "", exc)
        if not name:
            return disabled("no trigger profile chosen and no default")
        if spec is None:
            return disabled(f"trigger profile {name!r} names no shot gate")
        return self._shot_gates.status(spec, name)

    def scan_types(self) -> ScanTypesOut:
        """The scan types the form offers, from the logbook (never raises; no lock, no manager call)."""
        return self._scan_types.types()

    def interlocks(self) -> InterlocksOut:
        """The interlock server's running and saved configurations, for the form's choice (never raises).

        No lock, no manager call: one request to the interlock server. A
        server that does not answer is ``failed`` with the reason.
        """
        if not self._interlocks.enabled:
            return InterlocksOut(enabled=False, detail="no interlock server is configured for this scanner")  # fmt: skip
        try:
            configs = self._interlocks.configs()
        except ScannerError as exc:
            return InterlocksOut(enabled=True, state="failed", detail=exc.message)
        running = f"running: {configs.running}" if configs.running else "running: nothing loaded"  # fmt: skip
        return InterlocksOut(
            enabled=True,
            running=configs.running,
            saved=configs.saved,
            state="ok",
            detail=running,
        )

    def switch_interlocks(self, body: InterlocksSwitchIn) -> InterlocksOut:
        """Run *body.configuration* on the interlock server now; what it then runs.

        The operator's act from the form's choice (picked, then confirmed).
        The server's listing is read before the lock, so no HTTP round trip
        holds Stop or Pause behind it while a scan runs; the idle check and
        the switch then run under the one lock, so no scan is queued while
        the switch is decided. The same name as the running one switches nothing; a
        different one needs the operator and an idle manager with nothing
        waiting (a switch would otherwise change the interlocks of a scan
        that runs or waits). Refused or unreachable: raises, and the server
        keeps what it ran.
        """
        if not self._interlocks.enabled:
            raise ScannerError("invalid_request", "no interlock server is configured for this scanner")  # fmt: skip
        name = body.configuration.strip()
        if not name:
            raise ScannerError("invalid_request", "name the interlock configuration to run")  # fmt: skip
        current = self._interlocks.configs()
        if current.running != name:
            operator = (body.operator or "").strip() or None
            if not operator:
                raise ScannerError("invalid_request", f"switching the interlocks to {name!r} needs the operator's name")  # fmt: skip
            with self._lock:
                self._switch_interlocks(name, operator, current.running)
        return self.interlocks()

    def status(self) -> StatusOut:
        """One manager poll plus the readiness verdict (never raises)."""
        snap = self.client.status()
        verdict = self.client.readiness()
        reopening = self.reopening
        word, kit = verdicts.run_word(snap, verdict, reopening)
        # A verb that queues refuses a reopen first (_reopen_guard), then judges the poll.
        guard = verdicts.reopening_refusal() if reopening else None
        return StatusOut(
            connected=snap.connected,
            re_state=snap.re_state,
            manager_state=snap.manager_state,
            worker_exists=snap.worker_exists,
            worker_environment_state=snap.worker_environment_state,
            items_in_queue=snap.items_in_queue,
            running_item_uid=snap.running_item_uid,
            detail=snap.detail,
            readiness=verdict.state,
            readiness_detail=verdict.detail,
            experiment=self.experiment,
            identity=self.identity,
            tiled_writer=self.tiled_writer(),
            reopening=reopening,
            run_word=word,
            run_kit=kit,
            start_queue_blocker=verdicts.message(
                guard or verdicts.start_queue_refusal(snap, verdict)
            ),  # fmt: skip
            idle_blocker=verdicts.message(
                guard or verdicts.idle_refusal(snap, verdicts.IDLE_ONLY_ITEMS)
            ),  # fmt: skip
            reopen_blocker=verdicts.message(guard or verdicts.reopen_refusal(snap)),
            reopens=self._reopen_generation,
        )

    def trajectory(
        self, payload: dict[str, object], cancelled: threading.Event | None = None
    ) -> TrajectoryOut:
        """Calculate display coordinates without a manager or gateway call."""
        from geecs_schemas import Sweep
        from pydantic import ValidationError

        from .trajectory import preview

        try:
            sweep = Sweep.model_validate(payload)
        except ValidationError as exc:
            messages = [
                ".".join(map(str, error["loc"]))
                + ": "
                + error["msg"].removeprefix("Value error, ")
                for error in exc.errors(include_url=False, include_input=False)
            ]
            raise ScannerError("invalid_request", "; ".join(messages)) from exc
        return preview(sweep, cancelled)

    def health(self) -> HealthOut:
        """Liveness + the manager probe + the writer's word + version."""
        st = self.status()
        return HealthOut(
            ok=True,
            version=self.version,
            manager=st.connected,
            readiness=st.readiness,
            experiment=self.experiment,
            tiled_writer=st.tiled_writer,
        )

    def queue(self, history_limit: int = 10) -> QueueOut:
        """The running item, the waiting items front-first, recent history newest-first."""
        try:
            running = self.client.running_item()
            waiting = self.client.queue_items()
            history = self.client.history_items()
        except Exception as exc:
            raise ScannerError(
                "manager_unreachable", f"queue unavailable: {exc}"
            ) from exc
        run_row = _row(running, "running", "running") if running else None
        wait_rows = [
            _row(item, "queued", "queued", position=i + 1)
            for i, item in enumerate(waiting)
        ]
        done_rows = [_history_row(item) for item in reversed(history[-history_limit:])]
        head = "Running" if run_row else "Idle"
        summary = f"{head} · {len(wait_rows)} waiting · {len(history)} finished"
        return QueueOut(
            running=run_row, waiting=wait_rows, finished=done_rows, summary=summary
        )

    def list_configs(self, kind: str) -> ConfigListOut:
        """The names of one config kind (``presets``, ``trigger_profiles``, …)."""
        method = CONFIG_KINDS.get(kind)
        if method is None:
            raise ScannerError(
                "not_found", f"no config kind {kind!r}", kinds=sorted(CONFIG_KINDS)
            )
        try:
            if kind == "optimizer_configs":
                names, unavailable = self.resolver.optimizer_config_listing()
                return ConfigListOut(
                    kind=kind,
                    names=names,
                    unavailable=unavailable,
                    experiment=self.experiment,
                )
            result = getattr(self.resolver, method)()
        except Exception as exc:
            raise ScannerError(
                "internal_error", f"listing {kind} failed: {exc}"
            ) from exc
        if kind == "scan_variables":
            names = sorted(result.variables)
        elif kind == "setups":
            names = sorted(result)
        else:
            names = list(result)
        return ConfigListOut(kind=kind, names=names, experiment=self.experiment)

    def scan_variables(self) -> list[ScanVariableOut]:
        """The catalog as the variable picker lists it — pseudo entries scannable too.

        A pseudo entry has no single ``target`` (the worker binds it as a
        noun of its own, GEECS-Plugins#879); the picker shows its kind.
        """
        catalog = self._catalog()
        out: list[ScanVariableOut] = []
        for name, spec in sorted(catalog.items()):
            kind = str(getattr(spec, "kind", "?"))
            pseudo = kind == "pseudo"
            out.append(
                ScanVariableOut(
                    name=name,
                    kind=kind,
                    target=None if pseudo else str(getattr(spec, "target", "") or ""),
                )
            )
        return out

    def preset(self, name: str) -> dict[str, Any]:
        """One preset document, as JSON."""
        try:
            return self.resolver.resolve_preset(name).model_dump(mode="json")
        except Exception as exc:
            raise ScannerError("not_found", f"preset {name!r}: {exc}") from exc

    def devices(self) -> list[str]:
        """Every device reference the manager resolves (the add-device list)."""
        try:
            return sorted(self.client.allowed_device_names())
        except Exception as exc:
            raise ScannerError(
                "manager_unreachable", f"device list unavailable: {exc}"
            ) from exc

    def progress(self) -> ProgressOut:
        """The latest-run picture from the streams."""
        return ProgressOut.of(self.streams.snapshot())

    def console_since(self, seq: int) -> list[ConsoleLine]:
        """Console lines newer than *seq*."""
        return self.streams.console_since(seq)

    def scan_log(self, offset: int, folder: str) -> ScanLogOut:
        """The ``scan.log`` of *folder* from *offset* on (read-only; see :mod:`.scanlog`)."""
        from geecs_scanner.service.scanlog import read_scan_log

        progress = self.streams.snapshot()
        out = read_scan_log(folder, offset)
        out.scan_number = (
            progress.scan_number if folder == progress.scan_folder else None
        )
        return out

    # ---------------------------------------------------------- submission

    def preflight(self, preset_doc: Mapping[str, Any]) -> PreflightOut:
        """Validate and pre-check a preset document; submit nothing."""
        preset = self._validate_preset(preset_doc)
        self._refuse_while_reopening()
        catalog = self._catalog()
        stamp = self._worker_stamp()
        reopens = bool(self._stale_inputs(preset, stamp)) and self._can_reopen()
        report = self._run_preflight(preset, catalog)
        self._check_worker_configs(report, preset, stamp, reopens_first=reopens)
        out = _preflight_out(report)
        if report.refusal is None:
            item = self._expand(preset, catalog)
            summary = summarize_item(
                {"name": item.name, "args": item.args, "kwargs": item.kwargs}
            )
            out.plan = PlanCallOut(
                name=item.name,
                args=item.args,
                kwargs=item.kwargs,
                references=item.references,
            )
            out.summary = summary.text
            out.planned_shots = summary.planned_shots
        return out

    def submit(self, body: SubmitIn) -> SubmitOut:
        """Preflight, require every question acknowledged, stamp (with the running interlocks), queue."""
        if (body.interlocks or "").strip().lower() not in ("", "none"):
            raise ScannerError(
                "invalid_request",
                f"this page asked to switch the interlocks to {body.interlocks!r} at submit, which the scanner "
                "no longer does: reload the page, pick the configuration in the interlocks choice "
                "(it switches the server at once), then Start",
            )
        preset = self._validate_preset(body.preset)
        self._refuse_while_reopening()
        stamp = self._worker_stamp()
        reopened = self._reopen_if_stale(preset, stamp, body.operator)
        if reopened is not None:
            stamp = self._worker_stamp()  # the open wrote its own
        generation = self._reopen_guard()
        catalog = self._catalog()
        report = self._run_preflight(preset, catalog)
        self._check_worker_configs(report, preset, stamp)
        if report.refusal is not None:
            raise ScannerError("invalid_request", report.refusal)
        pending = [q for q in report.questions if q.check not in set(body.acknowledged)]
        if pending:
            raise ScannerError(
                "policy_refusal",
                f"{len(pending)} preflight question(s) need acknowledging before this scan is queued",
                needs_acknowledgement=[
                    PreflightQuestionOut(**vars(q)).model_dump() for q in pending
                ],
            )
        outcomes = list(report.outcomes) + [
            PreflightOutcome(
                check=q.check, result=PreflightCheckResult.CONTINUED, detail=q.message
            )
            for q in report.questions
        ]
        from geecs_bluesky.qs_client import build_submission_record

        record = build_submission_record(outcomes, client=self.identity)
        md: dict[str, Any] = {"geecs": {"submission": record.model_dump(mode="json")}}
        if body.operator:
            md["geecs"]["operator"] = body.operator
        scan_log_variables = self._scan_log().for_submission()
        if scan_log_variables:
            md["geecs"]["scan_log_variables"] = scan_log_variables
        # Read outside the lock: an HTTP round trip must never hold Stop or
        # Pause behind it. A switch needs an idle, empty queue, so the only
        # race is a switch landing between this read and the add of a scan
        # submitted while idle; that scan's record then names the old one.
        running = self._running_interlocks()
        if running is not None:
            md["geecs"]["interlocks"] = {"configuration": running}
        with self._lock:
            self._check_generation(generation)  # a reopen ran while this preflight did
            result = self.client.submit_preset(
                preset,
                catalog=catalog,
                md=md,
                clear_pending=body.clear_pending,
                resolver=self.resolver,
                append=body.append,
            )
        if not result.ok:
            if result.pending_items:
                raise ScannerError(
                    "policy_refusal",
                    (
                        result.message
                        or "the queue holds items; clear them or retry with clear_pending"
                    ),
                    pending_items=[
                        _row(i, "queued", "queued").model_dump()
                        for i in result.pending_items
                    ],
                )
            raise ScannerError(
                "manager_unreachable", result.message or "submission refused"
            )
        item = self._expand(preset, catalog)
        summary = summarize_item(
            {"name": item.name, "args": item.args, "kwargs": item.kwargs}
        )
        return SubmitOut(
            item_uid=result.item_uid,
            message=result.message,
            submitted_as=self.identity,
            planned_shots=summary.planned_shots,
            summary=summary.text,
            reopened=reopened,
        )

    # ------------------------------------------- the worker's loaded configs

    def _worker_stamp(self) -> Any:
        """What the worker loaded at its last environment open, or ``None`` (no stamp configured or readable, or another experiment's)."""
        if self._stamp_path is None:
            return None
        from geecs_bluesky.environment_stamp import read_stamp

        stamp = read_stamp(self._stamp_path)
        if stamp is not None and stamp.experiment != self.experiment:
            logger.warning("environment stamp %s is %s's, not %s's: not judged", self._stamp_path, stamp.experiment, self.experiment)  # fmt: skip
            return None
        return stamp

    def _stale_inputs(self, preset: Any, stamp: Any) -> list[str]:
        """The scan's configs that changed since the open (``[]`` without a stamp, or when the disk does not read)."""
        if stamp is None:
            return []
        from geecs_bluesky.environment_stamp import changes

        try:
            current = self.resolver.environment_inputs()
        except (OSError, RuntimeError) as exc:  # the preflight's check says why
            logger.warning("configs on disk not digested: %s", exc)
            return []
        return changes(stamp, current, getattr(preset, "trigger_profile", None))

    def _can_reopen(self) -> bool:
        """Whether a reopen would be allowed now (no reopen running, the manager idle, nothing waits)."""
        if self.reopening:
            return False
        return verdicts.reopen_refusal(self.client.status()) is None

    def _reopen_if_stale(self, preset: Any, stamp: Any, operator: Optional[str]) -> Optional[str]:  # fmt: skip
        """Reopen the environment when this scan's configs changed since it opened and nothing runs or waits; what was reopened, or ``None``.

        The worker reads its trigger profiles and the other open-time inputs
        only at environment open, so a scan queued on a stale environment
        runs an edited profile as it was loaded and refuses a new one. A
        reopen refused because something started meanwhile is no reopen:
        the preflight then judges the stale configs (``worker_configs``).
        """
        stale = self._stale_inputs(preset, stamp)
        if not stale or not self._can_reopen():
            return None
        changed = ", ".join(stale)
        try:
            out = self.reopen_environment(
                ReopenIn(
                    operator=operator or "",
                    reason=f"before a submit: changed since the environment opened at {stamp.opened_hhmm}: {changed}",
                )
            )
        except ScannerError as exc:
            if exc.kind != "policy_refusal":
                raise
            logger.info("no reopen before the submit: %s", exc.message)
            return None
        return f"the worker reopened its environment first ({out.seconds:g} s), because {changed} changed since it opened at {stamp.opened_hhmm}"  # fmt: skip

    def _check_worker_configs(self, report: Any, preset: Any, stamp: Any, *, reopens_first: bool = False) -> None:  # fmt: skip
        """Add the ``worker_configs`` check to a report the rest of the preflight did not refuse."""
        if report.refusal is not None or self._stamp_path is None:
            return
        from geecs_bluesky.qs_client import check_worker_configs

        check_worker_configs(
            report,
            preset,
            stamp,
            self.resolver.environment_inputs,
            reopens_first=reopens_first,
        )

    # ---------------------------------------------------- idle-only items

    def optimizer_config(self, name: str) -> OptimizerConfigOut:
        """Read one optimizer and its required devices through the resolver."""
        from geecs_schemas import optimizer_required_devices
        from geecs_schemas.optimizer_config import DiagnosticMeasurement

        try:
            cfg = self.resolver.resolve_optimizer_config(name)
            diagnostics = {
                m.diagnostic: self.resolver.diagnostic_device(m.diagnostic)
                for m in cfg.measurements.values()
                if isinstance(m, DiagnosticMeasurement)
            }
            return OptimizerConfigOut(
                name=name,
                document=cfg.model_dump(mode="json"),
                required_devices=sorted(optimizer_required_devices(cfg, diagnostics)),
                shots_per_step=cfg.run.shots_per_step,
                max_iterations=cfg.run.max_iterations,
            )
        except Exception as exc:
            raise ScannerError("invalid_request", str(exc)) from exc

    def optimization(self) -> OptimizationOut:
        """The latest observed optimization iteration."""
        return self.streams.optimization()

    def set_optimization_best(self, body: SetBestIn) -> ItemOut:
        """Queue the recorded best physical positions after a run has finished."""
        from geecs_bluesky.qs_client.presets import scan_variable_reference

        generation = self._reopen_guard()
        with self._lock:
            self._check_generation(generation)
            self._require_idle("Set to best")
            result = self.optimization()
            if result.run_uid != body.run_uid:
                raise ScannerError(
                    "policy_refusal", "the selected optimization is not the latest run"
                )
            if not result.finished or result.exit_status != "success":
                raise ScannerError(
                    "policy_refusal", "optimization must have completed successfully"
                )
            if result.expired or result.invalidated_reason:
                raise ScannerError(
                    "policy_refusal",
                    result.invalidated_reason or "the best-move offer has expired",
                )
            if not result.best_moves or any(
                v is None for v in result.best_moves.values()
            ):
                raise ScannerError(
                    "policy_refusal", "this run has no feasible best point"
                )
            args = [
                item
                for name, value in result.best_moves.items()
                for item in (scan_variable_reference(name), value)
            ]
            logger.info(
                "Set to best requested by %s for run %s: %s",
                body.operator or self.identity,
                body.run_uid,
                result.best_moves,
            )
            queued = self.client.submit_plan("mv", args=args, kwargs={})
            if queued.ok:
                self.streams.invalidate_optimization(
                    "best-settings move was queued; check its result before making another move"
                )
        if not queued.ok:
            raise ScannerError(
                "manager_unreachable", queued.message or "Set to best was refused"
            )
        return ItemOut(
            item_uid=queued.item_uid,
            message=queued.message,
            submitted_as=self.identity,
            plan="mv",
            summary="Set to best",
        )

    def move(self, body: MoveIn) -> ItemOut:
        """Queue one manual move — a stock ``mv`` item — while nothing runs or waits.

        *variable* is resolved exactly as a scan axis would be: a catalog
        name through the experiment's scan-variable catalog (a pseudo
        entry becomes its own namespace noun), a ``Device:Variable`` or a
        bare device passed through as the worker's dotted reference.
        """
        import math

        from geecs_bluesky.qs_client.presets import scan_variable_reference

        name = body.variable.strip()
        if not name:
            raise ScannerError("invalid_request", "pick a variable to move")
        if not math.isfinite(body.value):
            raise ScannerError("invalid_request", f"value {body.value!r} is not finite")
        try:
            reference = scan_variable_reference(name, self._catalog())
        except Exception as exc:
            raise ScannerError("invalid_request", str(exc)) from exc
        out = self._queue_item("mv", [reference, body.value], {}, what="a move")
        out.reference = reference
        return out

    # ------------------------------------------------------------ setups

    def setups(self) -> list[SetupOut]:
        """Every setup of the experiment: name, steps, writes, nested names, who captured it."""
        from geecs_scanner.service.setups import flatten

        setups = self._setups()
        out: list[SetupOut] = []
        for name in sorted(setups):
            setup = setups[name]
            nested = [str(s.setup) for s in setup.steps if str(s.do) == "apply"]
            row = SetupOut(name=name, description=setup.description, steps=len(setup.steps), nested=nested)  # fmt: skip
            if setup.captured is not None:
                row.captured_by = setup.captured.by
                row.captured_at = setup.captured.at.isoformat()
            try:
                flat = flatten(name, setup, setups, "")
                row.steps = len(flat.steps)
                row.writes = sum(1 for s, _ in flat.steps if s.do == "set")
            except ScannerError as exc:
                row.problem = exc.message
            out.append(row)
        return out

    def setup(self, name: str) -> SetupDetailOut:
        """The preview: every step applying *name* would run, in order, and the hazard confirms it asks."""
        from geecs_scanner.service.setups import describe, hazards

        flat = self._flattened(name)
        steps = [describe(i, s, o) for i, (s, o) in enumerate(flat.steps, 1)]
        out = SetupDetailOut(
            name=name,
            description=flat.description,
            steps=steps,
            writes=sum(1 for s in steps if s.do == "set"),
            digest=flat.digest,
            path=flat.path,
        )
        try:
            out.hazards = hazards(flat, resolver=self.resolver, db_families=self._db_families())  # fmt: skip
        except ScannerError as exc:
            out.hazard_problem = exc.message
        return out

    async def setup_diff(self, name: str) -> SetupDiffOut:
        """Each ``set`` step of *name* against its live readback (``/api/readback``'s path); nothing written.

        On the app's loop like :meth:`readback`: the files are read on a
        thread, the readbacks concurrently, and no lock or DB is touched.
        """
        import asyncio

        from geecs_schemas import setup_value_matches

        flat = await asyncio.to_thread(self._flattened, name)
        sets = [(i, s) for i, (s, _) in enumerate(flat.steps, 1) if s.do == "set"]
        readback = self._readback_source()
        readings = await asyncio.gather(
            *(
                readback.read(s.device, s.variable, word=isinstance(s.value, str))
                for _, s in sets
            )
        )
        rows: list[SetupDiffRow] = []
        for (index, step), reading in zip(sets, readings):
            row = SetupDiffRow(index=index, device=step.device, variable=step.variable, value=step.value, ok=reading.ok, detail=reading.detail)  # fmt: skip
            if reading.ok:
                row.reading = (
                    reading.text if reading.text is not None else reading.value
                )
                row.will_change = not setup_value_matches(step.value, row.reading)
                if reading.value is not None and not isinstance(step.value, str):
                    row.difference = reading.value - float(step.value)
            rows.append(row)
        return SetupDiffOut(
            name=name,
            digest=flat.digest,
            rows=rows,
            changes=sum(1 for r in rows if r.will_change),
            unread=sum(1 for r in rows if not r.ok),
        )

    def apply_setup(self, name: str, body: SetupApplyIn) -> ItemOut:
        """Queue ``apply_setup(name)``: operator required, every question acknowledged, idle only.

        The questions are the setup's writes and one hazard confirm per
        hazardous step (:mod:`.setups`); one not acknowledged is
        ``policy_refusal`` carrying ``needs_acknowledgement`` and the
        setup's ``digest``, never acknowledged here. The item's ``md``
        carries the digest the operator confirmed, which the worker checks
        before its first write. No grant is checked (the queue path, like a
        move or a scan).
        """
        from geecs_scanner.service.setups import hazards, provenance, questions

        operator = (body.operator or "").strip()
        if not operator:
            raise ScannerError(
                "invalid_request",
                "enter your name (the operator) first: a setup is applied under it",
            )
        generation = self._reopen_guard()
        # Refused before its questions: an operator never confirms writes that
        # cannot be queued. The check that counts is repeated under the lock.
        self._require_idle(f"setup {name!r}")
        flat = self._flattened(name)
        found = hazards(flat, resolver=self.resolver, db_families=self._db_families())
        asked = questions(flat, found)
        pending = [q for q in asked if q.check not in set(body.acknowledged)]
        if pending:
            raise ScannerError(
                "policy_refusal",
                f"{len(pending)} question(s) need acknowledging before setup {name!r} is applied",
                needs_acknowledgement=[q.model_dump() for q in pending],
                digest=flat.digest,
            )
        commit_of = getattr(self.resolver, "configs_commit", None)
        md = provenance(flat, operator=operator, commit=commit_of() if commit_of else None, answered=asked, client=self.identity)  # fmt: skip
        logger.info(
            "setup %r (%s, digest %s) applied by %s: %d hazard confirm(s)",
            name,
            flat.path,
            flat.digest[:12],
            operator,
            len(found),
        )
        return self._queue_item(
            "apply_setup",
            [name],
            {"md": md},
            what=f"setup {name!r}",
            generation=generation,
        )

    def calibration(self) -> CalibrationOut:
        """The stored shot offsets (``shot_offsets.yaml``), summarized for the panel."""
        path = str(getattr(self.resolver, "shot_offsets_path", "") or "")
        try:
            stored = self.resolver.resolve_shot_offsets()
        except Exception as exc:  # noqa: BLE001 — an unreadable file is an honest answer
            return CalibrationOut(stored=False, path=path, detail=str(exc))
        if stored is None:
            return CalibrationOut(
                stored=False, path=path, detail="no shot offsets measured yet"
            )
        devices = [
            CalibrationDeviceOut(
                name=n,
                offset_s=d.offset_s,
                scatter_s=getattr(d, "scatter_s", None),
                shots=getattr(d, "shots", None),
                geecs_device=getattr(d, "geecs_device", None) or None,
            )
            for n, d in sorted(stored.devices.items())
        ]
        worst = max(devices, key=lambda d: abs(d.offset_s), default=None)
        return CalibrationOut(
            stored=True,
            path=path,
            reference=stored.reference,
            measured_at=stored.measured_at,
            trigger_profile=stored.trigger_profile,
            trigger_rate_hz=stored.trigger_rate_hz,
            description=stored.description,
            devices=devices,
            max_offset_s=abs(worst.offset_s) if worst else None,
            max_offset_device=worst.name if worst else None,
        )

    def calibration_check(self, body: CalibrationIn) -> ItemOut:
        """Queue ``check_shot_sync`` over *devices* (box OFF, no shot, no run)."""
        kwargs: dict[str, Any] = {}
        if body.trigger_profile:
            kwargs["trigger_profile"] = body.trigger_profile
        if body.tolerance_s is not None:
            kwargs["tolerance_s"] = body.tolerance_s
        return self._queue_item(
            "check_shot_sync",
            [self._device_references(body.devices)],
            kwargs,
            what="a sync check",
        )

    def calibration_measure(self, body: CalibrationIn) -> ItemOut:
        """Queue ``measure_shot_offsets`` over *devices*; ``write`` stores the result."""
        kwargs: dict[str, Any] = {"write": bool(body.write)}
        if body.trigger_profile:
            kwargs["trigger_profile"] = body.trigger_profile
        if body.shots is not None:
            if body.shots < 1:
                raise ScannerError("invalid_request", "shots must be at least 1")
            kwargs["shots"] = body.shots
        out = self._queue_item(
            "measure_shot_offsets",
            [self._device_references(body.devices)],
            kwargs,
            what="an offset measurement",
        )
        if body.write:
            out.message = (out.message + " · " if out.message else "") + (
                "a written measurement reaches the worker at its next environment "
                "open, not immediately"
            )
        return out

    def save_preset(self, name: str, body: SavePresetIn) -> SavePresetOut:
        """Save a preset as ``presets/<name>.yaml``: a commit to main, through the configurator.

        The URL's *name* is the file stem and wins over the document's. The
        scanner never writes the configs tree: the configurator validates,
        commits as the operator (required) and fast-forwards the checkout
        this service reads (:mod:`.preset_saver`).
        """
        import re

        stem = name
        while stem.endswith((".yaml", ".yml")):
            stem = stem.rsplit(".", 1)[0]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", stem):
            raise ScannerError(
                "invalid_request",
                f"preset name {stem!r} is not a file name: use letters, digits, "
                "'_', '-' and '.', no separators",
            )
        operator = (body.operator or "").strip()
        if not operator:
            raise ScannerError(
                "invalid_request",
                "enter your name (the operator) first: a saved preset is a commit under it",
            )
        doc = dict(body.preset)
        doc["name"] = stem
        preset = self._validate_preset(doc)
        # The 409 is decided here, from the listing, so the page's "replace?"
        # dialog does not hang on the wording of a refusal; the configurator
        # refuses a create over an existing file underneath (a race's backstop).
        try:
            existing = set(self.resolver.list_presets())
        except Exception:  # noqa: BLE001 — a listing never raises in the real resolver
            existing = set()
        if not body.overwrite and stem in existing:
            raise ScannerError(
                "policy_refusal",
                f"preset {stem!r} already exists; replace it or pick another name",
                exists=True,
            )
        saved = self._presets.save(stem, preset.model_dump(mode="json"), operator=operator, overwrite=body.overwrite)  # fmt: skip
        return SavePresetOut(
            name=stem, path=saved.path, message=saved.message, commit=saved.commit
        )

    # ------------------------------------------------------- configurator

    def preflight_trigger_profile(
        self, body: TriggerProfilePreflightIn
    ) -> PreflightOut:
        """The worker's checks of an unsaved trigger profile (the configurator's dry run); nothing is queued.

        Without a preset: the profile's own checks (the schema, the adapter
        the worker builds the trigger box from, its devices' liveness).
        With one: the full preflight of that preset under the draft profile.
        """
        if body.preset is None:
            from geecs_bluesky.qs_client import run_trigger_profile_preflight

            report = run_trigger_profile_preflight(body.document, self.experiment)
            return _preflight_out(report)
        from geecs_schemas import TriggerProfile
        from pydantic import ValidationError

        try:
            profile = TriggerProfile.model_validate(body.document)
        except ValidationError as exc:
            return PreflightOut(refusal=f"the trigger profile is not valid: {exc}")
        preset = self._validate_preset(body.preset)
        fn = self._preflight or _default_preflight()
        report = fn(
            preset,
            self.experiment,
            client=self.client,
            catalog=self._catalog(),
            resolver=self.resolver,
            trigger_profile=profile,
        )
        return _preflight_out(report)

    @property
    def reopening(self) -> bool:
        """Whether a reopen is in progress (the status chip's "reopening")."""
        return self._reopening.is_set()

    def reopen_environment(self, body: ReopenIn) -> ReopenOut:
        """Close and reopen the worker environment, so it re-reads its configs and devices; idle and empty only.

        The worker reads trigger profiles, the scan-variable catalogue, the
        native-device registry, the shot offsets and the GEECS DB's roster at
        environment open, and a reopen is the only reload (the configurator's
        apply, the page's Refresh devices). The lists this service keeps from
        the DB are dropped with it. With ``restart_gateway`` the CA gateway
        restarts **between the close and the open**: with no environment no
        client can start a plan, so its CA dropout never lands on a scan. A
        gateway that does not come back is reported (``gateway_restarted``),
        and the environment opens all the same; it needs the operator's name
        and is refused while or after another reopen ran meanwhile. Under the one
        lock, so no verb of this service lands between the check and the
        open: refused (``policy_refusal``) unless the manager answers, the
        environment exists and is idle, nothing runs **and nothing waits**
        (a closed environment is not idle; reopening one is the readiness
        unit's work). Every verb that queues (a preflight, a submit, a move,
        an action, a calibration, Set to best) is refused with ``reopening``
        meanwhile, and so is one that began before the reopen and reaches
        the lock after it (the reopen generation moved: a submit's preflight
        judged the old configs, and a caller timed out on the wait must never
        see its item run later).
        The open waits for the manager **ready** (the queue client's
        ``environment_open``: the plan list settled, the readiness unit's
        rule). After it the queue is started if items wait (one added past
        this service, which could not start a queue with no environment).
        A close refused (another client started a plan) is
        ``policy_refusal``: nothing changed. An open that did not come up
        ready is ``manager_unreachable``: it may still be opening, and one
        left closed is the readiness unit's to reopen.
        """
        import time

        if body.restart_gateway and not (body.operator or "").strip():
            raise ScannerError("invalid_request", "restarting the CA gateway needs the operator's name (every reader of it is affected)")  # fmt: skip
        # A plain reopen waits its turn; a second gateway restart would be one more dropout for every reader.
        generation = self._reopen_guard() if body.restart_gateway else None
        with self._lock:
            if generation is not None:
                self._check_generation(generation)
            refusal = verdicts.reopen_refusal(self.client.status())
            if refusal is not None:
                raise refusal
            logger.info(
                "reopening the worker environment for %s (%s)",
                body.operator or "an unnamed caller",
                body.reason or "no reason given",
            )
            start = time.monotonic()
            gateway_ok: Optional[bool] = None
            gateway_said = ""
            self._reopen_generation += 1
            self._reopening.set()
            try:
                ok, message = self.client.environment_close()
                if not ok:
                    raise ScannerError("policy_refusal", f"the environment did not close, so nothing changed (another client may have started a plan): {message}")  # fmt: skip
                if body.restart_gateway:
                    gateway_ok, gateway_said = self._restart_gateway()
                ok, message = self.client.environment_open()
                if not ok:
                    if gateway_said:
                        message = f"{message}; {gateway_said}"
                    raise ScannerError("manager_unreachable", f"the environment did not come up ready: {message} (one still opening may yet come up; one left closed is the readiness unit's to reopen)")  # fmt: skip
                after = self.client.status()
                started = False
                if after.items_in_queue:
                    started, why = self.client.queue_start()
                    if not started:
                        logger.warning("queue start after the reopen refused: %s", why)
            finally:
                self._forget_device_lists()  # before the flag clears: pages read the lists again on it
                self._reopening.clear()
        message = "the worker environment reopened: it reads the configs repo as committed"  # fmt: skip
        return ReopenOut(
            ok=True,
            message=f"{message}; {gateway_said}" if gateway_said else message,
            queue_started=started,
            gateway_restarted=gateway_ok,
            seconds=round(time.monotonic() - start, 1),
        )

    def _restart_gateway(self) -> tuple[bool, str]:
        if self._gateway is None:
            from geecs_scanner.service.gateway import CaGateway

            self._gateway = CaGateway(self.experiment)
        ok, said = self._gateway.restart()
        logger.log(logging.INFO if ok else logging.WARNING, "reopen: %s", said)
        return ok, said

    def _forget_device_lists(self) -> None:
        """Have the lists kept from the GEECS DB read again; an injected source without ``forget`` keeps none."""
        for source in (self._settables, self._logged_variables, self._device_types):
            forget = getattr(source, "forget", None)
            if forget is not None:
                forget()

    # --------------------------------------------------------------- verbs

    def pause(self, body: VerbIn) -> VerbOut:
        """Deferred pause: lands at the plan's next checkpoint (the next shot)."""
        return self._verb("request_pause", body)

    def resume(self, body: VerbIn) -> VerbOut:
        """Resume a paused plan."""
        return self._verb("request_resume", body)

    def stop(self, body: VerbIn) -> VerbOut:
        """Graceful stop: from paused directly, from running via pause."""
        return self._verb("stop_scan", body)

    def clear(self) -> VerbOut:
        """Remove every waiting item; the running one is not affected."""
        with self._lock:
            ok, message = self.client.clear_queue()
        return VerbOut(ok=ok, message=message)

    def start_queue(self, body: VerbIn) -> VerbOut:
        """Start a stopped queue, so the items waiting in it run in order.

        A failed or stopped scan stops the queue (a failed one returns to
        its front), stranding what waits behind it; this is the gesture
        that runs it all. Under
        the one lock, refused (``policy_refusal``) unless the environment is
        ready, nothing runs or is paused, the manager's queue is stopped and
        at least one item waits; refused with ``reopening`` while a reopen
        runs or after one ran meanwhile. The first waiting item may be the
        scan that just failed: the page says so before it posts.
        """
        generation = self._reopen_guard()
        with self._lock:
            self._check_generation(generation)
            snap = self.client.status()
            # an unreachable manager is refused before the readiness read, as it always was
            verdict = self.client.readiness() if snap.connected else None
            refusal = verdicts.start_queue_refusal(snap, verdict)
            if refusal is not None:
                raise refusal
            logger.info(
                "queue start by %s: %d item(s) waiting",
                body.operator or "an unnamed caller",
                snap.items_in_queue,
            )
            try:
                ok, message = self.client.queue_start()
            except Exception as exc:
                raise ScannerError(
                    "manager_unreachable", f"queue start failed: {exc}"
                ) from exc
        return VerbOut(ok=ok, message=message)

    def remove_queued(self, uid: str) -> VerbOut:
        """Remove one waiting item; the running uid is a refusal, an unknown one not found."""
        with self._lock:
            try:
                running = self.client.running_item() or {}
                is_running = running.get("item_uid") == uid
                ok, message = (
                    (False, "") if is_running else self.client.remove_item(uid)
                )
            except Exception as exc:
                raise ScannerError(
                    "manager_unreachable", f"remove failed: {exc}"
                ) from exc
        if is_running:
            raise ScannerError(
                "policy_refusal", "the running item is never removed; stop it instead"
            )
        if not ok:
            raise ScannerError("not_found", message)
        return VerbOut(ok=True, message=message)

    def _verb(self, name: str, body: VerbIn) -> VerbOut:
        if body.force:
            logger.info("%s forced by %s", name, body.operator or "unknown operator")
        with self._lock:
            ok, message = getattr(self.client, name)()
        return VerbOut(ok=ok, message=message)

    # ------------------------------------------------------------- helpers

    def _catalog(self) -> Mapping[str, Any]:
        try:
            return dict(self.resolver.scan_variable_catalog().variables)
        except Exception as exc:  # noqa: BLE001 — no catalog is a valid tree
            logger.warning("scan-variable catalog unavailable: %s", exc)
            return {}

    def _validate_preset(self, doc: Mapping[str, Any]) -> Any:
        from pydantic import ValidationError

        from geecs_schemas import Preset, Sweep

        try:
            preset = Preset.model_validate(dict(doc))
            if preset.plan is not None and preset.plan.name == "sweep":
                if preset.plan.args:
                    raise ScannerError(
                        "invalid_request",
                        "Sweep takes its trajectory in kwargs.sweep, without positional arguments.",
                    )
                # Save also uses this path. Schema validation must not depend
                # on a successful (optional, resource-bounded) preview.
                Sweep.model_validate(preset.plan.kwargs.get("sweep"))
        except ValidationError as exc:
            raise ScannerError(
                "invalid_request",
                "the preset document is not valid",
                errors=[
                    {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]}
                    for e in exc.errors()
                ],
            ) from exc

        return preset

    def _reopen_guard(self) -> int:
        """Before a verb that queues: the reopen generation (read first), refused while a reopen runs."""
        generation = self._reopen_generation
        self._refuse_while_reopening()
        return generation

    def _check_generation(self, generation: int) -> None:
        """Under the lock: refuse when a reopen ran since :meth:`_reopen_guard` (a verb never queues after waiting one out)."""
        if self._reopen_generation != generation:
            self._refuse_while_reopening(force=True)

    def _refuse_while_reopening(self, *, force: bool = False) -> None:
        """A preflight during a reopen would read the environment closed; say why instead."""
        if force or self.reopening:
            raise verdicts.reopening_refusal()

    def _run_preflight(self, preset: Any, catalog: Mapping[str, Any]) -> Any:
        fn = self._preflight or _default_preflight()
        # No lock: the preflight reads the manager and the gateway itself
        # (a couple of seconds of CA reads); a status poll must not wait on it.
        report = fn(
            preset,
            self.experiment,
            client=self.client,
            catalog=catalog,
            resolver=self.resolver,
        )
        if report.refusal is not None:
            self._refuse_while_reopening()  # a reopen began mid-check: the real reason
        return report

    def _expand(self, preset: Any, catalog: Mapping[str, Any]) -> Any:
        from geecs_bluesky.qs_client import expand_against_tree

        def tree() -> list[str]:
            with self._lock:
                return self.client.allowed_device_names()

        # As the submit expands: over the tree when some device is not
        # required (conditions told apart, an unknown device left out).
        try:
            return expand_against_tree(
                preset, tree, catalog=catalog, resolver=self.resolver
            )
        except Exception as exc:
            raise ScannerError("invalid_request", str(exc)) from exc

    def _queue_item(
        self,
        name: str,
        args: list[Any],
        kwargs: dict[str, Any],
        *,
        what: str,
        generation: Optional[int] = None,
    ) -> ItemOut:
        """Add a non-scan item while the manager is idle and nothing waits.

        *generation* is the reopen generation the caller read before its own
        checks (:meth:`_reopen_guard`), when it judged anything first.
        """
        if generation is None:
            generation = self._reopen_guard()
        with self._lock:
            self._check_generation(generation)
            self._require_idle(what)
            result = self.client.submit_plan(name, args=args, kwargs=kwargs)
            if result.ok and name in ("mv", "apply_setup"):
                self.streams.invalidate_optimization(
                    "hardware changed after this optimization"
                )
        if not result.ok:
            raise ScannerError(
                "manager_unreachable", result.message or f"{what} was refused"
            )
        summary = summarize_item({"name": name, "args": args, "kwargs": kwargs})
        return ItemOut(
            item_uid=result.item_uid,
            message=result.message,
            submitted_as=self.identity,
            plan=name,
            summary=summary.text,
        )

    def _switch_interlocks(
        self, name: str, operator: str, running: Optional[str]
    ) -> None:
        """Under the lock: refuse unless idle (the manager's answer only), then run *name* (see :meth:`switch_interlocks`)."""
        refusal = verdicts.idle_refusal(self.client.status(), "switching the interlocks")  # fmt: skip
        if refusal is not None and refusal.kind == "policy_refusal":
            raise ScannerError(
                "policy_refusal",
                f"not switching the interlocks from {running or 'nothing'!r} to {name!r}: "
                f"that would change the interlocks of a scan that is running or waiting in the queue "
                f"({refusal.message}); switch once the queue is empty",
                **refusal.extra,
            )
        if refusal is not None:
            raise refusal
        message = self._interlocks.switch(name, operator=operator)
        logger.info("interlocks switched to %r by %s: %s", name, operator, message)

    def _running_interlocks(self) -> Optional[str]:
        """What the interlock server runs, for the submit's record; ``None`` without a server or an answer.

        A record, never a gate: an unreachable server is logged and the
        scan is queued without the key (shots are gated by the trigger
        profile's shot gate, not by this).
        """
        if not self._interlocks.enabled:
            return None
        try:
            return self._interlocks.configs().running
        except ScannerError as exc:
            logger.warning(
                "submit: the running interlocks not recorded: %s", exc.message
            )
            return None

    def _require_idle(self, what: str) -> None:
        """Refuse *what* unless the manager answers, nothing runs and nothing waits."""
        refusal = verdicts.idle_refusal(self.client.status(), what)
        if refusal is not None:
            raise refusal

    def _setups(self) -> dict[str, Any]:
        try:
            return dict(self.resolver.setups())
        except Exception as exc:
            raise ScannerError(
                "invalid_request", f"the setups could not be read: {exc}"
            ) from exc

    def _flattened(self, name: str) -> Any:
        """The setup *name* flattened, with its digest and file; ``not_found`` when unknown."""
        from geecs_scanner.service.setups import flatten

        setups = self._setups()
        if name not in setups:
            raise ScannerError(
                "not_found", f"no setup {name!r} in setups/", setups=sorted(setups)
            )
        return flatten(name, setups[name], setups, self.resolver.setup_repo_path(name))

    def _db_families(self) -> Optional[dict[str, str]]:
        """Each DB device's device type; ``None`` when the DB did not answer (the hazards then ask)."""
        if self._device_types is None:
            from geecs_scanner.service.settables import DbDeviceTypes

            self._device_types = DbDeviceTypes(self.experiment)
        return self._device_types.by_device()

    @staticmethod
    def _device_references(devices: list[str]) -> list[str]:
        from geecs_bluesky.qs_client.presets import scan_variable_reference

        names = [d.strip() for d in devices if d and d.strip()]
        if len(names) < 2:
            raise ScannerError(
                "invalid_request",
                "a calibration needs at least two triggered devices — the "
                "measurement is the spread between them",
            )
        try:
            return [scan_variable_reference(n) for n in names]
        except Exception as exc:
            raise ScannerError("invalid_request", str(exc)) from exc


def _preflight_out(report: Any) -> PreflightOut:
    """A ``PreflightReport`` as the API answers it (no plan call)."""
    return PreflightOut(
        refusal=report.refusal,
        questions=[PreflightQuestionOut(**vars(q)) for q in report.questions],
        outcomes=list(report.outcomes),
    )


def _row(
    item: dict, state: str, word: str, *, position: Optional[int] = None
) -> QueueRow:
    summary = summarize_item(item)
    return QueueRow(
        state=state,
        word=word,
        plan=summary.plan,
        summary=summary.text,
        user=_operator(item),
        detail=summary.description,
        item_uid=item.get("item_uid"),
        position=position,
        planned_shots=summary.planned_shots,
    )


def _operator(item: dict) -> str:
    """Who pressed Start: ``md["geecs"]["operator"]`` when recorded, else the manager's user.

    The manager's ``user`` is this process's identity, the same on every
    row; the operator the page or GEECS-MCP sent is the name worth a column.
    """
    kwargs = item.get("kwargs") if isinstance(item.get("kwargs"), dict) else {}
    md = kwargs.get("md") if isinstance(kwargs.get("md"), dict) else {}
    geecs = md.get("geecs") if isinstance(md.get("geecs"), dict) else {}
    return str(geecs.get("operator") or item.get("user") or "")


def _history_row(item: dict) -> QueueRow:
    result = item.get("result") if isinstance(item.get("result"), dict) else {}
    word, state = exit_word(result.get("exit_status"))
    row = _row(item, state, word)
    scan_ids = result.get("scan_ids") or []
    row.scan_numbers = [n for n in (_int(x) for x in scan_ids) if n is not None]
    row.run_uids = [str(u) for u in (result.get("run_uids") or []) if u]
    msg = str(result.get("msg") or "").strip().splitlines()
    row.detail = msg[0] if msg else row.detail
    return row


def _int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
