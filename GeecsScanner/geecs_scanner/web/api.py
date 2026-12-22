"""The JSON API — one route per service verb.

Sync handlers on purpose: every service call blocks on the manager, and
FastAPI runs a ``def`` route on its threadpool.  Listing answers are
``no-cache`` — a queue changes while it is looked at.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import suppress
from typing import Any

from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from geecs_scanner.service.errors import ScannerError
from geecs_scanner.service.models import (
    CalibrationIn,
    CalibrationOut,
    ConfigListOut,
    HealthOut,
    InterlocksOut,
    ScanTypesOut,
    InterlocksSwitchIn,
    ItemOut,
    LoggedVariablesOut,
    MoveIn,
    OptimizationOut,
    OptimizerConfigOut,
    SetBestIn,
    PreflightOut,
    ProgressOut,
    QueueOut,
    ReadbackOut,
    ReopenIn,
    ReopenOut,
    SavePresetIn,
    SavePresetOut,
    SetupApplyIn,
    SetupDetailOut,
    SetupDiffOut,
    SetupOut,
    ScanLogListIn,
    ScanLogListOut,
    ScanVariableOut,
    SettablesOut,
    ShotGateOut,
    StatusOut,
    SubmitIn,
    SubmitOut,
    TriggerProfilePreflightIn,
    VerbIn,
    VerbOut,
)
from geecs_scanner.service.scanner import ScannerService
from geecs_scanner.service.trajectory import MAX_INPUT_BYTES, TrajectoryOut

_NO_CACHE = {"Cache-Control": "no-cache"}


def register(router: APIRouter, service: ScannerService) -> None:  # noqa: C901, PLR0915
    """Attach the API routes to *router*."""

    @router.get("/health", response_model=HealthOut)
    def health() -> HealthOut:
        """Liveness + the manager probe + version (the fleet-map check)."""
        return service.health()

    @router.post("/api/trajectory", response_model=TrajectoryOut)
    async def trajectory(request: Request) -> TrajectoryOut:  # noqa: C901
        """Bound the raw body before JSON parsing or Sweep validation."""
        too_large = "Trajectory input exceeds the 256 KiB preview budget."
        length = request.headers.get("content-length")
        if length is not None:
            try:
                size = int(length)
            except ValueError as exc:
                raise ScannerError(
                    "invalid_request", "Invalid Content-Length."
                ) from exc
            if size < 0:
                raise ScannerError("invalid_request", "Invalid Content-Length.")
            if size > MAX_INPUT_BYTES:
                raise ScannerError("invalid_request", too_large)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_INPUT_BYTES:
                raise ScannerError("invalid_request", too_large)
            body.extend(chunk)
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError) as exc:
            raise ScannerError(
                "invalid_request", "Trajectory input must be valid JSON."
            ) from exc
        if not isinstance(payload, dict):
            raise ScannerError("invalid_request", "Trajectory input must be an object.")
        cancelled = threading.Event()

        async def watch_disconnect() -> None:
            while not await request.is_disconnected():
                await asyncio.sleep(0.05)
            cancelled.set()

        watcher = asyncio.create_task(watch_disconnect())
        try:
            return await run_in_threadpool(service.trajectory, payload, cancelled)
        finally:
            cancelled.set()
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

    @router.get("/api/status", response_model=StatusOut)
    def status(response: Response) -> StatusOut:
        """One manager poll plus the readiness verdict."""
        response.headers.update(_NO_CACHE)
        return service.status()

    @router.get("/api/queue", response_model=QueueOut)
    def queue(response: Response, history: int = 10) -> QueueOut:
        """Running, waiting and recently finished items."""
        response.headers.update(_NO_CACHE)
        return service.queue(history_limit=history)

    @router.get("/api/progress", response_model=ProgressOut)
    def progress(response: Response) -> ProgressOut:
        """The latest-run picture from the streams (also carried by /api/events)."""
        response.headers.update(_NO_CACHE)
        return service.progress()

    @router.get("/api/configs/{kind}", response_model=ConfigListOut)
    def configs(kind: str, response: Response) -> ConfigListOut:
        """Names of one config kind: presets, trigger_profiles, scan_variables, actions, optimizer_configs."""
        response.headers.update(_NO_CACHE)
        return service.list_configs(kind)

    @router.get(
        "/api/configs/optimizer_configs/{name}", response_model=OptimizerConfigOut
    )
    def optimizer_config(name: str) -> OptimizerConfigOut:
        """The selected optimizer document and required devices."""
        return service.optimizer_config(name)

    @router.get("/api/optimization", response_model=OptimizationOut)
    def optimization() -> OptimizationOut:
        """Latest optimization iteration, also carried over SSE."""
        return service.optimization()

    @router.post("/api/optimization/best", response_model=ItemOut)
    def set_best(body: SetBestIn) -> ItemOut:
        """Move to the completed run's recorded best physical positions."""
        return service.set_optimization_best(body)

    @router.get("/api/configs/presets/{name}")
    def preset(name: str, response: Response) -> dict[str, Any]:
        """One preset document."""
        response.headers.update(_NO_CACHE)
        return service.preset(name)

    @router.post("/api/configs/presets/{name}", response_model=SavePresetOut)
    def save_preset(name: str, body: SavePresetIn) -> SavePresetOut:
        """Save a preset (the URL names the file): a commit to main, through the configurator."""
        return service.save_preset(name, body)

    @router.get("/api/shot-gate", response_model=ShotGateOut)
    def shot_gate(response: Response, trigger_profile: str = "") -> ShotGateOut:
        """The shot gate of the profile the form submits under (empty: the default); for the chip."""
        response.headers.update(_NO_CACHE)
        return service.shot_gate(trigger_profile or None)

    @router.get("/api/scan-types", response_model=ScanTypesOut)
    def scan_types(response: Response) -> ScanTypesOut:
        """The scan types for the form's choice (read from the logbook)."""
        response.headers.update(_NO_CACHE)
        return service.scan_types()

    @router.get("/api/interlocks", response_model=InterlocksOut)
    def interlocks(response: Response) -> InterlocksOut:
        """The interlock server's running and saved configurations; for the form's choice."""
        response.headers.update(_NO_CACHE)
        return service.interlocks()

    @router.post("/api/interlocks", response_model=InterlocksOut)
    def switch_interlocks(body: InterlocksSwitchIn) -> InterlocksOut:
        """Run a saved interlock configuration now (the operator's pick; refused unless idle)."""
        return service.switch_interlocks(body)

    @router.post("/api/preflight/trigger-profile", response_model=PreflightOut)
    def preflight_trigger_profile(body: TriggerProfilePreflightIn) -> PreflightOut:
        """The worker's checks of an unsaved trigger profile (the configurator's dry run); queues nothing."""
        return service.preflight_trigger_profile(body)

    @router.post("/api/environment/reopen", response_model=ReopenOut)
    def reopen_environment(body: ReopenIn | None = None) -> ReopenOut:
        """Close and reopen the worker environment (it re-reads its configs and devices), restarting the CA gateway between when asked; idle and empty only."""
        return service.reopen_environment(body or ReopenIn())

    @router.get("/api/scan-variables", response_model=list[ScanVariableOut])
    def scan_variables(response: Response) -> list[ScanVariableOut]:
        """The catalog as the picker lists it; pseudo entries present but not scannable."""
        response.headers.update(_NO_CACHE)
        return service.scan_variables()

    @router.get("/api/devices", response_model=list[str])
    def devices(response: Response) -> list[str]:
        """Every device reference the manager resolves."""
        response.headers.update(_NO_CACHE)
        return service.devices()

    @router.post("/api/preflight", response_model=PreflightOut)
    def preflight(preset_doc: dict[str, Any]) -> PreflightOut:
        """Validate and pre-check a preset; submit nothing."""
        return service.preflight(preset_doc)

    @router.post("/api/submit", response_model=SubmitOut)
    def submit(body: SubmitIn) -> SubmitOut:
        """Preflight, require every question acknowledged, stamp, queue."""
        return service.submit(body)

    @router.post("/api/pause", response_model=VerbOut)
    def pause(body: VerbIn | None = None) -> VerbOut:
        """Deferred pause at the plan's next checkpoint (the next shot, or mid-batch)."""
        return service.pause(body or VerbIn())

    @router.post("/api/resume", response_model=VerbOut)
    def resume(body: VerbIn | None = None) -> VerbOut:
        """Resume a paused plan."""
        return service.resume(body or VerbIn())

    @router.post("/api/stop", response_model=VerbOut)
    def stop(body: VerbIn | None = None) -> VerbOut:
        """Graceful stop."""
        return service.stop(body or VerbIn())

    @router.post("/api/clear", response_model=VerbOut)
    def clear() -> VerbOut:
        """Remove every waiting item."""
        return service.clear()

    @router.post("/api/queue/start", response_model=VerbOut)
    def start_queue(body: VerbIn | None = None) -> VerbOut:
        """Start a stopped queue: the waiting items run, front first."""
        return service.start_queue(body or VerbIn())

    @router.delete("/api/queue/{uid}", response_model=VerbOut)
    def remove_queued(uid: str) -> VerbOut:
        """Remove one waiting item."""
        return service.remove_queued(uid)

    # ---------------------------------------------------- idle-only items

    @router.get("/api/settables", response_model=SettablesOut)
    def settables(response: Response) -> SettablesOut:
        """Every numeric settable of the experiment, alias-first, from the GEECS DB."""
        response.headers.update(_NO_CACHE)
        return service.settables()

    @router.get("/api/scan-log-variables", response_model=ScanLogListOut)
    def scan_log_variables(response: Response) -> ScanLogListOut:
        """The shared scan-log list every scan records (and its version)."""
        response.headers.update(_NO_CACHE)
        return service.scan_log_list()

    @router.put("/api/scan-log-variables", response_model=ScanLogListOut)
    def save_scan_log_variables(body: ScanLogListIn) -> ScanLogListOut:
        """Replace the list; 409 ``conflict`` with the current list when *version* is stale."""
        return service.save_scan_log_list(body)

    @router.get("/api/logged-variables", response_model=LoggedVariablesOut)
    def logged_variables(response: Response) -> LoggedVariablesOut:
        """Every variable of the experiment and whether scans record it (the picker)."""
        response.headers.update(_NO_CACHE)
        return service.logged_variables()

    @router.get("/api/readback", response_model=ReadbackOut)
    async def readback(
        variable: str, response: Response, units: str = "", word: bool = False
    ) -> ReadbackOut:
        """One live reading of ``Device:Variable`` over the gateway — the readback, not ``:SP``; ``word`` reads it as text."""
        response.headers.update(_NO_CACHE)
        return await service.readback(variable, units=units, word=word)

    @router.post("/api/move", response_model=ItemOut)
    def move(body: MoveIn) -> ItemOut:
        """One manual move as an ``mv`` queue item; refused unless idle."""
        return service.move(body)

    @router.get("/api/setups", response_model=list[SetupOut])
    def setups(response: Response) -> list[SetupOut]:
        """The experiment's setups: names, step counts, nested setups, who captured them."""
        response.headers.update(_NO_CACHE)
        return service.setups()

    @router.get("/api/setups/{name}", response_model=SetupDetailOut)
    def setup(name: str, response: Response) -> SetupDetailOut:
        """The preview: every step applying it would run, its digest and hazard confirms."""
        response.headers.update(_NO_CACHE)
        return service.setup(name)

    @router.get("/api/setups/{name}/diff", response_model=SetupDiffOut)
    async def setup_diff(name: str, response: Response) -> SetupDiffOut:
        """Its writes against the live readbacks; nothing written."""
        response.headers.update(_NO_CACHE)
        return await service.setup_diff(name)

    @router.post("/api/setups/{name}/apply", response_model=ItemOut)
    def apply_setup(name: str, body: SetupApplyIn | None = None) -> ItemOut:
        """Queue ``apply_setup(name)``: operator required, questions acknowledged, idle only."""
        return service.apply_setup(name, body or SetupApplyIn())

    @router.get("/api/calibration", response_model=CalibrationOut)
    def calibration(response: Response) -> CalibrationOut:
        """The stored shot offsets, summarized."""
        response.headers.update(_NO_CACHE)
        return service.calibration()

    @router.post("/api/calibration/check", response_model=ItemOut)
    def calibration_check(body: CalibrationIn) -> ItemOut:
        """Queue ``check_shot_sync`` (box OFF, costs no shot); refused unless idle."""
        return service.calibration_check(body)

    @router.post("/api/calibration/measure", response_model=ItemOut)
    def calibration_measure(body: CalibrationIn) -> ItemOut:
        """Queue ``measure_shot_offsets``; ``write`` stores the result. Refused unless idle."""
        return service.calibration_measure(body)
