"""Screen files: read one, bind it against the experiment's devices, and the routes that draw and write it.

``<experiment>/screens/<name>.yaml`` is validated by GEECS-Schemas'
``Screen`` and bound by ``resolve_screen`` against the installed families,
``panel_devices.yaml`` and ``native_devices.yaml``, and the module's roster
(read at most every ``ROSTER_TTL_S``): a device only the module lists (a
DB device) is bound deferred, its roles judged on the page by the module's
device route. A button may name a setup, checked against the
experiment's ``setups/`` and applied by the module. A group widget draws a
device's rail group as its device page does: the server reads the module's
device route for it when it draws the page (``device_pages.embedded``,
handed in by the app, since that module builds on this one). The page reads live values
from Hare itself; the routes here only pass the module's answers through:
a device's verdicts, a put, and an action run's start, state and stop,
each write sent once.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import Awaitable, Callable, Collection
from urllib.parse import quote
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import yaml
from geecs_schemas.screens import screen_artifact
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse
from geecs_schemas import (
    NATIVE_DEVICES_FILENAME,
    PANEL_DEVICES_FILENAME,
    SCREENS_DIRNAME,
    Bound,
    NativeDevices,
    PanelDevices,
    Role,
    Screen,
    ScreenError,
    load_families,
    load_setups,
    resolve_screen,
)
from pydantic import BaseModel, ConfigDict, Field

from geecs_control_room.module_client import (
    gateway_problem,
    ModuleClient,
    ModuleUnavailable,
)
from geecs_control_room.settings import Settings

if TYPE_CHECKING:  # device_pages builds on this module: its type only
    from geecs_control_room.device_pages import Embedded

_NAME = re.compile(r"^[\w-]+$")
#: Raster images only: an SVG opened directly would run its script on this origin.
_IMAGE = re.compile(r"^[\w-]+\.(png|jpe?g|gif|webp)$", re.IGNORECASE)
#: How long the module's roster names are reused: the module's own native cadence.
ROSTER_TTL_S = 10.0

#: §3's words, each worn as a kit state: crit for an alarm, warn for any other doubt.
KIT_STATE = {
    "live": "ok",
    "stale": "degraded",
    "not answering": "degraded",
    "unreachable": "degraded",
    "off": "unknown",
    "error": "failed",
    "unknown": "unknown",
}


@dataclass
class Loaded:
    """A screen bound to its roles, or why it could not be: the HTTP status and every problem."""

    screen: Optional[Screen] = None
    rows: list[list[Bound]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    status: int = 200
    #: Why the problems may all be one thing (the module's roster is incomplete); drawn first.
    cause: str = ""

    @property
    def columns(self) -> int:
        """The grid's width: the right edge of the widest group."""
        groups = self.screen.groups if self.screen else []
        return max((g.at[1] + g.size[1] - 1 for g in groups), default=1)

    @property
    def stacks(self) -> Optional[list[list[int]]]:
        """Each column's groups top to bottom, packed as a LabVIEW panel is; ``None`` (the grid) when one spans columns."""
        groups = self.screen.groups if self.screen else []
        if any(g.size[1] > 1 for g in groups):
            return None
        columns: list[list[int]] = [[] for _ in range(self.columns)]
        for i in sorted(range(len(groups)), key=lambda i: groups[i].at):
            columns[groups[i].at[1] - 1].append(i)
        return columns


def registry(folder: Path) -> tuple[PanelDevices, NativeDevices]:
    """The experiment's ``panel_devices.yaml`` and ``native_devices.yaml`` (either missing: empty); a misfit raises."""
    panel, native = PanelDevices(), NativeDevices.model_validate({})
    if (folder / PANEL_DEVICES_FILENAME).is_file():
        panel = PanelDevices.from_path(folder / PANEL_DEVICES_FILENAME)
    if (folder / NATIVE_DEVICES_FILENAME).is_file():
        native = NativeDevices.from_path(folder / NATIVE_DEVICES_FILENAME)
    return panel, native


def load(settings: Settings, name: str, deferred: Collection[str] = ()) -> Loaded:
    """Read and bind ``<name>.yaml`` (``deferred``: the module's device names); a missing file is 404, any misfit 422."""
    folder = settings.experiment_dir
    path = (
        screen_artifact(folder / SCREENS_DIRNAME, name, settings.configs_root)
        if _NAME.fullmatch(name)
        else None
    )
    if path is None or path.suffix != ".yaml":
        return Loaded(problems=[f"no screen {name!r} in {settings.experiment}"], status=404)  # fmt: skip
    try:
        screen = Screen.from_path(path)
        panel, native = registry(folder)
        setups: set[str] = set()
        runs = any(w.bind and w.bind.action for g in screen.groups for w in g.widgets)
        if runs:  # a button names a setup: the experiment's setups/ holds it
            setups = set(load_setups(folder))
        bound = resolve_screen(screen, load_families(), panel, native, deferred, setups)
        return Loaded(screen, bound)
    except ScreenError as exc:
        return Loaded(problems=exc.problems, status=422)
    except (ValueError, yaml.YAMLError, OSError) as exc:
        # ValueError covers pydantic's ValidationError and load_setups' own
        # refusals (a name that is not its file stem, two files of one stem)
        return Loaded(problems=[str(exc)], status=422)


#: A widget kind as the rail's control draws it (``_panel.html``'s ``control``, by ``spec.type``); a toggle
#: or a flipper is the rail's two-state pair.
_DRAWN = {
    "setpoint": "setpoint",
    "select": "enum",
    "button": "command",
    "readout": "readback",
}
#: A pair's words when the record has none of its own (a bit, a toggle's numbers): off, then on.
PAIR = ("Off", "On")


def role_spec(role: Optional[Role], name: str) -> dict[str, Any]:
    """What the rail's control macro reads from a family role: whole, text, readback, done flag, tolerance (no role: a DB device's, none here)."""
    keys = ("text", "settled_by", "tolerance", "tolerance_by")
    return {"integer": bool(role and role.integer), "readback": (role.readback if role else None) or name} | {k: getattr(role, k) if role else None for k in keys}  # fmt: skip


def spec_of(bound: Bound) -> dict[str, Any]:
    """A bound widget as the rail's control macro reads it: the screen's label and units over the role's, the kind's control.

    A deferred widget (a DB device) has no role here: the page takes its
    type, text and tolerance from the module's device route.
    """
    w, role = bound.widget, bound.role
    b = w.bind
    name = (b.pv or b.role) if b else ""
    spec: dict[str, Any] = {"name": name, "type": _DRAWN.get(w.kind, "pair"), "writable": w.kind != "readout"}  # fmt: skip
    spec |= {"label": w.label or (role.label if role else name), "units": w.units or (role.units if role else None)}  # fmt: skip
    return spec | role_spec(role, name) | {"choices": role.choices if role else None, "enum_labels": not w.values}  # fmt: skip


def pair_values(bound: Bound) -> tuple[float, float]:
    """What a toggle's or a flipper's pair writes: off, then on (its ``values``; else 0 and 1)."""
    v = bound.widget.values
    return (v.off, v.on) if v else (0, 1)


class PutBody(BaseModel):
    """A write as the module takes it: role (and axis), value, operator, hazard confirm."""

    model_config = ConfigDict(extra="forbid")

    role: str
    axis: Optional[str] = None
    value: Union[bool, float, int, str]
    operator: str = Field(min_length=1)
    confirm: bool = False


class RunBody(BaseModel):
    """An action run as the module takes it: who asks, the plan's one hazard confirm, and the digest of the setup as shown."""

    model_config = ConfigDict(extra="forbid")

    operator: str = Field(min_length=1)
    confirm: bool = False
    digest: str | None = Field(None, min_length=1)


class _Roster:
    """The module's device names, re-read every ``ROSTER_TTL_S`` (one read at a time); the last good set, and why, while it is unreadable."""

    def __init__(self) -> None:
        self._names: frozenset[str] = frozenset()
        self._at, self._error = -math.inf, "not read yet"
        self._lock = (
            asyncio.Lock()
        )  # concurrent pages wait for the one read, never see an empty set

    async def names(self, module: ModuleClient) -> tuple[frozenset[str], Optional[str]]:
        async with self._lock:
            if time.monotonic() - self._at >= ROSTER_TTL_S:
                self._error = await self._read(module)
                self._at = time.monotonic()
            return self._names, self._error

    async def _read(self, module: ModuleClient) -> Optional[str]:
        try:
            status, body = await module.devices()
        except ModuleUnavailable as exc:
            return str(exc)
        if status != 200 or body.get("devices") is None:
            return f"the module answered {status}"
        self._names = frozenset(d["name"] for d in body["devices"])
        missing, why = gateway_problem(body)  # up, but no DB device read yet
        return why if missing else None


def unreachable(exc: ModuleUnavailable, what: str) -> JSONResponse:
    """The module did not answer: an unknown outcome, never a refusal."""
    body = {"outcome": "unknown", "code": "module_unreachable", "detail": f"{what}: {exc}"}  # fmt: skip
    return JSONResponse(body, status_code=502)


def passed(status: int, body: Any) -> JSONResponse:
    """The module's answer, as it gave it."""
    return JSONResponse(body, status_code=status)


async def through(
    call: Any, why: str
) -> JSONResponse:  # Any: the module client's awaitable
    """One pass-through: the module's answer, or ``module_unreachable`` with ``why``."""
    try:
        return passed(*await call)
    except ModuleUnavailable as exc:
        return unreachable(exc, why)


#: Journal rows of one device that ``/api/devices/{name}/writes`` gives.
WRITES = 200

#: A group widget's key: (device, axis, group), as ``resolve_screen`` bound it.
GroupKey = tuple[str, Optional[str], str]
#: The group widgets' keys → each drawn as its device page draws it (``device_pages.embedded``).
Embed = Callable[[ModuleClient, Collection[GroupKey]], Awaitable["dict[GroupKey, Embedded]"]]  # fmt: skip


def group_keys(loaded: Loaded) -> list[GroupKey]:
    """The screen's group widgets as (device, axis, group), in order, once each."""
    found = [(w.bind.device or "", w.bind.axis, w.bind.group or "") for row in loaded.rows for b in row if (w := b.widget).kind == "group" and w.bind]  # fmt: skip
    return list(dict.fromkeys(found))


async def _writes(module: ModuleClient, name: str) -> tuple[int, Any]:
    """The device's newest journal rows, oldest first: a read for services that hold no Canopy key."""
    status, body = await module.get("/journal", device=name, entries=WRITES)
    if status != 200:
        return status, body
    if any(w["device"] != name for w in body):
        # a module from before the filter: this device's rows may be further back
        return 502, {"code": "module_too_old", "detail": "the module does not give one device's writes"}  # fmt: skip
    return 200, {"writes": body}


def router(settings: Settings, embed: Embed) -> APIRouter:
    """The screen page, the screens' images, and the device pass-throughs; ``embed`` draws its group widgets."""
    r = APIRouter()
    roster = _Roster()

    @r.get("/screens/{name}")
    async def screen_page(request: Request, name: str) -> Any:
        names, error = await roster.names(request.app.state.module)
        loaded = load(settings, name, names)
        if (
            error and loaded.status == 422
        ):  # a DB device may be refused for want of the roster: say so before the widgets
            loaded.cause = f"the module's roster is incomplete ({error}): a DB device cannot be bound"  # fmt: skip
        keys = group_keys(loaded)
        groups = await embed(request.app.state.module, keys) if keys else {}
        context = {"loaded": loaded, "name": name, "kit_state": KIT_STATE, "spec_of": spec_of, "pair_values": pair_values, "pair": PAIR, "groups": groups, "edit_url": settings.editor_url("screen", f"{name}.yaml")}  # fmt: skip
        templates = request.app.state.templates
        return templates.TemplateResponse(
            request, "screen.html", context, status_code=loaded.status
        )

    @r.get("/screens/files/{file}")
    async def screen_image(file: str) -> Any:
        path: Path = settings.experiment_dir / SCREENS_DIRNAME / file
        if not _IMAGE.fullmatch(file) or not path.is_file():
            return JSONResponse({"code": "not_found", "detail": file}, status_code=404)
        return FileResponse(path)

    @r.get("/api/devices/{name}")
    async def device(request: Request, name: str) -> Any:
        try:
            status, body = await request.app.state.module.device(name)
        except ModuleUnavailable as exc:
            return unreachable(exc, "the module did not answer")
        return JSONResponse(body, status_code=status)

    @r.get("/api/devices/{name}/writes")
    async def writes(request: Request, name: str) -> Any:
        return await through(_writes(request.app.state.module, name), "the module did not answer")  # fmt: skip

    @r.post("/api/devices/{name}/put")
    async def put(request: Request, name: str, body: PutBody) -> Any:
        try:
            sent = body.model_dump(exclude_none=True)
            status, answer = await request.app.state.module.put(name, sent)
        except ModuleUnavailable as exc:
            why = "no answer; read the device and the journal before repeating it"
            return unreachable(exc, why)
        return JSONResponse(answer, status_code=status)

    return r


def action_router() -> APIRouter:
    """The action pass-throughs: the module's plans, a run's start (sent once), its state and its stop."""
    r = APIRouter()

    @r.get("/api/actions")
    async def actions(request: Request) -> Any:
        return await through(request.app.state.module.get("/actions"), "the module did not answer")  # fmt: skip

    @r.post("/api/actions/{plan}/run")
    async def run(request: Request, plan: str, body: RunBody) -> Any:
        call = request.app.state.module.post(f"/actions/{quote(plan, safe='')}/run", body.model_dump(exclude_none=True))  # fmt: skip
        return await through(
            call, "no answer; read the actions list before running it again"
        )

    @r.get("/api/actions/runs/{run_id}")
    async def action_run(request: Request, run_id: str) -> Any:
        call = request.app.state.module.get(f"/actions/runs/{quote(run_id, safe='')}")
        return await through(call, "the module did not answer")

    @r.post("/api/actions/runs/{run_id}/stop")
    async def stop(request: Request, run_id: str) -> Any:
        call = request.app.state.module.post(
            f"/actions/runs/{quote(run_id, safe='')}/stop", {}
        )
        return await through(call, "no answer; the run's state says whether it stopped")

    return r
