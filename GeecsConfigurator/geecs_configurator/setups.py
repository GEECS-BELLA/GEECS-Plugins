"""Setups on the surface: capture from live readbacks, the diff against them and the device list, all read-only.

All are the scanner's, reached over HTTP (``apply.ScannerClient``);
this module adds no rule of its own, and applies nothing: a setup is
applied from the Control Room's setups page, through Canopy's device
module, which the page links to (``GEECS_CONFIGURATOR_CONTROL_ROOM_URL``).

- **Capture reads, never writes.** It asks the experiment's scanner for one
  readback per ``Device:Variable`` (``GET /api/readback``, the path the
  scanner's own diff reads; a variable the scanner says answered with
  something not a number, its ``not_numeric`` flag, is read again as a
  word; one that did not answer stays unread, never a word) and answers a draft ``Setup``: one ``set`` step per value read,
  ``captured`` naming the operator, the time and the readbacks. Nothing is
  written, to a device or to the configs repo: the draft is saved through
  the one save route (``PUT /api/documents/setup/<name>.yaml`` with
  ``create``), which makes the operator the author, judges the tier and
  refuses a path this box does not own.
- **The diff is relayed**, status and body as the scanner answered it:
  ``GET /api/setups/{name}/diff``, each ``set`` step's readback, nothing
  written.
- **The device list is relayed** the same way (``GET /api/device-list``), for
  the page's suggestions, a trigger profile's too (the scan variables' are its
  scannable part, ``?scannable=true``); Validate reads it anew
  (:func:`check_draft`) and :mod:`.setup_check` judges the draft by it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from geecs_schemas import ScanVariables, Setup, TriggerProfile
from pydantic import BaseModel, Field, ValidationError

from geecs_configurator.apply import ScannerClient
from geecs_configurator.settings import Settings
from geecs_configurator.setup_check import DeviceCheck, DeviceList, check_devices

router = APIRouter(prefix="/api")

#: The most variables one capture reads (each is one readback through the scanner).
MAX_CAPTURE = 200


class CaptureIn(BaseModel):
    """What to capture: the new setup's name, its description, who captures it, and the variables to read."""

    name: str
    description: str = ""
    operator: str
    variables: list[str] = Field(
        description="Device:Variable names, in the order the steps take"
    )


class Unread(BaseModel):
    """A variable the capture could not read, and why."""

    variable: str
    detail: str


class Captured(BaseModel):
    """A draft setup from live readbacks: not saved, never written to a device."""

    id: str = Field(description="The document id a save creates: <name>.yaml")
    document: dict[str, Any]  # Any: the setup as served (Setup.model_dump(mode="json"))
    unread: list[Unread] = []


def _scanner(request: Request, experiment: str | None) -> tuple[str, ScannerClient]:
    """The experiment's scanner (the served one by default); 503 when none is configured."""
    exp = experiment or request.app.state.settings.experiment
    scanner = request.app.state.consumers.scanners.get(exp)
    if scanner is None:
        raise HTTPException(503, f"no scanner configured for {exp or 'this experiment'} (GEECS_CONFIGURATOR_SCANNER_URL)")  # fmt: skip
    return exp, scanner


def applies_for(settings: Settings, experiment: str) -> bool:
    """Whether this box's Control Room applies ``experiment``'s setups: one it owns (``GEECS_CONFIGURATOR_EXPERIMENTS``).

    A box that names what it owns links only those to its Control Room,
    whether or not its commit path is on; a read-only box naming nothing
    (the commit path refuses to start so) links every experiment it shows.
    """
    owned = settings.ownership.experiments
    return experiment in owned if owned else not settings.commits


def _read(
    scanner: ScannerClient, variable: str
) -> tuple[Any, str]:  # Any: a number or a word
    """One readback through the scanner: ``(value, "")``, or ``(None, why not)``."""
    try:
        status, body = scanner.readback(variable)
        if status == 200 and body.get("not_numeric"):  # it answered, with a word: never on no answer (a slow numeric channel stays unread)  # fmt: skip
            status, body = scanner.readback(variable, word=True)
    except (httpx.HTTPError, ValueError) as exc:
        return None, f"the scanner did not answer: {' '.join(str(exc).split())[:200]}"
    if status != 200:
        error = body.get("error") if isinstance(body, dict) else None
        return None, (error or {}).get("message") or f"the scanner answered {status}"
    if not body.get("ok"):
        return None, body.get("detail") or "no reading"
    return (body["text"] if body.get("text") is not None else body["value"]), ""


def capture(
    scanner: ScannerClient, body: CaptureIn, *, now: datetime | None = None
) -> Captured:
    """Read each variable through the scanner and draft the setup; raise ``ValueError`` when nothing can be drafted."""
    steps, readbacks, unread = [], [], []
    for name in body.variables:
        device, sep, variable = name.strip().partition(":")
        if not (sep and device and variable):
            unread.append(Unread(variable=name, detail="not a Device:Variable name"))
            continue
        value, why = _read(scanner, f"{device}:{variable}")
        if why:
            unread.append(Unread(variable=name, detail=why))
            continue
        steps.append({"do": "set", "device": device, "variable": variable, "value": value})  # fmt: skip
        readbacks.append({"device": device, "variable": variable})
    if not steps:
        raise ValueError("no readback answered: nothing to capture")
    at = (now or datetime.now().astimezone()).isoformat(timespec="seconds")
    draft = {"name": body.name, "description": body.description, "steps": steps, "captured": {"by": body.operator.strip(), "at": at, "readbacks": readbacks}}  # fmt: skip
    setup = Setup.model_validate(draft)
    return Captured(id=f"{setup.name}.yaml", document=setup.model_dump(mode="json"), unread=unread)  # fmt: skip


@router.post("/setups/capture", response_model=Captured)
def capture_route(request: Request, body: CaptureIn, experiment: str | None = None) -> Captured:  # fmt: skip
    """A draft setup from the live readbacks of ``variables`` (nothing saved; nothing written to a device)."""
    if not body.operator.strip():
        raise HTTPException(422, "the operator is required: they are the setup's capturer and its commit's author")  # fmt: skip
    if not body.variables:
        raise HTTPException(422, "choose the variables to capture")
    if len(body.variables) > MAX_CAPTURE:
        raise HTTPException(422, f"at most {MAX_CAPTURE} variables per capture")
    _, scanner = _scanner(request, experiment)
    try:
        return capture(scanner, body)
    except ValidationError as exc:
        raise HTTPException(422, [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]) from exc  # fmt: skip
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _relay(
    scanner: ScannerClient, method: str, path: str, body: Any = None
) -> JSONResponse:  # Any: the page's JSON
    try:
        status, out = scanner.relay(method, path, body)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"the scanner did not answer: {' '.join(str(exc).split())[:200]}") from exc  # fmt: skip
    return JSONResponse(out, status_code=status)


@router.get("/device-list")
def device_list(request: Request, experiment: str | None = None, scannable: bool = False) -> JSONResponse:  # fmt: skip
    """The experiment's devices and their variables, the scanner's list (the step and write fields' and the capture's suggestions); ``scannable``: only what can be scanned."""
    path = "/api/device-list?scannable=true" if scannable else "/api/device-list"
    return _relay(_scanner(request, experiment)[1], "GET", path)


#: The kinds whose device, variable and value are the scanner's device list's.
DEVICE_KINDS: dict[str, type[Setup] | type[TriggerProfile] | type[ScanVariables]] = {"setup": Setup, "trigger_profile": TriggerProfile, "scan_variables": ScanVariables}  # fmt: skip


def check_draft(
    request: Request,
    kind: str,
    experiment: str | None,
    document: Any,  # Any: the page's JSON, schema-valid
) -> DeviceCheck:
    """A schema-valid draft of a kind in :data:`DEVICE_KINDS` against the scanner's device list, read now; why it was not checked when the list cannot be had."""
    try:
        status, body = _scanner(request, experiment)[1].relay("GET", "/api/device-list")
        if status != 200:
            return DeviceCheck(detail=f"the scanner's device list answered {status}")
        listed = DeviceList.model_validate(body)
    except HTTPException as exc:
        return DeviceCheck(detail=str(exc.detail))
    except httpx.HTTPError as exc:
        return DeviceCheck(detail=f"the scanner did not answer: {' '.join(str(exc).split())[:200]}")  # fmt: skip
    except ValidationError:
        return DeviceCheck(detail="the scanner's answer is not a device list (is it of another version?)")  # fmt: skip
    return check_devices(DEVICE_KINDS[kind].model_validate(document), listed)


@router.get("/setups/{name}/diff")
def setup_diff(request: Request, name: str, experiment: str | None = None) -> JSONResponse:  # fmt: skip
    """The committed setup's writes against the live readbacks: the scanner's diff, as it answered."""
    return _relay(_scanner(request, experiment)[1], "GET", f"/api/setups/{_quoted(name)}/diff")  # fmt: skip


def _quoted(name: str) -> str:
    from urllib.parse import quote

    return quote(name, safe="")
