"""The experiment's home, the Control Room: the top strip, the two device lists, the launcher, the device directory.

The lists sort the module's words; they judge nothing. **Not live** holds
every device whose state is not ``live``; **In alarm** every device whose
state, or any of whose roles' verdicts, is ``error``: the module's word for
an EPICS severity of major or invalid (except a never-processed record,
``unknown``, and a silent device, ``not answering``, both "Not live"), and
for a device with a tripped fault bit. A row's cause is the module's own
evidence: the heartbeat's word and the roles that are not ``live``, by word.
A device whose detail the module did not give is ``unread``: its roles'
alarms are unknown, so the alarm list is "none" only when ``unread`` is
empty (a ``live`` state says nothing about an alarmed setpoint). The strip reads the scanner's
API, its run word the manager's (``re_state``, as the scanner's own page
has it); "unreachable" there is a state, not an error page. The presets
are the module's (Squirrel's snapshots behind it): listed, saved, diffed,
marked golden and restored through its routes, each write sent once (the
module resolves a scope, screens included). The strip's "baseline" is the
golden snapshots' differing rows, polled slowly, and incomplete while a
row of theirs could not be compared. The device directory is the
registry's every device (``native_devices.yaml`` + ``panel_devices.yaml``,
joined as the pickers join them), grouped by page kind in ``KINDS`` order,
a device whose family no page draws last and unlinked; its words are the
module's, read in the same poll as the two lists (``words``).
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx
import yaml
from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from geecs_schemas import (
    HOME_LAYOUT_FILENAME,
    PANEL_DEVICES_FILENAME,
    SCREENS_DIRNAME,
    HomeLayout,
    PanelDevices,
    load_families,
)
from geecs_schemas.screens import screen_artifact
from pydantic import ValidationError

from urllib.parse import quote

from geecs_control_room.device_pages import (
    KINDS,
    catalogue,
    db_devices,
    kind_of,
    roster_kind,
    roster_of,
    roster_states,
    state_word,
)
from geecs_control_room.module_client import ModuleClient, ModuleUnavailable
from geecs_control_room.screens import KIT_STATE, through
from geecs_control_room.settings import Settings

#: The cause's words, most telling first; ``live`` is never a cause.
_WORDS = ("error", "not answering", "unreachable", "stale", "off", "unknown")
#: Role names shown per word before "+N".
_NAMED = 3
_LINK_TITLES = {"scanner": "Scanner", "portal": "Data Portal", "logbook": "Logbook", "transport": "Transport", "config_editor": "Config editor"}  # fmt: skip
#: Each of the strip's two scanner reads, made at once: inside the page's 3 s timeout,
#: yet longer than one of the queue client's 2 s manager round trips.
SCANNER_TIMEOUT_S = 2.5
#: A save waits for Squirrel's job inside the module (60 s there); a diff reads every saved row live.
SAVE_TIMEOUT_S, DIFF_TIMEOUT_S = 65.0, 12.0
#: The baseline's diffs read every saved PV live: once per process per period, however many tabs poll.
BASELINE_TTL_S = 10.0
#: The manager's words as the strip's kit states (others: unknown), for a scanner
#: whose status carries no ``run_word`` / ``run_kit`` yet (the strip relays those).
_RUN_STATE = {
    "running": "running",
    "paused": "paused",
    "pausing": "paused",
    "idle": "ok",
}


def _role(entry: dict[str, Any]) -> str:
    name = (
        entry.get("label") or entry["role"]
    )  # the family's label reads better than the role
    return f"{name}[{entry['axis']}]" if entry.get("axis") else name


def cause(state: str, detail: Optional[dict[str, Any]], only: tuple[str, ...] = _WORDS) -> str:  # fmt: skip
    """The module's evidence for ``state``: the heartbeat's word, then the roles not live, by word."""
    if detail is None:
        return f"{state}; the module gave no detail for it"
    parts = []
    if detail.get("heartbeat") not in (None, "live") and detail["heartbeat"] in only:
        parts.append(f"heartbeat {detail['heartbeat']}")
    by_word: dict[str, list[str]] = {}
    for entry in detail.get("roles", []):
        by_word.setdefault(entry.get("verdict") or "", []).append(_role(entry))
    for word in only:
        if names := by_word.get(word):
            more = f" +{len(names) - _NAMED}" if len(names) > _NAMED else ""
            parts.append(f"{word}: {', '.join(names[:_NAMED])}{more}")
    if parts:
        return "; ".join(parts)
    # a tripped fault bit makes a device error with every role live; the route does not name it yet
    fault = " (a fault bit, perhaps: the device route does not name one yet)" if state == "error" else ""  # fmt: skip
    return f"the module's state is {state}; it names no role{fault}"


def sort_devices(
    roster: list[dict[str, Any]],
    details: dict[str, Optional[dict[str, Any]]],
    journal: list[dict[str, Any]],
    iocs: dict[str, str],
) -> dict[str, list[dict[str, Any]]]:
    """Sort the roster into ``not_live`` and ``in_alarm`` (a device may sit in both); ``unread`` names the devices without detail."""
    last = {row["device"]: row for row in journal}  # oldest first: the newest wins
    lists: dict[str, list[dict[str, Any]]] = {"not_live": [], "in_alarm": []}
    # no detail: the roles' verdicts are unknown, not clear; the page must not read "none"
    lists["unread"] = [
        {"name": d["name"]} for d in roster if details.get(d["name"]) is None
    ]
    for device in roster:
        name, state = device["name"], device.get("state") or "unknown"
        detail = details.get(name)
        roles = (detail or {}).get("roles", [])
        row = {"name": name, "family": device.get("family"), "state": state}
        # its device page: a DB device's is settables; None: a family no page draws
        row["kind"] = roster_kind(device)
        row |= {"kit": KIT_STATE.get(state, "unknown"), "ioc": iocs.get(name)}
        row["last"] = last.get(name)
        if state != "live":
            lists["not_live"].append(row | {"cause": cause(state, detail)})
        if state == "error" or any(e.get("verdict") == "error" for e in roles):
            lists["in_alarm"].append(row | {"cause": cause(state, detail, ("error",))})
    return lists


def _iocs(settings: Settings) -> dict[str, str]:
    """Each device's serving IOC, from ``panel_devices.yaml`` (none: no IOC shown)."""
    path = settings.experiment_dir / PANEL_DEVICES_FILENAME
    try:
        panel = PanelDevices.from_path(path) if path.is_file() else PanelDevices()
    except (ValidationError, yaml.YAMLError, OSError):
        return {}
    return {name: d.ioc for name, d in panel.devices.items() if d.ioc}


#: The directory's last group: registry devices whose family no device page draws.
NO_PAGE = "no page yet"


@dataclass
class Directory:
    """The registry's devices grouped for the home: ``(kind, rows)`` per page kind with devices, ``NO_PAGE`` last."""

    groups: list[tuple[str, list[dict[str, Any]]]] = field(default_factory=list)
    problem: Optional[str] = None
    state: str = "ok"  # ok | empty (no device in the registry) | error (the files do not validate)
    silent: Optional[str] = None  # why the roster's DB devices are not listed


def directory(settings: Settings, roster: Optional[list[dict[str, Any]]] = None, silent: Optional[str] = None) -> Directory:  # fmt: skip
    """Every registry device under its page kind (``KINDS`` order, a kind with none left out), the unpaged last; each row's IOC from ``panel_devices.yaml``.

    The GEECS DB devices are the module's roster's (``roster``, read once at
    page load): under ``settables``, by name. ``silent``: why the roster could
    not be read, said in the note (the registry's devices are listed regardless).
    """
    found = catalogue(settings)
    db = db_devices(roster or [])
    silent = silent and f"GEECS DB devices not listed: {silent}"
    if (
        not found.rows and not db
    ):  # unreadable files are an error; files that list nothing (or only conflicts) are empty
        return Directory(problem=found.problem, state="error" if found.unreadable else "empty", silent=silent)  # fmt: skip
    iocs = _iocs(settings)
    rows = [r | {"ioc": iocs.get(r["name"])} for r in found.rows] + db
    groups = [(k, [r for r in rows if r["kind"] == k]) for k in [*KINDS, None]]
    named = [(k or NO_PAGE, g) for k, g in groups if g]
    return Directory(named, found.problem, silent=silent)


def words(
    names: list[str],
    roster: list[dict[str, Any]],
    details: dict[str, Optional[dict[str, Any]]],
) -> dict[str, dict[str, Optional[str]]]:
    """The directory's words for ``names``: the roster's state (the pickers' rule), the IOC heartbeat from the device's detail.

    The heartbeat is ``unknown`` for a device whose detail the module did not
    give, a device the roster lacks included; ``None`` (no IOC) only when the
    module's detail names none.
    """
    states = roster_states(roster)
    out: dict[str, dict[str, Optional[str]]] = {}
    for name in names:
        detail = details.get(name) if name in states else None
        beat = detail.get("heartbeat") if detail is not None else "unknown"
        out[name] = {**state_word(states, name), "heartbeat": beat}
        out[name]["heartbeatKit"] = beat and KIT_STATE.get(beat, "unknown")
    return out


async def device_lists(settings: Settings, module: ModuleClient) -> dict[str, Any]:
    """The roster sorted into the two lists and the directory's words, or why it could not be read (never an empty list then)."""
    try:
        status, body = await module.devices()
    except ModuleUnavailable as exc:
        return {"ok": False, "detail": f"the module did not answer: {exc}"}
    if status != 200:
        return {"ok": False, "detail": f"the module answered {status}: {body.get('detail', body)}"}  # fmt: skip
    roster = body.get("devices", [])

    async def detail(device: dict[str, Any]) -> Optional[dict[str, Any]]:
        # a live DB device's roles carry no module verdict: its detail says nothing the roster does not
        if device.get("source") == "gateway" and device.get("state") == "live":
            return {"roles": []}
        try:
            got, answer = await module.device(device["name"])
        except ModuleUnavailable:
            return None
        return answer if got == 200 else None

    async def rows() -> Optional[list[dict[str, Any]]]:
        try:
            got, journal = await module.journal(200)
        except ModuleUnavailable:
            return None
        return journal if got == 200 else None

    # the details and the journal at once: the whole read is two module reads long
    *answers, journal = await asyncio.gather(*(detail(d) for d in roster), rows())  # fmt: skip
    details = dict(zip([d["name"] for d in roster], answers))
    lists = sort_devices(roster, details, journal or [], _iocs(settings))
    devices = [{"name": d["name"], "family": d.get("family"), "kind": roster_kind(d)} for d in roster]  # fmt: skip
    named = [r["name"] for r in catalogue(settings).rows] + [r["name"] for r in db_devices(roster)]  # fmt: skip
    answer = {"ok": True, "devices": devices, "journal": journal is not None} | lists
    return answer | {"words": words(named, roster, details)}


async def strip(scanner: Optional[httpx.AsyncClient]) -> dict[str, Any]:
    """The run state and Scan#/Shot# from the scanner's API; unreachable is a state."""
    if scanner is None:
        return {"scanner": "not configured", "run": "unknown", "kit": "unknown"}
    try:
        answers = await asyncio.gather(scanner.get("/api/status"), scanner.get("/api/progress"))  # fmt: skip
        status, progress = (r.raise_for_status().json() for r in answers)
    except (httpx.HTTPError, ValueError):
        return {"scanner": "unreachable", "run": "unknown", "kit": "unknown"}
    keep = ("scan_number", "shots_done", "planned_total", "state")
    tail = {k: progress.get(k) for k in keep}
    if "run_word" in status and "run_kit" in status:
        # the scanner's own word and colour, so the strip and the scanner page agree
        return {"scanner": "ok", "run": status["run_word"], "kit": status["run_kit"]} | tail  # fmt: skip
    # An older scanner (a rolling deploy: the scanner goes first) sends no run word:
    # derive it as before. Delete this branch once every scanner sends run_word.
    if not status.get("connected"):
        run = "queue server unreachable"
    else:
        run = (
            status.get("re_state") or "unknown"
        )  # the manager's word; progress lags a pause
    return {"scanner": "ok", "run": run, "kit": _RUN_STATE.get(run, "unknown")} | tail


class SaveBody(BaseModel):
    """A save as the module takes it: the name, who saves, the scope."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=255)
    operator: str = Field(min_length=1)
    scope: dict[str, list[str]] = {}


class GoldenBody(BaseModel):
    """The golden mark as the module takes it: who sets it, for this scope (default the snapshot's own)."""

    model_config = ConfigDict(extra="forbid")

    operator: str = Field(min_length=1)
    scope: dict[str, list[str]] = {}


class RestoreBody(BaseModel):
    """A restore as the module takes it: who asks, the one hazard confirm, a device subset."""

    model_config = ConfigDict(extra="forbid")

    operator: str = Field(min_length=1)
    confirm: bool = False
    devices: Optional[list[str]] = None


async def presets(settings: Settings, module: ModuleClient) -> dict[str, Any]:
    """The module's presets, and the launcher's screens for the save dialog's scope picker."""
    try:
        status, body = await module.get("/presets")
    except ModuleUnavailable as exc:
        return {"ok": False, "detail": f"the module did not answer: {exc}"}
    if status != 200:
        return {"ok": False, "detail": f"the module answered {status}: {body.get('detail', body)}"}  # fmt: skip
    screens = [e.title for _, entries in launcher(settings).areas for e in entries if e.href]  # fmt: skip
    return {"ok": True, "presets": body.get("presets", []), "screens": screens}


#: A diff row was compared only when its word is a comparison's outcome; any other word (the module's, present
#: or future: unread, unsaved, retired, unsupported) leaves the baseline verdict incomplete.
_COMPARED = ("same", "differs")


async def baseline(settings: Settings, module: ModuleClient) -> dict[str, Any]:
    """The golden snapshots' differing rows, summed, and the rows that could not be compared (``incomplete``): the strip's "differs from baseline"; none without a golden."""
    listing = await presets(settings, module)
    if not listing["ok"]:
        return listing
    golden = [p for p in listing["presets"] if p.get("golden")]

    async def differs(p: dict[str, Any]) -> dict[str, Any]:
        try:
            status, body = await module.get(f"/presets/{quote(p['id'], safe='')}/diff", DIFF_TIMEOUT_S)  # fmt: skip
        except ModuleUnavailable as exc:
            return {"name": p["name"], "error": f"the module did not answer: {exc}"}
        if status != 200:
            return {"name": p["name"], "error": f"the module answered {status}: {body.get('detail', body)}"}  # fmt: skip
        incomplete = sum(r["word"] not in _COMPARED for r in body["rows"])
        return {
            "name": p["name"],
            "differs": body["counts"]["differs"],
            "incomplete": incomplete,
        }

    rows = await asyncio.gather(*(differs(p) for p in golden))
    if failed := [r for r in rows if "error" in r]:
        return {
            "ok": False,
            "detail": "; ".join(f"{r['name']}: {r['error']}" for r in failed),
        }
    total = {k: sum(r[k] for r in rows) for k in ("differs", "incomplete")}
    return {"ok": True, "golden": len(golden), "presets": rows} | total


class _Baseline:
    """The baseline, read at most every ``BASELINE_TTL_S`` for the whole process: every tab shares one diff of each golden."""

    def __init__(self) -> None:
        self._body: dict[str, Any] = {"ok": False, "detail": "not read yet"}
        self._at, self._lock = -math.inf, asyncio.Lock()

    def invalidate(self) -> None:
        """The next read is fresh (a golden mark changed what the baseline is)."""
        self._at = -math.inf

    async def read(self, settings: Settings, module: ModuleClient, fresh: bool = False) -> dict[str, Any]:  # fmt: skip
        """The cached body, or a fresh one when it is older than the period or ``fresh`` (a run just ended)."""
        async with self._lock:
            if fresh or time.monotonic() - self._at >= BASELINE_TTL_S:
                self._body = await baseline(settings, module)
                self._at = time.monotonic()
            return self._body


@dataclass
class Entry:
    """One launcher entry: where it opens, or why it cannot (``href`` None)."""

    title: str
    href: Optional[str] = None
    reason: str = ""
    families: list[str] = field(default_factory=list)
    kind: Optional[str] = (
        None  # a device page's kind word: its picks open /device/<kind>/<name>
    )

    canopy: bool = False


@dataclass
class Launcher:
    """The home layout, including the operator tools grouped with a single area."""

    areas: list[tuple[str, list[Entry]]] = field(default_factory=list)
    device_pages: list[Entry] = field(default_factory=list)
    links: list[Entry] = field(default_factory=list)
    area_tools: list[Entry] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    state: str = "ok"  # ok | empty (no file) | error (it does not validate)

    @property
    def single_area(self) -> bool:
        """Whether the operator tools have one unambiguous area."""
        return len(self.areas) == 1


def launcher(settings: Settings) -> Launcher:
    """Read ``<experiment>/home.yaml``; a missing screen, family or link setting is a disabled entry."""
    folder = settings.experiment_dir
    path = folder / HOME_LAYOUT_FILENAME
    if not path.is_file():
        return Launcher(problems=[f"no {HOME_LAYOUT_FILENAME} in {settings.experiment}"], state="empty")  # fmt: skip
    try:
        layout = HomeLayout.from_path(path)
    except (ValidationError, yaml.YAMLError, OSError) as exc:
        return Launcher(problems=[str(exc)], state="error")

    def screen(name: str) -> Entry:
        path = screen_artifact(folder / SCREENS_DIRNAME, name, settings.configs_root)
        if path is None:
            return Entry(
                name, reason=f"no {SCREENS_DIRNAME}/{name}.yaml or {name}.screen.json"
            )
        if path.suffix == ".yaml":
            return Entry(name, f"/screens/{name}")
        return Entry(
            name,
            f"{settings.browser_url}/screens/operator.html?screen={quote(name)}",
            canopy=True,
        )

    installed = load_families()
    pages = []
    for page in layout.device_pages:
        unknown = [f for f in page.families if f not in installed]
        why = f"no family {', '.join(unknown)} installed" if unknown else ""
        kinds = {kind_of(f) for f in page.families} - {None}
        kind = (
            kinds.pop() if len(kinds) == 1 else None
        )  # families of two kinds: no one page
        pages.append(
            Entry(page.title, None if unknown else "", why, page.families, kind)
        )
    links = [
        Entry(
            _LINK_TITLES.get(word, word),
            url,
            "" if url else f"not configured: GEECS_CONTROL_ROOM_{word.upper()}_URL",
        )  # fmt: skip
        for word in layout.links
        # the config editor opens on this experiment
        for url in [
            settings.editor_url()
            if word == "config_editor"
            else settings.links.get(word)
        ]  # fmt: skip
    ]
    areas = [(a.title, [screen(n) for n in a.screens]) for a in layout.areas]
    result = Launcher(areas, pages, links)
    # For a single-area experiment the operator tools belong beside its screens.
    # Keep these out of areas itself: that list also supplies preset screen scopes.
    if result.single_area:
        result.links = []
        for word, entry in zip(layout.links, links):
            if word == "transport":
                result.area_tools.append(entry)
            else:
                result.links.append(entry)
    return result


def preset_router(settings: Settings) -> APIRouter:
    """The presets: the list and the baseline the home polls, and the pass-throughs (a save, a diff, the golden mark, a restore), each sent once."""
    r = APIRouter()
    cached = _Baseline()

    @r.get("/api/home/presets")
    async def preset_list(request: Request) -> dict[str, Any]:
        return await presets(settings, request.app.state.module)

    @r.get("/api/home/baseline")
    async def baseline_chip(request: Request, fresh: bool = False) -> dict[str, Any]:
        return await cached.read(settings, request.app.state.module, fresh)

    @r.post("/api/presets")
    async def save(request: Request, body: SaveBody) -> Any:
        call = request.app.state.module.post(
            "/presets", body.model_dump(), SAVE_TIMEOUT_S
        )
        return await through(
            call, "no answer; read the presets list before saving again"
        )

    @r.get("/api/presets/{preset_id}/diff")
    async def diff(request: Request, preset_id: str, devices: list[str] = Query([])) -> Any:  # fmt: skip
        call = request.app.state.module.get(f"/presets/{quote(preset_id, safe='')}/diff", DIFF_TIMEOUT_S, **({"devices": devices} if devices else {}))  # fmt: skip
        return await through(call, "the module did not answer")

    @r.post("/api/presets/{preset_id}/golden")
    async def golden(request: Request, preset_id: str, body: GoldenBody) -> Any:
        call = request.app.state.module.post(f"/presets/{quote(preset_id, safe='')}/golden", body.model_dump())  # fmt: skip
        answer = await through(call, "no answer; the list says whether the mark took")
        cached.invalidate()  # after the module answered: the baseline is another snapshot's now
        return answer

    @r.post("/api/presets/{preset_id}/restore")
    async def restore(request: Request, preset_id: str, body: RestoreBody) -> Any:
        call = request.app.state.module.post(f"/presets/{quote(preset_id, safe='')}/restore", body.model_dump(exclude_none=True))  # fmt: skip
        return await through(call, "no answer; read the journal before restoring again")

    return r


def router(settings: Settings, scanner: Optional[httpx.AsyncClient]) -> APIRouter:
    """The home page and the two JSON reads it polls."""
    r = APIRouter()

    @r.get("/")
    async def home(request: Request) -> Any:
        roster, silent = await roster_of(request.app.state.module)
        context = {"launcher": launcher(settings), "directory": directory(settings, roster, silent), "edit_url": settings.editor_url("home_layout", HOME_LAYOUT_FILENAME)}  # fmt: skip
        return request.app.state.templates.TemplateResponse(request, "home.html", context)  # fmt: skip

    @r.get("/api/home/devices")
    async def devices(request: Request) -> dict[str, Any]:
        return await device_lists(settings, request.app.state.module)

    @r.get("/api/home/strip")
    async def run_strip() -> dict[str, Any]:
        return await strip(scanner)

    return r
