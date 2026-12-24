"""The home, at ``/``: the facility's front page, and what this experiment gives it.

The page (``home.html``, drawn by ``home.js`` from ``/api/state``) shows every
experiment of the facility, its devices by room, the shared services and the
IOC hosts. What it shows is the home file's (``home_site``); other services are
read over HTTP (``home_sources``); ``home_view`` sorts. This experiment's own
devices, screens and links are this process's: the registry and the module's
words, ``home.yaml`` (``launcher``) and the settings.

``device_lists`` is that device read, also served at ``/api/home/devices`` for
another facility page. It sorts the module's words and judges nothing. **Not
live** holds every device whose state is not ``live``; **In alarm** every
device whose state, or any of whose roles' verdicts, is ``error``: the module's
word for an EPICS severity of major or invalid (except a never-processed
record, ``unknown``, and a silent device, ``not answering``, both "Not live"),
and for a device with a tripped fault bit. A row's cause is the module's own
evidence: the heartbeat's word and the roles that are not ``live``, by word. A
device whose detail the module did not give is ``unread``: its roles' alarms
are unknown. ``devices`` is the registry's every device and the roster's, with
its page kind; a module that does not answer still leaves the registry's, so
their pages can be opened.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import quote

import yaml
from fastapi import APIRouter, Request
from geecs_schemas import (
    HOME_LAYOUT_FILENAME,
    SCREENS_DIRNAME,
    HomeLayout,
    load_families,
)
from geecs_schemas.screens import screen_artifact

from geecs_control_room.device_pages import catalogue, db_devices, kind_of, roster_kind, roster_states, state_word  # fmt: skip
from geecs_control_room.home_site import Experiment, Service, Site, own_id
from geecs_control_room.home_sources import Sources
from geecs_control_room.home_view import experiment_view, systems_view
from geecs_control_room.module_client import (
    ModuleClient,
    ModuleUnavailable,
    gateway_problem,
)
from geecs_control_room.screens import KIT_STATE, registry
from geecs_control_room.settings import Settings

#: The cause's words, most telling first; ``live`` is never a cause.
_WORDS = ("error", "not answering", "unreachable", "stale", "off", "unknown")
#: Role names shown per word before "+N".
_NAMED = 3
_LINK_TITLES = {"scanner": "Scanner", "portal": "Data Portal", "logbook": "Logbook", "transport": "Transport", "config_editor": "Config editor"}  # fmt: skip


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
) -> dict[str, list[dict[str, Any]]]:
    """Sort the roster into ``not_live`` and ``in_alarm`` (a device may sit in both); ``unread`` names the devices without detail."""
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
        row["kit"] = KIT_STATE.get(state, "unknown")
        if state != "live":
            lists["not_live"].append(row | {"cause": cause(state, detail)})
        if state == "error" or any(e.get("verdict") == "error" for e in roles):
            lists["in_alarm"].append(row | {"cause": cause(state, detail, ("error",))})
    return lists


def words(names: list[str], roster: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The roster's state word for each of ``names``, one the roster lacks included (the pickers' rule)."""
    states = roster_states(roster)
    return {name: state_word(states, name) for name in names}


async def device_lists(settings: Settings, module: ModuleClient) -> dict[str, Any]:
    """The devices, the lists and the words, or why the module could not be read (the registry's devices are given regardless)."""
    found = catalogue(settings)

    def silent(detail: str) -> dict[str, Any]:
        return {"ok": False, "detail": detail, "devices": found.rows, "problem": found.problem}  # fmt: skip

    try:
        status, body = await module.devices()
    except ModuleUnavailable as exc:
        return silent(f"the module did not answer: {exc}")
    if status != 200:
        return silent(f"the module answered {status}: {body.get('detail', body)}")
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

    answers = await asyncio.gather(*(detail(d) for d in roster))
    details = dict(zip([d["name"] for d in roster], answers))
    lists = sort_devices(roster, details)
    devices = [{"name": d["name"], "family": d.get("family"), "kind": roster_kind(d)} for d in roster]  # fmt: skip
    listed = {d["name"] for d in roster}
    devices += [r for r in found.rows if r["name"] not in listed]
    named = [r["name"] for r in found.rows] + [r["name"] for r in db_devices(roster)]
    problem = "; ".join(p for p in (gateway_problem(body)[1], found.problem) if p)
    answer = {"ok": True, "devices": devices, "problem": problem} | lists
    return answer | {"words": words(named, roster)}


@dataclass
class Entry:
    """One launcher entry: where it opens, or why it cannot (``href`` empty). A page of this Control Room is a path without its leading slash; a setting may itself be a path (``/canopy``) on the front door."""

    name: str
    title: str
    href: str = ""
    reason: str = ""


@dataclass
class Launcher:
    """The screens ``home.yaml`` lists, the device kinds it names, its links, and what is wrong with it."""

    areas: list[tuple[str, list[Entry]]] = field(default_factory=list)
    device_pages: list[Entry] = field(default_factory=list)
    links: list[Entry] = field(default_factory=list)
    problem: str = ""


def _titled(stem: str) -> str:
    words = stem.replace("_", " ").replace("-", " ")
    return words[:1].upper() + words[1:]


def launcher(settings: Settings) -> Launcher:
    """Read ``<experiment>/home.yaml``; a missing screen, family or link setting is an entry with its reason."""
    folder = settings.experiment_dir
    path = folder / HOME_LAYOUT_FILENAME
    if not path.is_file():
        return Launcher(problem=f"no {HOME_LAYOUT_FILENAME} in {settings.experiment}")
    try:
        layout = HomeLayout.from_path(path)
    except (ValueError, yaml.YAMLError, OSError) as exc:
        return Launcher(problem=str(exc))

    def screen(name: str) -> Entry:
        path = screen_artifact(folder / SCREENS_DIRNAME, name, settings.configs_root)
        if path is None:
            why = f"no {SCREENS_DIRNAME}/{name}.yaml or {name}.screen.json"
            return Entry(name, _titled(name), reason=why)
        if path.suffix == ".yaml":
            return Entry(name, _titled(name), f"screens/{quote(name)}")
        # an operator screen, drawn by Canopy's viewer
        return Entry(name, _titled(name), f"{settings.browser_url}/screens/operator.html?screen={quote(name)}")  # fmt: skip

    installed = load_families()

    def pages(page: Any) -> Entry:
        if unknown := [f for f in page.families if f not in installed]:
            return Entry(page.title, page.title, reason=f"no family {', '.join(unknown)} installed")  # fmt: skip
        kinds = {kind_of(f) for f in page.families} - {None}
        if len(kinds) != 1:
            return Entry(page.title, page.title, reason="no one page draws its families")  # fmt: skip
        return Entry(page.title, page.title, f"device/{kinds.pop()}")

    def link(word: str) -> Entry:
        url = settings.editor_url() if word == "config_editor" else settings.links.get(word, "")  # fmt: skip
        why = "" if url else f"not configured: GEECS_CONTROL_ROOM_{word.upper()}_URL"
        return Entry(word, _LINK_TITLES.get(word, word), url, why)

    areas = [(a.title, [screen(n) for n in a.screens]) for a in layout.areas]
    return Launcher(areas, [pages(p) for p in layout.device_pages], [link(w) for w in layout.links])  # fmt: skip


def _door(entry: Entry, note: str = "") -> dict[str, str]:
    return {"title": entry.title, "url": entry.href, "note": entry.reason or note}


def own_tab(settings: Settings, found: Launcher) -> dict[str, Any]:
    """Return this experiment's buttons and screens, as its tab shows them.

    ``home.yaml``'s screens and device kinds in its order, then the pages every
    experiment has. A link it names is a button, except the transport overview,
    which is a screen.
    """
    buttons = [_door(e) for e in found.links if e.name != "transport"]
    buttons.append({"title": "Presets", "url": "presets", "note": ""})
    listed = [e for _, entries in found.areas for e in entries] + found.device_pages
    doors = [_door(e) for e in listed]
    doors += [_door(e, "Every station, first to last") for e in found.links if e.name == "transport"]  # fmt: skip
    doors += [
        {"title": "Setups", "url": "setups", "note": "Every saved setup, applied step by step"},
        {"title": "Camera panels", "url": "camera-panels", "note": "Saved sets of cameras, shown together"},
    ]  # fmt: skip
    return {
        "links": buttons,
        "screens": doors,
        "problem": found.problem,
        "edit": settings.editor_url("home_layout", HOME_LAYOUT_FILENAME),
    }


async def restart_page(settings: Settings, site: Site, sources: Sources, device: str) -> str:  # fmt: skip
    """Troubleshoot's page that restarts the IOC of a native device; "" where the one running IOC of its name is not known.

    The IOC is the registry's ``ioc``, else the service named after the device
    (``U_Box``: ``u-box``); whether it may be restarted is asked there.
    """
    if not settings.troubleshoot_url or site.server_ioc_status_file is None:
        return ""
    try:
        entry = registry(settings.experiment_dir)[0].devices.get(device)
    except (ValueError, yaml.YAMLError, OSError):
        return ""
    if entry is None:
        return ""
    ioc = entry.ioc or device.lower().replace("_", "-")
    status = await sources.systems(site.server_ioc_status_file)
    hosts = [h["host"] for h in status.get("hosts") or [] for s in h["services"] if s["name"] == ioc and s["state"] in ("running", "restarting")]  # fmt: skip
    return f"{settings.troubleshoot_url}/restart/{quote(hosts[0], safe='')}/{quote(ioc, safe='')}" if len(hosts) == 1 else ""  # fmt: skip


def router(settings: Settings, site: Site, problem: str, sources: Sources, now: Callable[[], dt.datetime]) -> APIRouter:  # fmt: skip
    """The page, the read it polls and this experiment's device read."""
    r = APIRouter()
    own = own_id(settings.experiment)

    async def nothing() -> None:
        return None

    async def experiment(request: Request, exp: Experiment) -> dict[str, Any]:
        here, module = exp.id == own, request.app.state.module
        scanner = exp.server_scanner_url or (settings.scanner_url if here else "")
        if here:
            devices = sources.devices("here", lambda: device_lists(settings, module))
        else:
            room = exp.server_control_room_url
            devices = sources.devices(room) if room else nothing()
        run, found = await asyncio.gather(sources.run(scanner) if scanner else nothing(), devices)  # fmt: skip
        view = experiment_view(site, exp, run, found, now().date(), here)
        if here:
            tab = own_tab(settings, launcher(settings))
            view |= {"links": tab["links"] + view["links"], "screens": tab["screens"] + view["screens"], "problem": tab["problem"], "edit": tab["edit"]}  # fmt: skip
        return view

    async def service(svc: Service) -> dict[str, Any]:
        health = await sources.health(svc.server_health_url) if svc.server_health_url else None  # fmt: skip
        return {"title": svc.title, "url": svc.url, "note": svc.note, "health": health}

    async def systems() -> dict[str, Any]:
        path = site.server_ioc_status_file
        return systems_view(site, await sources.systems(path) if path else None, now())

    @r.get("/")
    async def home(request: Request) -> Any:
        return request.app.state.templates.TemplateResponse(request, "home.html", {"site": site, "problem": problem})  # fmt: skip

    @r.get("/api/state")
    async def state(request: Request) -> dict[str, Any]:
        experiments, services, hosts = await asyncio.gather(
            asyncio.gather(*(experiment(request, e) for e in site.experiments)),
            asyncio.gather(*(service(s) for s in site.services)),
            systems(),
        )
        return {"facility": site.facility, "experiments": experiments, "services": services, "systems": hosts, "troubleshoot": settings.troubleshoot_url}  # fmt: skip

    @r.get("/api/home/devices")
    async def devices(request: Request) -> dict[str, Any]:
        return await device_lists(settings, request.app.state.module)

    return r
