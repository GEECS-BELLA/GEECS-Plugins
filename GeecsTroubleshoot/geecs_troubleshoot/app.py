"""The app: the page, a case's page, and the API under them.

A page address names a path (``/device/<name>/<problem>``) and creates nothing;
``POST /api/cases`` alone does, and it posts nothing: ``.../post`` does. ``GET /api/cases/<id>`` is the whole case.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Optional
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi import Path as InPath
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from geecs_web_theme.web import (
    ForwardedPrefixMiddleware,
    RevalidatingStaticFiles,
    make_templates,
    mount_theme,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from geecs_troubleshoot import restart
from geecs_troubleshoot.desk import Desk
from geecs_troubleshoot.models import ONLY_RESTART, Case, Subject, day_and_number, named
from geecs_troubleshoot.paths import PROBLEMS, problem_title
from geecs_troubleshoot.post import Logbook, subject_title
from geecs_troubleshoot.reads import NotHere, Reads, Unread
from geecs_troubleshoot.settings import Experiment, Settings
from geecs_troubleshoot.store import Store
from geecs_troubleshoot.subjects import Subjects
from geecs_troubleshoot.talk import add_chat

_PKG = Path(__file__).resolve().parent
#: A host or a service in an address; the two make a subject's name.
Part = Annotated[str, InPath(max_length=59)]


class Report(BaseModel):
    """What the button sends."""

    model_config = ConfigDict(extra="forbid")

    subject: Subject
    problem: str
    scan: Optional[str] = Field(None, max_length=120)
    reporter: str = Field(max_length=120)

    _named = field_validator("reporter")(named)

    @model_validator(mode="after")
    def _scan_named(self) -> "Report":
        """A case about a scan says which, and no other does."""
        if (self.subject.kind == "scan") != (self.scan is not None):
            raise ValueError("a scan is picked for a problem of a scan, and for no other")  # fmt: skip
        if self.scan:
            day, number = day_and_number(self.scan)
            self.scan = (
                f"{day}/{number}"  # one way to write it: two reports of it are the same
            )
        return self


class PressIn(BaseModel):
    """What a button on a case sends: who pressed it."""

    model_config = ConfigDict(extra="forbid")

    by: str = Field(max_length=120)
    _named = field_validator("by")(named)


class RestartAloneIn(PressIn):
    """What the restart button sends with no case: also the press's own id, the same when it is sent again."""

    id: str = Field(pattern=r"^[0-9a-f]{10,32}$")


class CaseOut(Case):
    """A case with what its page needs beside it."""

    title: str
    problem_title: str
    entry_url: str = ""
    #: The scan's page in the Data Portal.
    scan_url: str = ""
    #: The logbook does not have one of its restarts yet, and is still tried.
    posting: bool = False


def _scan_url(settings: Settings, case: Case) -> str:
    if case.subject.kind != "scan" or not case.scan or not settings.portal_browser_url:
        return ""
    day, number = day_and_number(case.scan)
    return f"{settings.portal_browser_url}/run/jump/{day}?prefer={number}&experiment={quote(case.experiment)}"  # fmt: skip


def _shown(settings: Settings, desk: Desk, case: Case) -> CaseOut:
    """Add to a case what its page needs."""
    exp = next((e for e in settings.experiments if e.name == case.experiment), None)
    url = f"{exp.logbook_browser_url}/entry/{case.entry_id}" if exp and exp.logbook_browser_url and case.entry_id else ""  # fmt: skip
    picked = problem_title(case.subject.kind, case.problem)
    return CaseOut(**case.model_dump(), title=subject_title(case), problem_title=picked, entry_url=url, scan_url=_scan_url(settings, case), posting=desk.posting(case))  # fmt: skip


def _pages(app: FastAPI, templates: Jinja2Templates, store: Store, chat: bool) -> None:  # fmt: skip
    """The pages: the form, which an address may prefill, and a case."""

    def page(request: Request, kind: str = "", name: str = "", problem: str = "") -> Any:  # fmt: skip
        return templates.TemplateResponse(request, "report.html", {"kind": kind, "name": name, "problem": problem})  # fmt: skip

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> Any:
        return page(request)

    @app.get("/device/{name}", response_class=HTMLResponse)
    @app.get("/device/{name}/{problem}", response_class=HTMLResponse)
    async def device(request: Request, name: str, problem: str = "") -> Any:
        return page(request, "device", name, problem)

    @app.get("/ioc/{host}/{service}", response_class=HTMLResponse)
    @app.get("/ioc/{host}/{service}/{problem}", response_class=HTMLResponse)
    async def ioc(request: Request, host: str, service: str, problem: str = "") -> Any:
        return page(request, "ioc", f"{host}/{service}", problem)

    @app.get("/restart/{host}/{service}", response_class=HTMLResponse)
    async def restart_page(request: Request, host: Part, service: Part) -> Any:
        """The restart of one IOC, without a report: any page may link here."""
        return templates.TemplateResponse(request, "restart.html", {"host": host, "service": service, "found": True})  # fmt: skip

    @app.get("/scanner/{experiment}", response_class=HTMLResponse)
    @app.get("/scanner/{experiment}/{problem}", response_class=HTMLResponse)
    async def scanner(request: Request, experiment: str, problem: str = "") -> Any:
        return page(request, "scanner", experiment, problem)

    @app.get("/scan/{experiment}", response_class=HTMLResponse)
    @app.get("/scan/{experiment}/{problem}", response_class=HTMLResponse)
    async def scan(request: Request, experiment: str, problem: str = "") -> Any:
        """Which one is in the query, for the page's script: ``?day=2026-12-08&scan=11``."""
        return page(request, "scan", experiment, problem)

    @app.get("/cases/{id}", response_class=HTMLResponse)
    async def case_page(request: Request, id: str) -> Any:
        found = store.get(id)
        return templates.TemplateResponse(request, "case.html", {"id": id, "found": found is not None, "chat": chat}, status_code=200 if found else 404)  # fmt: skip


async def _reportable(settings: Settings, subject: Subject, subjects: Subjects) -> Experiment:  # fmt: skip
    """Return the experiment whose logbook takes the case; refuse a subject no list has, or one off on purpose."""
    if (row := await subjects.find(subject)) is None:
        raise HTTPException(404, f"{subject.name} is not in the list")
    if row.get("dormant") is not None:
        raise HTTPException(409, f"{subject.name} is off on purpose: {row['dormant'] or 'no reason given'}")  # fmt: skip
    own = {"device": row.get("experiment", ""), "scanner": subject.name, "scan": subject.name}  # fmt: skip
    return settings.experiment(own.get(subject.kind, "")) or settings.experiments[0]


def _api(app: FastAPI, settings: Settings, subjects: Subjects, desk: Desk, store: Store, now: Callable[[], dt.datetime]) -> None:  # fmt: skip
    """The JSON API."""

    @app.get("/api/subjects")
    async def listing() -> dict[str, Any]:
        """The pick lists and the problems of each kind."""
        return await subjects.listing()

    @app.get("/api/scans/{experiment}")
    async def scans(experiment: str, day: Optional[dt.date] = None) -> dict[str, Any]:
        """A day's scans; of no day given, the last one's that has any."""
        if (exp := settings.experiment(experiment)) is None:
            raise HTTPException(404, f"no experiment {experiment}")
        try:
            return await subjects.scans(exp, day, now().date())
        except Unread as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/cases", status_code=201)
    async def report(body: Report, response: Response) -> CaseOut:
        """Open a case; the same report within half an hour answers 200 with the one there is."""
        if body.problem not in PROBLEMS[body.subject.kind]:
            raise HTTPException(422, f"no problem {body.problem!r} for this kind")
        exp = await _reportable(settings, body.subject, subjects)
        case, new = desk.open(exp, body.subject, body.problem, body.scan, body.reporter)  # fmt: skip
        if not new:
            response.status_code = 200
        return _shown(settings, desk, case)

    @app.get("/api/cases/{id}")
    async def one(id: str) -> CaseOut:
        """The whole case."""
        if (case := store.get(id)) is None:
            raise HTTPException(404, f"no case {id}")
        return _shown(settings, desk, case)


def _posts(app: FastAPI, settings: Settings, desk: Desk, store: Store) -> None:
    """The post of a case, which only a press makes."""

    @app.post("/api/cases/{id}/post", status_code=202)
    async def post(id: str, body: PressIn) -> CaseOut:
        """Post the checked case to the logbook; the case says how it goes."""
        case = store.get(id)
        if case is None or case.problem == ONLY_RESTART:
            raise HTTPException(404, f"no report {id}")
        if case.status != "checked":
            raise HTTPException(409, "It is still being checked")
        return _shown(settings, desk, desk.post(case, body.by))


async def _offer(desk: Desk, case: Case) -> dict[str, Any]:
    """Whether the case's IOC may be restarted now, and what to say before it is; else why not."""
    try:
        ioc, first = await desk.offer(case)
    except NotHere as exc:
        return {"shown": False, "why": str(exc)}
    except (restart.NotNow, Unread) as exc:
        return {"shown": True, "can": False, "why": str(exc)}
    return {"shown": True, "can": True, "host": ioc.host, "service": ioc.service, "stops": restart.stops(ioc), "first": first}  # fmt: skip


async def _begun(settings: Settings, desk: Desk, press: Awaitable[Case]) -> CaseOut:  # fmt: skip
    """The case of a restart that began; one that did not is refused with why."""
    try:
        return _shown(settings, desk, await press)
    except NotHere as exc:
        raise HTTPException(404, f"Not restarted: {exc}") from exc
    except (restart.NotNow, Unread) as exc:
        raise HTTPException(409, f"Not restarted: {exc}") from exc


def _restarts(app: FastAPI, settings: Settings, desk: Desk, store: Store) -> None:  # fmt: skip
    """The restart of a case's IOC, or of any IOC with no report: whether it can be offered now, and the press."""

    def known(id: str) -> tuple[Case, Experiment]:
        case = store.get(id)
        exp = case and next((e for e in settings.experiments if e.name == case.experiment), None)  # fmt: skip
        if case is None or exp is None:
            raise HTTPException(404, f"no case {id}")
        return case, exp

    @app.get("/api/cases/{id}/restart")
    async def offered(id: str) -> dict[str, Any]:
        """Whether the case's IOC may be restarted now; ``shown`` false: there is nothing to say about it."""
        case, _ = known(id)
        return await _offer(desk, case)

    @app.get("/api/restart/{host}/{service}")
    async def offered_alone(host: Part, service: Part) -> dict[str, Any]:
        """Whether the IOC may be restarted now."""
        return await _offer(desk, desk.unreported(f"{host}/{service}"))

    @app.post("/api/cases/{id}/restart", status_code=202)
    async def press(id: str, body: PressIn) -> CaseOut:
        """Restart it; the case's ``restarts`` say how it goes."""
        case, exp = known(id)
        return await _begun(settings, desk, desk.restart(exp, case, body.by))

    @app.post("/api/restart/{host}/{service}", status_code=202)
    async def press_alone(host: Part, service: Part, body: RestartAloneIn) -> CaseOut:
        """Restart it; the case that comes back says how it goes. Sent again, it is the same restart."""
        return await _begun(
            settings, desk, desk.restart_alone(f"{host}/{service}", body.by, body.id)
        )


def create_app(
    settings: Settings,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    logbook_transport: Optional[httpx.AsyncBaseTransport] = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now().astimezone(),
    chat_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> FastAPI:
    """Build the app; the transports are the tests' seams."""
    reads, logbook = Reads(settings, transport), Logbook(logbook_transport)
    subjects = Subjects(reads)
    store = Store(settings.state_dir / "cases.db")
    desk = Desk(reads, logbook, store, now)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        desk.start()
        yield
        await desk.stop()
        await reads.aclose()
        await logbook.aclose()
        store.close()

    app = FastAPI(title="GEECS Troubleshoot", lifespan=lifespan)
    app.add_middleware(ForwardedPrefixMiddleware)
    mount_theme(app)
    app.mount("/static", RevalidatingStaticFiles(directory=str(_PKG / "static")), name="static")  # fmt: skip

    _pages(app, make_templates(_PKG / "templates"), store, bool(settings.chat_url))

    _api(app, settings, subjects, desk, store, now)
    _posts(app, settings, desk, store)
    if settings.chat_url:
        add_chat(app, settings.chat_url, lambda id: _shown(settings, desk, c) if (c := store.get(id)) else None, chat_transport)  # fmt: skip
    _restarts(app, settings, desk, store)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
