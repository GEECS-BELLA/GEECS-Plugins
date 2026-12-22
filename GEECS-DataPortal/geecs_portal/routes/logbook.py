"""Send a rendered plot into the scan's logbook entry."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from geecs_data_utils import ScanTag

from geecs_portal import analysis_runs, logbook_send
from geecs_portal.routes.common import _run_day
from geecs_portal.state import PortalState, get_state

router = APIRouter()


class FitToLogbook(BaseModel):
    """One fit's numbers as the Plot tab lists them under the plot."""

    #: The table's heading: ``"Y Polynomial fit"`` (``· 11-03 S005`` in an overlay).
    title: str = Field(min_length=1, max_length=200)
    formula: str = Field("", max_length=200)
    #: ``(name, "value ± error")`` per fitted number, as shown.
    terms: list[tuple[str, str]] = Field(default_factory=list, max_length=20)
    r2: Optional[float] = None
    points: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _short_terms(self) -> "FitToLogbook":
        for name, text in self.terms:
            if len(name) > 40 or len(text) > 80:
                raise ValueError("a fit term is a short name and its value")
        return self


class PlotToLogbook(BaseModel):
    """One image on its way to the scan logbook, from one of two sources.

    ``image``: a rendered plot as a data URL rather than multipart form
    data — the page already holds one (``Plotly.toImage`` returns it)
    and form parsing would pull in ``python-multipart``, which this
    package does not otherwise need. Base64 costs a third in size, which
    a plot PNG can afford.

    ``path``: an artifact an analysis run produced, named as the run
    listing names it (relative to ``analysis/ScanNNN/``). The portal
    reads it off the share itself, under the artifact route's
    containment rule, so a client that has only a reference — the MCP
    server posting an agent's figures — never moves image bytes.
    Exactly one of the two is given.
    """

    #: The logbook requires a name on every entry and invents none.
    #: ``\S`` because a blank one survives ``min_length`` and is then the
    #: logbook's 422 — our malformed request arriving as the peer's fault.
    author: str = Field(min_length=1, max_length=120, pattern=r"\S")
    #: ``data:image/png;base64,…`` — the only data-URL form accepted.
    image: str = Field("", max_length=12_000_000)
    #: An analysis artifact's listing path (``UC_Crop/.../summary.png``);
    #: raster images only, the artifact route's inline set.
    path: str = Field("", max_length=1_000)
    #: Alt text: what the plot shows. Also names its fits and description.
    caption: str = Field("", max_length=300)
    #: What the sender wrote about the plot: text in the entry, in its notes
    #: list above the images. Empty writes none.
    description: str = Field("", max_length=logbook_send.MAX_DESCRIPTION_CHARS)
    #: The portal URL that made it — the page state IS the analysis.
    source_url: str = Field("", max_length=4_000)
    #: Append to this entry when the page already made one for the scan.
    #: Anchored to the logbook's id alphabet (``uuid4().hex[:12]``): the
    #: value becomes a path segment in the URLs we build, and a ``/`` or a
    #: ``..`` in it would address some other route under that base.
    entry: str = Field("", max_length=64, pattern=r"^[0-9a-f]*$")
    #: ``entry`` must exist: a missing one is a 404, not a fresh entry.
    #: For a client that made the entry itself (the MCP server's agent
    #: draft); the page's own memory of an entry may go stale, its default.
    entry_required: bool = False
    #: The settings set the plot was drawn with, whole, as the page read it
    #: at send time: stored in the entry beside the image, so the plot can
    #: be drawn again after the set has changed. A rendered plot's only (an
    #: artifact was drawn by an analysis, not by a set); kept as sent, its
    #: size capped by the send.
    settings: Optional[dict] = None
    #: The name that set had. Recorded with the settings, never read back.
    settings_name: str = Field("", max_length=64)
    #: The plot's fit results (the Plot tab's tables under the plot),
    #: written into the entry as text above the images.
    fits: list[FitToLogbook] = Field(
        default_factory=list, max_length=logbook_send.MAX_FIT_LINES
    )

    @model_validator(mode="after")
    def _one_source(self) -> "PlotToLogbook":
        if bool(self.image) == bool(self.path):
            raise ValueError("give exactly one of 'image' (a data URL) or 'path'")
        if self.settings is not None and not self.image:
            raise ValueError("'settings' go with a rendered 'image', not a 'path'")
        if self.entry_required and not self.entry:
            raise ValueError("entry_required needs an 'entry'")
        return self


def _artifact_image(
    portal: PortalState, uid: str, day: str, relative: str
) -> tuple[bytes, str, str, ScanTag]:
    """(bytes, filename, content type, the scan's tag) of one raster artifact, or 404/400.

    The same gate as ``GET /run/{uid}/artifact`` (the feature must be on,
    the run must resolve to a scan folder); the containment, the inline
    set and the size cap are ``analysis_runs.read_inline_artifact``'s —
    one artifact contract for the route that serves and the route that
    forwards. Only the inline raster set is sent — the logbook stores
    images and PDFs, and a sidecar table is not a figure.
    """
    portal.analysis_available()
    _, _, analysis_folder, tag = portal.analysis_context(uid, day)
    try:
        found = analysis_runs.read_inline_artifact(
            analysis_folder, relative, max_bytes=logbook_send.MAX_PLOT_BYTES
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=503, detail=f"artifact unreadable: {exc}"
        ) from exc
    if found is None:
        raise HTTPException(status_code=404, detail="no such artifact")
    return (*found, tag)


@router.post("/api/run/{uid}/logbook", status_code=201)
def run_logbook_send(
    uid: str,
    payload: PlotToLogbook,
    request: Request,
    day: str = "",
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """Put one image — a rendered plot, or a run's artifact — into this scan's entry.

    The portal's **second** write verb (after the analysis runs; the
    analysis documents' saves are the configurator's) and, like it, an
    explicit act: nothing is sent that a person (or, through the MCP server, an agent) did not ask
    for.  It writes to the logbook's own service through that service's
    public API, and touches neither the scans tree nor any portal state
    (an artifact source is READ off the analysis tree, nothing more).

    Ladder: no absolute ``--logbook-url`` / not this experiment / no
    scan number or day → 404 (there is no entry for it to join) · a
    malformed image → 400 · an artifact path that does not resolve →
    404, one that is not a raster image → 400 · the logbook unreachable
    → 503 · the logbook refusing → its own status for the verdicts that
    are about this payload (409/413/415, and 404 for an ``entry_required``
    entry that is gone — never a fresh one), else 502.  The reply carries
    the attachment ``link`` the body now shows, so a caller appending
    more can cite it, and the entry's ``url`` as the browser reaches it
    (the browser base, never the address this process dialled).  With
    ``settings`` (the Plot tab sends the set the plot was drawn with) the
    entry also gets that document as an attachment, ``settings_link`` in
    the reply; null when none came or the logbook did not take it.
    """
    detail = portal.load_run(uid)
    if not portal.logbook_send_allowed(detail):
        raise HTTPException(
            status_code=404, detail="no logbook entry this scan could join"
        )
    if payload.path:
        # The artifact lives under the RESOLVED folder, so the entry it
        # joins is that folder's scan: its tag names the day and the
        # number.  The start document's time is stamped later than the
        # folder is claimed, so across midnight the two disagree, and
        # the figure must not land on the next day's same-numbered scan.
        png, name, content_type, tag = _artifact_image(portal, uid, day, payload.path)
        day_iso = f"{tag.year:04d}-{tag.month:02d}-{tag.day:02d}"
        scan = tag.number
        filename = f"scan{scan:03d}-{name}"
    else:
        # _run_day, not _resolved_folder: the folder is not wanted, and
        # resolving one stats the SMB share.  A rendered plot's send
        # touches the scans mount not at all.
        run_day = _run_day(detail, day)
        if not portal.logbook_sendable(detail, run_day):
            raise HTTPException(
                status_code=404, detail="no logbook entry this scan could join"
            )
        try:
            png = logbook_send.decode_png_data_url(payload.image)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        day_iso, scan = run_day.isoformat(), detail.summary.scan_number
        filename, content_type = f"scan{scan:03d}-plot.png", "image/png"
    try:
        result = logbook_send.send_plot(
            base_url=portal.logbook_send_base,
            day=day_iso,
            scan=scan,
            author=payload.author.strip(),
            png=png,
            caption=payload.caption,
            source_url=payload.source_url,
            entry_id=payload.entry or None,
            filename=filename,
            content_type=content_type,
            client=portal.logbook_client,
            entry_required=payload.entry_required,
            settings=payload.settings,
            settings_name=payload.settings_name,
            fits=tuple(
                logbook_send.SentFit(f.title, f.formula, tuple(f.terms), f.r2, f.points)
                for f in payload.fits
            ),
            description=payload.description,
        )
    except ValueError as exc:  # the image or the settings: too big, or empty
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except logbook_send.LogbookUnreachable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except logbook_send.LogbookRefused as exc:
        # 409/413/415 are verdicts on what we sent and mean the same
        # to our caller; anything else is the peer's own trouble, and
        # a peer's 500 must not read as ours. A missing required entry is
        # the caller's own entry not being there: its 404.
        verdicts = (404, 409, 413, 415) if payload.entry_required else (409, 413, 415)
        status = exc.status if exc.status in verdicts else 502
        raise HTTPException(status_code=status, detail=exc.detail) from exc
    return JSONResponse(
        {
            "entry_id": result.entry_id,
            "appended": result.appended,
            "url": f"{portal.logbook_browser_base(request)}/entry/{result.entry_id}",
            "link": result.link,
            # The settings document's link when settings came with the plot
            # and the logbook kept them; null otherwise.
            "settings_link": result.settings_link,
        },
        status_code=201,
    )
