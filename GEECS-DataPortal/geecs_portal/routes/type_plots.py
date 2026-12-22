"""Post a scan type's standard plots into the scan's logbook entry.

The Analysis tab's "post type plots" (``geecs_portal.type_plots`` has the
logbook half): one job on the analysis worker thread runs each of the
type's recipes whose summaries are not on disk yet (all of them with
``redo``), draws each of its plot sets on the scan with the plot pages
themselves (:mod:`geecs_portal.render`), then posts every figure into the
scan's one note, signed by the operator who asked.
An explicit act, like the runs and the plot send: nothing posts unasked.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from geecs_data_utils import ScanTag
from geecs_data_utils.data.sfile import scan_is_settled

from geecs_portal import analysis_runs, logbook_send, render, type_plots
from geecs_portal.routes.logbook import FitToLogbook
from geecs_portal.state import PortalState, get_state

logger = logging.getLogger(__name__)

router = APIRouter()

#: A type's job is kept beside the analyses' under this prefix, so the
#: one-run-per-scan gate covers both and the two keys never collide
#: (an analysis id is a YAML stem or ``namespace/stem``, never ``type:…``).
JOB_PREFIX = "type:"


class TypePlotsRequest(BaseModel):
    """Who asks, for which type, and whether to run its analyses again."""

    #: The type's file stem in ``scan_types/``.
    scan_type: str = Field(min_length=1, max_length=64)
    #: The note's author; ``\\S`` so a blank one is ours to refuse.
    author: str = Field(min_length=1, max_length=120, pattern=r"\S")
    #: Run every recipe again, even where its summaries are on disk.
    redo: bool = False


class ScanTypePlotsRequest(TypePlotsRequest):
    """The logbook's ask: a scan by day and number, so of a named experiment."""

    #: The asker's experiment; empty (a logbook that names none) is served.
    experiment: str = Field(default="", max_length=120)


def _types(portal: PortalState) -> dict:
    if portal.scan_types_dir is None:
        raise HTTPException(
            status_code=404,
            detail="scan types are not configured on this portal "
            "(start it with --configs-root and --experiment)",
        )
    return type_plots.load_scan_types(portal.scan_types_dir)


@router.get("/api/run/{uid}/type-plots")
def type_plots_list(
    uid: str, request: Request, portal: PortalState = Depends(get_state)
) -> JSONResponse:
    """The types this portal offers and this scan's type-plot jobs.

    ``sendable`` says whether a post could reach the logbook at all (an
    absolute ``--logbook-url``, a run of this experiment); the tab hides
    its control when it cannot. ``logbook`` is the logbook as the browser
    reaches it: a finished job's first artifact, ``entry/<id>``, is a
    permalink under it.
    """
    portal.analysis_available()
    types = _types(portal)
    detail = portal.load_run(uid)
    jobs = {
        key[len(JOB_PREFIX) :]: job.to_json()
        for key, job in portal.runner.jobs_for(uid).items()
        if key.startswith(JOB_PREFIX)
    }
    return JSONResponse(
        {
            "types": [
                {
                    "id": stem,
                    "title": scan_type.title(stem),
                    "description": scan_type.description or "",
                    "recipes": list(scan_type.recipes),
                    "plot_sets": [p.model_dump() for p in scan_type.plot_sets],
                }
                for stem, scan_type in types.items()
            ],
            "jobs": jobs,
            "sendable": portal.logbook_send_allowed(detail),
            "logbook": portal.logbook_browser_base(request),
        },
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/api/run/{uid}/type-plots", status_code=202)
def type_plots_start(
    uid: str,
    payload: TypePlotsRequest,
    day: str = "",
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """Run the type's analyses as needed and post their summaries (202 + the job).

    Ladder: runs off or no types configured 404 · no logbook to send to
    404 · unknown type 404 · folder unresolvable 404 · the scan still
    recording 409 (a summary of half a scan would be posted as the scan's)
    · a run already in progress for this scan 409 (its record in the body).
    Past that, everything — a recipe that fails, the logbook refusing —
    lands in the job record.
    """
    portal.analysis_available()
    types = _types(portal)
    detail = portal.load_run(uid)
    if not portal.logbook_send_allowed(detail):
        raise HTTPException(
            status_code=404, detail="no logbook entry this scan could join"
        )
    scan_type = types.get(payload.scan_type)
    if scan_type is None:
        raise HTTPException(
            status_code=404, detail=f"no scan type: {payload.scan_type!r}"
        )
    _, folder, analysis_folder, tag = portal.analysis_context(uid, day)
    if not scan_is_settled(folder):
        raise HTTPException(
            status_code=409,
            detail="the scan is still recording: post its plots once it has finished",
        )
    stem = payload.scan_type
    operator = payload.author.strip()
    config_dir = Path(portal.processing_config_dir)
    infos = portal.processing_infos()

    iso_day = f"{tag.year:04d}-{tag.month:02d}-{tag.day:02d}"

    def run(report: analysis_runs.RunReport) -> Optional[list]:
        figures, notes = _figures(
            portal,
            scan_type.recipes,
            infos,
            config_dir,
            analysis_folder,
            tag,
            payload.redo,
        )
        try:
            drawn, why = _plot_sets(portal, scan_type.plot_sets, iso_day, tag)
        finally:
            # a browser's pages filled this process's tile caches; give the
            # memory back before the post (the analysis runs' own rule)
            if scan_type.plot_sets:
                analysis_runs.release_memory()
        figures += drawn
        notes += why
        over = len(figures) - type_plots.MAX_FIGURES
        if over > 0:
            notes.append(f"{over} more figures: over the {type_plots.MAX_FIGURES} a post carries")  # fmt: skip
            figures = figures[: type_plots.MAX_FIGURES]
        if not figures:
            report.outcome(
                {
                    "state": analysis_runs.NO_DATA,
                    "degraded": False,
                    "message": "nothing to post: "
                    + (
                        "; ".join(notes) or "the type names no recipe or plot set"
                    ),  # fmt: skip
                    "counts": {"posted": 0, "not_posted": len(notes)},
                }
            )
            return []
        result = type_plots.post_figures(
            base_url=portal.logbook_send_base,
            day=iso_day,
            scan=tag.number,
            stem=stem,
            title=scan_type.title(stem),
            operator=operator,
            figures=figures,
            notes=notes,
            client=portal.logbook_client,
        )
        report.outcome(
            {
                "state": analysis_runs.DONE,
                "degraded": bool(notes),
                "message": "; ".join(notes) or None,
                "counts": {"posted": len(figures), "not_posted": len(notes)},
            }
        )
        logger.info(
            "type plots %s on scan %s: %s entry %s, %d figures",
            stem,
            tag.number,
            result.action,
            result.entry_id,
            len(figures),
        )
        return [f"entry/{result.entry_id}", *result.links]

    try:
        job = portal.runner.start(uid, JOB_PREFIX + stem, run)
    except analysis_runs.RunInProgress as exc:
        return JSONResponse(
            {"detail": "a run is in progress for this scan", "job": exc.job.to_json()},
            status_code=409,
        )
    except RuntimeError as exc:  # shutting down
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse(job.to_json(), status_code=202)


def _figures(
    portal: PortalState,
    recipes: list[str],
    infos: dict,
    config_dir: Path,
    analysis_folder: Path,
    tag: ScanTag,
    redo: bool,
) -> tuple[list[type_plots.Figure], list[str]]:
    """Each recipe's summary figures, its analysis run first where they are missing.

    A recipe that cannot run or draws nothing is a note, never the end of
    the post: the others' figures still go. A destructive kind is never
    run from here (it would need the scan number typed, which this act does
    not ask for): it is a note too.
    """
    figures: list[type_plots.Figure] = []
    notes: list[str] = []
    for recipe in recipes:
        info = infos.get(recipe)
        if info is None:
            notes.append(f"{recipe}: not a loadable analysis on this portal")
            continue
        if info.destructive:
            notes.append(f"{recipe}: deletes data, so it is never run from a scan type")
            continue
        found = type_plots.summary_images(analysis_folder, info.output_name)
        if redo or not found:
            why = _run(portal, recipe, config_dir, tag)
            if why:
                notes.append(f"{recipe}: {why}")
                continue
            found = type_plots.summary_images(analysis_folder, info.output_name)
        if not found:
            notes.append(f"{recipe}: drew no summary figure")
            continue
        figures.extend(_read(analysis_folder, found, recipe, tag, notes))
    return figures, notes


def _plot_sets(
    portal: PortalState, plot_sets: list, day: str, tag: ScanTag
) -> tuple[list[type_plots.Figure], list[str]]:
    """Each plot set drawn on the scan by its page, headless; a set that does not draw is a note.

    The picture is the one the page's Send posts, with the set frozen
    beside it as Send freezes it. A render writes nothing (the renderer
    refuses every request that is not a read).
    """
    figures: list[type_plots.Figure] = []
    notes: list[str] = []
    if not plot_sets:
        return figures, notes
    if not portal.plot_page or portal.renderer is None or not portal.render_base:
        why = (
            "the plot pages are not mounted on this portal"
            if not portal.plot_page
            else "this portal draws no plot sets (install the render extra and "
            "its browser: playwright install chromium)"
        )
        return figures, [f"shared/{p.set} ({p.page}): {why}" for p in plot_sets]
    for plot_set in plot_sets:
        name = f"shared/{plot_set.set} ({plot_set.page})"
        url = render.page_url(
            portal.render_base,
            page=plot_set.page,
            set_stem=plot_set.set,
            day=day,
            scan=tag.number,
        )
        try:
            shown = portal.renderer(url)
        except render.RenderFailed as exc:
            notes.append(f"{name}: {exc}")
            continue
        except Exception as exc:  # one set's failure is a note, not the post's end
            logger.exception("type plots: rendering %s failed", url)
            notes.append(f"{name}: not drawn ({type(exc).__name__}: {exc})")
            continue
        if len(shown.png) > logbook_send.MAX_PLOT_BYTES:
            notes.append(f"{name}: its picture is over the send cap")
            continue
        try:
            sized = len(json.dumps(shown.settings, allow_nan=False))
        except ValueError:  # a NaN or infinity: the send's own refusal
            notes.append(f"{name}: its settings are not JSON a send carries")
            continue
        if sized > logbook_send.MAX_SETTINGS_BYTES:
            notes.append(f"{name}: its settings are over the send cap")
            continue
        figures.append(
            type_plots.Figure(
                path=url,
                data=shown.png,
                filename=f"scan{tag.number:03d}-{plot_set.page}-{plot_set.set}.png",
                content_type="image/png",
                caption=f"{shown.caption} · {shown.set_name or name}",
                frozen=type_plots.FrozenSet(
                    set_name=shown.set_name,
                    settings=shown.settings,
                    source_url=shown.source_url,
                    fits=_sent_fits(shown.fits, name, notes),
                ),
            )
        )
    return figures, notes


def _sent_fits(
    fits: list[dict], name: str, notes: list[str]
) -> tuple[logbook_send.SentFit, ...]:
    """The page's fits (``fitsOf`` in ``plot_tools.js``), checked as the send route checks them.

    A fit the send's own model (:class:`~geecs_portal.routes.logbook.FitToLogbook`)
    refuses is left out with a note; past :data:`~geecs_portal.logbook_send.MAX_FIT_LINES`
    the rest are dropped, as the send caps them.
    """
    sent: list[logbook_send.SentFit] = []
    for fit in fits[: logbook_send.MAX_FIT_LINES]:
        try:
            checked = FitToLogbook.model_validate(fit)
        except ValidationError:
            notes.append(f"{name}: a fit's numbers could not be read, left out")
            continue
        sent.append(
            logbook_send.SentFit(
                checked.title,
                checked.formula,
                tuple(checked.terms),
                checked.r2,
                checked.points,
            )
        )
    return tuple(sent)


def _read(
    analysis_folder: Path,
    found: list[str],
    recipe: str,
    tag: ScanTag,
    notes: list[str],
) -> list[type_plots.Figure]:
    """Read one recipe's summary rasters; a file that cannot be read is a note."""
    figures: list[type_plots.Figure] = []
    for relative in found:
        try:
            read = analysis_runs.read_inline_artifact(
                analysis_folder, relative, max_bytes=logbook_send.MAX_PLOT_BYTES
            )
        except (ValueError, OSError) as exc:
            notes.append(f"{relative}: {exc}")
            continue
        if read is None:
            notes.append(f"{relative}: gone before it was read")
            continue
        data, name, content_type = read
        figures.append(
            type_plots.Figure(
                path=relative,
                data=data,
                filename=f"scan{tag.number:03d}-{name}",
                content_type=content_type,
                caption=f"{recipe} · {name}",
            )
        )
    return figures


def _run(portal: PortalState, recipe: str, config_dir: Path, tag: ScanTag) -> str:
    """Run one recipe on the scan here, on the job's thread; ``""``, or why it gave nothing."""
    try:
        result = analysis_runs.run_scan_analyzer(
            portal.factory, recipe, config_dir, tag
        )
    except Exception as exc:  # one recipe's failure is a note, not the post's end
        logger.exception("type plots: %s on scan %s failed", recipe, tag.number)
        return f"its analysis failed ({type(exc).__name__}: {exc})"
    finally:
        analysis_runs.release_memory()
    return "" if result is not None else "its analysis found no data"


# --- The same verbs by day and scan number: the logbook's side --------------
#
# The logbook knows a scan by its day and number, never by a run uid, so its
# type picker (GeecsLogbook's ``type_posts``) asks these. Each resolves the
# day's run of that number and hands it to the uid routes above, so the two
# never differ in what they post.


@router.get("/api/scan-types")
def scan_types_list(portal: PortalState = Depends(get_state)) -> JSONResponse:
    """The experiment's scan types, scan-free, and which experiment: what a picker offers.

    Not gated on the analysis feature: a list of names runs nothing. A
    portal without ``--configs-root`` is a 404, as the uid route's.
    """
    types = _types(portal)
    return JSONResponse(
        {
            "experiment": portal.default_experiment,
            "types": [
                {
                    "id": stem,
                    "title": scan_type.title(stem),
                    "description": scan_type.description or "",
                }
                for stem, scan_type in types.items()
            ],
        },
        headers={"Cache-Control": "no-cache"},
    )


def _refusal(portal: PortalState, experiment: str) -> Optional[JSONResponse]:
    """The 409 for a request naming another experiment than this portal's, or None.

    A day and number name a scan only within an experiment. The body's
    ``experiment`` (the one served) tells this refusal from a scan that is
    busy, which the asker retries.
    """
    served = portal.default_experiment
    if not experiment or experiment == served:
        return None
    return JSONResponse(
        {
            "detail": f"this portal serves experiment {served!r}, not "
            f"{experiment!r}: ask that experiment's own portal",
            "experiment": served,
        },
        status_code=409,
    )


def _scan_uid(portal: PortalState, day: str, number: int) -> str:
    """The uid of this experiment's scan *number* on *day*, or 404.

    The scan is named by its folder's day and number (the logbook's), and a
    run is listed by its start document's day, which for a scan claimed just
    before midnight is the next one. So both days' runs of that number are
    candidates, and only those whose folder IS *day* and *number* count: a
    neighbour's run never posts, nor blocks this one. Two that both resolve
    here is a real double claim, refused.
    """
    try:
        when = date.fromisoformat(day)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"bad day {day!r}") from exc
    seen: dict[str, None] = {}
    for listed_day in (when, when + timedelta(days=1)):
        runs, error = portal.list_day(portal.default_experiment, listed_day, "")
        if error and listed_day == when:
            raise HTTPException(status_code=503, detail=f"day listing failed: {error}")
        seen.update((run.uid, None) for run in runs if run.scan_number == number)
    want = (when.year, when.month, when.day, number)
    uids = []
    for uid in seen:
        try:
            _, _, _, tag = portal.analysis_context(uid, day)
        except HTTPException:
            continue
        if (tag.year, tag.month, tag.day, tag.number) == want:
            uids.append(uid)
    if len(uids) != 1:
        raise HTTPException(
            status_code=404,
            detail=f"no single scan {number} on {day}"
            + (f" ({len(uids)} runs claim it)" if uids else ""),
        )
    return uids[0]


@router.get("/api/scan/{day}/{number}/type-plots")
def scan_type_plots_jobs(
    day: str,
    number: int,
    experiment: str = "",
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """The scan's type-plot jobs, by type: the logbook reads how its post went."""
    if (refused := _refusal(portal, experiment)) is not None:
        return refused
    portal.analysis_available()
    uid = _scan_uid(portal, day, number)
    jobs = {
        key[len(JOB_PREFIX) :]: job.to_json()
        for key, job in portal.runner.jobs_for(uid).items()
        if key.startswith(JOB_PREFIX)
    }
    return JSONResponse({"jobs": jobs}, headers={"Cache-Control": "no-cache"})


@router.post("/api/scan/{day}/{number}/type-plots", status_code=202)
def scan_type_plots_start(
    day: str,
    number: int,
    payload: ScanTypePlotsRequest,
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """:func:`type_plots_start` for the scan *number* on *day*: the same ladder, the same job."""
    if (refused := _refusal(portal, payload.experiment)) is not None:
        return refused
    portal.analysis_available()
    return type_plots_start(
        _scan_uid(portal, day, number), payload, day=day, portal=portal
    )
