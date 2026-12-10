"""Post a scan type's standard plots into the scan's logbook entry.

The Analysis tab's "post type plots" (``geecs_portal.type_plots`` has the
logbook half): one job on the analysis worker thread runs each of the
type's recipes whose summaries are not on disk yet (all of them with
``redo``), then posts every summary figure into the scan's one draft.
An explicit act, like the runs and the plot send: nothing posts unasked.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from geecs_data_utils import ScanTag
from geecs_data_utils.data.sfile import scan_is_settled

from geecs_portal import analysis_runs, logbook_send, type_plots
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
    #: Named in the draft; ``\\S`` so a blank one is ours to refuse.
    author: str = Field(min_length=1, max_length=120, pattern=r"\S")
    #: Run every recipe again, even where its summaries are on disk.
    redo: bool = False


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
        if not figures:
            report.outcome(
                {
                    "state": analysis_runs.NO_DATA,
                    "degraded": False,
                    "message": "nothing to post: "
                    + ("; ".join(notes) or "the type names no recipe"),  # fmt: skip
                    "counts": {"posted": 0, "not_posted": len(notes)},
                }
            )
            return []
        result = type_plots.post_figures(
            base_url=portal.logbook_send_base,
            day=f"{tag.year:04d}-{tag.month:02d}-{tag.day:02d}",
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
    over = len(figures) - type_plots.MAX_FIGURES
    if over > 0:
        notes.append(f"{over} more figures: over the {type_plots.MAX_FIGURES} a post carries")  # fmt: skip
    return figures[: type_plots.MAX_FIGURES], notes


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
