"""Health and the browsing JSON API: the pages' own data, as JSON."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi import Path as InPath
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from starlette.requests import Request

from geecs_web_theme.web import root_of

from geecs_data_utils.io import analysis_outputs, shot_images
from geecs_data_utils.scan_info import scan_folder_name
from geecs_data_utils.scan_paths import daily_scan_folder
from geecs_data_utils.scan_report import ScanReport, render, scan_report, shot_rows  # fmt: skip
from geecs_data_utils.tiled_catalog import metadata_rows

from geecs_portal import analysis
from geecs_portal.day_scans import parse_rules, run_json
from geecs_portal.routes.common import (
    _LISTING_HEADERS,
    _jump_target,
    _parse_iso_day,
    _portal_version,
    _resolved_folder,
    _summary_json,
)
from geecs_portal.state import PortalState, get_state

router = APIRouter()


@router.get("/health")
def health(portal: PortalState = Depends(get_state)) -> dict:
    """Liveness + catalog probe (the fleet-map health check) + version."""
    status = portal.catalog.probe()
    return {
        "ok": status.ok,
        "catalog": status.label,
        "version": _portal_version(),
    }


# ------------------------- browsing JSON API -------------------------
# The page-shaped reads (day list, run overview, device probe, the
# day jump) as JSON — for scripts and agents, so everything a
# browser shows is readable without scraping HTML.  Same helpers as
# the templates, so the two surfaces cannot drift.
@router.get("/api/day/{day}")
def api_day(
    request: Request,
    day: str,
    experiment: str = "",
    filter: str = "",
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """The day page as JSON: its runs (newest first), filtered."""
    selected = _parse_iso_day(day)
    exp = experiment or portal.default_experiment
    runs, error = portal.list_day(exp, selected, filter)
    if error:
        raise HTTPException(status_code=503, detail=f"catalog unavailable: {error}")
    payload = {
        "day": selected.isoformat(),
        "prev_day": (selected - timedelta(days=1)).isoformat(),
        "next_day": (selected + timedelta(days=1)).isoformat(),
        "experiment": exp,
        "filter": filter,
        "runs": [_summary_json(run) for run in runs],
        "page": f"{root_of(request)}/day/{selected.isoformat()}",
    }
    return JSONResponse(payload, headers=_LISTING_HEADERS)


@router.get("/api/day/{day}/scans")
def api_day_scans(
    day: str,
    experiment: str = "",
    where: str = "",
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """The day's scans judged by their s-files: conditions, and the ``where`` rules.

    On demand only (the day page's button): every scan's s-file is read
    (cached by its modification time). ``where`` is a JSON list of
    ``ScanRule`` (a condition's label, or a column's mean in a range); each
    run's ``verdict`` is ``pass`` / ``mixed`` / ``fail`` / ``missing``.
    """
    selected = _parse_iso_day(day)
    exp = experiment or portal.default_experiment
    try:
        rules = parse_rules(where)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"where: {exc}") from exc
    runs, error = portal.list_day(exp, selected, "")
    if error:
        raise HTTPException(status_code=503, detail=f"catalog unavailable: {error}")
    numbers = [r.scan_number for r in runs if r.scan_number is not None]
    means = sorted({r.column for r in rules if r.op == "between"})
    found = portal.day_scans.summaries(exp, selected, numbers, means)
    labels: dict[str, list[str]] = {}
    columns: set[str] = set()
    for summary in found.values():
        if summary is not None:
            columns |= summary.columns
            for column, names in summary.labels.items():
                labels.setdefault(column, names)
    out = [
        {
            "uid": r.uid,
            "scan_number": r.scan_number,
            **run_json(found.get(r.scan_number), rules),
        }
        for r in runs
    ]
    counts: dict[str, int] = {}
    for row in out:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    payload = {
        "day": selected.isoformat(),
        "experiment": exp,
        "rules": [r.model_dump(exclude_none=True) for r in rules],
        "runs": out,
        "counts": counts,
        "condition_labels": labels,
        "columns": sorted(columns),
    }
    return JSONResponse(payload, headers=_LISTING_HEADERS)


def _folder_of(
    day: str,
    number: Annotated[int, InPath(ge=0, le=99999)],
    experiment: str = "",
    portal: PortalState = Depends(get_state),
) -> Path:
    """The folder of a scan, by its day and number: no catalog is asked, so a run that it lost, or never got, is read too."""
    selected = _parse_iso_day(day)
    exp = experiment or portal.default_experiment
    if not re.fullmatch(r"\w[\w .-]*", exp):  # it names a folder
        raise HTTPException(status_code=404, detail=f"no experiment {exp!r}")
    scans = daily_scan_folder(exp, day=selected)
    if scans is None:
        raise HTTPException(status_code=503, detail="the data folder is not set here")
    folder = scans / scan_folder_name(number)
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"no folder of scan {number} on {day}")  # fmt: skip
    return folder


class ScanReportAnswer(BaseModel):
    """What a scan's folder recorded, and the same as ``geecs-scan-report`` prints it."""

    report: ScanReport
    text: str


@router.get("/api/scan/{day}/{number}/report", response_model=ScanReportAnswer)
def api_scan_report(folder: Path = Depends(_folder_of)) -> Response:
    """How a scan ended, how fast it ran and what it waited for (``geecs_data_utils.scan_report``)."""
    report = scan_report(folder)
    body = ScanReportAnswer(report=report, text=render(report))
    # pydantic's own JSON: a number that is not one becomes null
    return Response(body.model_dump_json(), media_type="application/json", headers=_LISTING_HEADERS)  # fmt: skip


@router.get("/api/scan/{day}/{number}/log")
def api_scan_log(folder: Path = Depends(_folder_of)) -> Response:
    """The scan's ``scan.log`` as it is, a running scan's so far; its times are the scanner's local ones."""
    try:
        # read whole, not streamed: a running scan's grows meanwhile
        text = (folder / "scan.log").read_bytes()
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"{folder.name} has no scan.log") from exc  # fmt: skip
    return Response(text, media_type="text/plain; charset=utf-8", headers=_LISTING_HEADERS)  # fmt: skip


@router.get("/api/scan/{day}/{number}/shots")
def api_scan_shots(
    folder: Path = Depends(_folder_of),
    device: str = "",
    start: Annotated[int, Query(ge=1)] = 1,
    count: Annotated[int, Query(ge=1, le=500)] = 100,
    incomplete: bool = False,
) -> JSONResponse:
    """The shot table, a row per fire (``GeecsBluesky/EVENT_SCHEMA.md``): ``count`` rows from the ``start``-th.

    ``device`` adds that device's own values; ``incomplete`` keeps the fires
    that lack a record.
    """
    try:
        rows = shot_rows(folder, device)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if incomplete and "complete" in rows:
        rows = rows[~rows["complete"].astype(bool)]
    part = rows.iloc[start - 1 : start - 1 + count]
    # pandas' own JSON: a number that is not one becomes null
    shown = json.loads(part.to_json(orient="records", double_precision=6))
    return JSONResponse({"rows": shown, "start": start, "of": len(rows)}, headers=_LISTING_HEADERS)  # fmt: skip


@router.get("/api/run/jump/{day}")
def api_run_jump(
    request: Request,
    day: str,
    prefer: int = 0,
    experiment: str = "",
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """The day steppers' target as JSON (see :func:`run_jump`)."""
    selected = _parse_iso_day(day)
    exp = experiment or portal.default_experiment
    runs, error = portal.list_day(exp, selected, "")
    if error:
        raise HTTPException(status_code=503, detail=f"catalog unavailable: {error}")
    target = _jump_target(runs, prefer)
    page = (
        f"{root_of(request)}/run/{target.uid}"
        if target
        else f"{root_of(request)}/day/{selected.isoformat()}"
    )
    payload = {
        "day": selected.isoformat(),
        "experiment": exp,
        "prefer": prefer,
        "uid": target.uid if target else None,
        "scan_number": target.scan_number if target else None,
        "matched": bool(target and prefer and target.scan_number == prefer),
        "runs": len(runs),
        "page": page,
    }
    return JSONResponse(payload, headers=_LISTING_HEADERS)


@router.get("/api/run/{uid}")
def api_run(
    request: Request,
    uid: str,
    day: str = "",
    experiment: str = "",
    portal: PortalState = Depends(get_state),
) -> JSONResponse:
    """One run as JSON: the rail, the Overview tab and the device list.

    ``metadata`` is the Overview table verbatim (``metadata_rows``);
    ``devices`` are the image device folders (their tier is the
    separate ``/device`` probe — one listing per device); the
    neighbours and ``day_runs`` are the scan steppers and dropdown;
    ``analysis_enabled`` says whether the page offers the Analysis
    tab (same gate as the template).
    """
    detail = portal.load_run(uid)
    run_day, folder = _resolved_folder(detail, day)
    exp = experiment or portal.default_experiment
    prev_uid, next_uid, day_runs = portal.neighbours(uid, exp, run_day)
    payload = {
        "uid": uid,
        "run_day": run_day.isoformat() if run_day else None,
        "experiment": exp,
        "summary": _summary_json(detail.summary),
        "metadata": [[field, value] for field, value in metadata_rows(detail)],
        "start_doc": analysis.jsonable_document(detail.start_doc or {}),
        "stop_doc": analysis.jsonable_document(detail.stop_doc or {}),
        "event_rows": None if detail.data is None else len(detail.data),
        "scan_folder": str(folder) if folder else None,
        "devices": shot_images.image_devices(folder) if folder else [],
        "neighbours": {"prev_uid": prev_uid, "next_uid": next_uid},
        "day_runs": [_summary_json(run) for run in day_runs],
        "prev_day": (run_day - timedelta(days=1)).isoformat() if run_day else None,
        "next_day": (run_day + timedelta(days=1)).isoformat() if run_day else None,
        "processing_options": portal.processing_names(),
        "analysis_enabled": portal.analysis_enabled_for(folder),
        "configurator": portal.configurator_url or None,
        "logbook": portal.logbook_url(request, detail, run_day) or None,
        "logbook_send": portal.logbook_sendable(detail, run_day),
        "page": f"{root_of(request)}/run/{uid}",
        "portal_version": _portal_version(),
    }
    return JSONResponse(payload, headers=_LISTING_HEADERS)


@router.get("/api/run/{uid}/device")
def api_device(
    uid: str, device: str = "", day: str = "", portal: PortalState = Depends(get_state)
) -> JSONResponse:
    """One device's gallery tier — what clicking its name decides.

    Same ``device_kind`` probe as the page (one directory listing,
    no pixel reads), so the JSON and the Images tab can never
    disagree about whether a device renders.
    """
    detail = portal.load_run(uid)
    if not device:
        raise HTTPException(status_code=400, detail="device is required")
    run_day, folder = _resolved_folder(detail, day)
    if folder is None:
        raise HTTPException(status_code=404, detail="scan folder not resolvable")
    probe = shot_images.device_kind(folder, device)
    if probe.kind == "missing":
        raise HTTPException(status_code=404, detail=f"unknown device {device!r}")
    renderable = probe.kind in ("stack", "native")
    payload = {
        "uid": uid,
        "run_day": run_day.isoformat() if run_day else None,
        "device": device,
        "kind": probe.kind,
        "renderable": renderable,
        "path": str(probe.path) if probe.path else None,
        "ext": probe.ext,
        "event_rows": None if detail.data is None else len(detail.data),
        "planned_shots": detail.summary.shots,
        # A recipe draws a device's raw shot, never an analysis output.
        "processing_options": (
            portal.processing_names()
            if renderable and not analysis_outputs.is_output_name(device)
            else []
        ),
    }
    return JSONResponse(payload, headers=_LISTING_HEADERS)
