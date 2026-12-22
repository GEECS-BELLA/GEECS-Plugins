"""The ``ScanInfoScanNNN.ini`` callback.

The ini is written at the start document (the ``[Scan Info]`` keys
downstream readers parse) and rewritten at the stop document with
``ScanEndInfo`` filled in.  Both writes replace the file atomically: the
logbook and the portal parse it while a scan runs, and a truncated file
reads as a scan with no info.

A run submitted with a scan-log list (``md["geecs"]["scan_log_variables"]``,
stamped by the web scanner) also gets a ``[Scan Log]`` section naming it.
The values are not written here: the logbook reads them from the s-file's
first row, which already holds every logged column.

A run submitted with a scan type (``md["geecs"]["scan_type"]``, the stem
of a ``scan_types/`` file the operator picked in the web scanner) gets a
``[Scan Type]`` section naming it: the logbook shows it as the scan's type
until someone tags another.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from geecs_bluesky._fs import replace_text
from geecs_bluesky.callbacks._base import Document, _RunCallback, _scan_folder
from geecs_schemas.scan_type import SCAN_TYPE_STEM

logger = logging.getLogger(__name__)

#: What a scan type's name may be in the ini: GEECS-Schemas' rule, checked
#: here too because a client's own ``md`` reaches the worker unvalidated.
_SCAN_TYPE_NAME = SCAN_TYPE_STEM


def scan_parameter(start: Mapping[str, Any]) -> str:
    """The legacy ``Scan Parameter``: the first motor's ``Device Variable`` header.

    ``"Shotnumber"`` for a motionless run (ScanAnalysis reads that, or
    ``"noscan"``, as *no parameter varied*).  The header comes from the
    start document's ``geecs_scalar_headers`` (the motor's readback
    column); the ophyd name is the fallback.
    """
    motors = list(start.get("motors") or [])
    if not motors:
        return "Shotnumber"
    motor = str(motors[0])
    headers: Mapping[str, str] = start.get("geecs_scalar_headers") or {}
    for key, header in headers.items():
        if key == motor or key.startswith(motor + "-"):
            return header
    return motor


def first_axis(start: Mapping[str, Any]) -> tuple[float, float, float]:
    """``(start, end, step)`` of the outermost scanned axis, from the stock metadata.

    Reads ``plan_pattern`` / ``plan_pattern_args`` the way the stock plans
    write them (``inner_product`` for ``scan``, ``inner_list_product`` for
    ``list_scan``, ``outer_product`` / ``outer_list_product`` for the
    grids), then ``plan_args``' ``start`` / ``stop`` / ``num`` (``x2x_scan``,
    ``log_scan``), then ``extents`` + ``shape``; zeros for a motionless run
    or an unknown shape.  A relative plan's values are its offsets.
    """
    if start.get("plan_name") == "sweep":
        projection = start.get("sweep_first_axis")
        if isinstance(projection, (list, tuple)) and len(projection) == 3:
            try:
                return tuple(float(v) for v in projection)
            except (TypeError, ValueError):
                pass
    pattern = start.get("plan_pattern")
    pargs: Mapping[str, Any] = start.get("plan_pattern_args") or {}
    args = list(pargs.get("args") or [])
    try:
        if pattern in ("inner_list_product", "outer_list_product") and len(args) > 1:
            return _from_points(list(args[1]))
        if pattern == "inner_product" and len(args) > 2:
            num = int(pargs.get("num") or start.get("num_points") or 1)
            return _from_range(float(args[1]), float(args[2]), num)
        if pattern == "outer_product" and len(args) > 3:
            return _from_range(float(args[1]), float(args[2]), int(args[3]))
        plan_args: Mapping[str, Any] = start.get("plan_args") or {}
        if {"start", "stop", "num"} <= set(plan_args):
            return _from_range(
                float(plan_args["start"]),
                float(plan_args["stop"]),
                int(plan_args["num"]),
            )
        extents = start.get("extents")
        shape = start.get("shape")
        if extents and shape:
            lo, hi = extents[0]
            return _from_range(float(lo), float(hi), int(shape[0]))
    except (TypeError, ValueError, IndexError):
        logger.debug("could not derive the scan axis from %r", pattern, exc_info=True)
    return 0.0, 0.0, 0.0


def _from_range(start: float, stop: float, num: int) -> tuple[float, float, float]:
    step = (stop - start) / (num - 1) if num > 1 else 0.0
    return start, stop, step


def _from_points(points: list[Any]) -> tuple[float, float, float]:
    if not points:
        return 0.0, 0.0, 0.0
    first, last = float(points[0]), float(points[-1])
    step = float(points[1]) - first if len(points) > 1 else 0.0
    return first, last, step


def shots_per_step(start: Mapping[str, Any]) -> int:
    """The legacy ``Shots per step``: ``count``'s ``num``, else the bound plan's value."""
    if start.get("plan_name") == "count" or not start.get("motors"):
        return int(start.get("num_points") or start.get("shots_per_step") or 1)
    return int(start.get("shots_per_step") or 1)


def scan_info_lines(start: Mapping[str, Any], *, end_info: str = "") -> list[str]:
    """The ``[Scan Info]`` ini lines for one run (the legacy key set, verbatim)."""
    mode = "standard" if start.get("motors") else "noscan"
    first, last, step = first_axis(start)
    description = str(start.get("description") or "")
    return [
        "[Scan Info]\n",
        f"Scan No = {start.get('scan_number', 0)}\n",
        f'ScanStartInfo = "{description}"\n',
        f'Scan Parameter = "{scan_parameter(start)}"\n',
        f"Start = {first}\n",
        f"End = {last}\n",
        f"Step size = {step}\n",
        f"Shots per step = {shots_per_step(start)}\n",
        f'ScanEndInfo = "{end_info}"\n',
        f'ScanMode = "{mode}"\n',
        'Scanner = "bluesky"\n',
        f'Plan = "{start.get("plan_name", "")}"\n',
        f'Trigger profile = "{start.get("trigger_profile", "")}"\n',
        *scan_log_lines(start),
        *scan_type_lines(start),
    ]


def scan_type_lines(start: Mapping[str, Any]) -> list[str]:
    """The ``[Scan Type]`` section: the scan type the run was submitted with.

    One key, ``Name``, the type's file stem, written only when it is a
    type's name (GEECS-Schemas' stem rule, checked here too: a client's own
    ``md`` reaches the worker unvalidated): anything else, or no type,
    writes no section, so a malformed value never reaches the ini.
    """
    geecs = start.get("geecs")
    name = geecs.get("scan_type") if isinstance(geecs, Mapping) else None
    if not isinstance(name, str) or not _SCAN_TYPE_NAME.match(name):
        return []
    return ["\n", "[Scan Type]\n", f"Name = {name}\n"]


def scan_log_lines(start: Mapping[str, Any]) -> list[str]:
    """The ``[Scan Log]`` section: the run's scan-log list as one JSON value.

    One key whose value is a JSON list of ``Device:Variable`` names — a
    value may hold ``:`` and ``=``, a key may not (ConfigParser splits on
    both), and one key can never collide with another.  No list, no
    section.
    """
    geecs = start.get("geecs")
    names = geecs.get("scan_log_variables") if isinstance(geecs, Mapping) else None
    if not names:
        return []
    return [
        "\n",
        "[Scan Log]\n",
        f"Variables = {json.dumps([str(n) for n in names])}\n",
    ]


class ScanInfoCallback(_RunCallback):
    """Write ``ScanInfoScanNNN.ini`` at the start document; fill ``ScanEndInfo`` at the stop."""

    def on_start(self, start: dict[str, Any]) -> None:
        """Write the ini into the claimed folder."""
        self._write(start)

    def on_stop(self, start: dict[str, Any], stop: Document) -> None:
        """Rewrite the ini with the run's outcome."""
        exit_status = str(stop.get("exit_status") or "")
        reason = str(stop.get("reason") or "")
        end_info = exit_status + (f": {reason}" if reason else "")
        self._write(start, end_info=end_info)

    @staticmethod
    def _write(start: Mapping[str, Any], *, end_info: str = "") -> Path | None:
        folder = _scan_folder(start)
        if folder is None:
            return None
        path = folder / f"ScanInfo{folder.name}.ini"
        text = "".join(scan_info_lines(start, end_info=end_info))
        try:
            replace_text(path, text, fsync=False)
        except OSError as exc:
            # A rename over the file needs DELETE access on SMB (EACCES), and
            # fails while another client holds it open without delete sharing
            # (EBUSY from Linux CIFS). The in-place write it replaced may
            # still work then; a reader may catch it half-written, which
            # beats losing ScanEndInfo. If it fails too, the callback logs it.
            logger.warning(
                "atomic replace of %s refused (%s); writing in place", path, exc
            )
            path.write_text(text, encoding="utf-8")
        logger.info("Scan info written to %s", path)
        return path
