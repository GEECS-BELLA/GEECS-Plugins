"""Derived views of a scan folder.

Nothing in this module is stored by the logbook. Every field is read from
files the scanner already wrote — ``ScanInfoScanNNN.ini`` and the folder
listing — so a ``ScanSummary`` can always be rebuilt from the share and can
never drift from the data it describes.

Human commentary is a separate concern and does not appear here.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional

from geecs_data_utils.scan_info import ScanEndStatus
from pydantic import BaseModel, Field

#: A scan's outcome — Data-Utils' vocabulary, shared with the portal's
#: folder catalog (:func:`geecs_data_utils.scan_info.classify_end_info`).
ScanStatus = ScanEndStatus

#: Why a scan's first-shot values are, or are not, on the page.
ValuesState = Literal["ok", "recording", "no_sfile", "no_shots"]

#: How a scan status maps onto the kit's shared status vocabulary
#: (:data:`geecs_web_theme.STATES`), which is what drives the chip colour.
#:
#: The mapping is deliberately NOT the identity on two names, and the
#: reason is in "Status is reported, not inferred" in this package's
#: CLAUDE.md. ``incomplete`` — an empty ``ScanEndInfo`` — is the most
#: common state on the real share, so painting it amber painted most of a
#: day amber; it is an absence of information, which is what the kit's
#: ``unknown`` means. Our ``unknown`` is the opposite case: something WAS
#: written and we cannot read it, which earns the amber.
#:
#: Nothing is lost where two statuses do share a colour, because the chip
#: keeps its own *word* — the reader still sees "aborted" or "not
#: finalised" written on it. Colour carries severity; text carries which.
#:
#: ``tests/test_models.py`` pins every value to a real kit state and every
#: :data:`ScanStatus` to an entry here, so adding a status without deciding
#: its severity fails rather than rendering an uncoloured chip.
KIT_STATE: dict[str, str] = {
    "success": "ok",
    "failed": "failed",
    "aborted": "degraded",
    # NOT degraded. `incomplete` means ScanEndInfo is still empty — the most
    # common state on the real share (37 of 49 across four sampled days), and
    # this file's "Status is reported, not inferred" section records that
    # painting it amber "painted most of a day amber". It is an absence of
    # information, which is what the kit's `unknown` means.
    "incomplete": "unknown",
    # ...and this one IS the suspicious case: a non-empty ScanEndInfo we do
    # not recognise. Something was written and we cannot read it, which is
    # worth a colour. This pair is deliberately not the identity mapping.
    "unknown": "degraded",
}


class ScanSummary(BaseModel):
    """One scan, as its folder describes it.

    Attributes
    ----------
    number : int
        The scan number, i.e. ``NNN`` in ``ScanNNN``.
    started : datetime or None
        When the scan ran, by ``scan_info.scan_start_time`` (the
        portal's rule): the s-file's first LabVIEW ``DateTime Timestamp``,
        else ``scan.log``'s first record, else the ``ScanInfo`` file's own
        mtime — approximate, and flagged by ``started_approximate`` — each
        only when it falls on the folder's day. ``None`` when none does.
        Never the scan *folder's* mtime: any later pass that writes into
        the folder moves it, measured over an hour off the real start.
    started_approximate : bool
        Whether ``started`` is the ScanInfo mtime rather than a recorded
        timestamp, so the view can mark it rather than implying precision
        it does not have.
    parameter : str or None
        ``Scan Parameter`` — the scanned variable, or ``"Shotnumber"`` for
        a no-scan acquisition.
    start, end, step_size : float or None
        The scan range, as written by the scanner.
    shots_per_step : int or None
        ``Shots per step``.
    mode : str or None
        ``ScanMode`` — typically ``"standard"`` or ``"noscan"``.
    plan, scanner : str or None
        ``Plan`` and ``Scanner``, e.g. ``"scan"`` / ``"bluesky"``.
    trigger_profile : str or None
        ``Trigger profile``.
    purpose : str or None
        ``ScanStartInfo`` — the operator's stated reason for the scan,
        captured at submission. This is the one human-authored field the
        scanner already records, so the logbook displays it rather than
        asking for it again.
    status : ScanStatus
        Derived from ``ScanEndInfo`` and the run-closed evidence; see
        :func:`geecs_data_utils.scan_info.classify_end_info`.
    failure_reason : str or None
        The text of ``ScanEndInfo`` with its ``fail:`` prefix stripped,
        when the scan failed. ``None`` otherwise.
    devices : list of str
        Per-device subdirectory names found in the scan folder.
    has_scan_info : bool
        Whether ``ScanInfoScanNNN.ini`` exists. False is a normal state for
        a scan that is still running or that ended before writing it.
    folder_name : str
        The scan folder's own name (``Scan005``; a lenient parse may accept
        another padding), for readers that go back to the folder.
    scan_log_variables : list of str
        The web scanner's scan-log list as the scan recorded it (the ini's
        ``[Scan Log]`` section): ``Device:Variable`` names. Empty for a
        scan without one.
    start_values : dict or None
        Each listed variable's value at the first shot, as the s-file
        spells it — ``None`` for a listed name the s-file has no column
        for. ``None`` as a whole unless ``values_state`` is ``"ok"``.
    values_state : str
        Why the values are or are not there: ``"ok"``; ``"recording"`` (no
        s-file yet and the scan is not finalised — it arrives at the close);
        ``"no_sfile"`` (finished, failed or aborted without one);
        ``"no_shots"`` (an s-file with a header and no row — the run ended
        before its first shot).
    sfile : str or None
        The scan's s-file, the first of
        :func:`geecs_data_utils.data.sfile.sfile_candidates` the folder
        listings show; ``None`` when it has none.
    """

    number: int
    started: Optional[datetime] = None
    started_approximate: bool = False
    parameter: Optional[str] = None
    start: Optional[float] = None
    end: Optional[float] = None
    step_size: Optional[float] = None
    shots_per_step: Optional[int] = None
    mode: Optional[str] = None
    plan: Optional[str] = None
    scanner: Optional[str] = None
    trigger_profile: Optional[str] = None
    purpose: Optional[str] = None
    status: ScanStatus = "unknown"
    failure_reason: Optional[str] = None
    devices: list[str] = Field(default_factory=list)
    has_scan_info: bool = False
    folder_name: str = ""
    scan_log_variables: list[str] = Field(default_factory=list)
    start_values: Optional[dict[str, Optional[str]]] = None
    values_state: ValuesState = "ok"
    sfile: Optional[str] = None

    @property
    def label(self) -> str:
        """Return the folder-style identifier, e.g. ``"Scan005"``."""
        return f"Scan{self.number:03d}"


class DaySummary(BaseModel):
    """Every scan folder present for one date.

    Attributes
    ----------
    day : date
        The date this summary covers.
    experiment : str
        The experiment whose share was read.
    folder : str
        The ``scans/`` directory the summary was read from, for display and
        for the "derived — not stored here" provenance line.
    exists : bool
        Whether that directory exists. A date with no scans is a normal,
        empty day rather than an error.
    scans : list of ScanSummary
        Present scans, ordered by scan number.
    """

    day: date
    experiment: str
    folder: str
    exists: bool = False
    scans: list[ScanSummary] = Field(default_factory=list)

    @property
    def failed(self) -> int:
        """Return how many scans on this day ended in a failure."""
        return sum(1 for s in self.scans if s.status == "failed")


class DayStamp(BaseModel):
    """A fingerprint of everything one day page shows, for a cheap "has it changed".

    Attributes
    ----------
    day : date
        The date fingerprinted.
    stamp : str
        A short hash of the day's scan summaries (every derived fact the
        page draws) and of its entries' mark, both books. It changes when
        anything on the page would, and is also the response's ETag.
    scans : int
        How many scan folders the day holds.
    entries : int
        How many live entries the day holds, both books.
    """

    day: date
    stamp: str
    scans: int
    entries: int
