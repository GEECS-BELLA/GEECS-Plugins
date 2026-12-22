"""THE s-file reader and path convention — one home, not three.

The GEECS scanner exports a per-scan scalar summary ("s-file"),
``s{number}.txt`` (number **unpadded**), tab-separated, living in the
*day's* ``analysis/`` folder — a sibling of ``scans/``, not inside the
scan folder.  Its headers are verbatim LabVIEW column names
(``"Bin #"``, ``"Shotnumber"``, ``"Device Variable"`` spellings), a
namespace disjoint from the Bluesky event schema — which is why the
union frame (:mod:`geecs_data_utils.scan_frame`) keeps both without
reconciliation.

Before this module the read and the path convention were duplicated in
``ScanData.load_scalars`` and twice in ScanAnalysis (``base.py``).
Consolidate here; the writer-side sites
(``copy_fresh_sfile_to_analysis``, ``tiled_export``) are deliberately
out of scope.  Two facts about a scan live here under their own names:
:func:`run_closed_evidence` (its data is written: a surface shows it
finished) and :func:`scan_is_settled` (the scanner has stopped writing
it: analysis may run).  Strictly read-only (repo scan-folder invariant).
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from geecs_data_utils.scan_info import parse_scan_folder_name, read_scan_info_file

if TYPE_CHECKING:  # pragma: no cover - import cycle guard for type checkers
    import pandas as pd


def sfile_path_for_scan(scan_folder: Path) -> Path:
    """The s-file path for a canonical ``scans/ScanNNN`` folder.

    Pure path construction (nothing is touched on disk — the caller
    checks existence): ``{day}/analysis/s{N}.txt`` with the scan number
    taken from the folder name, **unpadded** per the LabVIEW convention.

    Parameters
    ----------
    scan_folder : Path
        A ``scans/ScanNNN`` folder path (existing or not).

    Returns
    -------
    Path
        The conventional s-file path for that scan.

    Raises
    ------
    ValueError
        When *scan_folder* is not shaped ``.../scans/ScanNNN``.
    """
    number = parse_scan_folder_name(scan_folder.name)
    if number is None or scan_folder.parent.name != "scans":
        raise ValueError(f"{scan_folder} is not a canonical scans/ScanNNN folder")
    return scan_folder.parent.parent / "analysis" / f"s{number}.txt"


def read_sfile_head(path: Path) -> tuple[list[str], list[str]]:
    """An s-file's header and first data row — two lines, never the file.

    The column names and the first shot's values as the file spells them
    (strings; a blank file gives empty lists).  The s-file is written in
    place at the run's close, so a reader racing that write can see a
    short first row; key any cache on the file's ``(mtime, size)``.

    Raises
    ------
    OSError
        When *path* cannot be opened.
    """
    with open(path, encoding="utf-8", errors="replace") as handle:
        header = handle.readline().rstrip("\r\n")
        first = handle.readline().rstrip("\r\n")
    return (header.split("\t") if header else []), (first.split("\t") if first else [])


def sfile_candidates(scan_dir: Path) -> list[Path]:
    """Where a scan's s-file may be, in the order to try: analysis copy first.

    The day's ``analysis/sNNN.txt`` first — Master Control's only copy, and
    the one ScanAnalysis appends its scalars to, so it holds every column
    the scanner's ``ScanDataScanNNN.txt`` does and more — then
    ``ScanDataScanNNN.txt``. The one order every first-row reader uses (the
    portal's folder catalog, the logbook), so the columns a scan offers do
    not depend on who asks.  Pure path construction; nothing is touched.
    """
    candidates = [scan_data_txt_path_for(scan_dir)]
    with contextlib.suppress(ValueError):  # not a canonical scans/ScanNNN folder
        candidates.insert(0, sfile_path_for_scan(scan_dir))
    return candidates


def sfile_head_for_scan(scan_dir: Path) -> tuple[list[str], list[str], bool]:
    """A scan's s-file header and first row, from the first of :func:`sfile_candidates` it has.

    Opening one is also the run-closed evidence
    (:func:`run_closed_evidence` accepts either file), so the closure
    verdict costs no extra stat.

    Returns
    -------
    tuple
        ``(header, first_row, closed)``; empty lists and ``False`` when
        neither file is readable.
    """
    for path in sfile_candidates(scan_dir):
        try:
            header, first = read_sfile_head(path)
        except OSError:
            continue
        return header, first, True
    return [], [], False


def sfile_row_count(path: Path) -> int:
    """An s-file's data rows: every non-blank line after the header.

    One row per shot the run recorded (a refire is its own row), so this is
    the scan's actual shot count, where ``num_points × shots_per_step`` is
    only the plan.  Reads the whole file, unlike :func:`read_sfile_head`:
    key any cache on the file's ``(mtime, size)``.  It counts lines and
    parses nothing; ``scan_summary.summarize_scan``'s ``shots`` is the
    same count through ``read_sfile`` (pandas), for the filters that need
    the values anyway — the two agree on any file pandas reads.

    Raises
    ------
    OSError
        When *path* cannot be opened.
    """
    lines = 0
    with open(path, "rb") as handle:
        for line in handle:
            if line.strip():
                lines += 1
    return max(lines - 1, 0)


def sfile_rows_for_scan(scan_dir: Path) -> Optional[int]:
    """A scan's recorded shots, from the first of :func:`sfile_candidates` it has.

    ``None`` when neither s-file is readable (a run still recording, or one
    that wrote none).
    """
    for path in sfile_candidates(scan_dir):
        try:
            return sfile_row_count(path)
        except OSError:
            continue
    return None


def header_for_variable(variable: str) -> str:
    """The s-file column name of a ``Device:Variable``: ``"Device Variable"``."""
    device, _, name = variable.partition(":")
    return f"{device} {name}" if name else variable


#: What Master Control and the scanner append to an aliased variable's column name.
ALIAS_SEPARATOR = " Alias:"


def plain_column(column: str) -> str:
    """A column name without its LabVIEW alias suffix: ``"Device Variable"``."""
    cut = column.find(ALIAS_SEPARATOR)
    return column[:cut] if cut >= 0 else column


def column_alias(column: str) -> Optional[str]:
    """A column's LabVIEW alias, ``"Jet_X (mm)"``, or ``None`` when it has none."""
    cut = column.find(ALIAS_SEPARATOR)
    alias = column[cut + len(ALIAS_SEPARATOR) :].strip() if cut >= 0 else ""
    return alias or None


def sfile_column(name: str, header: list[str]) -> Optional[str]:
    """The column of *header* that records the variable *name* names, if any.

    A variable is written ``Device Variable``, or
    ``Device Variable Alias:<alias>`` when the database gives it an alias, so
    the two forms, and two different aliases, are the same variable.  The
    exact name wins; else the first column equal to *name* once both lose
    their alias suffix (:func:`plain_column`).
    """
    if name in header:
        return name
    plain = plain_column(name)
    return next((column for column in header if plain_column(column) == plain), None)


def scan_data_txt_path_for(scan_folder: Path) -> Path:
    """The scanner-written scalar table inside a scan folder: ``ScanDataScanNNN.txt``.

    Pure path construction from the folder's own name (``ScanData`` +
    ``ScanNNN`` + ``.txt``); nothing is touched on disk.  The native
    scanner writes it at the stop document, the legacy scanner wrote it
    at the end of every scan — either way it exists only once the run
    closed, which is what :func:`run_closed_evidence` reads off it.
    """
    scan_folder = Path(scan_folder)
    return scan_folder / f"ScanData{scan_folder.name}.txt"


def stream_table_parquet_path_for(scan_folder: Path, stream: str) -> Path:
    """The Tiled writer's table for one event stream: ``ScanDataScanNNN-<stream>.parquet``.

    The s-file's sibling (GeecsBluesky 0.110.0): ``geecs-tiled-writer`` writes
    each stream's rows here at the run's close and registers the file in the
    Tiled catalog, so the scan folder is the record and the catalog can be
    rebuilt from it.  Pure path construction, as :func:`scan_data_txt_path_for`;
    the stream name must be a plain name (``primary``, ``shots``, ``baseline``,
    ``<device>_stream``) — a path separator or a hidden-file dot is refused.
    """
    scan_folder = Path(scan_folder)
    if not stream or "/" in stream or "\\" in stream or stream.startswith("."):
        raise ValueError(f"not a stream name: {stream!r}")
    return scan_folder / f"ScanData{scan_folder.name}-{stream}.parquet"


def run_closed_evidence(scan_folder: Path) -> Optional[Path]:
    """A file that exists only once the scanner closed the run, or ``None``.

    :func:`scan_data_txt_path_for` first, then the analysis tree's s-file
    (:func:`sfile_path_for_scan`) — both are written when the run ends.
    Read-only: nothing is written or created.  A folder that is not a
    canonical ``scans/ScanNNN`` path has only the first candidate.
    """
    scan_folder = Path(scan_folder)
    candidates = [scan_data_txt_path_for(scan_folder)]
    try:  # noqa: SIM105 — keeps the except comment
        candidates.append(sfile_path_for_scan(scan_folder))
    except ValueError:  # not a canonical scans/ScanNNN folder
        pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


#: How long the scanner's own files must sit unchanged before a closed scan is settled (seconds).
SETTLE_SECONDS = 10.0

#: How long a run that closed with no table waits for one (seconds): the
#: native scanner writes its table on a thread after the stop document, once
#: its image stacks finalize (a 15 s timeout), so a table can still come.
ROWLESS_SETTLE_SECONDS = 60.0


def scan_is_settled(scan_folder: Path, *, now: Optional[float] = None) -> bool:
    """Whether the scanner has stopped writing the scan, so analysis may run over it.

    Settled: the scanner's own files in the scan folder
    (``ScanInfoScanNNN.ini``, ``ScanDataScanNNN.txt``) have not changed for
    :data:`SETTLE_SECONDS` and the run closed — its ``ScanData`` table and
    the analysis s-file both exist, or, for a run with no rows, its
    ``ScanEndInfo`` is filled and nothing has changed for
    :data:`ROWLESS_SETTLE_SECONDS`.  Of what analysis writes, only the
    s-file's existence is read — never its time or contents, and analysis
    never deletes it — so an analysis run never unsettles a scan.  For a
    native scan the s-file's existence means it is complete, because the
    native writer publishes it by rename; another writer's s-file (LabVIEW
    Master Control's, ``ScanData.copy_fresh_sfile_to_analysis``) carries no
    such guarantee.  Not
    :func:`run_closed_evidence`, which says the data is written (a surface
    shows the scan finished) while the files may still be changing.
    Read-only.
    """
    folder = Path(scan_folder)
    table = scan_data_txt_path_for(folder)
    info = folder / f"ScanInfo{folder.name}.ini"
    stamps: dict[Path, float] = {}
    for path in (table, info):
        with contextlib.suppress(OSError):
            stamps[path] = path.stat().st_mtime
    if not stamps:
        return False
    age = (time.time() if now is None else now) - max(stamps.values())
    if table in stamps:
        try:
            has_sfile = sfile_path_for_scan(folder).is_file()
        except ValueError:  # not a canonical scans/ScanNNN folder: no s-file to read
            has_sfile = False
        return has_sfile and age >= SETTLE_SECONDS
    end_info = (read_scan_info_file(info).get("ScanEndInfo") or "").strip()
    return bool(end_info) and age >= ROWLESS_SETTLE_SECONDS


def read_sfile(path: Path) -> "pd.DataFrame":
    r"""Read one s-file into a DataFrame, headers verbatim.

    One ``read_csv(sep="\t")`` with pandas' default dtype inference —
    numeric columns come back numeric, string columns stay strings (the
    dtype-tolerant contract downstream consumers already assume).

    Parameters
    ----------
    path : Path
        The s-file (raises ``FileNotFoundError`` naturally when absent).

    Returns
    -------
    pandas.DataFrame
        The scalar table, one row per shot, columns as LabVIEW wrote
        them.
    """
    import pandas as pd

    return pd.read_csv(path, delimiter="\t")
