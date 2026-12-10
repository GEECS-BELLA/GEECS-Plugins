"""Event-schema column semantics for Tiled-recorded GEECS runs — schema v1.

Everywhere a consumer *interprets* an event-stream column name or a
start/stop-document key (the scan browser, drift analysis, future
ScanAnalysis Tiled readers), the rule lives here, sourced from
``GeecsBluesky/EVENT_SCHEMA.md`` (the canonical data contract) — never
from ad-hoc string guessing spread across consumers.  When the event
schema evolves, this is the single file to touch.

Column families (schema v1):

- Row identity: ``scan_event_index`` / ``bin_number`` / ``shot_index_in_bin``,
  plus ``announced_shot`` on a scan-mode run (the files' shot number).
- Per synchronous device ``<dev>-<variable>`` data columns plus companion
  columns (``-acq_timestamp``, ``-t0_acq_timestamp``, ``-shot_id``,
  ``-shot_offset``, ``-valid``, ``-nonscalar_save_path``).
- Background telemetry: every column of the ``telemetry_<device>`` ophyd
  device, keyed ``telemetry_<device>-<safe_var>`` (dtype-tolerant — may be
  float *or* string; never assume numeric).
- ``geecs_scalar_headers`` in the start doc maps scalar data keys back to
  their legacy ``Device Variable`` headers (``safe_name()`` mangling is
  irreversible; this map is the only recovery path) — used here for
  display-name prettification.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

if TYPE_CHECKING:
    import pandas as pd

#: The ``geecs_event_schema`` version this module targets.
TARGET_SCHEMA_VERSION = 1

#: The shot number a scan-mode run announced for the row's shot: the number in
#: the devices' ``ScanNNN_<device>_SSS`` file names (:func:`announced_shots`).
ANNOUNCED_SHOT_COLUMN = "announced_shot"

#: Its s-file header (``tiled_export``); both spellings match by token.
SFILE_ANNOUNCED_SHOT = "Announced Shot"

#: Row-identity columns: the first three on every row of every mode, the
#: announced shot on a scan-mode run's rows only.
ID_COLUMNS: tuple[str, ...] = (
    "scan_event_index",
    "bin_number",
    "shot_index_in_bin",
    ANNOUNCED_SHOT_COLUMN,
)

#: The 1-based step index — groups rows into steps for per-step statistics.
BIN_COLUMN = "bin_number"

#: The 1-based global row index — the default plot X axis ("shot #").
SHOT_INDEX_COLUMN = "scan_event_index"

#: Ophyd device-name prefix marking Tier-2 background-telemetry columns.
TELEMETRY_PREFIX = "telemetry_"

#: Companion-column suffixes contributed per synchronous device
#: (schema v1 "Per synchronous device" table).  These are matching
#: machinery / diagnostics, not measurements — hidden from the default
#: Y-column offering and from drift analysis.
COMPANION_SUFFIXES: tuple[str, ...] = (
    "-acq_timestamp",
    "-t0_acq_timestamp",
    "-shot_id",
    "-shot_offset",
    "-valid",
    "-nonscalar_save_path",
)

_ACQ_TIMESTAMP_SUFFIX = "-acq_timestamp"

#: Reader-side per-key event-timestamp prefix: Tiled/databroker exposes
#: each Bluesky event key's *recording* timestamp as a ``ts_<key>``
#: column when the primary stream is read as a table.  These are Unix
#: epoch seconds stamped by the event pipeline — machinery, not
#: measurements (front-ends hide them from pick lists by default).
KEY_TIMESTAMP_PREFIX = "ts_"


def is_telemetry_column(column: str) -> bool:
    """Return whether *column* is a Tier-2 background-telemetry column.

    Parameters
    ----------
    column : str
        An event-stream column name.

    Returns
    -------
    bool
        True for ``telemetry_<device>-<safe_var>`` columns.
    """
    return column.startswith(TELEMETRY_PREFIX)


def is_companion_column(column: str) -> bool:
    """Return whether *column* is a schema-v1 companion (machinery) column.

    Parameters
    ----------
    column : str
        An event-stream column name.

    Returns
    -------
    bool
        True for ``-acq_timestamp`` / ``-t0_acq_timestamp`` / ``-shot_id`` /
        ``-shot_offset`` / ``-valid`` / ``-nonscalar_save_path`` columns.
    """
    return column.endswith(COMPANION_SUFFIXES)


def is_id_column(column: str) -> bool:
    """Return whether *column* is one of the row-identity columns.

    Parameters
    ----------
    column : str
        An event-stream column name.

    Returns
    -------
    bool
        True for ``scan_event_index`` / ``bin_number`` / ``shot_index_in_bin``
        / ``announced_shot``.
    """
    return column in ID_COLUMNS


def announced_shot_column(columns: Sequence[str]) -> Optional[str]:
    """Find the run's announced-shot column, or ``None`` outside scan mode.

    Matches every spelling by :func:`normalize_token`: the event key
    ``announced_shot`` and the s-file header ``Announced Shot``.  When the
    run has it, a device's shot-numbered files join to rows by its value.

    Parameters
    ----------
    columns : sequence of str
        All column names of a run's rows (event table or s-file).

    Returns
    -------
    str or None
        The matching column name, or ``None`` when the run has none.
    """
    for column in columns:
        if normalize_token(str(column)) == ANNOUNCED_SHOT_COLUMN:
            return str(column)
    return None


def announced_shots(frame: Any) -> Optional[Any]:
    """The announced shot of every row, or ``None`` outside scan mode.

    THE file-number rule for a scan-mode run's ``ScanNNN_<device>_SSS``
    files, shared by every reader that joins them to rows: the value of
    :func:`announced_shot_column`, never the row index.  The two differ
    once an announced shot ends in no row (in a run recorded before the
    shot table, an immediate pause rewound the shot in progress and
    announced the replay under the next number).

    Parameters
    ----------
    frame : pandas.DataFrame
        A run's rows (event table or s-file).

    Returns
    -------
    pandas.Series or None
        Floats aligned with *frame*, NaN where a row has no usable number
        (absent, non-numeric, below 1); ``None`` when the run has no
        announced-shot column.
    """
    column = announced_shot_column([str(c) for c in frame.columns])
    if column is None:
        return None
    import pandas as pd

    values = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return values.where(values >= 1)


def is_acq_timestamp_column(column: str) -> bool:
    """Return whether *column* is a device ``acq_timestamp`` column.

    Parameters
    ----------
    column : str
        An event-stream column name.

    Returns
    -------
    bool
        True for ``<dev>-acq_timestamp`` columns (the file-join key).
    """
    return column.endswith(_ACQ_TIMESTAMP_SUFFIX)


def normalize_token(name: str) -> str:
    """Collapse a name to a lowercase ``_``-separated matching token.

    THE device↔column normalization rule (runs of non-alphanumerics →
    ``_``): the join key between event/s-file column prefixes and on-disk
    device folder names.  Shared by this module's matcher and
    ScanAnalysis's reader (which recognises more column spellings but
    normalizes through this same rule) — never re-derive the regex in a
    consumer.

    Parameters
    ----------
    name : str
        A device name, folder stem, or column prefix.

    Returns
    -------
    str
        The canonical matching token.
    """
    import re

    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


#: Backwards-compatible private alias (pre-0.20.0 internal name).
_normalize_token = normalize_token


def device_acq_timestamp_column(columns: Sequence[str], device: str) -> Optional[str]:
    """Find *device*'s own ``acq_timestamp`` event column, or ``None``.

    THE device↔column rule, for every spelling the column takes across
    the data paths — ``"<dev>-acq_timestamp"`` (event key),
    ``"<Device> acq_timestamp"`` (s-file header), ``"<Device>:acq_timestamp"``
    (in-memory frame): the whole column name and the device both go
    through :func:`normalize_token` and must then be equal to
    ``"<token>_acq_timestamp"``, so ``U_BCaveMagSpec-interpSpec`` matches
    ``u_bcavemagspec_interpspec-acq_timestamp``, and telemetry / ``ts_``
    companions never match (their prefixes carry extra tokens).  Shared
    by ScanAnalysis's shot mapper, the ``.himg`` stack converter and the
    portal — never re-derive it in a consumer.

    Parameters
    ----------
    columns : sequence of str
        All event-stream column names.
    device : str
        Device name or on-disk device folder stem.

    Returns
    -------
    str or None
        The matching ``<dev>-acq_timestamp`` column name, or ``None``
        when the run has no timestamp column for this device.
    """
    return _device_companion_column(columns, device, "acq_timestamp")


def is_stamp(value: Any) -> bool:  # Any: one table cell, of any type
    """Whether one ``acq_timestamp`` cell is a shot stamp: finite and above zero."""
    import math

    try:
        stamp = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(stamp) and stamp > 0


def carries_stamps(values: Any) -> bool:  # Any: any iterable of cells (a pandas column)
    """Whether an ``acq_timestamp`` column says anything about shots.

    Only one column says nothing: ``0.0`` on every row, the placeholder of a
    LabVIEW device that never sets its ``acq_timestamp``, sampled as a plain
    reading (outside scan mode, where ``shot_stamp_systimestamp`` would have
    stood in for it). Every shot-to-file join treats such a column as
    absent, so the files map by shot number. Any other column is real: a
    ``NaN`` cell is the event schema's "no frame for this shot" and a
    non-positive one a miss, both refused — never a neighbour's file, even
    when every row missed.

    Parameters
    ----------
    values : iterable
        The column's cells.

    Returns
    -------
    bool
        ``False`` only for a non-empty column whose every cell is exactly 0.
    """
    cells = 0
    for value in values:
        cells += 1
        try:
            if float(value) != 0.0:
                return True
        except (TypeError, ValueError):
            return True
    return cells == 0


def device_valid_column(columns: Sequence[str], device: str) -> Optional[str]:
    """Find *device*'s own ``valid`` companion column, or ``None``.

    The same normalized-name rule as :func:`device_acq_timestamp_column`
    (``"<dev>-valid"`` / ``"<Device> valid"`` / ``"<Device>:valid"``).  A
    row where this column is false is a shot whose frame belongs to a
    different physical shot: every shot→file join must treat it as
    missed.  Never re-derive the match in a consumer.

    Parameters
    ----------
    columns : sequence of str
        All event-stream column names.
    device : str
        Device name or on-disk device folder stem.

    Returns
    -------
    str or None
        The matching ``<dev>-valid`` column name, or ``None`` when the
        run carries no validity column for this device.
    """
    return _device_companion_column(columns, device, "valid")


def _device_companion_column(
    columns: Sequence[str], device: str, companion: str
) -> Optional[str]:
    """The column whose normalized name is ``<device token>_<companion>``."""
    wanted = f"{_normalize_token(device)}_{companion}"
    for column in columns:
        if _normalize_token(str(column)) == wanted:
            return str(column)
    return None


def derived_folder_prefixes(folder: str) -> list[str]:
    """The devices a derived folder may be named after, longest name first.

    THE parent rule of a derived device folder: a folder named
    ``<device>-<suffix>`` (``U_BCaveICT-scopeTrace.Channel1``,
    ``UC_BCaveMagSpecCam1-interpSpec``) is written beside ``<device>``'s
    own folder from that device's shots.  A device name may itself hold a
    ``-``, so every prefix that ends before a ``-`` is a candidate and the
    longest is tried first.  This is the rule for a folder met on disk with
    nothing else known about it; a recipe that names its sibling's suffix
    (ScanAnalysis's ``core_source``) strips that suffix instead and needs
    no inference.  Never re-derive the split in a viewer.

    Parameters
    ----------
    folder : str
        An on-disk device folder name.

    Returns
    -------
    list of str
        The candidate parent names, longest first; empty for a name with
        no ``-``.
    """
    parts = str(folder).split("-")
    prefixes = ("-".join(parts[:count]) for count in range(len(parts) - 1, 0, -1))
    return [prefix for prefix in prefixes if normalize_token(prefix)]


def derived_folder_parent(folder: str, known: Callable[[str], bool]) -> Optional[str]:
    """The device a derived *folder* is named after, among those *known*, or ``None``.

    *known* says whether a name is a device the caller can join on: one
    with an ``acq_timestamp`` column (:func:`has_acq_timestamp`), or one a
    run's shot table holds records for.  A folder that is itself known has
    no parent here: its own stamps always win.  Otherwise the answer is the
    longest :func:`derived_folder_prefixes` candidate that is known, and
    ``None`` when none is.

    Parameters
    ----------
    folder : str
        An on-disk device folder name.
    known : callable
        ``known(name) -> bool``.

    Returns
    -------
    str or None
        The parent device's name as the folder spells it.
    """
    if known(folder):
        return None
    for prefix in derived_folder_prefixes(folder):
        if known(prefix):
            return prefix
    return None


def has_acq_timestamp(columns: Sequence[str]) -> Callable[[str], bool]:
    """Whether a device has its own ``acq_timestamp`` column in *columns*, as a predicate."""
    return lambda device: device_acq_timestamp_column(columns, device) is not None


def data_columns(columns: Sequence[str]) -> list[str]:
    """Return the measurement columns — data variables, machinery excluded.

    Parameters
    ----------
    columns : sequence of str
        All event-stream column names.

    Returns
    -------
    list of str
        Columns that are neither row identity nor companion machinery —
        device data variables, the scan-device readback, and telemetry.
        Order preserved.
    """
    return [c for c in columns if not is_id_column(c) and not is_companion_column(c)]


def is_key_timestamp_column(column: str) -> bool:
    """Return whether *column* is a reader-side ``ts_`` event timestamp.

    Parameters
    ----------
    column : str
        An event-stream column name.

    Returns
    -------
    bool
        True for ``ts_<key>`` columns — the per-key Bluesky event
        recording times Tiled adds when reading the primary stream.
    """
    return column.startswith(KEY_TIMESTAMP_PREFIX)


def timestamp_epoch(column: str) -> Optional[str]:
    """The epoch convention of a timestamp-valued column, by name.

    Two conventions coexist in scan data: reader-side ``ts_`` columns
    hold **Unix** epoch seconds (Bluesky event times), while anything
    named for an acquisition timestamp — the ``<dev>-acq_timestamp``
    companions and the s-file's ``"<dev> acq_timestamp"`` headers —
    holds **LabVIEW** epoch seconds (the wire convention; offset in
    ``geecs_data_utils.io.scan_stack.LABVIEW_EPOCH_OFFSET``).  Renderers
    use this to show timestamps as real datetimes instead of raw
    seconds.

    This is a NAME heuristic: a hypothetical measurement column whose
    name merely contains ``acq_timestamp`` (or a device genuinely named
    ``ts_*``) would be converted anyway, yielding plausible-looking
    1904/1970-era dates.  No such column exists in schema v1 — every
    ``acq_timestamp`` spelling (event companions, s-file headers) holds
    wire-epoch seconds, and ``ts_`` is a reader-side Tiled artifact
    outside the wire contract — but keep the collision mode in mind
    when naming new columns.

    Parameters
    ----------
    column : str
        A column name from any provenance (event stream or s-file).

    Returns
    -------
    str or None
        ``"unix"``, ``"labview"``, or ``None`` for a non-timestamp name.
    """
    if is_key_timestamp_column(column):
        return "unix"
    if "acq_timestamp" in column:
        return "labview"
    return None


def plottable_columns(frame: Any) -> list[str]:
    """Return the columns of *frame* offered as scalar-plot picks.

    The ONE pick-list rule shared by the scalar-plotting front-ends
    (the data portal; the Qt console's scan browser before its deletion)
    — every consumer takes this helper, so they cannot drift.  Schema machinery (row
    identity + companion columns) is excluded via :func:`data_columns`,
    and plottability is tolerant coercion per the dtype-tolerant
    telemetry contract ("never assume numeric") — an object-typed column
    of numeric strings is plottable, an all-NaN/all-string column is not.

    Parameters
    ----------
    frame : pandas.DataFrame
        A run's event table.

    Returns
    -------
    list of str
        Data columns with at least one finite numeric value, frame order.
    """
    return [
        column
        for column in data_columns([str(c) for c in frame.columns])
        if numeric_series(frame, column) is not None
    ]


def numeric_series(frame: Any, column: str) -> Optional[Any]:
    """Coerce one column of *frame* to floats, or ``None`` if not plottable.

    Parameters
    ----------
    frame : pandas.DataFrame
        A run's event table.
    column : str
        The column to coerce.

    Returns
    -------
    pandas.Series or None
        The column coerced to ``float64`` when it exists and holds at
        least one finite value; ``None`` otherwise (absent, duplicated
        label, datetime/timedelta, all-NaN, or non-numeric —
        dtype-tolerant telemetry contract).
    """
    if column not in frame.columns:
        return None
    import numpy as np
    import pandas as pd

    raw = frame[column]
    if not isinstance(raw, pd.Series):
        # Duplicated column label — frame[column] is a DataFrame.
        return None
    if pd.api.types.is_datetime64_any_dtype(raw) or pd.api.types.is_timedelta64_dtype(
        raw
    ):
        # Coercion would yield "plottable" ~1e18 ns integers.
        return None
    series = pd.to_numeric(raw, errors="coerce")
    # to_numpy(na_value=nan) also flattens nullable dtypes (Int64/Float64
    # with pd.NA), which a per-value float() loop would crash on.
    values = series.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).any():
        return None
    return pd.Series(values, index=raw.index, name=raw.name)


def word_cells(frame: Any, column: str) -> Optional[Any]:
    """Return one column's words — its non-empty text cells, stripped — or ``None``.

    A column of words is one :func:`numeric_series` refuses that holds at
    least one non-empty text cell: an ``on`` / ``off`` flag the scanner
    writes as text. A column with any finite number is a number column,
    its text cells noise; datetime and timedelta columns are not words.

    Parameters
    ----------
    frame : pandas.DataFrame
        A run's event table.
    column : str
        The column to read.

    Returns
    -------
    pandas.Series or None
        The non-empty cells as stripped ``str``, on *frame*'s index (empty
        cells dropped); ``None`` when the column is absent, duplicated,
        numeric, a datetime, or has no word.
    """
    if column not in frame.columns or numeric_series(frame, column) is not None:
        return None
    import pandas as pd

    raw = frame[column]
    if not isinstance(raw, pd.Series) or not (
        pd.api.types.is_object_dtype(raw) or pd.api.types.is_string_dtype(raw)
    ):
        return None
    words = raw.dropna().astype(str).str.strip()
    words = words[words != ""]
    return words if len(words) else None


def text_columns(frame: Any) -> list[str]:
    """Return the data columns of *frame* that hold words (:func:`word_cells`).

    The scan-scalar picks :func:`plottable_columns` leaves out: a flag the
    page can show as text but never plot. Disjoint from it by construction.

    Parameters
    ----------
    frame : pandas.DataFrame
        A run's event table.

    Returns
    -------
    list of str
        Data columns of words, frame order.
    """
    return [
        column
        for column in data_columns([str(c) for c in frame.columns])
        if word_cells(frame, column) is not None
    ]


def telemetry_columns(columns: Sequence[str]) -> list[str]:
    """Return the Tier-2 telemetry data columns (drift-analysis candidates).

    Parameters
    ----------
    columns : sequence of str
        All event-stream column names.

    Returns
    -------
    list of str
        ``telemetry_<device>-<safe_var>`` data columns, companion columns
        excluded.  Telemetry is dtype-tolerant: callers must still guard
        against string-typed columns.
    """
    return [c for c in data_columns(columns) if is_telemetry_column(c)]


def display_name(
    column: str, scalar_headers: Optional[Mapping[str, str]] = None
) -> str:
    """Prettify a column name for display.

    Parameters
    ----------
    column : str
        The event-stream column name.
    scalar_headers : mapping, optional
        The start-doc ``geecs_scalar_headers`` map (data key → legacy
        ``Device Variable`` header).  ``safe_name()`` mangling is
        irreversible, so this map is the only faithful recovery; when a
        column is absent from it (telemetry, machinery, id columns) a
        readable fallback is derived from the key itself.

    Returns
    -------
    str
        The legacy header when known, else ``device : variable`` split on
        the schema's device/variable dash (telemetry prefix stripped, with
        a ``[t]`` marker so Tier-2 provenance stays visible).
    """
    if scalar_headers:
        header = scalar_headers.get(column)
        if header:
            return str(header)
    name = column
    telemetry = is_telemetry_column(name)
    if telemetry:
        name = name[len(TELEMETRY_PREFIX) :]
    device, dash, variable = name.partition("-")
    pretty = f"{device} : {variable}" if dash else name
    return f"{pretty} [t]" if telemetry else pretty


def reference_acq_timestamp_column(
    columns: Sequence[str], start_doc: Mapping[str, Any]
) -> Optional[str]:
    """Pick the row-time column: the reference device's ``acq_timestamp``.

    Parameters
    ----------
    columns : sequence of str
        All event-stream column names.
    start_doc : mapping
        The run start document.  Free-run mode names the pacemaker under
        ``reference_device``; strict mode has no reference, so the first
        ``-acq_timestamp`` column stands in.

    Returns
    -------
    str or None
        The chosen ``<dev>-acq_timestamp`` column, or ``None`` when the
        run has no synchronous device.
    """
    candidates = [c for c in columns if is_acq_timestamp_column(c)]
    if not candidates:
        return None
    reference = start_doc.get("reference_device")
    if reference:
        wanted = f"{reference}{_ACQ_TIMESTAMP_SUFFIX}"
        if wanted in candidates:
            return wanted
    return candidates[0]


def pinned_columns(columns: Sequence[str], start_doc: Mapping[str, Any]) -> list[str]:
    """Return the always-shown table columns: shot sequence + row time.

    Parameters
    ----------
    columns : sequence of str
        All event-stream column names.
    start_doc : mapping
        The run start document (reference-device lookup).

    Returns
    -------
    list of str
        ``scan_event_index`` (when present) followed by the reference
        ``acq_timestamp`` column (when present).
    """
    pinned: list[str] = []
    if SHOT_INDEX_COLUMN in columns:
        pinned.append(SHOT_INDEX_COLUMN)
    time_column = reference_acq_timestamp_column(columns, start_doc)
    if time_column is not None:
        pinned.append(time_column)
    return pinned


def scan_motors(start_doc: Mapping[str, Any]) -> list[str]:
    """The ophyd names of the devices this run stepped; empty for a motorless run.

    Reads the **stock bluesky** key ``motors`` — the plural list every
    ``bluesky.plans`` scan verb puts in its start document — and falls back to
    the singular ``motor`` that the retired GEECS funnel wrote, so runs from
    either backend classify the same way.

    This mattered: the native-Bluesky scanner registers the stock verbs, which
    write ``motors``, while these readers looked only for ``motor``.  Every
    1D scan taken on the native path therefore classified as ``NOSCAN`` in the
    data portal, contributed no scan-variable column, and reported
    ``is_stepped() is False`` — with a perfectly correct ``ScanInfo`` ini
    sitting beside it saying ``ScanMode = "standard"``.

    Parameters
    ----------
    start_doc : mapping
        The run start document.

    Returns
    -------
    list of str
        One entry per stepped device, in the plan's axis order (outermost
        first); empty when nothing was stepped.
    """
    raw = start_doc.get("motors") or start_doc.get("motor")
    if not raw:
        return []
    if isinstance(raw, str):
        return [raw]
    try:
        return [str(m) for m in raw]
    except TypeError:  # not iterable — a single non-string object
        return [str(raw)]


def scan_variable_columns(
    columns: Sequence[str], start_doc: Mapping[str, Any]
) -> list[str]:
    """Return the scan-device readback columns (stepped-scan X candidates).

    Parameters
    ----------
    columns : sequence of str
        All event-stream column names.
    start_doc : mapping
        The run start document; the stepped devices come from
        :func:`scan_motors` (``motors``, or the funnel's ``motor``).

    Returns
    -------
    list of str
        Data columns contributed by the scan device (its readback), empty
        for motorless runs.  Multi-axis grids record every axis readback,
        so several columns may return.
    """
    motors = scan_motors(start_doc)
    if not motors:
        return []
    matches: list[str] = [
        column
        for column in data_columns(columns)
        if column in motors or any(column.startswith(f"{m}-") for m in motors)
    ]
    return matches


def scan_mode(start_doc: Mapping[str, Any]) -> str:
    """Classify a run's scan shape (mode chip / grouping).

    Parameters
    ----------
    start_doc : mapping
        The run start document.

    Returns
    -------
    str
        ``"OPT"`` for adaptive-scan plans, ``"NOSCAN"`` for motorless runs
        (statistics collection), ``"GRID"`` for multi-axis runs, else
        ``"1D"``.
    """
    plan_name = str(start_doc.get("plan_name") or "")
    if "adaptive" in plan_name or "optimize" in plan_name:
        return "OPT"
    motors = scan_motors(start_doc)
    if not motors:
        return "NOSCAN"
    if plan_name == "sweep":
        payload = start_doc.get("sweep")
        trajectory = payload.get("trajectory") if isinstance(payload, Mapping) else None
        if isinstance(trajectory, Mapping):
            return (
                "GRID"
                if trajectory.get("kind") == "axes"
                and trajectory.get("combine") == "product"
                and len(trajectory.get("axes") or []) > 1
                else "1D"
            )
    # `plan_pattern` is the stock bluesky discriminator and the only reliable
    # one: `scan`/`rel_scan`/`list_scan` move N motors along ONE correlated
    # trajectory (`inner_product`, `inner_list_product`) and are 1D however
    # many motors they name; only `grid_scan`'s `outer_product` is a grid.
    # (GeecsBluesky's ScanInfo writer reads `plan_pattern` the same way for
    # Start/End/Step; it does not classify grids. Only this reader does.)
    pattern = str(start_doc.get("plan_pattern") or "")
    if pattern:
        return "GRID" if pattern.startswith("outer_") else "1D"
    # Funnel vocabulary (no plan_pattern): a list of motors, or its own
    # grid_shape / scan_axes keys, meant a grid.
    if len(motors) > 1:
        return "GRID"
    if start_doc.get("grid_shape") or (
        isinstance(start_doc.get("scan_axes"), Sequence)
        and len(start_doc.get("scan_axes") or []) > 1
    ):
        return "GRID"
    return "1D"


def total_shots(start_doc: Mapping[str, Any]) -> Optional[int]:
    """Return the planned shot total (``num_points × shots_per_step``).

    Parameters
    ----------
    start_doc : mapping
        The run start document.

    Returns
    -------
    int or None
        The planned total, or ``None`` when the loop dimensions are absent.
    """
    num_points = start_doc.get("num_points")
    shots_per_step = start_doc.get("shots_per_step")
    if num_points is None or shots_per_step is None:
        return None
    try:
        return int(num_points) * int(shots_per_step)
    except (TypeError, ValueError):
        return None


def recorded_shots(stop_doc: Optional[Mapping[str, Any]]) -> Optional[int]:
    """Return the shots the run recorded: its rows stream's event count.

    The rows are ``primary`` (a strict or shot-table run, one event per
    fire, refires included), else a recorded gated run's ``shots``.  A
    folder scan's synthesized stop document carries its s-file's rows the
    same way (``geecs_data_utils.folder_catalog``).

    Parameters
    ----------
    stop_doc : mapping, optional
        The run stop document.

    Returns
    -------
    int or None
        The count, or ``None`` with no stop document or no event count
        (a run still recording).
    """
    events = (stop_doc or {}).get("num_events")
    if not isinstance(events, Mapping):
        return None
    count = events.get("primary", events.get("shots"))
    try:
        return int(count) if count is not None else None
    except (TypeError, ValueError):
        return None


def is_stepped_scan(start_doc: Mapping[str, Any]) -> bool:
    """Return whether the run stepped a scan variable (per-step stats apply).

    Parameters
    ----------
    start_doc : mapping
        The run start document.

    Returns
    -------
    bool
        True when a motor was stepped (see :func:`scan_motors`).
    """
    return bool(scan_motors(start_doc))


def shot_axis_for_frame(frame: "pd.DataFrame") -> "pd.Series":
    """Resolve shot identity consistently across Grid, Plot and Images.

    Native ``scan_event_index`` wins, with missing values filled from the
    s-file identity. A suffixed ``Shotnumber (s-file)`` is unambiguously
    the s-file key after a namespace collision and takes priority over
    an unsuffixed column. Explicit identities also win for s-file-only
    frames, whose row indices need not match their recorded shot numbers.
    Only frames with no identity column use one-based row labels; applying
    filters preserves those original labels.
    """
    import pandas as pd

    columns = [
        name
        for name in (SHOT_INDEX_COLUMN, "Shotnumber (s-file)", "Shotnumber")
        if name in frame.columns
    ]
    if not columns:
        return frame.index.to_series() + 1
    shot = pd.to_numeric(frame[columns[0]], errors="coerce").copy()
    for name in columns[1:]:
        shot = shot.fillna(pd.to_numeric(frame[name], errors="coerce"))
    return shot
