"""A magnetic spectrometer's energy per camera column, in the raw sensor frame, never resampled.

Three layers; only the last depends on the shot:

1. **Camera** (static, one row of the camera table): pixel ``(c, r)`` to
   screen coordinate ``s`` [mm],
   ``s = s_ref + sign·k·[(c − c_ref)·cos θ + (r − r_ref)·sin θ]``, evaluated
   at ``r = r_ref`` for a column's energy. ``c`` and ``r`` are 0-based
   pixel coordinates of the frame the row was fitted in (its ``frame``).
2. **Spectrometer** (static, the trajectory table): ``s`` to
   ``p_eff = p / B`` [MeV/c per T]. The table is tracked at 1 T, so its
   momentum column *is* ``p_eff``. Linear in ``s``; NaN outside the
   screen's reach.
3. **Shot**: ``p = f_E·B·p_eff``, ``E = √(p² + m²) − m`` (kinetic, MeV).
   ``f_E`` is the energy-scale factor, recorded on its own and never folded
   into ``k`` or ``B``.

Layers 1–2 are :func:`p_eff_per_column`, separable from the multiply by
the field (:func:`kinetic_energy`): live, the field arrives as a second
input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    import numpy as np
    from geecs_data_utils.tables import Table

#: Electron rest energy, MeV (CODATA 2018).
ELECTRON_MASS_MEV = 0.51099895
#: The camera table's row key.
CAMERA = "camera"
#: The frames a camera row may be fitted in: the raw areaDetector frame (the
#: driver's NDArray before any plugin flips it, the frames a native scan
#: saves) or a LabVIEW-stored image (flipped and cropped by the old server).
FRAMES = ("raw_ad", "labview_stored")
#: The trajectory table's columns, as the tracking file names them.
SIDE_LOGIC = "side logic"
MOMENTUM = "momentum [MeV/c]"
SCREEN_COLUMNS = {"side": "side screen [m]", "front": "front screen [m]"}
#: The electron's angle to each screen's normal where it lands, in degrees
#: (the tracking file's names; the side column is the bending angle less
#: 90°, the front column the bending angle itself).
ANGLE_COLUMNS = {
    "side": "bending angle at side screen [dgr]",
    "front": "bending angle at front screen [dgr]",
}
#: Front-screen rows above this momentum are the table's far tail and its
#: sentinel rows (1e9, 1e10 MeV/c), dropped before the interpolation.
FRONT_MAX_MOMENTUM = 2000.0


@dataclass(frozen=True)
class CameraRow:
    """One camera's calibration: the layer-1 parameters and the frame they hold in.

    ``width`` and ``height`` are the sensor image the fit was made on;
    a frame whose pixel coordinates fall outside them is not that image.
    """

    camera: str
    screen: str
    frame: str
    k_mm_per_px: float
    sign: int
    c_ref: float
    r_ref: float
    s_ref_mm: float
    theta_deg: float
    width: int
    height: int


@dataclass(frozen=True)
class ScreenTable:
    """One screen's ``p_eff`` against ``s`` [mm], ``s`` strictly increasing.

    ``angle_deg`` is the electron's angle to the screen's normal at each
    row, or ``None`` when the table has no angle column for the screen.
    """

    s_mm: np.ndarray
    p_eff: np.ndarray
    angle_deg: np.ndarray | None = None


def camera_row(table: Table, camera: str) -> CameraRow:
    """The camera table's row for *camera*, parsed and checked."""
    for index in range(len(table)):
        row = table.row(index)
        if row[CAMERA].strip() == camera:
            return _parse_row(row)
    raise ValueError(f"camera {camera!r} is not in the camera table")


def _parse_row(row: Mapping[str, str]) -> CameraRow:
    parsed = CameraRow(
        camera=row[CAMERA].strip(),
        screen=row["screen"].strip(),
        frame=row["frame"].strip(),
        k_mm_per_px=float(row["k_mm_per_px"]),
        sign=int(float(row["sign"])),
        c_ref=float(row["c_ref"]),
        r_ref=float(row["r_ref"]),
        s_ref_mm=float(row["s_ref_mm"]),
        theta_deg=float(row["theta_deg"]),
        width=int(float(row["width"])),
        height=int(float(row["height"])),
    )
    name = parsed.camera
    if parsed.screen not in SCREEN_COLUMNS:
        raise ValueError(
            f"camera {name}: screen {parsed.screen!r} is not side or front"
        )
    if parsed.frame not in FRAMES:
        raise ValueError(
            f"camera {name}: frame {parsed.frame!r} is not one of {FRAMES}"
        )
    if parsed.sign not in (-1, 1):
        raise ValueError(f"camera {name}: sign must be +1 or -1")
    if not parsed.k_mm_per_px > 0:
        raise ValueError(f"camera {name}: k_mm_per_px must be positive")
    if parsed.width <= 0 or parsed.height <= 0:
        raise ValueError(f"camera {name}: width and height must be positive")
    return parsed


@dataclass(frozen=True)
class StoredToRaw:
    """A measured map from a LabVIEW-stored image to the raw sensor frame.

    Stored pixel ``(cl, rl)`` is raw pixel ``(x0 + a·cl, y0 + b·rl)``;
    ``a = -1`` is a stored image mirrored left-right, ``b = -1`` one
    mirrored top-bottom. ``x0``/``y0`` place the stored image's pixel 0 on
    the raw frame. ``width``, ``height``, ``binning``, ``reverse_x``,
    ``reverse_y``, ``offset_x`` and ``offset_y`` are the raw camera's
    settings the raw frame was taken at (areaDetector's), which the
    converted row then holds for. ``measured_from`` names the images the
    map was measured on.
    """

    a: int
    b: int
    x0: int
    y0: int
    width: int
    height: int
    binning: int
    reverse_x: int
    reverse_y: int
    offset_x: int
    offset_y: int
    measured_from: str


def raw_ad_row(row: Mapping[str, str], transform: StoredToRaw) -> dict[str, str]:
    """A ``labview_stored`` camera row rewritten for the raw frame, by a measured map.

    With ``cl = a·(cr − x0)`` and ``rl = b·(rr − y0)``, layer 1 holds on
    the raw frame with ``c_ref' = x0 + a·c_ref``, ``r_ref' = y0 + b·r_ref``,
    ``sign' = a·sign`` and ``θ' = a·b·θ``: every physical pixel keeps its
    screen position, so its energy. ``k`` is unchanged, so the two frames
    must share their binning; the map is pixel for pixel, so a LabVIEW path
    that decimated or rescaled is not such a map and must not be converted.
    The new row's sensor cells are the raw camera's; its ``fiducial_scan``,
    ``fitted_by`` and ``date`` stay its parent's (the fit's, not the
    conversion's: ``measured_from`` dates the map), and its ``note`` starts
    with the map and what it was measured from, then the parent's note, so a
    converted row always names its stored parent. Refused: a row not fitted
    on a stored image or without a ``note`` cell, a flip other than ±1, a
    map or binning that is not a whole number, a binning the row lacks or
    the raw camera does not share, a stored image that does not fit inside
    the raw frame, and a tab or line break in ``measured_from`` (it is
    written into a cell).
    """
    parent = _parse_row(row)
    name = parent.camera
    if parent.frame != "labview_stored":
        raise ValueError(
            f"camera {name}: its row is fitted in {parent.frame}, not labview_stored"
        )
    if "note" not in row:
        raise ValueError(
            f"camera {name}: the camera table has no note column to record the map in"
        )
    if any(ch in transform.measured_from for ch in "\t\r\n"):
        raise ValueError(
            f"camera {name}: measured_from holds a tab or line break, which would "
            "split the table's cell"
        )
    whole = (
        "a", "b", "x0", "y0", "width", "height", "binning",
        "reverse_x", "reverse_y", "offset_x", "offset_y",
    )  # fmt: skip
    if not all(float(getattr(transform, field)).is_integer() for field in whole):
        raise ValueError(
            f"camera {name}: the map's {', '.join(whole)} must be whole numbers "
            "(the map is pixel for pixel)"
        )
    if transform.a not in (-1, 1) or transform.b not in (-1, 1):
        raise ValueError(f"camera {name}: a and b must be +1 or -1")
    binning = row.get("binning", "").strip()
    if not binning:
        raise ValueError(
            f"camera {name}: its row has no binning, so the map's binning cannot be checked"
        )
    if float(binning) != transform.binning:
        raise ValueError(
            f"camera {name}: the row was fitted at binning {binning}, the raw "
            f"frame is binned {transform.binning}: k and the pixels differ, not a flip and shift"
        )
    corners = (
        (
            transform.x0,
            transform.x0 + transform.a * (parent.width - 1),
            transform.width,
        ),
        (
            transform.y0,
            transform.y0 + transform.b * (parent.height - 1),
            transform.height,
        ),
    )
    for first, last, size in corners:
        if min(first, last) < 0 or max(first, last) > size - 1:
            raise ValueError(
                f"camera {name}: the stored image maps to raw pixels {first}..{last}, "
                f"outside the raw frame's {size}"
            )
    a, b = int(transform.a), int(transform.b)
    x0, y0 = int(transform.x0), int(transform.y0)
    note = (
        f"raw_ad from the labview_stored row: stored (cl, rl) -> raw "
        f"(x0 + a*cl, y0 + b*rl) with a={a} b={b} x0={x0} y0={y0}, "
        f"measured from {transform.measured_from}"
    )
    parent_note = row["note"].strip()
    converted = dict(row)
    converted.update(
        frame="raw_ad",
        sign=str(a * parent.sign),
        c_ref=_number(x0 + a * parent.c_ref),
        r_ref=_number(y0 + b * parent.r_ref),
        theta_deg=_number(a * b * parent.theta_deg),
        width=str(int(transform.width)),
        height=str(int(transform.height)),
        binning=str(int(transform.binning)),
        reverse_x=str(int(transform.reverse_x)),
        reverse_y=str(int(transform.reverse_y)),
        offset_x=str(int(transform.offset_x)),
        offset_y=str(int(transform.offset_y)),
        note=f"{note}; parent's note: {parent_note}" if parent_note else note,
    )
    _parse_row(converted)
    return converted


def _number(value: float) -> str:
    """A cell for *value*: exact (``repr``), and ``0.0`` never ``-0.0``."""
    return repr(float(value) + 0.0)


def screen_table(table: Table, screen: str, *, angles: bool = False) -> ScreenTable:
    """The trajectory rows of *screen*, sorted by screen position, in mm.

    Side-screen rows have ``side logic`` 1, front-screen rows 0, each row
    chosen by its own cell: the HTU tracking file lists the side rows first,
    so the legacy ``magspec`` split (the first 1 starts the side rows,
    :func:`magspec_calibration.trajectory`) does not apply. A blank ``side
    logic`` cell is refused, naming the row: this reader cannot tell its
    screen. Only that screen's position and momentum cells are converted
    (the other screen's may be blank). With *angles*, that screen's angle
    (:data:`ANGLE_COLUMNS`) too, for the rows kept only: a table without the
    column, a blank cell, or an angle of 90° or more from the normal (another
    convention, which would turn the weight negative) is refused, naming the
    row. Front
    rows above :data:`FRONT_MAX_MOMENTUM` are dropped: on the front screen
    the position falls as the momentum rises, towards the sentinel rows.
    Two rows at one position would make ``p_eff`` ambiguous and are refused.
    """
    import numpy as np

    if screen not in SCREEN_COLUMNS:
        raise ValueError(f"screen {screen!r} is not side or front")
    wanted = 1.0 if screen == "side" else 0.0
    logic = table.strings(SIDE_LOGIC)
    blank = next((i for i, cell in enumerate(logic) if not cell.strip()), None)
    if blank is not None:
        raise ValueError(
            f"the trajectory table's 'side logic' is blank on data row {blank + 1}: "
            "each row's screen is read from its own cell"
        )
    rows = [i for i, cell in enumerate(logic) if float(cell) == wanted]
    positions = table.strings(SCREEN_COLUMNS[screen])
    momenta = table.strings(MOMENTUM)
    s = np.array([1000.0 * float(positions[i]) for i in rows])
    p = np.array([float(momenta[i]) for i in rows])
    if screen == "front":
        keep = p <= FRONT_MAX_MOMENTUM
        s, p = s[keep], p[keep]
        rows = [i for i, kept in zip(rows, keep) if kept]
    angle = _angles(table, screen, rows) if angles else None
    if s.size < 2:
        raise ValueError(
            f"the trajectory table has fewer than two {screen}-screen rows"
        )
    order = np.argsort(s, kind="stable")
    s, p = s[order], p[order]
    angle = None if angle is None else angle[order]
    if not np.all(np.diff(s) > 0):
        raise ValueError(
            f"the {screen}-screen positions repeat: p_eff would be ambiguous"
        )
    return ScreenTable(s, p, angle)


def _angles(table: Table, screen: str, rows: list[int]) -> np.ndarray:
    """*screen*'s angle to its normal on *rows*, each cell checked."""
    import numpy as np

    column = ANGLE_COLUMNS[screen]
    if column not in table.columns:
        raise ValueError(f"the trajectory table has no {column!r} column")
    cells = table.strings(column)
    values = []
    for i in rows:
        cell = cells[i].strip()
        if not cell:
            raise ValueError(
                f"the trajectory table's {column!r} is blank on data row {i + 1}"
            )
        value = float(cell)
        if not abs(value) < 90.0:
            raise ValueError(
                f"the trajectory table's {column!r} is {value:g} on data row {i + 1}: "
                "not an angle to the screen's normal (|angle| < 90)"
            )
        values.append(value)
    return np.array(values)


def screen_position(row: CameraRow, columns: np.ndarray) -> np.ndarray:
    """Layer 1: each column's screen coordinate [mm], at ``r = r_ref``."""
    import numpy as np

    theta = math.radians(row.theta_deg)
    return row.s_ref_mm + row.sign * row.k_mm_per_px * (
        (np.asarray(columns, dtype=float) - row.c_ref) * math.cos(theta)
    )


def p_eff_per_column(
    row: CameraRow, table: ScreenTable, columns: np.ndarray
) -> np.ndarray:
    """Layers 1–2: ``p / B`` [MeV/c per T] per column, NaN off the screen's table."""
    import numpy as np

    s = screen_position(row, columns)
    return np.interp(s, table.s_mm, table.p_eff, left=np.nan, right=np.nan)


def incidence_per_column(
    row: CameraRow, table: ScreenTable, columns: np.ndarray
) -> np.ndarray:
    """Each column's angle to the screen's normal [deg], NaN off the screen's table.

    Like ``p_eff``, a property of the screen position alone: no field.
    """
    import numpy as np

    if table.angle_deg is None:
        raise ValueError("the screen table was read without its angles")
    s = screen_position(row, columns)
    return np.interp(s, table.s_mm, table.angle_deg, left=np.nan, right=np.nan)


def kinetic_energy(
    p_eff: np.ndarray, field_t: float, energy_scale: float
) -> np.ndarray:
    """Layer 3: kinetic energy [MeV] from ``p = f_E·B·p_eff``."""
    import numpy as np

    p = energy_scale * field_t * np.asarray(p_eff, dtype=float)
    return np.sqrt(p * p + ELECTRON_MASS_MEV**2) - ELECTRON_MASS_MEV


def density_per_energy(
    counts: np.ndarray, energy: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """``counts / |dE/dc|`` per column: the spectrum per MeV, on the columns.

    ``dE/dc`` is the centred difference over the column coordinates
    (one-sided at the ends); NaN wherever an energy it needs is NaN.
    """
    import numpy as np

    if energy.size < 2:
        return np.full(energy.shape, np.nan)
    slope = np.gradient(
        np.asarray(energy, dtype=float), np.asarray(columns, dtype=float)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(counts, dtype=float) / np.abs(slope)


def camera_metrics(
    counts: np.ndarray,
    energy: np.ndarray,
    density: np.ndarray,
    weighted: np.ndarray | None = None,
) -> dict[str, float]:
    """The spectrum on this camera only: peak and mean energy, total counts.

    *counts* are the column sums, totalled as they are; *weighted* are the
    values the spectrum is made of (the sums times a per-column weight,
    *counts* when omitted), which the mean weights by; *density* is them per
    MeV, which the peak is taken on.

    The peak is the energy where the spectrum per MeV (*density*) is
    largest, not the brightest column: the dispersion changes along the
    screen, so a column spans more MeV at one end than the other. The mean
    weights each column's energy by its counts (a column's counts are its
    electrons). A spectrum with no positive value (beam off, or all
    background) has no peak: NaN, as the mean when the counts do not sum
    positive. Columns with no energy (off the table) are left out. The
    camera's frame edges and an overlap with the next camera cut the
    spectrum, so these say nothing about the beam beyond this camera.
    """
    import numpy as np

    weighted = counts if weighted is None else weighted
    on = np.isfinite(energy) & np.isfinite(counts)
    total = float(np.sum(counts[on])) if on.any() else math.nan
    peak = mean = math.nan
    dense = on & np.isfinite(density)
    if dense.any() and np.max(density[dense]) > 0:
        peak = float(energy[dense][int(np.argmax(density[dense]))])
    use = on & np.isfinite(weighted)
    weight = float(np.sum(weighted[use])) if use.any() else math.nan
    if use.any() and weight > 0:
        mean = float(np.sum(weighted[use] * energy[use]) / weight)
    finite = energy[np.isfinite(energy)]
    return {
        "E_peak_cam_MeV": peak,
        "E_mean_cam_MeV": mean,
        "counts_cam": total,
        "E_min_cam_MeV": float(finite.min()) if finite.size else math.nan,
        "E_max_cam_MeV": float(finite.max()) if finite.size else math.nan,
    }
