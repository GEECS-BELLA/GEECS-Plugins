"""A magnetic spectrometer's energy per camera column: never resampled, the field per shot.

The calibration is two tables the recipe binds (``algorithms.magspec_columns``):
a camera table, one row per camera (pixel to screen coordinate, with the
frame the row was fitted in and its provenance), and the spectrometer's
trajectory table (screen coordinate to ``p / B``). Each shot's field is the
scan's recorded column ``field_column`` names, times ``field_scale``. The
processed frame is kept as it is; the energy, ``p / B``, the column sums
and the spectrum per MeV are 1D extras on the frame's own column
coordinates, which a scan host writes as a table per shot. ``incidence_weight``
weights the column sums by the electrons' path through the screen before
the spectrum is formed, per column, so the frame is never rewritten.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Literal, Mapping, Optional

from pydantic import Field, model_validator

from geecs_analysis.registry import AnalysisTable, MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_data_utils.tables import Table

    from geecs_analysis.measurement import Measurement

#: The spec fields that bind the two tables.
TABLE_FIELDS = ("camera_table", "trajectory_table")
#: The spec fields naming the recorded columns read per shot.
SHOT_COLUMNS = ("field_column", "current_column")
#: The per-shot table a scan host writes from the extras, against the sensor column.
ANALYSIS_TABLES = (
    AnalysisTable(
        "-energy_per_column",
        ("energy", "p_eff", "counts", "density"),
        optional_columns=("incidence",),
    ),
)
#: A rotation that moves the screen coordinate by more than this many columns
#: over the frame's rows earns a note: the energy is evaluated at ``r_ref``.
ROTATION_NOTE_PX = 1.0
#: A share of negative column counts (of the absolute total) above this earns
#: a note: the background left the strip below zero.
NEGATIVE_NOTE_FRACTION = 0.1


class MagspecColumnsSpec(MeasureSpec):
    """Energy per column of a spectrometer camera, in the frame its calibration was fitted in.

    ``camera`` picks the camera table's row; the row says which screen
    the camera views and which frame (``raw_ad`` or ``labview_stored``)
    its parameters hold in, and the measure refuses a row fitted in
    another frame than ``frame``: a LabVIEW image is mirrored and cropped
    against the raw sensor's. ``energy_scale`` is the energy-scale factor,
    recorded on every shot and never folded into the camera's scale or the
    field.
    """

    kind: Literal["magspec_columns"] = "magspec_columns"
    scalar_docs: ClassVar[Mapping[str, str]] = {
        "field_T": "The dipole field used for this shot, in T",
        "field_from_current_T": (
            "The field from the supply current (tesla_per_amp × the current), "
            "a cross-check; only with current_column, NaN for a shot without its value"
        ),
        "field_recorded": (
            "1 when the field is the shot's recorded value, 0 when it is "
            "field_t (no field column, or no reading for this shot)"
        ),
        "energy_scale": "The energy-scale factor applied (f_E)",
        "E_peak_cam_MeV": (
            "Kinetic energy where the spectrum per MeV (weighted by "
            "incidence_weight) peaks on this camera, "
            "in MeV; cut by the frame's edges, so only this camera's view; "
            "NaN when no value of the spectrum is positive"
        ),
        "E_mean_cam_MeV": (
            "Mean kinetic energy over this camera's columns, each weighted by "
            "its column sum times incidence_weight, in MeV; NaN when those do "
            "not sum positive"
        ),
        "counts_cam": (
            "Sum of the frame over the columns with an energy (never weighted)"
        ),
        "E_min_cam_MeV": "The lowest energy any column of this frame has, in MeV",
        "E_max_cam_MeV": "The highest energy any column of this frame has, in MeV",
    }
    camera: str = Field(
        ..., min_length=1, description="The camera table's row: its `camera` cell."
    )
    camera_table: Optional[str] = Field(
        None,
        min_length=1,
        description="Binding key of the camera table input (required).",
    )
    trajectory_table: Optional[str] = Field(
        None,
        min_length=1,
        description="Binding key of the trajectory table input (required).",
    )
    frame: Literal["raw_ad", "labview_stored"] = Field(
        "raw_ad",
        description=(
            "The frame this recipe reads: raw_ad (the areaDetector driver's "
            "frames, as a native scan saves them) or labview_stored (an old "
            "LabVIEW image). The camera row must have been fitted in it."
        ),
    )
    field_column: Optional[str] = Field(
        None,
        min_length=1,
        description="The scan's recorded column holding each shot's field (a Hall probe's).",
    )
    field_scale: float = Field(
        1.0,
        description=(
            "Multiplies the field column's value into tesla (1e-3 for mT; "
            "negative for a probe that reads the field reversed). The scaled "
            "field must be positive."
        ),
    )
    field_t: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "The field in T for a shot without field_column's value; without "
            "it such a shot has no result."
        ),
    )
    current_column: Optional[str] = Field(
        None,
        min_length=1,
        description="The scan's recorded column of the magnet supply's current in A, for the cross-check.",
    )
    tesla_per_amp: float = Field(
        8.0529e-3,
        gt=0,
        description="The magnet's excitation: field per supply current, T/A (the cross-check only).",
    )
    energy_scale: float = Field(
        1.0, gt=0, description="The energy-scale factor f_E: p = f_E × B × p/B."
    )
    whole_width: bool = Field(
        True,
        description=(
            "The frame keeps every column of the camera row's image: a frame "
            "whose columns are not 0..width-1 is refused, since a frame of "
            "another width is another crop of the sensor and would be mapped "
            "shifted. False lets the recipe's roi cut columns, and also accepts "
            "a narrower frame, mapped as if its column 0 were the row's."
        ),
    )
    incidence_weight: Literal["none", "cos"] = Field(
        "none",
        description=(
            "Weight each column sum by the electrons' path through the screen: "
            "cos multiplies it by the cosine of the angle to the screen's "
            "normal there (the trajectory table's angle column for the "
            "camera's screen), so an electron crossing obliquely counts once. "
            "The spectrum, the peak and the mean use the weighted sums."
        ),
    )

    @model_validator(mode="after")
    def _both_tables(self) -> "MagspecColumnsSpec":
        """Both tables are bound (no calibration without them); a scale is nonzero."""
        if self.camera_table is None or self.trajectory_table is None:
            raise ValueError("magspec_columns needs camera_table and trajectory_table")
        if self.field_scale == 0:
            raise ValueError("field_scale must not be zero")
        return self

    def emitted_scalars(self) -> frozenset[str]:
        """The field, the scale and the camera's spectrum scalars; the cross-check with its column."""
        names = set(self.scalar_docs)
        if self.current_column is None:
            names.discard("field_from_current_T")
        return frozenset(names)


@measure(
    MagspecColumnsSpec,
    ndim={2},
    analysis_tables=ANALYSIS_TABLES,
    tables=TABLE_FIELDS,
    shot_scalars=SHOT_COLUMNS,
)
def magspec_columns(
    frame: Frame,
    spec: MagspecColumnsSpec,
    *,
    camera_table: Optional[Table] = None,
    trajectory_table: Optional[Table] = None,
) -> Measurement:
    """Each column's kinetic energy at this shot's field, and the spectrum on it.

    The column sums are the processed frame summed over its rows (the
    recipe's ROI and background decide which rows and what level). The
    frame's coordinates must be the camera row's pixels: within its width
    and height, with ``r_ref`` among the frame's rows, and (``whole_width``,
    the default) its columns exactly the row's ``0..width-1``, so a crop of
    another width is refused. The ``roi`` step keeps the sensor coordinates.
    A frame read in its own pixels cannot say its binning, its sensor offset
    (areaDetector MinX/MinY) or its reversal, so a row is valid only for
    frames taken at the row's own (its ``binning``, ``offset_x``/``offset_y``
    and ``reverse_x``/``reverse_y`` cells): a frame of the row's width taken
    at another offset is mapped shifted, not refused. A recipe whose input
    reads with ``sensor_offset`` gets frames in sensor coordinates (the
    capture stack's recorded offset; a binned or reversed stack is refused
    there), so a row fitted on the whole sensor at offset 0 holds for every
    crop of rows, and a crop that loses ``r_ref`` or a column is refused here.
    """
    import numpy as np
    from geecs_data_utils.frames import Frame

    from geecs_analysis.algorithms import magspec_columns as calibration
    from geecs_analysis.measurement import Measurement

    if frame.data.ndim != 2:
        raise ValueError("magspec_columns requires a 2D frame")
    if camera_table is None or trajectory_table is None:
        raise ValueError("magspec_columns needs its camera and trajectory tables")
    row = calibration.camera_row(camera_table, spec.camera)
    if row.frame != spec.frame:
        raise ValueError(
            f"camera {row.camera} was fitted in the {row.frame} frame; this recipe "
            f"reads {spec.frame}"
        )
    rows_axis, columns_axis = frame.axes
    rows, columns = rows_axis.values, columns_axis.values
    _check_coordinates(row, rows, columns, whole_width=spec.whole_width)
    field, recorded = _field(frame, spec)
    table = calibration.screen_table(
        trajectory_table, row.screen, angles=spec.incidence_weight == "cos"
    )
    p_eff = calibration.p_eff_per_column(row, table, columns)
    energy = calibration.kinetic_energy(p_eff, field, spec.energy_scale)
    counts = np.sum(np.asarray(frame.data, dtype=float), axis=0)
    weighted, incidence = counts, None
    if spec.incidence_weight == "cos":
        incidence = calibration.incidence_per_column(row, table, columns)
        weighted = counts * np.cos(np.radians(incidence))
    density = calibration.density_per_energy(weighted, energy, columns)
    scalars = {
        "field_T": field,
        "field_recorded": 1.0 if recorded else 0.0,
        "energy_scale": spec.energy_scale,
        **calibration.camera_metrics(counts, energy, density, weighted),
    }
    if spec.current_column is not None:
        scalars["field_from_current_T"] = _field_from_current(frame, spec)
    notes = _notes(spec, row, field, recorded, counts, energy, rows)

    def extra(values, unit: str, label: str) -> Frame:
        return Frame(values, (columns_axis,), frame.shot, unit, label)

    extras = {
        "energy": extra(energy, "MeV", "Energy"),
        "p_eff": extra(p_eff, "MeV/c/T", "p/B"),
        "counts": extra(counts, frame.unit or "counts", "Column sum"),
        "density": extra(density, "counts/MeV", "Spectrum"),
    }
    if incidence is not None:
        extras["incidence"] = extra(incidence, "deg", "Angle to the screen's normal")
    return Measurement(scalars=scalars, frame=frame, notes=tuple(notes), extras=extras)


def _notes(spec, row, field, recorded, counts, energy, rows) -> list[str]:
    """The shot's notes: a fallback field, negative counts, a wide rotation, no table."""
    import numpy as np

    on = np.isfinite(energy)
    notes = []
    if not recorded and spec.field_column is not None:
        notes.append(
            f"no {spec.field_column!r} value for this shot: the field is field_t "
            f"({field:g} T), not a reading"
        )
    negative = -float(np.sum(counts[on][counts[on] < 0]))
    if negative > NEGATIVE_NOTE_FRACTION * float(np.sum(np.abs(counts[on]))):
        notes.append(
            f"camera {row.camera}: {negative:g} of the summed counts are negative "
            "(the background level); the mean and the total include them"
        )
    spread = abs(math.sin(math.radians(row.theta_deg))) * float(rows.max() - rows.min())
    if spread > ROTATION_NOTE_PX:
        notes.append(
            f"camera {row.camera}: its rotation moves the screen coordinate by "
            f"{spread:.1f} columns over the frame's rows; energies are at r_ref"
        )
    if not np.isfinite(energy).any():
        notes.append(
            f"camera {row.camera}: no column is on the {row.screen} screen's table"
        )
    return notes


def _check_coordinates(row, rows, columns, *, whole_width: bool) -> None:
    """The frame is the row's image: inside its pixels, ``r_ref`` among its rows.

    With *whole_width*, its columns are exactly the row's ``0..width-1``.
    """
    if columns.min() < 0 or columns.max() > row.width - 1:
        raise ValueError(
            f"camera {row.camera}: columns {columns.min():g}..{columns.max():g} are "
            f"outside its {row.width}-pixel width"
        )
    if whole_width and (
        columns.size != row.width
        or columns.min() != 0
        or columns.max() != row.width - 1
    ):
        raise ValueError(
            f"camera {row.camera}: the frame's columns {columns.min():g}..{columns.max():g} "
            f"are not the row's whole 0..{row.width - 1}: another crop of the sensor "
            "(whole_width: false lets a recipe cut columns)"
        )
    if rows.min() < 0 or rows.max() > row.height - 1:
        raise ValueError(
            f"camera {row.camera}: rows {rows.min():g}..{rows.max():g} are outside "
            f"its {row.height}-pixel height"
        )
    if not rows.min() <= row.r_ref <= rows.max():
        raise ValueError(
            f"camera {row.camera}: r_ref {row.r_ref:g} is outside the frame's rows "
            f"{rows.min():g}..{rows.max():g} (the ROI)"
        )


def _field(frame: Frame, spec: MagspecColumnsSpec) -> tuple[float, bool]:
    """Return the shot's field in T and whether it was recorded (else ``field_t``).

    A shot with neither has no result.
    """
    column = spec.field_column
    if column is not None and frame.shot is not None and column in frame.shot.scalars:
        value = float(frame.shot.scalars[column]) * spec.field_scale
        if not value > 0:
            raise ValueError(
                f"the shot's field {column!r} is {value:g} T, not positive"
            )
        return value, True
    if spec.field_t is not None:
        return spec.field_t, False
    raise ValueError(
        "no field for this shot: "
        + (
            f"no {column!r} value and no field_t"
            if column
            else "no field_column or field_t"
        )
    )


def _field_from_current(frame: Frame, spec: MagspecColumnsSpec) -> float:
    """The cross-check field from the supply current, NaN without it."""
    column = spec.current_column
    if frame.shot is None or column not in frame.shot.scalars:
        return math.nan
    return float(frame.shot.scalars[column]) * spec.tesla_per_amp
