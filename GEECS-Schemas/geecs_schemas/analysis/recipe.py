"""The analysis recipe: one device's analysis as the analysis core runs it (format v3).

A recipe says where the frames come from (``input:``), how each frame is
processed (``steps:``, an ordered, repeatable list), what is measured on it
(``measure:``), how it is drawn (``figure:``, the per-frame draw), which
scan-level figures summarise the scan (``summaries:``, a list of frozen
kinds), and how the run behaves (``scan:``).  The file stem is the
recipe's ID, the name groups refer to and the task queue tracks.

Two vocabularies meet here.  The *frame* of the document (naming, input,
runtime, figure, summaries) is schema vocabulary and is fully typed in
this module.  The *numerical* vocabulary (which steps and measures exist
and what parameters they take) is the analysis core's registry
(``geecs_analysis.steps`` / ``geecs_analysis.measures``, one file per
builtin) and is not duplicated here: a :class:`StepRef` / :class:`MeasureRef`
carries the registered name plus its parameters as they were written, and
the core binds them to the registry when it compiles the recipe, refusing
unknown names, unknown parameters and steps that do not support the
input's dimensionality.  A schema-only consumer (a listing, MCP, this
package's corpus walk) therefore validates a recipe's frame without the
core; the editor lists the step vocabulary from the core's registry.

This is format version 3, the shape the analysis core reads natively; the
retired version 2 document (``analyzer:`` + ``image:``) is refused.
"""

from __future__ import annotations

import math

from typing import Annotated, Any, ClassVar, Dict, List, Literal, Optional, Tuple, Union

from pydantic import ConfigDict, Field, PrivateAttr, model_validator

from geecs_schemas._base import (
    SchemaModel,
    Tier,
    VersionedSchemaModel,
    declared_schema_version,
)
from geecs_schemas.analysis.processing_1d import Data1DLoading, Data1DType
from geecs_schemas.scan_type import SCAN_TYPE_STEM

CURRENT_RECIPE_VERSION = 3


# --------------------------------------------------------------- vocabulary


class StepRef(SchemaModel):
    """One processing step by its registered name, parameters as written.

    Every key other than ``step`` is a parameter of that step and is
    validated by the analysis core's registry when the recipe compiles
    (unknown parameters are refused there, exactly as unknown keys are
    refused here for typed sections).
    """

    model_config = ConfigDict(extra="allow")

    step: str = Field(
        ...,
        min_length=1,
        description=(
            "Registered step name ('roi', 'median', 'background_constant', "
            "...). The remaining keys are that step's parameters."
        ),
    )

    def parameters(self) -> Dict[str, Any]:
        """The step's parameters as written (everything but ``step``)."""
        return dict(self.model_extra or {})


class MeasureRef(SchemaModel):
    """The measure by its registered kind, parameters as written.

    ``none`` (the default) processes frames without measuring anything.
    """

    model_config = ConfigDict(extra="allow")

    kind: str = Field(
        default="none",
        min_length=1,
        description=(
            "Registered measure kind ('beam', 'line', 'none'). The remaining "
            "keys are that measure's parameters."
        ),
    )

    def parameters(self) -> Dict[str, Any]:
        """The measure's parameters as written (everything but ``kind``)."""
        return dict(self.model_extra or {})


# -------------------------------------------------------------------- input

#: What starts an input folder that names an analysis run's per-shot outputs
#: (``{day}/analysis/ScanNNN/<folder>/``) instead of a folder under
#: ``scans/ScanNNN/``: ``analysis:<folder>`` (the folder's own series) or
#: ``analysis:<folder>/<series>``. The same prefix as data-utils'
#: ``io.analysis_outputs.OUTPUT_PREFIX``, the reader that resolves it.
ANALYSIS_OUTPUT_PREFIX = "analysis:"


def is_analysis_output(folder: Optional[str]) -> bool:
    """Whether an input folder names an analysis output rather than a scan subfolder."""
    return bool(folder) and str(folder).startswith(ANALYSIS_OUTPUT_PREFIX)


def _one_part(part: str) -> bool:
    return (
        bool(part) and part not in {".", ".."} and "/" not in part and "\\" not in part
    )


def _series_named(folder: str) -> str:
    """The name in full: ``analysis:x`` and ``analysis:x/`` are ``analysis:x/x``."""
    if not is_analysis_output(folder):
        return folder
    output, _, series = folder[len(ANALYSIS_OUTPUT_PREFIX) :].partition("/")
    return f"{ANALYSIS_OUTPUT_PREFIX}{output}/{series or output}"


class _InputBase(SchemaModel):
    #: Declared here so ``kind`` stays the first key of every input; each
    #: input narrows it to its literal.
    kind: str = Field(..., description="Input kind.")
    folder: Optional[str] = Field(
        None,
        description=(
            "Data subfolder under scans/ScanNNN/ when it differs from the "
            "device (stitched or post-processed outputs in a sibling folder), "
            "or analysis:<folder> to read the per-shot files an earlier "
            "analysis wrote under analysis/ScanNNN/<folder>/ "
            "(analysis:<folder>/<series> when the folder holds several)."
        ),
    )
    file_tail: Optional[str] = Field(
        None,
        description=(
            "Filename suffix that identifies this device's files ('.png', "
            "'.txt', '_postprocessed.tsv'); unset uses the kind's default."
        ),
    )
    format: Optional[Literal["per_shot_files", "device_hdf5"]] = Field(
        None,
        description=(
            "'device_hdf5' reads the per-device frame stack the PVA gateway's "
            "file plugin writes; a camera falls back to per-shot files when no "
            "stack can be mapped, a 'pva_stack' trace does not."
        ),
    )


class CameraInput(_InputBase):
    """Frames are camera images (2D)."""

    ndim: ClassVar[int] = 2

    kind: Literal["camera"] = Field("camera", description="Image input.")
    sensor_offset: bool = Field(
        False,
        description=(
            "Place each frame where its capture stack says it sits on the "
            "sensor (areaDetector's NDArrayDimOffset: the driver's MinX, MinY), "
            "so the frame's coordinates, an axis-unit roi and a measure's pixel "
            "coordinates are the sensor's whatever the camera's crop. Needs "
            "format device_hdf5 and a host that reads the scan's stack (a scan "
            "run, or a preview of a scan); any other host refuses the recipe. "
            "The origin is the selected frames': a stack's recorded offset (none "
            "recorded: 0, 0); per-shot files in a folder with no stack, (0, 0); "
            "per-shot files the run fell back to beside a stack are refused. The analysis allows only the steps that keep sensor "
            "coordinates (levels, clips, gaussian, median, object_filter, and "
            "roi and circular_mask in units: axis) and the measures that read "
            "the frame's coordinates (magspec_columns, none). Near the crop's "
            "edge a filter sees the edge, as on any crop."
        ),
    )

    @model_validator(mode="after")
    def _offset_needs_the_stack(self) -> "CameraInput":
        """Only a capture stack records where its frames sit on the sensor."""
        if self.sensor_offset and self.format != "device_hdf5":
            raise ValueError(
                "input.sensor_offset reads the offset the capture stack records: "
                f"it needs format device_hdf5, not {self.format!r}"
            )
        return self


class LineInput(_InputBase):
    """Frames are traces (1D): how one file is read and scaled."""

    ndim: ClassVar[int] = 1

    kind: Literal["line"] = Field("line", description="Trace input.")
    loading: Data1DLoading = Field(..., description="How to read one trace file.")
    x_scale: float = Field(
        1.0, description="Multiply the file's x values by this before processing."
    )
    y_scale: float = Field(
        1.0, description="Multiply the file's y values by this before processing."
    )
    x_unit: str = Field("", description="Unit of the scaled x axis (axis labels).")
    y_unit: str = Field("", description="Unit of the scaled y values (axis labels).")
    label: str = Field("", description="What the trace is (the y-axis label).")
    storage_dtype: Literal["float32", "float64"] = Field(
        "float32",
        description=(
            "Precision of the stored processed trace; statistics are taken "
            "from the stored values, so this rounds them too."
        ),
    )
    siblings: Optional[List[str]] = Field(
        None,
        description=(
            "Stitch: data folders of other devices whose same-shot traces are "
            "joined to this input's and sorted by x before processing (the "
            "segments of a multi-camera spectrometer). A shot missing from a "
            "sibling is stitched without it. Beside an analysis:<folder> input "
            "each sibling is an analysis output too (analysis:<folder> or "
            "analysis:<folder>/<series>); the two forms do not mix."
        ),
    )
    stitch_at: Optional[List[float]] = Field(
        None,
        description=(
            "Stitch cuts in the files' own x (before x_scale), one per "
            "sibling, increasing: the input's trace "
            "and its siblings, in the order listed, are the segments from low "
            "x to high, and each keeps only its own window — the first x < "
            "stitch_at[0], the k-th stitch_at[k-1] <= x < stitch_at[k], the "
            "last x >= its cut — so where two cameras overlap only one is "
            "kept. Unset joins every sample of every segment."
        ),
    )

    @model_validator(mode="after")
    def _stack_source_agrees(self) -> "LineInput":
        """A capture-stack trace needs both switches, or the reader reads nothing."""
        stack_source = self.loading.data_type == Data1DType.PVA_STACK
        stack_format = self.format == "device_hdf5"
        if stack_source != stack_format:
            raise ValueError(
                "a line input reading the per-device capture stack needs BOTH "
                "loading.data_type: pva_stack and format: device_hdf5 — this "
                f"recipe has data_type {self.loading.data_type.value!r} with "
                f"format {self.format!r}, which reads nothing"
            )
        return self

    @model_validator(mode="after")
    def _stitch_cuts(self) -> "LineInput":
        """One finite cut per sibling, strictly increasing; cuts need siblings."""
        if self.stitch_at is None:
            return self
        siblings = self.siblings or []
        if len(self.stitch_at) != len(siblings):
            raise ValueError(
                f"input.stitch_at has {len(self.stitch_at)} cut(s) for "
                f"{len(siblings)} sibling(s): one cut between each pair of "
                "neighbouring segments"
            )
        if any(not math.isfinite(cut) for cut in self.stitch_at):
            raise ValueError("input.stitch_at must be finite numbers")
        if any(b <= a for a, b in zip(self.stitch_at, self.stitch_at[1:])):
            raise ValueError("input.stitch_at must increase strictly")
        return self


RecipeInput = Annotated[Union[CameraInput, LineInput], Field(discriminator="kind")]


class ScanStatistic(SchemaModel):
    """A frame computed from a scan's own frames of this device, before the run.

    ``scan`` unset means the scan being analyzed; a number means that scan of
    the same day (a dark scan).  ``scan_type`` instead names a scan type: the
    latest scan of the same day before the analyzed one whose ScanInfo carries
    that type (``[Scan Type]``, stamped by the web scanner when the scan was
    submitted with it), found by the scan host.  The statistic is taken per
    pixel across every frame, exactly (no subsampling); the scan host caches
    the result in the analysis tree beside that scan's other outputs.
    """

    scan: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Scan number of the same day to take the frames from; unset takes "
            "them from the scan being analyzed."
        ),
    )
    scan_type: Optional[str] = Field(
        None,
        description=(
            "Take the frames from the latest earlier scan of the same day "
            "stamped with this scan type (its file's stem, e.g. 'background'), "
            "instead of a fixed scan number."
        ),
    )
    statistic: Literal["mean", "median", "percentile"] = Field(
        "mean", description="Per-pixel statistic across the scan's frames."
    )
    percentile: Optional[float] = Field(
        None,
        ge=0,
        le=100,
        description="The percentile (0-100) when statistic is 'percentile'.",
    )

    @model_validator(mode="after")
    def _one_source_scan(self) -> "ScanStatistic":
        """A scan number or a scan type, not both; a type is a type's stem."""
        if self.scan is not None and self.scan_type is not None:
            raise ValueError("from_scan takes a scan number or a scan_type, not both")
        if self.scan_type is not None and not SCAN_TYPE_STEM.match(self.scan_type):
            raise ValueError(
                f"scan_type {self.scan_type!r} is not a scan type's name "
                "(lowercase letters, digits, '-' and '_', at most 27 characters)"
            )
        return self

    @model_validator(mode="after")
    def _percentile_goes_with_its_statistic(self) -> "ScanStatistic":
        """A percentile value exactly when the statistic is a percentile."""
        if (self.statistic == "percentile") != (self.percentile is not None):
            raise ValueError(
                "percentile is required for statistic 'percentile' and only for it"
            )
        return self


class FrameInput(SchemaModel):
    """An input the source layer loads (or computes) before the run and binds by name.

    Steps refer to it by the key it is stored under (``background_frame``'s
    ``source``), a measure by the key its spec names.  The analysis core
    never opens a file or reads a scan; the scan host does: a ``path``
    (``{scan_dir}`` resolved to the device's data directory), a ``from_scan``
    statistic over a scan's frames, or a ``table`` — a tab-delimited text
    table (a spectrometer's calibration survey) for a measure that declares
    a table input.  Exactly one of the three is set.
    """

    path: Optional[str] = Field(
        None,
        min_length=1,
        description=(
            "File to load ('{scan_dir}' stands for the device's data "
            "directory under the scan)."
        ),
    )
    from_scan: Optional[ScanStatistic] = Field(
        None,
        description=(
            "Compute the frame from a scan's frames (a dark scan's mean, or "
            "this scan's median/percentile) instead of loading a file."
        ),
    )
    fallback_level: Optional[float] = Field(
        None,
        description=(
            "When the file cannot be read, or no scan of a from_scan's "
            "scan_type is found, subtract this constant instead of the frame "
            "and warn; unset makes either an error."
        ),
    )
    table: Optional[str] = Field(
        None,
        min_length=1,
        description=(
            "Tab-delimited table to read (a calibration survey), relative to "
            "the analysis-configs root or absolute; bound for a measure that "
            "names it as a table input, never as a frame."
        ),
    )

    @model_validator(mode="after")
    def _one_source(self) -> "FrameInput":
        """Exactly one of path / from_scan / table; a fallback only for a file."""
        sources = [s for s in (self.path, self.from_scan, self.table) if s is not None]
        if len(sources) != 1:
            raise ValueError("an input needs exactly one of path, from_scan or table")
        typed = self.from_scan is not None and self.from_scan.scan_type is not None
        if self.path is None and not typed and self.fallback_level is not None:
            raise ValueError(
                "fallback_level applies to a path or a from_scan with a "
                "scan_type, not to another from_scan or a table"
            )
        return self


# ------------------------------------------------------------------- figure


class FigureStyle(SchemaModel):
    """The per-frame draw: matplotlib keyword groups and overlay styles by id.

    Each group passes straight to the matplotlib call of that name and is
    validated by rendering (the editor's preview); the analysis core owns
    the frame's geometry, so image ``extent`` cannot be set.  ``colorbar.show``
    hides the colorbar; an overlay entry's ``hidden`` hides that overlay and
    its ``scale`` sets a projection's height as a fraction of the image.
    Every summary kind reuses this draw for its panels.
    """

    # dict[str, Any] is deliberate throughout: the values are matplotlib's
    # own vocabulary (strings, numbers, sequences, scale names), validated
    # by drawing, not a second schema of matplotlib.
    imshow: Dict[str, Any] = Field(
        default_factory=dict,
        description="Axes.imshow keywords (cmap, vmin, vmax, ...).",
    )
    pcolormesh: Dict[str, Any] = Field(
        default_factory=dict,
        description="Axes.pcolormesh keywords, used for nonuniform image axes.",
    )
    plot: Dict[str, Any] = Field(
        default_factory=dict, description="Axes.plot keywords for traces."
    )
    colorbar: Dict[str, Any] = Field(
        default_factory=dict,
        description="Figure.colorbar keywords (label, ...); show: false hides it.",
    )
    axes: Dict[str, Any] = Field(
        default_factory=dict, description="Axes.set keywords (xlabel, ylabel, title)."
    )
    fig: Dict[str, Any] = Field(
        default_factory=dict, description="Figure keywords (figsize, dpi)."
    )
    overlays: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Style per overlay id the measure emits (projection_x, "
            "projection_y, com): Axes.plot keywords, plus hidden and scale."
        ),
    )


# ---------------------------------------------------------------- summaries


class _SummaryBase(SchemaModel):
    #: Frame dimensionalities this kind can summarise; checked against the
    #: recipe's input (validation, never selection).
    frame_ndim: ClassVar[frozenset[int]]


class ImageGridSummary(_SummaryBase):
    """One panel per bin (the bin-averaged image), one shared colour scale."""

    frame_ndim: ClassVar[frozenset[int]] = frozenset({2})

    kind: Literal["image_grid"] = Field(
        "image_grid", description="One panel per bin, one shared colour scale."
    )
    columns: Optional[int] = Field(
        None, ge=1, description="Panels per row; unset squares the grid."
    )
    panel_size: Optional[Tuple[float, float]] = Field(
        None,
        description="Panel (width, height) in inches; unset uses the renderer default.",
    )


class WaterfallSummary(_SummaryBase):
    """Every bin's (or, on a noscan, every shot's) trace as one row of a heat map."""

    frame_ndim: ClassVar[frozenset[int]] = frozenset({1})

    kind: Literal["waterfall"] = Field(
        "waterfall", description="Every row a bin's (or shot's) trace."
    )
    sort_key: Optional[str] = Field(
        None,
        description=(
            "On a noscan, order rows by this s-file column instead of shot "
            "number ('Device:Var' or a substring); also skips bin averaging."
        ),
    )
    sort_sigma: float = Field(
        3.0,
        gt=0,
        description="Drop rows whose sort-key value lies outside mean ± this many standard deviations.",
    )
    sort_bounds: Optional[Tuple[float, float]] = Field(
        None,
        description="Explicit (low, high) bounds on the sort key; overrides the sigma cut.",
    )
    even_spacing: Optional[bool] = Field(
        None,
        description=(
            "Draw rows at equal height regardless of position spacing; unset "
            "means yes when sorting by a key, no otherwise."
        ),
    )
    scale: Literal["auto", "sequential", "diverging", "custom"] = Field(
        "auto",
        description=(
            "'sequential' runs 0 to max; 'diverging' is symmetric about zero; "
            "'auto' centres on zero when the data crosses it; 'custom' uses "
            "vmin/vmax as given."
        ),
    )
    cmap: Optional[str] = Field(None, description="Matplotlib colormap name.")
    vmin: Optional[float] = Field(None, description="Colour scale minimum.")
    vmax: Optional[float] = Field(None, description="Colour scale maximum.")


class AverageSummary(_SummaryBase):
    """The scan's averaged frame (a noscan or count scan), drawn with ``figure``."""

    frame_ndim: ClassVar[frozenset[int]] = frozenset({1, 2})

    kind: Literal["average"] = Field(
        "average", description="The scan's averaged frame."
    )


class BandSummary(_SummaryBase):
    """A centre line with the shot-to-shot spread as a band, per bin or per scan.

    Every shot's trace is kept; per sample, ``mean`` draws ± ``sigma``
    standard deviations (ddof 1) and ``median`` the band between
    ``percentiles``, each over the shots whose sample is not NaN. On a
    parameter scan each bin gets its own line and band (``layout``); on a
    noscan, one line and band over every shot. A run that averages frames
    before analysis has no shots, so draws none.
    """

    frame_ndim: ClassVar[frozenset[int]] = frozenset({1})

    kind: Literal["band"] = Field(
        "band",
        description="A centre line with the shot-to-shot spread as a band.",
    )
    statistic: Literal["mean", "median"] = Field(
        "mean",
        description=(
            "'mean' draws mean ± sigma standard deviations; 'median' draws "
            "the median between the percentiles."
        ),
    )
    sigma: float = Field(
        1.0,
        gt=0,
        description="Band half-width in standard deviations (statistic: mean).",
    )
    percentiles: Tuple[float, float] = Field(
        (0.25, 0.75),
        description=(
            "Band (low, high) as fractions in [0, 1] (statistic: median); "
            "the default is the quartiles."
        ),
    )
    layout: Literal["overlay", "panels"] = Field(
        "overlay",
        description=(
            "On a parameter scan: 'overlay' draws every bin on one axes, a "
            "colour per bin; 'panels' one panel per bin with a shared y axis."
        ),
    )
    columns: Optional[int] = Field(
        None,
        ge=1,
        description="Panels per row (layout: panels); unset squares the grid.",
    )
    band_color: Optional[str] = Field(
        None,
        description=(
            "Band colour (any matplotlib colour); unset is gray, except "
            "overlay bands, which take their line's colour."
        ),
    )
    band_alpha: float = Field(0.3, gt=0, le=1, description="Band opacity, 0 to 1.")
    min_shots: int = Field(
        2,
        ge=1,
        description="Draw a bin only when at least this many shots reached it.",
    )

    @model_validator(mode="after")
    def _ordered_percentiles(self) -> "BandSummary":
        low, high = self.percentiles
        if not 0 <= low < high <= 1:
            raise ValueError("percentiles must satisfy 0 <= low < high <= 1")
        return self


class ScalarFitSummary(_SummaryBase):
    """A straight-line fit of measured scalars against the scan position.

    For each named scalar the points are (bin position, the bin's value);
    the fit's slope, intercept, zero crossing, their standard errors, r²
    and point count are scan-level numbers, written beside the figure.

    Provisional: scan-level results may get a recipe section of their own
    before 1.0, so this kind may move or be renamed.
    """

    frame_ndim: ClassVar[frozenset[int]] = frozenset({1, 2})

    kind: Literal["scalar_fit"] = Field(
        "scalar_fit",
        description="Fit measured scalars against the scan position.",
    )
    scalars: List[str] = Field(
        ...,
        min_length=1,
        description=(
            "Scalar keys to fit, bare as the measure emits them (e.g. kick_1); "
            "one fitted line each."
        ),
    )
    model: Literal["linear"] = Field(
        "linear",
        description="The fitted model: 'linear' (slope and intercept).",
    )


class FrogCompressorSummary(_SummaryBase):
    """A compressor scan's SHG-FROG traces fitted together with one model.

    Each bin's averaged trace on the FROG grid (a ``frog_ptycho`` recipe)
    is compared with the spectrogram of the measured fundamental spectrum
    carrying a shared input phase (orders 3..``max_order``) plus the
    grating pair's own phase at that stage reading; the separation moves
    ``cos(alpha_deg - beta_offset_deg)`` per mm of stage, held, never
    fitted. Free are the stage reading where the compressor's phase is
    nulled and the input phase. Fitted only when the scan steps
    ``stage_variable`` over at least ``min_positions`` positions; any other
    run skips it with a note, so a recipe can carry it whether or not the
    scan steps the compressor. The fit's numbers are written beside the
    figure.

    Provisional: scan-level results may get a recipe section of their own
    before 1.0, so this kind may move or be renamed.
    """

    frame_ndim: ClassVar[frozenset[int]] = frozenset({2})

    kind: Literal["frog_compressor"] = Field(
        "frog_compressor",
        description="Fit a compressor scan's FROG traces with one grating-pair model.",
    )
    stage_variable: str = Field(
        ...,
        min_length=1,
        description=(
            "The compressor stage's scan variable as the scan names it (e.g. "
            "STAGE-1BL-Compression Position.Axis 1); other scans skip the fit."
        ),
    )
    stage_scale: float = Field(
        1.0,
        gt=0,
        description="Millimetres of stage per unit of the scan variable.",
    )
    spectrum: str = Field(
        ...,
        min_length=1,
        description=(
            "Input key of the measured fundamental spectrum (a table with columns "
            "wavelength_nm and intensity): the model's amplitude."
        ),
    )
    groove_density_per_mm: float = Field(
        ..., gt=0, description="Groove density of both gratings, lines per mm."
    )
    alpha_deg: float = Field(
        ...,
        gt=-90,
        lt=90,
        description="Incidence angle on the first grating from its normal, degrees.",
    )
    separation_m: float = Field(
        ...,
        gt=0,
        description="Perpendicular grating separation at the nulled stage reading, m.",
    )
    design_wavelength_nm: float = Field(
        ...,
        gt=0,
        description="Wavelength the slant path is referenced to (the design point), nm.",
    )
    passes: int = Field(2, ge=1, description="Passes through the grating pair.")
    beta_offset_deg: float = Field(
        ...,
        description=(
            "Angle such that the separation moves cos(alpha_deg - beta_offset_deg) "
            "per unit stage travel (the stage's angle to the grating normal), degrees."
        ),
    )
    stage_shortens_separation: bool = Field(
        True,
        description="Whether a larger stage reading shortens the grating separation.",
    )
    max_order: int = Field(
        4,
        ge=3,
        le=6,
        description=(
            "Highest order of the shared input phase left free (from the third); "
            "higher orders lower the error but move the stage reading."
        ),
    )
    min_positions: int = Field(
        3,
        ge=3,
        description="Fewest distinct stage positions with a trace before the fit runs.",
    )


class FocalScanSummary(_SummaryBase):
    """A focal scan: the peak against the position with a fit, the spot at the peak and at half of it, the widths.

    Reads a ``focal_spot`` measure's scalars (the keys are options) from
    every shot: the peak's points and bin means ± their standard deviation
    with the fitted curve and its centre; the bin-averaged spot at the
    fitted peak and where the fit falls to ``level`` of it on each side
    (the scan's end, with a note, when it does not reach that far); the two
    widths against the position, along x/y and along the diagonals.
    """

    frame_ndim: ClassVar[frozenset[int]] = frozenset({2})

    kind: Literal["focal_scan"] = Field(
        "focal_scan",
        description="Peak versus position with a fit, the spots at peak and half peak, the widths.",
    )
    peak: str = Field(
        "peak_counts",
        description="Scalar key of the peak signal that locates the focus.",
    )
    fit: Literal["supergaussian", "gaussian"] = Field(
        "supergaussian", description="Curve fitted to the peak against the position."
    )
    level: float = Field(
        0.5,
        gt=0,
        lt=1,
        description="The side images are where the fitted peak falls to this fraction of its maximum.",
    )
    widths: str = Field(
        "core_2sigma",
        description=(
            "Prefix of the width scalars to plot: '<prefix>_x', '_y', '_x45' "
            "and '_y45' (core_2sigma, or full_2sigma for the halo-inclusive widths)."
        ),
    )
    width_unit: str = Field("µm", description="Unit of the widths, for the axis label.")


Summary = Annotated[
    Union[
        ImageGridSummary,
        WaterfallSummary,
        AverageSummary,
        BandSummary,
        ScalarFitSummary,
        FrogCompressorSummary,
        FocalScanSummary,
    ],
    Field(discriminator="kind"),
]

#: kind → option model, the frozen set of summary kinds.
SUMMARY_KINDS: Dict[str, type[_SummaryBase]] = {
    "image_grid": ImageGridSummary,
    "waterfall": WaterfallSummary,
    "average": AverageSummary,
    "band": BandSummary,
    "scalar_fit": ScalarFitSummary,
    "frog_compressor": FrogCompressorSummary,
    "focal_scan": FocalScanSummary,
}


# ------------------------------------------------------------------ runtime


class RecipeRuntime(SchemaModel):
    """How the recipe runs over a scan."""

    priority: int = Field(
        default=100,
        ge=0,
        description="Run order within a group: lower runs first. 100 is the background default.",
    )
    average_frames_first: bool = Field(
        default=False,
        description=(
            "Average each bin's frames before processing and measure once per "
            "bin, for metrics that are not linear in the image; default "
            "measures every frame."
        ),
    )
    save: bool = Field(
        default=True,
        description=(
            "Write the averages, the bins' data and figures, the summary "
            "figures, and a measure's per-shot images and shot store into the "
            "analysis tree. The s-file's scalar columns and a measure's "
            "per-shot tables are written regardless."
        ),
    )
    workers: int = Field(
        default=1,
        ge=1,
        description=(
            "Worker processes a scan run may use to read and measure frames "
            "in parallel; 1 (the default) runs in the calling process. The "
            "host caps it at its own limit and runs small scans serially; "
            "the outputs are identical either way."
        ),
    )


# ----------------------------------------------------------------- document


def sfile_scalar_column(output_name: str, key: str, suffix: str = "") -> str:
    """The s-file column a recipe writes one bare scalar to.

    ``<output_name>_<key><suffix>``; with an empty output name, the key and
    suffix alone. The one naming rule: ScanAnalysis writes by it and the
    Data Portal names a recipe's columns by it.
    """
    prefix = f"{output_name}_" if output_name else ""
    return f"{prefix}{key}{suffix}"


class AnalysisRecipe(VersionedSchemaModel):
    """One device's analysis: input, ordered steps, a measure, the draw, the summaries.

    The file's stem is the recipe ID that groups reference.  ``device`` is
    the device whose folder holds the input files and whose name stems the
    product files; ``output_name`` (defaulting to ``device``) labels
    everything written — s-file columns, the output folder.
    """

    tier: ClassVar[Tier] = "operator"

    schema_version: int = Field(
        CURRENT_RECIPE_VERSION,
        description=(
            "Format version of this recipe. Leave at 3 — tools update this "
            "automatically when the file format changes."
        ),
    )
    device: str = Field(
        ...,
        min_length=1,
        description="The device whose data folder under scans/ScanNNN/ is analyzed.",
    )
    output_name: Optional[str] = Field(
        None,
        description=(
            "Label for everything this recipe writes (s-file column prefix, "
            "output folder). Defaults to device; set it to run two recipes "
            "over one device with distinct outputs."
        ),
    )
    scalar_suffix: Optional[str] = Field(
        None,
        description="Suffix appended to every s-file column name; scalars only, never files or folders.",
    )
    description: Optional[str] = Field(
        None, description="Free-text note about this recipe."
    )
    # Documentary free-form fields (location, calibration notes): nothing
    # reads them, so they stay an open mapping rather than a model.
    metadata: Optional[Dict[str, Any]] = Field(
        None, description="Free-form documentary fields; nothing reads them."
    )
    input: RecipeInput = Field(
        ..., description="Where the frames come from and how one is read."
    )
    inputs: Dict[str, FrameInput] = Field(
        default_factory=dict,
        description=(
            "Inputs loaded before the run and bound by name: frames for steps "
            "that take one (a background image) or a measure that compares "
            "against one (the haso reference), and tables for a measure that "
            "reads one (the magspec calibration surveys)."
        ),
    )
    steps: List[StepRef] = Field(
        default_factory=list,
        description="Processing steps in order; any order, repeats allowed.",
    )
    measure: MeasureRef = Field(
        default_factory=MeasureRef,
        description="What is measured on each processed frame.",
    )
    scan: RecipeRuntime = Field(
        default_factory=RecipeRuntime, description="How the recipe runs over a scan."
    )
    figure: FigureStyle = Field(
        default_factory=FigureStyle,
        description="The per-frame draw, reused by every summary kind.",
    )
    summaries: List[Summary] = Field(
        default_factory=list,
        description=(
            "Scan-level figures, each a frozen kind with its own options; an "
            "empty list draws no summary."
        ),
    )
    _source_id: Optional[str] = PrivateAttr(default=None)

    @property
    def source_id(self) -> Optional[str]:
        """Filename-derived recipe ID when loaded from disk, if known."""
        return self._source_id

    @property
    def effective_output_name(self) -> str:
        """``output_name`` if set, else ``device`` — the one output label."""
        return self.output_name if self.output_name is not None else self.device

    def scalar_column(self, key: str) -> str:
        """The s-file column this recipe writes the bare scalar *key* to."""
        return sfile_scalar_column(
            self.effective_output_name, key, self.scalar_suffix or ""
        )

    @property
    def input_kind(self) -> str:
        """``"camera"`` or ``"line"`` — the same name on both document formats."""
        return self.input.kind

    @property
    def data_folder(self) -> str:
        """Where the files are: ``input.folder`` or the device (a subfolder of scans/ScanNNN/, or an ``analysis:`` output)."""
        return self.input.folder or self.device

    @property
    def reads_analysis_output(self) -> bool:
        """Whether the input is an earlier analysis's per-shot outputs (``analysis:<folder>``)."""
        return is_analysis_output(self.input.folder)

    @property
    def destructive(self) -> bool:
        """A recipe only adds files — never destructive (the ``.himg`` job's flag)."""
        return False

    @property
    def line_loading(self) -> Optional[Data1DLoading]:
        """How one trace file is read, for a line recipe; ``None`` for a camera."""
        return self.input.loading if isinstance(self.input, LineInput) else None

    @model_validator(mode="before")
    @classmethod
    def _refuse_other_versions(cls, data: object) -> object:
        """Refuse a document of another format; nothing is lifted here.

        The retired v2 diagnostic (``analyzer:`` + ``image:``) is refused
        with a message that names it.
        """
        if not isinstance(data, dict):
            return data
        version = declared_schema_version(data)
        if version is not None and version != CURRENT_RECIPE_VERSION:
            raise ValueError(
                f"schema_version {version} is not an analysis recipe (format "
                f"{CURRENT_RECIPE_VERSION}); the v2 diagnostic format is retired — "
                "rewrite it as a v3 recipe"
            )
        if version is None and ("analyzer" in data or "image" in data):
            raise ValueError(
                "this is a v2 analysis diagnostic (analyzer: + image:), not an "
                "analysis recipe; the v2 format is retired — rewrite it as a v3 recipe"
            )
        return data

    @property
    def sibling_folders(self) -> Tuple[str, ...]:
        """Folders whose same-shot traces are stitched to the input's; empty for most."""
        if isinstance(self.input, LineInput) and self.input.siblings:
            return tuple(self.input.siblings)
        return ()

    @property
    def stitch_cuts(self) -> Tuple[float, ...]:
        """The stitched segments' cuts in x (``input.stitch_at``); empty without them."""
        if isinstance(self.input, LineInput) and self.input.stitch_at:
            return tuple(self.input.stitch_at)
        return ()

    @model_validator(mode="after")
    def _siblings_are_other_folders(self) -> "AnalysisRecipe":
        """Each sibling is a distinct single folder, never the input's own.

        The input and its siblings are all ``analysis:`` outputs or all device
        folders; an output's name is checked by ``_analysis_output_input``.
        """
        folders = self.sibling_folders
        if is_analysis_output(self.device):
            return self  # refused by _analysis_output_input, which says the way out
        if any(is_analysis_output(f) != self.reads_analysis_output for f in folders):
            raise ValueError(
                "input.folder and input.siblings are all analysis: names or none "
                "of them is: device folders and analysis outputs do not stitch"
            )
        if len({_series_named(f) for f in folders}) != len(folders):
            raise ValueError("input.siblings repeats a folder")
        for folder in folders:
            if not self.reads_analysis_output and not _one_part(folder):
                raise ValueError(f"input.siblings entry {folder!r} is not one folder")
            if _series_named(folder) == _series_named(self.data_folder):
                raise ValueError(
                    f"input.siblings names the input's own folder {folder!r}"
                )
        return self

    def _check_output_name(self, field: str, folder: str) -> None:
        """Refuse a name that is not one output (and series), or is this recipe's own."""
        output, _, series = folder[len(ANALYSIS_OUTPUT_PREFIX) :].partition("/")
        if not _one_part(output) or (series and not _one_part(series)):
            raise ValueError(
                f"{field} {folder!r} is not analysis:<folder> or "
                "analysis:<folder>/<series>"
            )
        if output == self.effective_output_name:
            raise ValueError(
                f"{field} reads analysis output {output!r}, the folder this "
                "recipe writes to; give it another output_name"
            )

    @model_validator(mode="after")
    def _analysis_output_input(self) -> "AnalysisRecipe":
        """An ``analysis:`` input names one output folder (and series), read as it was written.

        ``device`` names what the run writes (its s-file columns and output
        folder), so it is never an ``analysis:`` name, and the output folder
        is never one the input or a sibling reads. The output's own files
        decide how they are read: no format, no file tail, and no
        ``from_scan`` background (it is a device's raw frames).
        """
        if is_analysis_output(self.device):
            raise ValueError(
                f"device {self.device!r} names an analysis output; put it in "
                "input.folder and give the device a plain name (it names the "
                "s-file columns and the output folder)"
            )
        if not self.reads_analysis_output:
            return self
        self._check_output_name("input.folder", str(self.input.folder))
        for sibling in self.sibling_folders:
            self._check_output_name("input.siblings entry", sibling)
        if self.input.format == "device_hdf5":
            raise ValueError(
                "an analysis output's own files decide how it is read: "
                "format device_hdf5 does not apply"
            )
        if self.input.file_tail is not None:
            raise ValueError(
                "an analysis output's series picks its files: leave file_tail unset "
                "(name the series, analysis:<folder>/<series>)"
            )
        scanned = sorted(k for k, v in self.inputs.items() if v.from_scan is not None)
        if scanned:
            raise ValueError(
                f"inputs {', '.join(scanned)}: a from_scan background is taken from a "
                "device's raw frames, which an analysis output input has none of"
            )
        return self

    @model_validator(mode="after")
    def _summaries_fit_the_input(self) -> "AnalysisRecipe":
        """Every summary kind must accept the input's dimensionality."""
        ndim = type(self.input).ndim
        for summary in self.summaries:
            if ndim not in summary.frame_ndim:
                raise ValueError(
                    f"summary kind {summary.kind!r} does not draw "
                    f"{self.input.kind} frames ({ndim}D)"
                )
        return self

    @model_validator(mode="after")
    def _summary_kinds_are_distinct(self) -> "AnalysisRecipe":
        """Each summary kind appears at most once: its products share one name."""
        seen: set = set()
        for summary in self.summaries:
            if summary.kind in seen:
                hint = (
                    "; one scalar_fit entry fits several scalars (list them all "
                    "under its scalars:)"
                    if summary.kind == "scalar_fit"
                    else ""
                )
                raise ValueError(
                    f"summaries lists kind {summary.kind!r} twice; each kind "
                    f"writes one file per device, so a second entry would "
                    f"overwrite the first{hint}"
                )
            seen.add(summary.kind)
        return self


__all__ = [
    "ANALYSIS_OUTPUT_PREFIX",
    "CURRENT_RECIPE_VERSION",
    "SUMMARY_KINDS",
    "AnalysisRecipe",
    "AverageSummary",
    "FocalScanSummary",
    "CameraInput",
    "FigureStyle",
    "FrameInput",
    "ScanStatistic",
    "ImageGridSummary",
    "LineInput",
    "MeasureRef",
    "RecipeInput",
    "RecipeRuntime",
    "ScalarFitSummary",
    "StepRef",
    "Summary",
    "WaterfallSummary",
    "declared_schema_version",
    "is_analysis_output",
]
