"""Builtin declarations without importing any numerical execution dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Callable,
    ClassVar,
    Literal,
    Mapping,
    Optional,
    TypeVar,
)

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from matplotlib.figure import Figure
    from geecs_analysis.measurement import Measurement


class SpecModel(BaseModel):
    """Immutable parameters; typos and nonfinite values are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class StepSpec(SpecModel):
    """Base of processing declarations."""


@dataclass(frozen=True)
class Curve:
    """One of a measure's extras as a live host serves it: its size, its unit and its axes, known before any frame.

    ``shape`` is the extra's (a trace: rows, columns) and the most it may
    hold; ``axes`` are ``(label, unit)``, one per dimension, the frame's own.
    """

    shape: tuple[int, ...]
    unit: str
    axes: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        """An axis per dimension, and something to hold."""
        if len(self.axes) != len(self.shape) or not self.shape or min(self.shape) < 1:
            raise ValueError(
                "a curve has one axis per dimension, each of one point or more"
            )


class MeasureSpec(SpecModel):
    """Base of measurement declarations with numpy-free scalar discovery."""

    #: What each scalar the measure can emit means, keyed by its bare name:
    #: one plain sentence with its units. The recipe reference and the config
    #: editor show these (via ``recipe_schema``'s ``x-scalars``); a test pins
    #: that every key ``emitted_scalars`` can return has an entry.
    scalar_docs: ClassVar[Mapping[str, str]] = {}

    def emitted_scalars(self) -> frozenset[str]:
        """Return every key this measure can emit for the configured options."""
        raise NotImplementedError

    def emitted_curves(self) -> Mapping[str, Curve]:
        """The extras a live host serves beside the scalars, by name, in order; none unless the measure says so."""
        return {}


SpecT = TypeVar("SpecT", bound=StepSpec)


@dataclass(frozen=True)
class StepDefinition:
    """A spec paired with its numerical function and supported dimensions."""

    spec: type[StepSpec]
    # Ordinary steps take (frame, spec); input-bound steps additionally take
    # one already-loaded Frame. The declaration below selects that signature.
    function: Callable[..., Frame]
    ndim: frozenset[int]
    input_field: str | None = None


_STEPS: dict[type[StepSpec], StepDefinition] = {}


def step(
    spec: type[SpecT], *, ndim: set[int], input_field: str | None = None
) -> Callable[[Callable[..., Frame]], Callable[..., Frame]]:
    """Register a builtin spec/function pair before the schema union is built."""
    if not ndim or not ndim <= {1, 2}:
        raise ValueError("Step dimensions must be a nonempty subset of {1, 2}")
    if input_field is not None and (
        input_field not in spec.model_fields
        or spec.model_fields[input_field].annotation is not str
    ):
        raise ValueError("An input field must name a string field on the step spec")

    def register(function: Callable[..., Frame]):
        if spec in _STEPS:
            raise ValueError(f"Step spec already registered: {spec.__name__}")
        _STEPS[spec] = StepDefinition(spec, function, frozenset(ndim), input_field)
        return function

    return register


def definitions() -> tuple[StepDefinition, ...]:
    """Return a stable snapshot of registered builtins in declaration order."""
    return tuple(_STEPS.values())


def definition(spec: StepSpec) -> StepDefinition:
    """Look up the function for a validated spec without string dispatch."""
    return _STEPS[type(spec)]


@dataclass(frozen=True)
class SiblingOutput:
    """One per-shot file a scan host writes into a folder beside the device's raw folder.

    The folder is ``<output name><suffix>`` in the scan folder and the file
    is named by the shot's raw file stem — the legacy spectrometer's
    ``-interp`` / ``-interpSpec`` products, which a stitcher reads as its
    input. ``source`` is ``"frame"`` (the measured frame) or the key of a
    1D extra. ``png16``: the 2D data times ``scale``, clipped to 0..65535
    and truncated to a 16-bit greyscale PNG. ``tsv``: the trace's axis and
    samples as two tab-separated columns headed ``<label> [<unit>]``.
    """

    suffix: str
    source: str
    format: Literal["png16", "tsv"]
    scale: float = 1.0

    def __post_init__(self) -> None:
        """Refuse a suffix that is not part of one folder name, or an unknown format."""
        if (
            not self.suffix
            or self.suffix in {".", ".."}
            or "/" in self.suffix
            or "\\" in self.suffix
        ):
            raise ValueError("A sibling output's suffix is part of one folder name")
        if not self.source:
            raise ValueError("A sibling output's source is 'frame' or an extra's key")
        if self.format not in ("png16", "tsv"):
            raise ValueError(f"Unknown sibling output format: {self.format!r}")


@dataclass(frozen=True)
class AnalysisImage:
    """One per-shot image a scan host writes under the scan's analysis folder.

    The folder is ``analysis/ScanNNN/<output name><suffix>/``. The format
    follows the raw data's: a device saved one file per shot gets one 16-bit
    PNG per shot, ``Scan{NNN}_<folder>_<shot>.png`` (the analysis-output
    naming every per-shot product there uses); a device saved as a capture
    stack gets one stack, ``<folder>/<folder>.h5``, in the same layout with
    the source frames' stamps. ``source`` is ``"frame"`` or a 2D extra's
    key; the data is clipped to 0..65535 and truncated to 16 bits in both.
    """

    suffix: str
    source: str = "frame"

    def __post_init__(self) -> None:
        """Refuse a suffix that is not part of one folder name."""
        if (
            not self.suffix
            or self.suffix in {".", ".."}
            or "/" in self.suffix
            or "\\" in self.suffix
        ):
            raise ValueError("An analysis image's suffix is part of one folder name")
        if not self.source:
            raise ValueError("An analysis image's source is 'frame' or an extra's key")


@dataclass(frozen=True)
class AnalysisTable:
    """One per-shot table a scan host writes under the scan's analysis folder.

    ``analysis/ScanNNN/<output name><suffix>/Scan{NNN}_<folder>_<shot>.txt``:
    a header line, then tab-separated columns — the shared axis of the
    ``columns`` extras, then each of them — the analysis-output tables the
    Data Portal draws as a trace row and a line recipe reads through an
    ``analysis:<folder>`` input. ``columns`` are 1D extras on one axis.
    ``undefined_below`` holds ``(column, reference, fraction)`` triples: the
    column is written NaN where the ``reference`` extra is below ``fraction``
    of its peak (a phase where there is no light); the extras stay whole.
    An ``optional`` table is written only for a measurement that carries
    its columns (``frog_ptycho``'s corrected pulse, present only when the
    recipe corrects); a measurement with none of them skips it, one with
    some is an error like any other.
    """

    suffix: str
    columns: tuple[str, ...]
    undefined_below: tuple[tuple[str, str, float], ...] = ()
    optional: bool = False

    def absent_from(self, extras: object) -> bool:
        """Whether an optional table has none of its columns in ``extras`` (skip it)."""
        return self.optional and not any(key in extras for key in self.columns)

    def __post_init__(self) -> None:
        """Refuse a suffix that is not part of one folder name, and an empty column list."""
        if (
            not self.suffix
            or self.suffix in {".", ".."}
            or "/" in self.suffix
            or "\\" in self.suffix
        ):
            raise ValueError("An analysis table's suffix is part of one folder name")
        if (
            not self.columns
            or not all(self.columns)
            or len(set(self.columns)) != len(self.columns)
        ):
            raise ValueError("An analysis table's columns are distinct extras' keys")
        for rule in self.undefined_below:
            if (
                len(rule) != 3
                or rule[0] not in self.columns
                or not rule[1]
                or not 0 < rule[2] < 1
            ):
                raise ValueError(
                    "An analysis table's undefined_below rule is (one of its columns, "
                    "an extra's key, a fraction between 0 and 1)"
                )


@dataclass(frozen=True)
class MeasureDefinition:
    """A measurement spec, function and supported dimensions.

    ``service`` names a host-supplied collaborator the measure calls (the
    FROG retrieval and the HASO WaveKit engine, external programs the core
    may not start); the host binds it in ``inputs`` under that key and the
    function then takes ``(frame, spec, service)``. ``sidecar`` names the
    per-shot table a scan host writes beside each shot from the
    measurement's 1D ``extras`` (``None``: none). ``shot_store`` names the
    per-scan store a scan host writes under the analysis tree from every
    single-shot measurement's frame and extras (``None``: none) — the
    ``haso`` measure's wavefront products, one HDF5 per scan.

    ``input_field`` names an optional string field of the spec holding a
    frame-binding key: a comparison frame of the measured kind (the
    ``haso`` measure's reference). The recipe declares it in ``inputs``
    like a step's background; the evaluator processes it through the same
    steps as the measured frame and hands it to the function as the last
    argument — ``None`` when the field is unset.

    ``channels`` names the line input's auxiliary channels the measure
    reads beside the trace (``frog_spectral_phase``'s ``weights``): columns
    the input's loading declares by name (``auxiliary_columns``), loaded
    with the trace, cut by the same sample selection, and handed to the
    function as a ``{name: Frame}`` mapping after every other argument —
    holding only the channels the input supplies.

    ``tables`` names the optional string fields of the spec that hold
    table-binding keys (the ``magspec`` measure's calibration surveys): the
    recipe declares each key under ``inputs`` as a ``table`` the scan host
    reads into a ``geecs_data_utils.tables.Table``, and the function
    receives them as keyword arguments named by the field, ``None`` for a
    field the spec leaves unset.

    ``shot_scalars`` names the optional string fields of the spec that hold
    a column name of the scan's recorded scalars (a teslameter's field read
    per shot): the host binds that column's value for each shot on its
    ``ShotMeta.scalars``, and the function reads it from the frame's shot —
    nothing is passed, so a shot that lacks the column is the measure's own
    fallback case.

    ``sibling_outputs`` are the per-shot files a scan host writes beside the
    device's raw folder from each single-shot measurement
    (:class:`SiblingOutput`; the ``magspec`` measure's ``-interp`` image and
    ``-interpSpec`` spectrum).

    ``analysis_images`` are the per-shot images a scan host writes under
    the scan's analysis folder, in the raw data's format
    (:class:`AnalysisImage`; the ``aperture_beam`` reconstruction).

    ``analysis_tables`` are the per-shot tables a scan host writes under the
    scan's analysis folder (:class:`AnalysisTable`; the ``frog_ptycho``
    spectrum and pulse).

    ``per_shot_axes`` says the measured frame's coordinates may differ from
    shot to shot (the ``magspec`` energy grid, which a per-shot field
    moves): a summary average folds them index-wise instead of refusing
    them, as the legacy average did.

    ``default`` marks the measure a new recipe of its frames starts with
    (:func:`default_measure`, the blank recipe an editor creates): at most
    one per frame dimensionality, a plain measure that needs no service,
    table, channel or bound frame.
    """

    spec: type[MeasureSpec]
    function: Callable[..., Measurement]
    ndim: frozenset[int]
    service: str | None = None
    sidecar: str | None = None
    shot_store: str | None = None
    input_field: str | None = None
    channels: tuple[str, ...] = ()
    tables: tuple[str, ...] = ()
    shot_scalars: tuple[str, ...] = ()
    sibling_outputs: tuple[SiblingOutput, ...] = ()
    per_shot_axes: bool = False
    default: bool = False
    analysis_images: tuple[AnalysisImage, ...] = ()
    analysis_tables: tuple[AnalysisTable, ...] = ()


_MEASURES: dict[type[MeasureSpec], MeasureDefinition] = {}
MeasureT = TypeVar("MeasureT", bound=MeasureSpec)


def _optional_string_field(spec: type[MeasureSpec], name: str) -> bool:
    """Whether ``name`` is an ``Optional[str]`` field of the spec (a binding slot)."""
    return name in spec.model_fields and spec.model_fields[name].annotation in (
        Optional[str],
        str | None,
    )


def _check_measure_fields(
    spec: type[MeasureSpec],
    input_field: str | None,
    tables: tuple[str, ...],
    shot_scalars: tuple[str, ...],
) -> None:
    """The binding slots a measure declares are distinct optional string fields."""
    if input_field is not None and not _optional_string_field(spec, input_field):
        raise ValueError(
            "A measure's input field must name an optional string field on its spec"
        )
    for label, names in (("tables", tables), ("shot_scalars", shot_scalars)):
        if len(set(names)) != len(names) or not all(
            _optional_string_field(spec, name) for name in names
        ):
            raise ValueError(
                f"A measure's {label} must name distinct optional string fields "
                "on its spec"
            )
    if input_field is not None and input_field in tables:
        raise ValueError("A measure's input field cannot also be a table field")


def _distinct_outputs(outputs, kind: type, label: str) -> tuple:
    """The declared per-shot outputs as a tuple: all of ``kind``, with distinct suffixes."""
    outputs = tuple(outputs)
    if not all(isinstance(output, kind) for output in outputs) or len(
        {output.suffix for output in outputs}
    ) != len(outputs):
        raise ValueError(f"A measure's {label} have distinct suffixes")
    return outputs


def measure(
    spec: type[MeasureT],
    *,
    ndim: set[int],
    service: str | None = None,
    sidecar: str | None = None,
    shot_store: str | None = None,
    input_field: str | None = None,
    channels: tuple[str, ...] = (),
    tables: tuple[str, ...] = (),
    shot_scalars: tuple[str, ...] = (),
    sibling_outputs: tuple[SiblingOutput, ...] = (),
    per_shot_axes: bool = False,
    default: bool = False,
    analysis_images: tuple[AnalysisImage, ...] = (),
    analysis_tables: tuple[AnalysisTable, ...] = (),
) -> Callable[[Callable[..., Measurement]], Callable[..., Measurement]]:
    """Register a builtin measure before constructing the spec union.

    A measure with a ``service`` receives the host's bound collaborator as a
    third argument; ``sidecar`` and ``shot_store`` name what a scan host
    persists per shot; ``input_field`` names the spec field that binds an
    optional comparison frame; ``channels`` the trace's auxiliary channels
    it reads; ``tables`` the spec fields that bind tables; ``shot_scalars``
    the spec fields naming recorded columns read per shot;
    ``sibling_outputs`` the per-shot files written beside the raw folder;
    ``analysis_images`` the per-shot images written under the analysis folder;
    ``analysis_tables`` the per-shot tables written there;
    ``per_shot_axes`` that the frame's coordinates may move shot to shot;
    ``default`` that a new recipe of these frames starts with it (one per
    frame dimensionality, :func:`default_measure`); see
    :class:`MeasureDefinition`.
    """
    if not ndim or not ndim <= {1, 2}:
        raise ValueError("Measure dimensions must be a nonempty subset of {1, 2}")
    for label, value in (
        ("service", service),
        ("sidecar", sidecar),
        ("shot_store", shot_store),
    ):
        if value is not None and not value:
            raise ValueError(f"A measure's {label} must be a nonempty name")
    tables = tuple(tables)
    shot_scalars = tuple(shot_scalars)
    _check_measure_fields(spec, input_field, tables, shot_scalars)
    channels = tuple(channels)
    if default and (service or input_field or channels or tables or shot_scalars):
        raise ValueError("A default measure is a plain one: a new recipe binds nothing for it (no service, frame input, channel, table or shot scalar)")  # fmt: skip
    if channels and (
        ndim != {1} or not all(channels) or len(set(channels)) != len(channels)
    ):
        raise ValueError("A measure's channels are distinct names on a trace measure")
    sibling_outputs = _distinct_outputs(
        sibling_outputs, SiblingOutput, "sibling outputs"
    )
    analysis_images = _distinct_outputs(
        analysis_images, AnalysisImage, "analysis images"
    )
    analysis_tables = _distinct_outputs(
        analysis_tables, AnalysisTable, "analysis tables"
    )
    if {t.suffix for t in analysis_tables} & {i.suffix for i in analysis_images}:
        raise ValueError("A measure's analysis images and tables have distinct folders")

    def register(function: Callable[..., Measurement]):
        if spec in _MEASURES:
            raise ValueError(f"Measure spec already registered: {spec.__name__}")
        if default and any(d.default and d.ndim & frozenset(ndim) for d in _MEASURES.values()):  # fmt: skip
            raise ValueError(f"A second default measure for {sorted(ndim)}D frames: {spec.__name__}")  # fmt: skip
        _MEASURES[spec] = MeasureDefinition(
            spec,
            function,
            frozenset(ndim),
            service,
            sidecar,
            shot_store,
            input_field,
            channels,
            tables,
            shot_scalars,
            sibling_outputs,
            per_shot_axes,
            default,
            analysis_images,
            analysis_tables,
        )
        return function

    return register


def measure_definitions() -> tuple[MeasureDefinition, ...]:
    """Return the builtin measurement declarations in registration order."""
    return tuple(_MEASURES.values())


def default_measure(ndim: int) -> MeasureDefinition:
    """The measure a new recipe of ``ndim``-D frames starts with: the one registered ``default=True`` for it."""
    hit = [d for d in _MEASURES.values() if d.default and ndim in d.ndim]
    if len(hit) != 1:
        raise LookupError(f"no default measure registered for {ndim}D frames")
    return hit[0]


def measure_definition(spec: MeasureSpec) -> MeasureDefinition:
    """Look up numerical execution for a validated measurement spec."""
    return _MEASURES[type(spec)]


@dataclass(frozen=True)
class SummaryOutput:
    """What a summary layout produced: its figure plus scan-level numbers.

    ``scalars`` are numbers computed across the whole scan (a fit's zero
    crossing), keyed by name; nonfinite values stay as they are, explained
    by ``notes``. A layout with no numbers returns a bare ``Figure``;
    :func:`summary_output` turns either shape into this one.
    """

    figure: Figure
    scalars: Mapping[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Own the numbers: a read-only copy of floats, notes as a tuple."""
        scalars = {str(k): float(v) for k, v in self.scalars.items()}
        object.__setattr__(self, "scalars", MappingProxyType(scalars))
        object.__setattr__(self, "notes", tuple(self.notes))


def summary_output(value: object) -> SummaryOutput:
    """Normalise a summary layout's return value to a :class:`SummaryOutput`.

    A layout returns either a matplotlib ``Figure`` (every picture-only
    kind) or a ``SummaryOutput``; consumers call this once instead of
    asking which.
    """
    if isinstance(value, SummaryOutput):
        return value
    return SummaryOutput(figure=value)


@dataclass(frozen=True)
class SummaryDefinition:
    """A summary kind: its option model, layout function, inputs and file marker.

    The layout returns a ``Figure`` or a :class:`SummaryOutput` (a figure
    plus scan-level scalars the sink writes as a JSON sidecar); consumers
    normalise through :func:`summary_output`. ``consumes`` names the scan product the layout draws: ``"panels"`` (one
    measurement per bin, or per shot on a noscan waterfall),
    ``"average"`` (the scan's one averaged measurement) or ``"shots"``
    (every shot's measurement, each at its bin's position; ``None`` for
    every shot of an unbinned run, which is one group). ``filename`` is the
    marker the sink appends to the device name; the portal's filename
    parser and MCP's display-file contract read these markers.

    ``tables`` names the string fields of the option model that hold
    table-binding keys (the ``frog_compressor`` kind's measured spectrum):
    the recipe declares each under ``inputs`` as a ``table``, the scan host
    reads it as it reads a measure's, and the layout receives the tables as
    keyword arguments named by the field (``None`` for a field left unset).
    """

    spec: type
    function: Callable[..., object]
    ndim: frozenset[int]
    consumes: str
    filename: str
    tables: tuple[str, ...] = ()


_SUMMARIES: dict[type, SummaryDefinition] = {}

#: The scan products a summary kind can draw (:class:`SummaryDefinition`).
CONSUMES = frozenset({"panels", "average", "shots"})


def summary(
    spec: type, *, consumes: str, filename: str, tables: tuple[str, ...] = ()
) -> Callable[[Callable[..., object]], Callable[..., object]]:
    """Register a summary kind's layout function for its schema option model.

    ``spec`` is one of the frozen kinds in ``geecs_schemas.analysis.recipe``
    (its ``frame_ndim`` says which frames it draws); the registry is what
    the sink and the editor enumerate, so adding a kind is one file here
    plus its option model there.
    """
    ndim = getattr(spec, "frame_ndim", None)
    if not ndim or not frozenset(ndim) <= {1, 2}:
        raise ValueError("A summary spec must declare frame_ndim within {1, 2}")
    if consumes not in CONSUMES:
        raise ValueError(f"A summary consumes one of {sorted(CONSUMES)}")
    if not filename or "/" in filename or "\\" in filename:
        raise ValueError("A summary needs a single-component filename marker")
    tables = tuple(tables)
    if len(set(tables)) != len(tables) or not all(
        name in spec.model_fields
        and spec.model_fields[name].annotation in (str, Optional[str], str | None)
        for name in tables
    ):
        raise ValueError(
            "A summary's tables must name distinct string fields on its spec"
        )

    def register(function: Callable[..., object]):
        if spec in _SUMMARIES:
            raise ValueError(f"Summary spec already registered: {spec.__name__}")
        _SUMMARIES[spec] = SummaryDefinition(
            spec, function, frozenset(ndim), consumes, filename, tables
        )
        return function

    return register


def summary_definitions() -> tuple[SummaryDefinition, ...]:
    """Return the registered summary kinds in registration order."""
    return tuple(_SUMMARIES.values())


def summary_definition(spec: object) -> SummaryDefinition:
    """Look up the layout for a validated summary option model."""
    return _SUMMARIES[type(spec)]
