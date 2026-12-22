"""Bind an analysis recipe (format v3) to the registry and compile it to run.

The schema types the recipe's frame; this module binds its ``steps`` and
``measure`` to the builtin registry, checks that each can process the
input's frames, and produces the in-memory compiled recipe the evaluator
(``engine.compiled.analyze_compiled``) runs. Consumers call :func:`compile_document`,
:func:`figure_of` and :func:`summaries_of`. No file access and no numerical
imports happen here.
"""

from __future__ import annotations

from typing import Union, get_args, get_origin

from geecs_schemas.analysis import AnalysisDocument, AnalysisRecipe, is_analysis_output
from geecs_schemas.analysis.recipe import LineInput
from pydantic import ValidationError

from geecs_analysis import summaries as _summaries  # noqa: F401 -- registers the summary kinds
from geecs_analysis.engine.compiled import (
    FileBackground,
    ScanBackground,
    TableInput,
    UnsupportedRecipe,
    CompiledRecipe,
    trace_channels,
)
from geecs_analysis.pipeline import (
    measure_input,
    measure_tables,
    shot_scalar_columns,
    summary_tables,
)
from geecs_analysis.registry import (
    definition,
    default_measure,
    definitions,
    measure_definition,
    measure_definitions,
    summary_definitions,
)
from geecs_analysis.render.specs import FigureSpec
from geecs_analysis.specs import Analysis
from geecs_analysis.steps.roi import RoiSpec

#: The published recipe reference: one card per step, measure and summary,
#: addressed as ``#step-<name>``, ``#measure-<kind>`` and ``#summary-<kind>``.
#: The project's public docs, not a facility value.
RECIPE_REFERENCE_URL = (
    "https://geecs-plugins.readthedocs.io/en/latest/sites/analysis_recipes/index.html"
)

# ``AnalysisDocument`` is the schemas' one alias, re-exported: a recipe or
# a .himg job (``compile_document`` refuses the job).


class RecipeError(ValueError):
    """A recipe names a step, measure, parameter or binding the core cannot run."""


def compile_recipe(
    recipe: AnalysisRecipe, *, allow_file_backgrounds: bool = False
) -> CompiledRecipe:
    """Bind the recipe's vocabulary to the registry and compile it, without I/O.

    Unknown step or measure names, unknown parameters, steps or a measure
    that do not process the input's frames, and bindings the steps and the
    measure do not use (or use without declaring) are refused with
    :class:`RecipeError` — so is an input declared as a table but bound as
    a frame, or the reverse.
    Frame and table inputs require a source host that loads them
    (``allow_file_backgrounds=True``); the live optimizer has none.
    """
    try:
        analysis = Analysis.model_validate(
            {
                "steps": [step.model_dump() for step in recipe.steps],
                "measure": recipe.measure.model_dump(),
            }
        )
    except ValidationError as exc:
        raise RecipeError(f"recipe does not bind to the registry: {exc}") from exc
    ndim = type(recipe.input).ndim
    for spec in analysis.steps:
        if ndim not in definition(spec).ndim:
            raise RecipeError(
                f"step {spec.step!r} does not process {recipe.input.kind} frames"
            )
    if ndim not in measure_definition(analysis.measure).ndim:
        raise RecipeError(
            f"measure {analysis.measure.kind!r} does not measure "
            f"{recipe.input.kind} frames"
        )
    required = _step_inputs(analysis)
    required |= _reference_input(recipe, analysis, required)
    tables = _table_inputs(recipe, analysis, required)
    required |= tables
    _check_declarations(recipe, required, tables)
    if required and not allow_file_backgrounds:
        raise RecipeError("frame and table inputs need a source host that loads them")
    if (required - tables) and isinstance(recipe.input, LineInput):
        raise RecipeError("frame inputs are loaded for camera recipes only")
    if shot_scalar_columns(analysis.measure) and recipe.scan.average_frames_first:
        # "measure …": the editor places the error on the measure section.
        raise RecipeError(
            "measure reads the scan's recorded scalars per shot; "
            "scan.average_frames_first averages the frames before it sees a shot"
        )
    common = dict(
        analysis=analysis,
        input_kind=recipe.input.kind,
        device=recipe.device,
        output_name=recipe.effective_output_name,
        metric_suffix=recipe.scalar_suffix,
    )
    if isinstance(recipe.input, LineInput):
        return _line_recipe(recipe.input, analysis, common)
    return _camera_recipe(recipe, analysis, common)


def input_kinds() -> dict[str, int]:
    """The recipe's input kinds and the frame dimensionality each reads (``{"camera": 2, "line": 1}``), from the schema's union."""
    union = get_args(AnalysisRecipe.model_fields["input"].annotation)
    models = get_args(union[0]) if union and get_origin(union[0]) is Union else union
    return {m.model_fields["kind"].default: m.ndim for m in models}


def blank_recipe(input_kind: str, *, name: str, device: str | None = None, input_fields: dict | None = None) -> dict:  # fmt: skip
    """The fewest-part recipe that binds for a new document: its input, no steps, the registry's default measure.

    ``name`` is the recipe's stem and its ``output_name`` (its own columns and
    folders); ``device`` the data folder (the name when not given) — an
    earlier analysis's output (``analysis:<folder>[/<series>]``) is the
    input's ``folder``, the device then the name, since the device names
    what is written;
    ``input_fields`` what the input kind requires beyond its kind (a trace's
    ``loading``). The measure is the one the registry declares the default
    for the input's frames (:func:`geecs_analysis.registry.default_measure`).
    Validated and bound here, so what an editor opens already compiles.
    :class:`RecipeError` names what is missing or unknown.
    """
    kinds = input_kinds()
    if input_kind not in kinds:
        raise RecipeError(f"no input kind {input_kind!r} (one of {', '.join(kinds)})")
    measure = default_measure(kinds[input_kind]).spec.model_fields["kind"].default
    folder = {"folder": device} if is_analysis_output(device) else {}
    document = {
        "schema_version": 3,
        "device": name if folder else (device or name),
        "output_name": name,
        "input": {"kind": input_kind, **folder, **(input_fields or {})},
        "steps": [],
        "measure": {"kind": measure},
    }
    try:
        recipe = AnalysisRecipe.model_validate(document)
    except ValidationError as exc:
        raise RecipeError(f"a {input_kind} input as chosen does not validate: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}") from exc  # fmt: skip
    compile_recipe(recipe, allow_file_backgrounds=True)
    return document


def binding_errors(recipe: AnalysisRecipe) -> list[dict]:
    """Why the recipe does not bind to the registry, each error at its field; ``[]`` when it binds.

    An editor's view of :func:`compile_recipe` (file backgrounds allowed: a
    scan run loads them). Each error is ``{"loc": [part, ...], "msg": str}``
    with ``loc`` the document's field path (``["steps", 1, "sigma"]``):
    pydantic's locations name the union variant (``steps.0.roi.bounds``),
    and the variant is dropped. An error the core raises in words is placed
    on the field its message names: the measure, the stitched input, the
    inputs, or the step by name.
    """
    try:
        compile_recipe(recipe, allow_file_backgrounds=True)
    except RecipeError as exc:
        cause = exc.__cause__
        if isinstance(cause, ValidationError):
            out = []
            for err in cause.errors():
                loc = list(err["loc"])
                if loc[:1] == ["steps"] and len(loc) > 2 and isinstance(loc[2], str):
                    del loc[2]
                elif loc[:1] == ["measure"] and len(loc) > 1:
                    del loc[1]
                out.append({"loc": loc, "msg": err["msg"]})
            return out
        message = str(exc)
        return [{"loc": _binding_location(message, recipe), "msg": message}]
    return []


def _binding_location(message: str, recipe: AnalysisRecipe) -> list:
    """The field a binding error points at, read off the core's own message."""
    if message.startswith("measure "):
        return ["measure"]
    if "stitched line input" in message:
        return ["input"]
    if "input" in message:
        # Frame and table bindings: declared under inputs, used by a step
        # or the measure; every mismatch names an input.
        return ["inputs"]
    if message.startswith("step "):
        name = message.split("'")[1] if "'" in message else ""
        index = next((i for i, s in enumerate(recipe.steps) if s.step == name), None)
        if index is not None:
            return ["steps", index]
    return ["steps"]


def _line_recipe(source: LineInput, analysis: Analysis, common: dict) -> CompiledRecipe:
    """The compiled line recipe: the source's scaling and the measure's channels."""
    try:
        channels = trace_channels(
            analysis.measure, source.loading.auxiliary_columns, analysis.steps
        )
    except UnsupportedRecipe as exc:
        raise RecipeError(str(exc)) from exc
    if channels and source.siblings:
        raise RecipeError("a stitched line input carries no auxiliary channels")
    return CompiledRecipe(
        **common,
        channels=channels,
        storage_dtype=source.storage_dtype,
        x_scale=source.x_scale,
        y_scale=source.y_scale,
        x_unit=source.x_unit,
        y_unit=source.y_unit,
        label=source.label,
    )


#: The measures that read the frame's own coordinates, so keep a placed
#: frame in sensor coordinates: ``magspec_columns`` (each column's energy at
#: its sensor column, ``r_ref`` among the sensor rows) and ``none``. Every
#: other measure is refused under ``input.sensor_offset`` (one that counts
#: pixels from the frame's first, as ``magspec``'s energy axis or the beam
#: measures' reset axes), and so is a new one until it is added here.
_SENSOR_PLACED_MEASURES = frozenset({"magspec_columns", "none"})

#: The image steps that keep a placed frame in sensor coordinates: pointwise
#: (a level, a clip), local filters (near a crop's edge they see the edge, as
#: on any crop: a result within a kernel's reach of the crop's edge, or an
#: object the crop cuts, differs from the full frame's), connected objects,
#: and the two that select in the frame's
#: coordinates, ``roi`` and ``circular_mask``, in ``units: axis`` only. Every
#: other step is refused under ``input.sensor_offset`` (a crosshair mask or a
#: rotation about the array's centre, a vignette at a fixed origin, a bound
#: background frame), and so is a new one until it is added here.
_SENSOR_PLACED_STEPS = frozenset(
    {
        "background_constant",
        "clip_above",
        "clip_below",
        "gaussian",
        "median",
        "zero_below",
        "object_filter",
        "roi",
        "circular_mask",
    }
)
_AXIS_UNIT_STEPS = frozenset({"roi", "circular_mask"})


def _check_sensor_placed(analysis: Analysis) -> None:
    """Refuse what would not stay in sensor coordinates under ``input.sensor_offset``.

    Only :data:`_SENSOR_PLACED_STEPS` compile, ``roi`` and ``circular_mask``
    in ``units: axis`` (an index one keeps other sensor pixels at every
    crop), and only :data:`_SENSOR_PLACED_MEASURES`.
    """
    for spec in analysis.steps:
        if spec.step not in _SENSOR_PLACED_STEPS:
            raise RecipeError(
                f"input.sensor_offset: the {spec.step} step would not keep the frame "
                "in sensor coordinates (it depends on where the frame starts); the "
                f"steps it allows: {', '.join(sorted(_SENSOR_PLACED_STEPS))}"
            )
        if spec.step in _AXIS_UNIT_STEPS and spec.units != "axis":
            raise RecipeError(
                f"input.sensor_offset: write the {spec.step} in units: axis (sensor "
                "pixels); in index units it keeps other sensor pixels at every crop"
            )
    if analysis.measure.kind not in _SENSOR_PLACED_MEASURES:
        raise RecipeError(
            f"input.sensor_offset: the {analysis.measure.kind} measure would not "
            "keep the frame in sensor coordinates; the measures it allows: "
            f"{', '.join(sorted(_SENSOR_PLACED_MEASURES))}"
        )


def _camera_recipe(
    recipe: AnalysisRecipe, analysis: Analysis, common: dict
) -> CompiledRecipe:
    """The compiled camera recipe: the crop origin and the host's input requests."""
    placed = bool(getattr(recipe.input, "sensor_offset", False))
    if placed:
        _check_sensor_placed(analysis)
    origin = (0, 0)
    for spec in analysis.steps:
        # Beam coordinates start where the first crop starts, as the pure
        # Frame API's axes do; no inactive section can shift them.
        if isinstance(spec, RoiSpec) and spec.units == "index":
            origin = tuple(int(lo or 0) for lo, _ in spec.bounds)
            break
    return CompiledRecipe(
        **common,
        camera_origin=origin,
        sensor_offset=placed,
        frame_origin=None if placed else (0, 0),
        file_backgrounds=tuple(
            FileBackground(key, binding.path, binding.fallback_level)
            for key, binding in recipe.inputs.items()
            if binding.path is not None
        ),
        scan_backgrounds=tuple(
            ScanBackground(
                key,
                binding.from_scan.scan,
                binding.from_scan.statistic,
                binding.from_scan.percentile,
                binding.from_scan.scan_type,
                binding.fallback_level,
            )
            for key, binding in recipe.inputs.items()
            if binding.from_scan is not None
        ),
        tables=tuple(
            TableInput(key, binding.table)
            for key, binding in recipe.inputs.items()
            if binding.table is not None
        ),
    )


def _step_inputs(analysis: Analysis) -> set[str]:
    """The frame keys the steps bind."""
    return {
        getattr(spec, definition(spec).input_field)
        for spec in analysis.steps
        if definition(spec).input_field is not None
    }


def _reference_input(
    recipe: AnalysisRecipe, analysis: Analysis, required: set[str]
) -> set[str]:
    """The measure's comparison frame, if any: its own key, never a step's."""
    reference = measure_input(analysis.measure)
    if reference is None:
        return set()
    if reference in required:
        # The reference goes through the steps: a step subtracting the
        # same frame would leave the measure comparing against zeros.
        raise RecipeError(
            f"frame input {reference!r} is bound by a step and by the measure; "
            "declare the measure's comparison frame under its own name"
        )
    binding = recipe.inputs.get(reference)
    if binding is not None and binding.fallback_level is not None:
        raise RecipeError(
            f"frame input {reference!r} is the measure's comparison frame; a "
            "fallback_level (a constant for a background step) cannot stand in for it"
        )
    return {reference}


def _table_inputs(
    recipe: AnalysisRecipe, analysis: Analysis, frames: set[str]
) -> set[str]:
    """The keys the measure and the summaries bind as tables, none of them a frame.

    The measure binds one per field; a summary may bind the measure's own
    key (the measured spectrum both use).
    """
    keys = list(measure_tables(analysis.measure).values())
    if len(set(keys)) != len(keys):
        raise RecipeError(
            "the measure binds one input under two table fields: "
            f"{sorted({key for key in keys if keys.count(key) > 1})}"
        )
    tables = set(keys)
    for options in recipe.summaries:
        tables |= set(summary_tables(options).values())
    if tables & frames:
        raise RecipeError(
            f"inputs bound both as a frame and as a table: {sorted(tables & frames)}"
        )
    return tables


def _check_declarations(
    recipe: AnalysisRecipe, required: set[str], tables: set[str]
) -> None:
    """Every bound key is declared, every declared key is used, each as its kind."""
    declared = set(recipe.inputs)
    if required - declared:
        raise RecipeError(
            "steps, the measure or a summary bind inputs the recipe does not declare: "
            f"{sorted(required - declared)}"
        )
    if declared - required:
        raise RecipeError(
            "recipe declares inputs no step or measure uses, nor a summary: "
            f"{sorted(declared - required)}"
        )
    for key, binding in recipe.inputs.items():
        if (binding.table is not None) != (key in tables):
            raise RecipeError(
                f"input {key!r} is declared as a "
                f"{'table' if binding.table is not None else 'frame'} but bound as a "
                f"{'frame' if binding.table is not None else 'table'}"
            )


def compile_document(
    document: AnalysisDocument, *, allow_file_backgrounds: bool = False
) -> CompiledRecipe:
    """Compile a recipe to the in-memory recipe the evaluator runs.

    Anything else from the analyzers tree (a ``.himg`` job: no frames, no
    measure) raises ``UnsupportedRecipe``, the refusal every caller of the
    core already handles.
    """
    if isinstance(document, AnalysisRecipe):
        return compile_recipe(document, allow_file_backgrounds=allow_file_backgrounds)
    raise UnsupportedRecipe(
        f"a {type(document).__name__} is not an analysis: it has no frames to analyze"
    )


def is_line(document: AnalysisDocument) -> bool:
    """Whether the document's frames are traces (1D)."""
    return document.input_kind == "line"


def figure_of(document: AnalysisRecipe) -> FigureSpec:
    """The per-frame draw: the recipe's ``figure``."""
    return FigureSpec.model_validate(document.figure.model_dump())


def summaries_of(document: AnalysisRecipe) -> tuple:
    """The summary kinds to draw, as declared."""
    return tuple(document.summaries)


def recipe_schema() -> dict:
    """The recipe's JSON Schema with ``steps`` and ``measure`` bound to the registry.

    The document's own schema types a step as an open reference (a registered
    name plus parameters as written) because the numerical vocabulary is the
    core's, not the schema package's. A form needs that vocabulary listed, so
    this replaces the reference types with the registry's discriminated unions
    (:class:`geecs_analysis.specs.Analysis`): one variant per registered step
    and measure, its parameters typed and described. Every step, measure and
    summary variant carries ``x-ndim``, the frame dimensionalities it
    processes, so a form can say which fit the input, and ``x-docs``, its
    card in the published reference (:data:`RECIPE_REFERENCE_URL`). Every
    measure variant also carries ``x-scalars``, its ``scalar_docs``: what
    each scalar it can write means. Validation is not
    changed by this: a document still validates as :class:`AnalysisRecipe`
    and then binds through :func:`compile_recipe`.
    """
    from geecs_analysis.specs import Analysis

    schema = AnalysisRecipe.model_json_schema()
    bound = Analysis.model_json_schema()
    defs = {**schema.get("$defs", {}), **bound.get("$defs", {})}
    defs.pop("StepRef", None)
    defs.pop("MeasureRef", None)
    for role, field, items in (
        ("step", "step", definitions()),
        ("measure", "kind", measure_definitions()),
        ("summary", "kind", summary_definitions()),
    ):
        for item in items:
            variant = defs[item.spec.__name__]
            name = item.spec.model_fields[field].default
            variant["x-ndim"] = sorted(item.ndim)
            variant["x-docs"] = f"{RECIPE_REFERENCE_URL}#{role}-{name}"
    for item in measure_definitions():
        defs[item.spec.__name__]["x-scalars"] = dict(item.spec.scalar_docs)
    properties = dict(schema["properties"])
    properties["steps"] = {
        **properties["steps"],
        "items": bound["properties"]["steps"]["items"],
    }
    properties["measure"] = {
        **bound["properties"]["measure"],
        "description": properties["measure"].get("description", ""),
    }
    return {**schema, "$defs": defs, "properties": properties}


__all__ = [
    "RECIPE_REFERENCE_URL",
    "AnalysisDocument",
    "RecipeError",
    "binding_errors",
    "blank_recipe",
    "input_kinds",
    "compile_document",
    "compile_recipe",
    "figure_of",
    "is_line",
    "recipe_schema",
    "summaries_of",
]
