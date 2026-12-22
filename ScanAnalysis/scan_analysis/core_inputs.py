"""Prepare the analysis core's file inputs through shared data-utils readers.

This is source orchestration, shared by explicit scan runs and portal previews.
Numerical execution stays in geecs-analysis; no files are written here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np
from geecs_analysis.engine.compiled import (
    CompiledRecipe,
    ScanBackground,
    UnsupportedRecipe,
)
from geecs_analysis.pipeline import bind_inputs
from geecs_analysis.registry import measure_definition
from geecs_analysis.recipe import AnalysisDocument, compile_document
from geecs_analysis.steps.background_constant import BackgroundConstantSpec
from geecs_analysis.steps.background_frame import BackgroundFrameSpec
from geecs_data_utils.config_roots import scan_analysis_config
from geecs_data_utils.frames import Frame
from geecs_data_utils.io.images import read_imaq_image
from geecs_data_utils.io.scan_stack import ShotRef, find_stack_file, read_sensor_origin
from geecs_data_utils.io.tables import read_table
from geecs_data_utils.tables import Table

from scan_analysis.core_services import check_sources, services_for

logger = logging.getLogger(__name__)


class ServicesNotRequested(UnsupportedRecipe):
    """The recipe's measure needs a service and this caller did not ask for one.

    A measure with a service (the FROG retrieval, the WaveKit engine) starts
    an external program per frame. Scan runs and the editor's explicit previews ask for it; a
    per-request view (the portal's shot browser) does not, and — this being
    an ``UnsupportedRecipe`` — keeps the route it had before the port, which
    refuses such a kind outright.
    """


@dataclass(frozen=True)
class PreparedRecipe:
    """An immutable compiled recipe, its loaded frame bindings and its services.

    ``inputs`` holds the frames the steps bind and, when the measure names a
    service (``core_services``), the collaborator built for it. ``tables``
    holds every table input the recipe declares, by key — the measure's
    (also bound in ``inputs``) and a summary's (``draw_summary``'s).
    Pickles (a pooled run sends it to each worker once): the bound inputs
    travel as a plain mapping and are rebound as a read-only view.
    """

    recipe: CompiledRecipe
    inputs: Mapping[str, object]
    tables: Mapping[str, Table] = field(default_factory=dict)

    def __getstate__(self) -> dict:
        """Pickle the bindings as plain dicts (a proxy view cannot be)."""
        return {
            "recipe": self.recipe,
            "inputs": dict(self.inputs),
            "tables": dict(self.tables),
        }

    def __setstate__(self, state: dict) -> None:
        """Restore the read-only binding view."""
        object.__setattr__(self, "recipe", state["recipe"])
        object.__setattr__(
            self,
            "inputs",
            bind_inputs(
                state["recipe"].analysis.steps,
                dict(state["inputs"]),
                measure=state["recipe"].analysis.measure,
            ),
        )
        object.__setattr__(
            self, "tables", MappingProxyType(dict(state.get("tables", {})))
        )


class ScanContextRequired(UnsupportedRecipe):
    """A scan background needs the scan it comes from, or a computed cache.

    A context-free preview (no scan folder), or a per-request view whose
    background no run has computed yet, refuses the recipe this way — an
    ``UnsupportedRecipe``, so the caller keeps its old route — rather than
    read a whole scan or write a file to draw one frame.
    """


def _typed_scan_backgrounds(
    recipe: CompiledRecipe,
    device: str,
    data_dir: Path | None,
    fallbacks: dict[str, float],
) -> list[ScanBackground]:
    """The recipe's scan backgrounds with each ``scan_type`` resolved to its scan.

    A type's scan must hold frames in ``<device>/`` (the folder the
    background is computed from); a type with no such earlier scan of the
    day puts its ``fallback_level`` in
    ``fallbacks`` (and is dropped), or raises ``FileNotFoundError`` without one.
    """
    from scan_analysis.core_backgrounds import latest_scan_of_type

    resolved = []
    for request in recipe.scan_backgrounds:
        if request.scan_type is None:
            resolved.append(request)
            continue
        if data_dir is None:
            raise ScanContextRequired(
                f"A {request.scan_type!r} scan background needs the analyzed "
                "scan (no scan folder given)"
            )
        scan_folder = Path(data_dir).parent
        number = latest_scan_of_type(scan_folder, request.scan_type, device)
        if number is not None:
            logger.info(
                "Background %r: Scan%03d, the latest %r scan before this one",
                request.key,
                number,
                request.scan_type,
            )
            resolved.append(replace(request, scan_number=number))
        elif request.fallback_level is not None:
            logger.warning(
                "No %r scan with %s frames before %s; subtracting "
                "constant_level=%s instead",
                request.scan_type,
                device,
                scan_folder.name,
                request.fallback_level,
            )
            fallbacks[request.key] = request.fallback_level
        else:
            raise FileNotFoundError(
                f"No {request.scan_type!r} scan with {device} frames before "
                f"{scan_folder.name} on its day (a scan's type is its ScanInfo "
                "[Scan Type])"
            )
    return resolved


def prepare_recipe(
    document: AnalysisDocument,
    *,
    data_dir: Path | None = None,
    services: bool = True,
    compute_scan_backgrounds: bool = True,
) -> PreparedRecipe:
    """Compile either document before reading inputs; load its frame inputs.

    ``data_dir`` is the device data directory, matching the old scan wrapper's
    ``{scan_dir}`` substitution. A context-free preview leaves the placeholder
    literal, as before. Load/float-conversion failures select the request's
    fallback constant and log a warning; a request without one (a v3 recipe
    that says so) makes the failure an error. Successfully loaded malformed
    geometry raises instead of silently selecting the constant. Each distinct
    background is loaded once for this prepared run, including repeated
    pipeline steps. A measure's service (the FROG retriever, the WaveKit
    engine) is built here from this host's config — and, for WaveKit, from
    the scan's own capture stack — so a host that cannot provide it fails
    now, before any shot is read; ``services=False`` refuses such a recipe
    with :class:`ServicesNotRequested` instead, before any file is read.

    A scan background (``scan.background_source``, a recipe's ``from_scan``
    input) is computed from its scan's frames by ``core_backgrounds`` — and
    cached — before any shot is read; ``compute_scan_backgrounds=False``
    uses only an existing cache and refuses the recipe
    (``ScanContextRequired``) otherwise.

    The table inputs (``recipe.tables``: the ``magspec`` calibration
    surveys, a ``frog_compressor`` summary's spectrum) are read here, a relative path against the analysis-configs
    root (``config_roots.scan_analysis_config``); a table that cannot be
    read fails the preparation — there is no fallback.

    A camera recipe with ``input.sensor_offset`` comes back unplaced
    (``frame_origin`` None): the origin belongs to the frames actually read,
    which the caller binds with :func:`sensor_placed` once it has resolved
    them (``core_scan.prepare_scan``; a preview, from the frame's source).
    """
    recipe = compile_document(document, allow_file_backgrounds=True)
    service = measure_definition(recipe.analysis.measure).service
    if service is not None and not services:
        raise ServicesNotRequested(
            f"the {recipe.analysis.measure.kind!r} measure runs the {service!r} "
            "service (an external program per frame); this caller did not ask "
            "for services"
        )
    inputs = {}
    fallbacks = {}
    for request in recipe.file_backgrounds:
        path = request.path
        if data_dir is not None:
            path = path.replace("{scan_dir}", str(data_dir))
        try:
            background = read_imaq_image(Path(path)).astype(np.float64)
        except Exception as exc:
            if request.fallback_level is None:
                raise
            # Legacy catches reader/float conversion failures, but shape
            # validation happens after loading and must remain a hard error.
            logger.warning(
                "Failed to load background from %s: %s. Falling back to constant_level=%s.",
                path,
                exc,
                request.fallback_level,
            )
            fallbacks[request.key] = request.fallback_level
        else:
            inputs[request.key] = Frame.from_array(background)
    from scan_analysis.core_recipe import scan_recipe

    scan_backgrounds = (
        _typed_scan_backgrounds(
            recipe, scan_recipe(document).device, data_dir, fallbacks
        )
        if any(r.scan_type for r in recipe.scan_backgrounds)
        else list(recipe.scan_backgrounds)
    )
    if fallbacks:
        steps = tuple(
            BackgroundConstantSpec(level=fallbacks[spec.source])
            if isinstance(spec, BackgroundFrameSpec) and spec.source in fallbacks
            else spec
            for spec in recipe.analysis.steps
        )
        recipe = replace(
            recipe, analysis=recipe.analysis.model_copy(update={"steps": steps})
        )
    for request in scan_backgrounds:
        inputs[request.key] = Frame.from_array(
            _scan_background(document, request, data_dir, compute_scan_backgrounds)
        )
    tables = {request.key: load_table(request.path) for request in recipe.tables}
    inputs.update(tables)
    services_built = services_for(recipe.analysis.measure, data_dir=data_dir)
    inputs.update(services_built)
    _check_scan_sources(document, recipe, scan_backgrounds, services_built, data_dir)
    return PreparedRecipe(
        recipe,
        bind_inputs(recipe.analysis.steps, inputs, measure=recipe.analysis.measure),
        MappingProxyType(tables),
    )


def _check_scan_sources(
    document, recipe, scan_backgrounds, services_built, data_dir
) -> None:
    """Let the measure's service refuse the scans its bound frames came from.

    ``scan_backgrounds`` are the requests as bound: a ``scan_type`` already
    resolved to its scan, one that took its fallback level left out.
    """
    from scan_analysis.core_backgrounds import background_cache_path
    from scan_analysis.core_recipe import scan_recipe

    if not services_built or not scan_backgrounds:
        return
    # Every scan input has a data_dir by now (ScanContextRequired otherwise).
    device = scan_recipe(document).device
    (service,) = services_built.values()
    folders = {
        background_cache_path(request, Path(data_dir), device)[0]
        for request in scan_backgrounds
    }
    check_sources(recipe.analysis.measure, service, sorted(folders))


class SensorOriginUnknown(UnsupportedRecipe):
    """A ``sensor_offset`` recipe's frames have no known place on the sensor.

    The frames' source decides it (:func:`sensor_placed`): with no source
    named, or per-shot files beside a capture stack, the recipe is refused
    rather than run in coordinates it cannot vouch for.
    """


def sensor_placed(recipe: CompiledRecipe, sources: Iterable[Path]) -> CompiledRecipe:
    """The recipe placed at the sensor position of the frames it will read.

    Only for a ``sensor_offset`` recipe (compiled unplaced); any other is
    returned as it is. *sources* are the inputs actually selected: a run's
    resolved references, a preview's frame source(s). The origin is theirs:

    - frames of a capture stack (``ShotRef``): the offset that stack
      records (``read_sensor_origin``; a binned or reversed stack is
      refused), one stack only;
    - per-shot files in a folder with no capture stack: ``(0, 0)``, files
      recording no offset (the LabVIEW-era frames);
    - per-shot files beside a capture stack (the run fell back to them,
      the stack joining no shot): refused. The stack's offset does not
      describe them and nothing records theirs.

    No source (a context-free preview, or a caller that does not say where
    its frames came from) is refused too (:class:`SensorOriginUnknown`).
    """
    if not recipe.sensor_offset:
        return recipe
    sources = list(sources)
    if not sources:
        raise SensorOriginUnknown(
            "this recipe reads frames at their sensor offset (input.sensor_offset): "
            "the frames' source (their capture stack) must be given, and none was"
        )
    stacks = {Path(str(source)) for source in sources if isinstance(source, ShotRef)}
    files = [Path(source) for source in sources if not isinstance(source, ShotRef)]
    if stacks and files:
        raise SensorOriginUnknown(
            "input.sensor_offset: the frames come from a capture stack and from "
            "per-shot files at once; their sensor positions cannot be one origin"
        )
    if len(stacks) > 1:
        raise SensorOriginUnknown(
            f"input.sensor_offset: the frames come from {len(stacks)} capture stacks"
        )
    if stacks:
        (stack,) = stacks
        origin = read_sensor_origin(stack)
    else:
        beside = sorted(
            {str(found) for f in files if (found := find_stack_file(f.parent))}
        )
        if beside:
            raise SensorOriginUnknown(
                "input.sensor_offset: the frames are per-shot files, but their folder "
                f"holds a capture stack ({beside[0]}) that joined none of these shots: "
                "the stack's offset does not describe the files and nothing records "
                "theirs"
            )
        origin = (0, 0)
    logger.debug("frames at sensor origin %s (row, column)", origin)
    return replace(recipe, frame_origin=origin)


def load_table(path: str) -> Table:
    """Read one table input; a relative path is under the analysis-configs root."""
    resolved = Path(path)
    if not resolved.is_absolute():
        root = scan_analysis_config.base_dir
        if root is None:
            raise FileNotFoundError(
                f"Table {path} is relative and no analysis-configs root is "
                "configured (SCAN_ANALYSIS_CONFIG_DIR or config.ini "
                "[Paths] scan_analysis_configs_path)"
            )
        resolved = root / resolved
    return read_table(resolved)


def _scan_background(document, request, data_dir, compute):
    """One scan-background request, resolved against the run's device folder."""
    from scan_analysis.core_backgrounds import resolve_scan_background
    from scan_analysis.core_recipe import scan_recipe

    if data_dir is None:
        raise ScanContextRequired(
            "A scan background needs the scan it comes from (no scan folder given)"
        )
    spec = scan_recipe(document)
    try:
        return resolve_scan_background(
            request,
            data_dir=Path(data_dir),
            device=spec.device,
            file_tail=spec.file_tail,
            prefer_stack=spec.prefer_stack,
            compute=compute,
        )
    except LookupError as exc:
        raise ScanContextRequired(str(exc)) from exc
