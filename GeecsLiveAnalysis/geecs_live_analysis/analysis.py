"""One frame in, one result out: the scan's recipe, plus the flags a live client needs.

The analysis is GEECS-Analysis' ``analyze_compiled`` on the raw frame, the
call the optimizer and the scan analysis make, so a live number and an
offline number from the same recipe and the same frame are the same
number. A camera recipe reads the frame itself; a line recipe reads one
channel of a scope's capture, built from the frame and its NDAttributes
by GEECS-Data-Utils' ``scope_capture``, the builder the scan's stack
reader uses. This module adds no analysis of its own: it compiles the recipe,
refuses what a live host cannot bind, and turns a measurement into the
served values — every scalar the recipe declares, the loop sample and its
flags. It judges no result: a flag reports a condition, and the client
(a loop's masks) decides what it means.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from geecs_analysis.engine.compiled import CompiledRecipe, analyze_compiled
from geecs_analysis.pipeline import shot_scalar_columns
from geecs_analysis.recipe import compile_document
from geecs_analysis.registry import measure_definition
from geecs_data_utils.frames import ShotMeta
from geecs_data_utils.io.scope_stack import channel_name, scope_capture
from geecs_schemas.analysis import load_analysis_document

from geecs_live_analysis.config import HOST_VALUES, InstanceConfig, RecipeFile

log = logging.getLogger(__name__)

#: The analysis raised: every recipe scalar is NaN. Never set by a NaN in
#: one value (a fwhm on a weak spot), so appending a sample element never
#: changes the flags existing elements are read with: a loop checks the
#: finiteness of the elements it uses itself.
FLAG_NO_RESULT = 1
#: The instance's no-beam rule holds, on a frame the analysis ran on.
FLAG_NO_BEAM = 2
#: A raw pixel is at or above the instance's saturation level.
FLAG_SATURATED = 4
#: The sample's fixed head, before the instance's elements.
SAMPLE_HEAD = ("UniqueId", "Flags")


class LiveRecipeError(ValueError):
    """A recipe or instance a live host cannot run."""


@dataclass(frozen=True)
class RawFrame:
    """One frame as the stream delivered it."""

    data: np.ndarray
    unique_id: int
    timestamp: float
    #: The NTNDArray's numeric attributes by name (a scope's
    #: ``SampleInterval``, ``PreTriggerSamples``, ``Enabled<CH>`` ...).
    attributes: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Result:
    """What one frame's analysis serves."""

    unique_id: int
    timestamp: float
    scalars: dict[str, float]
    host: dict[str, float]
    flags: int
    sample: tuple[float, ...]
    elapsed_ms: float
    error: str


def compile_live(recipe: RecipeFile) -> CompiledRecipe:
    """Compile a recipe that needs nothing bound but the frame.

    A camera recipe, or a line recipe on a scope's captures: its input is
    the scan's capture stack (``loading.data_type: pva_stack``), whose
    frames are the stream's, and ``loading.trace_index`` names the channel.
    A line recipe on a file format (a LabVIEW ``.tdms``), a stitched trace
    or auxiliary channels is refused. Frame and table inputs, a per-shot
    scalar and a host service are refused: this host binds none of them
    yet. ``compile_document`` refuses the inputs itself (no source host),
    as it does for the optimizer.
    """
    try:
        document = load_analysis_document(recipe.document)
        compiled = compile_document(document)
    except ValueError as exc:
        raise LiveRecipeError(f"{recipe.path.name}: {exc}") from exc
    if compiled.input_kind == "line":
        source = document.input
        if source.loading.data_type != "pva_stack":
            raise LiveRecipeError(
                f"{recipe.path.name}: a live line recipe reads a scope's captures: "
                f"its input is the scan's capture stack (pva_stack), "
                f"not {source.loading.data_type.value!r} files"
            )
        if source.siblings or compiled.channels:
            raise LiveRecipeError(
                f"{recipe.path.name}: a stitched trace or auxiliary channels "
                "are not read live yet"
            )
    elif compiled.input_kind != "camera":
        raise LiveRecipeError(
            f"{recipe.path.name}: a live analysis reads camera frames or scope captures"
        )
    measure = compiled.analysis.measure
    if measure_definition(measure).service is not None:
        raise LiveRecipeError(
            f"{recipe.path.name}: measure {measure.kind!r} needs a host service"
        )
    if shot_scalar_columns(measure):
        raise LiveRecipeError(
            f"{recipe.path.name}: measure {measure.kind!r} reads per-shot scalars"
        )
    return compiled


class Analyzer:
    """A compiled recipe and an instance's layout: frames in, results out."""

    def __init__(self, config: InstanceConfig, recipe: RecipeFile) -> None:
        self.config = config
        self._last_error = ""
        self.recipe_file = recipe
        self.recipe = compile_live(recipe)
        #: The scope channel a line recipe measures (A = 0); None for a camera.
        self.channel: str | None = None
        if self.recipe.input_kind == "line":
            loading = load_analysis_document(recipe.document).input.loading
            try:
                self.channel = channel_name(loading.trace_index)
            except ValueError as exc:
                raise LiveRecipeError(
                    f"{recipe.path.name}: trace_index: {exc}"
                ) from exc
        self.keys = tuple(sorted(self.recipe.analysis.measure.emitted_scalars()))
        if not self.keys:
            raise LiveRecipeError(
                f"{recipe.path.name}: the measure declares no scalars"
            )
        known = set(self.keys) | set(HOST_VALUES)
        names = list(config.sample.elements)
        if config.no_beam is not None:
            names.append(config.no_beam.value)
        unknown = sorted(set(names) - known)
        if unknown:
            raise LiveRecipeError(
                f"unknown value(s) {unknown}: the recipe declares {list(self.keys)}, "
                f"the host {list(HOST_VALUES)}"
            )
        if "saturated_pixels" in names and config.saturation is None:
            raise LiveRecipeError("saturated_pixels needs a saturation level")

    @property
    def sample_names(self) -> tuple[str, ...]:
        """Every element of the sample, by index."""
        return SAMPLE_HEAD + self.config.sample.elements

    def analyze(self, frame: RawFrame) -> Result:
        """Analyse one frame; a failure is a flagged result, never an exception."""
        start = time.perf_counter()
        error = ""
        host = None
        try:
            # A capture the builder refuses is that frame's failure, as an
            # exception in the core is.
            data = self._input(frame)
            host = self._host_values(self._raw(data))
            measurement = analyze_compiled(
                data,
                self.recipe,
                shot=ShotMeta(device=self.recipe.device, acq_timestamp=frame.timestamp),
            )
            scalars = {
                key: _as_float(measurement.scalars.get(key, math.nan))
                for key in self.keys
            }
        except Exception as exc:  # one bad frame must not stop the IOC
            scalars = dict.fromkeys(self.keys, math.nan)
            error = f"{type(exc).__name__}: {exc}"
            # An error logs its traceback once, until a different error replaces it.
            if error != self._last_error:
                log.error("frame %d: %s", frame.unique_id, error, exc_info=True)
                self._last_error = error
        if host is None:
            # A scope capture the builder refused has no measured channel to read.
            host = (
                self._host_values(frame.data)
                if self.channel is None
                else {"raw_max": math.nan, "saturated_pixels": 0.0}
            )
        values = {**scalars, **host}
        elements = tuple(values[name] for name in self.config.sample.elements)
        flags = 0
        if error:
            flags |= FLAG_NO_RESULT
        rule = self.config.no_beam
        # A failed analysis is NoResult alone: it must never read as no beam.
        if rule is not None and not error:
            level = values[rule.value]
            if not math.isfinite(level) or level < rule.below:
                flags |= FLAG_NO_BEAM
        if host["saturated_pixels"] > 0:
            flags |= FLAG_SATURATED
        sample = (float(frame.unique_id), float(flags), *elements)
        elapsed_ms = (time.perf_counter() - start) * 1e3
        return Result(
            frame.unique_id,
            frame.timestamp,
            scalars,
            host,
            flags,
            sample,
            elapsed_ms,
            error,
        )

    def _input(self, frame: RawFrame) -> np.ndarray:
        """What ``analyze_compiled`` reads: the frame, or the channel's ``[time, volts]``.

        The trace is the scan reader's for the same capture (one builder),
        so a live charge and an offline one are the same number.
        """
        if self.channel is None:
            return frame.data
        capture = scope_capture(
            frame.data,
            frame.attributes,
            index=frame.unique_id,
            stamp=frame.timestamp,
            source="stream",
        )
        try:
            return capture.trace(self.channel).data
        except (
            KeyError
        ) as exc:  # the channel off: its message, without a KeyError's quotes
            raise ValueError(exc.args[0]) from exc

    def _raw(self, data: np.ndarray) -> np.ndarray:
        """The raw values the host values read: the frame, or the channel's volts."""
        return data if self.channel is None else data[:, 1]

    def _host_values(self, data: np.ndarray) -> dict[str, float]:
        if data.size == 0:
            return {"raw_max": math.nan, "saturated_pixels": 0.0}
        level = self.config.saturation
        saturated = 0 if level is None else int(np.count_nonzero(data >= level))
        return {"raw_max": float(data.max()), "saturated_pixels": float(saturated)}


def _as_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan
