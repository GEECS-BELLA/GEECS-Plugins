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

import hashlib
import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from geecs_analysis.engine.compiled import CompiledRecipe, analyze_compiled
from geecs_analysis.measurement import NONFINITE
from geecs_analysis.pipeline import shot_scalar_columns
from geecs_analysis.recipe import compile_document
from geecs_analysis.registry import measure_definition
from geecs_data_utils.frames import ShotMeta
from geecs_data_utils.io.scope_stack import channel_name, scope_capture
from geecs_schemas.analysis import load_analysis_document

from geecs_live_analysis import curves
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
#: The frame was analysed with steps or a measure's number put while the analysis
#: ran that differ from the recipe file's: its numbers are not the file's recipe's.
FLAG_EDITED = 8
#: The most a put of steps may hold, in UTF-8 bytes: the ``Steps`` record's size.
STEPS_BYTES = 4096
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
    #: The steps' revision this frame was computed with, and what computed it:
    #: posted before the sample, so a sample is never ahead of its revision.
    revision: int = 0
    applied: str = ""
    #: What the measure says of this frame (a trace too weak to retrieve); empty when nothing.
    note: str = ""
    #: The frame's curves as one array (:mod:`geecs_live_analysis.curves`); None when the measure has none.
    curves: np.ndarray | None = None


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
    return _compile(recipe.document, recipe.path.name)


def _compile(document: dict, name: str) -> CompiledRecipe:
    """``compile_live`` for a document: the file's, or the file's with steps put live."""
    try:
        loaded = load_analysis_document(document)
        compiled = compile_document(loaded)
    except ValueError as exc:
        raise LiveRecipeError(f"{name}: {exc}") from exc
    if compiled.input_kind == "line":
        source = loaded.input
        if source.loading.data_type != "pva_stack":
            raise LiveRecipeError(
                f"{name}: a live line recipe reads a scope's captures: "
                f"its input is the scan's capture stack (pva_stack), "
                f"not {source.loading.data_type.value!r} files"
            )
        if source.siblings or compiled.channels:
            raise LiveRecipeError(
                f"{name}: a stitched trace or auxiliary channels are not read live yet"
            )
    elif compiled.input_kind != "camera":
        raise LiveRecipeError(
            f"{name}: a live analysis reads camera frames or scope captures"
        )
    measure = compiled.analysis.measure
    if measure_definition(measure).service is not None:
        raise LiveRecipeError(f"{name}: measure {measure.kind!r} needs a host service")
    if shot_scalar_columns(measure):
        raise LiveRecipeError(
            f"{name}: measure {measure.kind!r} reads per-shot scalars"
        )
    return compiled


def steps_text(steps: list | dict) -> str:
    """Steps (or a measure's numbers) as the text served and compared: JSON, keys sorted, no spaces."""
    return json.dumps(steps, sort_keys=True, separators=(",", ":"))


def compiled_steps_text(compiled: CompiledRecipe) -> str:
    """A compiled recipe's steps as text: what was validated, not how it was written.

    Each step is its name and the parameters that differ from the step's
    defaults, as the validated model holds them: ``"10"``, ``10`` and
    ``10.0`` are one level, and a default spelled out is no difference. Two
    recipes that run the same steps have the same text.
    """
    steps = [
        {"step": spec.step, **spec.model_dump(mode="json", exclude_defaults=True)}
        for spec in compiled.analysis.steps
    ]
    return steps_text(steps)


class Analyzer:
    """A compiled recipe and an instance's layout: frames in, results out."""

    def __init__(self, config: InstanceConfig, recipe: RecipeFile) -> None:
        self.config = config
        self._last_error = ""
        self.recipe_file = recipe
        self.recipe = compile_live(recipe)
        #: The steps running now, as their text; the file's until a put changes them.
        self.file_steps = compiled_steps_text(self.recipe)
        if config.live_steps and len(self.file_steps.encode()) >= STEPS_BYTES:
            raise LiveRecipeError(
                f"{recipe.path.name}: its steps are {len(self.file_steps.encode())} bytes "
                f"as text, more than the {STEPS_BYTES - 1} an instance with live_steps "
                "can serve"
            )
        self.steps = self.file_steps
        #: The measure's numbers that may be changed, as they run now and as the file has them.
        self.file_measure = {
            name: self._live_number(name) for name in config.live_measure
        }
        self.measure = dict(self.file_measure)
        #: The frame being analysed: when it started (monotonic), the recipe's
        #: revision it runs with and whether that is edited; None between frames.
        self._busy: tuple[float, int, bool] | None = None
        #: Counts every accepted change of the steps or the measure since the start (a
        #: revert included): a client that must know the recipe changed under it
        #: watches this number.
        self.revision = 0
        self._file_recipe = self.recipe
        self._swap = threading.Lock()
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
        #: The curves served beside the scalars: the measure's own, none for most.
        self.curves = dict(self.recipe.analysis.measure.emitted_curves())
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

    # ---------------------------------------------------------------- live steps
    @property
    def edited(self) -> bool:
        """Whether the steps or the measure's numbers running differ from the recipe file's."""
        return self.steps != self.file_steps or self.measure != self.file_measure

    @property
    def applied(self) -> str:
        """What computes a frame now.

        The file's identity, then the edit's while edited:
        ``+<first 12 hex of the sha256 of the steps' text>``, that text followed,
        when a measure's number differs from the file's, by a newline and those
        numbers as JSON (:func:`steps_text`'s spelling).
        """
        identity = self.recipe_file.identity
        if not self.edited:
            return identity
        text = self.steps
        if self.measure_edits:
            text += "\n" + self.measure_edits
        return f"{identity}+{hashlib.sha256(text.encode()).hexdigest()[:12]}"

    @property
    def measure_edits(self) -> str:
        """The measure's numbers that differ from the file's, as JSON; empty when none."""
        changed = {k: v for k, v in self.measure.items() if v != self.file_measure[k]}
        return steps_text(changed) if changed else ""

    def _live_number(self, name: str) -> int | float:
        """The file's value of a measure's number the instance lets a client change."""
        measure = self.recipe.analysis.measure
        value = getattr(measure, name, None) if name in type(measure).model_fields else None  # fmt: skip
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LiveRecipeError(
                f"live_measure: {name!r} is no number of measure {measure.kind!r}"
            )
        return value

    def _running(self) -> tuple[int, str, dict[str, int | float]]:
        """The revision, steps and measure's numbers running, at one moment."""
        with self._swap:
            return self.revision, self.steps, dict(self.measure)

    def _document(self, steps: list | None, measure: dict[str, int | float]) -> dict:
        """The file's recipe with an edit in it; *steps* None: the file's own."""
        document = {**self.recipe_file.document}
        if steps is not None:
            document["steps"] = steps
        changed = {k: v for k, v in measure.items() if v != self.file_measure[k]}
        if changed:
            document["measure"] = {**document["measure"], **changed}
        return document

    def check_measure(self, name: str, value: int | float) -> None:
        """Refuse a number a client may not put (:class:`LiveRecipeError`).

        No finite number, what the measure itself refuses (its own limits),
        and a change of what the analysis serves.
        """
        _, steps, measure = self._running()
        self._with_number(steps, measure, name, value)

    def _with_number(
        self, steps: str, measure: dict[str, int | float], name: str, value: int | float
    ) -> tuple[dict[str, int | float], CompiledRecipe]:
        """The measure's numbers with *name* put to *value*, and that recipe compiled with *steps*."""
        if not math.isfinite(value):
            raise LiveRecipeError(f"{name}: not a number")
        compiled = _compile(
            self._document(
                None if steps == self.file_steps else json.loads(steps),
                {**measure, name: value},
            ),
            f"{self.recipe_file.path.name} with {name} put to {value:g}",
        )
        spec = compiled.analysis.measure
        if (
            set(spec.emitted_scalars()) != set(self.keys)
            or dict(spec.emitted_curves()) != self.curves
        ):
            raise LiveRecipeError(f"{name}: {value:g} changes what this instance serves")  # fmt: skip
        return {k: getattr(spec, k) for k in measure}, compiled

    def apply_measure(self, name: str, value: int | float) -> None:
        """Run with the number put from the next frame on; a refusal changes nothing."""
        while True:  # again when another change, a revert among them, came between
            revision, steps, running = self._running()
            measure, compiled = self._with_number(steps, running, name, value)
            if self._take(steps, measure, compiled, revision):
                return

    def check_steps(self, text: str) -> tuple[str, CompiledRecipe]:
        """Steps as put: their canonical text and the recipe compiled with them.

        The recipe is the file's with its ``steps`` replaced: the input, the
        measure and so the scalars served stay the file's. Refused
        (:class:`LiveRecipeError`): an instance that takes no live steps,
        text that is not a JSON list or is too long to be served back, and
        anything the file's own recipe would be refused for.
        """
        if not self.config.live_steps:
            raise LiveRecipeError(
                "this instance takes no live steps (live_steps: false)"
            )
        try:
            steps = json.loads(text)
        except (TypeError, ValueError, RecursionError) as exc:
            raise LiveRecipeError(
                f"steps: not JSON ({type(exc).__name__}: {exc})"
            ) from exc
        if not isinstance(steps, list):
            raise LiveRecipeError("steps: a JSON list of steps")
        compiled = _compile(
            self._document(steps, self.measure),
            f"{self.recipe_file.path.name} with the steps put",
        )
        canonical = compiled_steps_text(compiled)
        if len(canonical.encode()) >= STEPS_BYTES:
            raise LiveRecipeError(f"steps: longer than {STEPS_BYTES - 1} bytes")
        return canonical, compiled

    def apply_steps(self, text: str) -> None:
        """Run the steps put from the next frame on; a refusal changes nothing."""
        self.take(*self.check_steps(text))

    def take(self, steps: str, compiled: CompiledRecipe) -> None:
        """Run steps already checked (:meth:`check_steps`'s answer) from the next frame on."""
        while True:  # again when another change, a revert among them, came between
            revision, _, measure = self._running()
            spec = compiled.analysis.measure
            if {k: getattr(spec, k) for k in measure} != measure:
                steps, compiled = self.check_steps(steps)
            elif self._take(steps, measure, compiled, revision):
                return

    def overdue(self, now: float, limit: float) -> int | None:
        """The revision of an edit a frame has run with for longer than *limit*, or None.

        A step put live can cost far more than the file's (a filter over the
        whole frame): the host reverts that revision (:meth:`revert_if`),
        rather than serve frozen records under a recipe nobody committed.
        The steps timed are the ones the frame in flight started with, not
        the ones running now: steps put since are not this frame's cost.
        """
        busy = self._busy
        if busy is None:
            return None
        started, revision, edited = busy
        return revision if edited and now - started > limit else None

    def revert(self) -> None:
        """Back to the recipe file's steps and measure, as read at the start."""
        self._take(self.file_steps, self.file_measure, self._file_recipe)

    def superseded(self, result: Result) -> bool:
        """Whether the steps changed while *result*'s frame was being analysed.

        Such a result is not posted: a client that reads the revision after
        its put completes must never then be handed a sample of the steps
        before it.
        """
        return result.revision < self.revision

    def revert_if(self, revision: int) -> bool:
        """Back to the file's recipe if *revision* is still the one running; whether it was."""
        with self._swap:
            if self.revision != revision or not self.edited:
                return False
            self.recipe, self.steps = self._file_recipe, self.file_steps
            self.measure = dict(self.file_measure)
            self.revision += 1
            return True

    def _take(
        self,
        steps: str,
        measure: dict[str, int | float],
        compiled: CompiledRecipe,
        since: int | None = None,
    ) -> bool:
        """Run this recipe; False, and nothing done, if it was compiled from an older revision than now (*since*)."""
        # Between frames: a frame is analysed, and flagged, with one recipe.
        with self._swap:
            if since is not None and since != self.revision:
                return False
            if steps == self.steps and measure == self.measure:
                return True
            self.recipe, self.steps, self.measure = compiled, steps, dict(measure)
            self.revision += 1
            return True

    @property
    def sample_names(self) -> tuple[str, ...]:
        """Every element of the sample, by index."""
        return SAMPLE_HEAD + self.config.sample.elements

    def analyze(self, frame: RawFrame) -> Result:
        """Analyse one frame; a failure is a flagged result, never an exception."""
        start = time.perf_counter()
        with self._swap:
            recipe, edited = self.recipe, self.edited
            revision, applied = self.revision, self.applied
            self._busy = (time.monotonic(), revision, edited)
        try:
            return self._analyze(frame, start, recipe, edited, revision, applied)
        finally:
            self._busy = None

    def _analyze(self, frame, start, recipe, edited, revision, applied) -> Result:
        error = note = ""
        host = None
        lines = curves.pack(self.curves, frame.unique_id, {}) if self.curves else None
        try:
            # A capture the builder refuses is that frame's failure, as an
            # exception in the core is.
            data = self._input(frame)
            host = self._host_values(self._raw(data))
            measurement = analyze_compiled(
                data,
                recipe,
                shot=ShotMeta(device=recipe.device, acq_timestamp=frame.timestamp),
            )
            scalars = {
                key: _as_float(measurement.scalars.get(key, math.nan))
                for key in self.keys
            }
            if self.curves:
                lines = curves.pack(self.curves, frame.unique_id, measurement.extras)
            # a NaN says it itself: the measure's own words alone
            note = "; ".join(
                n for n in measurement.notes if not n.startswith(NONFINITE)
            )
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
        if edited:
            flags |= FLAG_EDITED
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
            revision,
            applied,
            note,
            lines,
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
