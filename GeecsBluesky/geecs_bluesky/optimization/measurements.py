"""Compile live measurements once, then evaluate bins without filesystem reads."""

from __future__ import annotations

import importlib
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from geecs_schemas import OptimizerConfig, optimizer_required_devices
from geecs_data_utils.frames import ShotMeta
from geecs_schemas.optimizer_config import (
    DiagnosticMeasurement,
    SignalMeasurement,
    PythonDerived,
    MEASUREMENT_MATH,
    expression_references,
)
from geecs_schemas.restricted_expr import compile_expression
from geecs_schemas.scan_variables import split_device_variable
from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_core.pv_naming import pv_name
from geecs_core.db.variable_types import LABVIEW_EPOCH_OFFSET

from .live_frames import FrameSource, LiveFrameSource

if TYPE_CHECKING:
    from geecs_analysis.engine.compiled import CompiledRecipe
    from geecs_bluesky.config_resolver import ConfigsRepoResolver
    from geecs_bluesky.namespace import GeecsNamespace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompiledMeasurement:
    """Compiled recipe, event key and output names for one measurement."""

    name: str
    spec: SignalMeasurement | DiagnosticMeasurement
    device: str
    event_key: str
    keys: frozenset[str]
    recipe: CompiledRecipe | None = None
    readable: object | None = None


@dataclass(frozen=True)
class BinResult:
    """Reduced scalar values and their per-measurement valid-shot counts."""

    outputs: dict[str, float]
    valid_shots: dict[str, int]


@dataclass
class CompiledMeasurements:
    """A run's immutable measurement interpretation and held frame sources."""

    measurements: tuple[CompiledMeasurement, ...]
    derived: dict[str, Callable[[Mapping[str, float]], float]]
    sources: dict[str, FrameSource]
    required_devices: frozenset[str]
    output_names: tuple[str, ...]

    def frames_for(
        self, rows: Sequence[Mapping[str, float]], timeout: float = 2.0
    ) -> dict[str, dict[float, NDArray]]:
        """Join raw LabVIEW reading stamps to Unix PVA frame stamps."""
        frames = {}
        for measurement in self.measurements:
            if measurement.recipe is not None and measurement.device not in frames:
                stamps = [
                    float(row[measurement.event_key]) - LABVIEW_EPOCH_OFFSET
                    for row in rows
                    if math.isfinite(float(row.get(measurement.event_key, math.nan)))
                ]
                frames[measurement.device] = self.sources[
                    measurement.device
                ].await_frames(stamps, timeout)
        return frames

    def evaluate_bin(  # noqa: C901, PLR0912
        self,
        rows: Sequence[Mapping[str, float]],
        frames: Mapping[str, Mapping[float, NDArray]],
    ) -> BinResult:
        """Reduce valid measurements, then evaluate derived outputs in order."""
        from geecs_analysis.engine.compiled import analyze_compiled

        outputs: dict[str, float] = {}
        counts: dict[str, int] = {}
        for m in self.measurements:
            values: list[dict[str, float]] = []
            if isinstance(m.spec, SignalMeasurement):
                values = [
                    {m.name: float(row[m.event_key])}
                    for row in rows
                    if math.isfinite(float(row.get(m.event_key, math.nan)))
                ]
                valid = len(values)
            else:
                selected = []
                seen = set()
                for row in rows:
                    stamp = float(row.get(m.event_key, math.nan)) - LABVIEW_EPOCH_OFFSET
                    if stamp in seen:
                        continue
                    frame = frames.get(m.device, {}).get(stamp)
                    if frame is not None:
                        selected.append((stamp, frame))
                        seen.add(stamp)
                valid = len(selected)
                if m.spec.frames == "per_bin" and selected:
                    selected = [
                        (None, np.mean([frame for _, frame in selected], axis=0))
                    ]
                for stamp, frame in selected:
                    try:
                        result = analyze_compiled(
                            frame,
                            m.recipe,
                            shot=ShotMeta(device=m.device, acq_timestamp=stamp),
                        )
                        value = {
                            f"{m.name}.{key}": float(result.scalars[key])
                            for key in m.keys
                        }
                        if not all(math.isfinite(v) for v in value.values()):
                            raise ValueError("non-finite analyzer output")
                        values.append(value)
                    except Exception:  # noqa: BLE001 — failed analysis reads NaN
                        logger.warning(
                            "measurement %s: analysis failed", m.name, exc_info=True
                        )
                if m.spec.frames == "per_shot":
                    valid = len(values)
                elif not values:
                    valid = 0
            counts[m.name] = valid
            keys = (
                [m.name]
                if isinstance(m.spec, SignalMeasurement)
                else [f"{m.name}.{k}" for k in m.keys]
            )
            reducer = _REDUCERS.get(m.spec.reduce) or getattr(np, m.spec.reduce)
            for key in keys:
                outputs[key] = (
                    float(reducer([v[key] for v in values]))
                    if valid >= m.spec.min_shots and values
                    else math.nan
                )
        for name, evaluate in self.derived.items():
            try:
                outputs[name] = float(evaluate(dict(outputs)))
            except Exception:  # noqa: BLE001 — failed analysis reads NaN
                logger.warning("derived %s failed", name, exc_info=True)
                outputs[name] = math.nan
        return BinResult(outputs, counts)


def _sem(values: Sequence[float]) -> float:
    """The mean's standard error, ``std(ddof=1) / sqrt(n)``; NaN under two values."""
    n = len(values)
    return float(np.std(values, ddof=1) / math.sqrt(n)) if n >= 2 else math.nan


#: Reductions numpy does not name (the rest are ``numpy.<reduce>``).
_REDUCERS: dict[str, Callable[[Sequence[float]], float]] = {"sem": _sem}


def _refuse_unreachable_sem(cfg: OptimizerConfig, shots_per_step: int) -> None:
    """Refuse a ``sem`` reduction that can never be finite, before the claim.

    It needs two values per step: under two shots a step, or on a
    ``per_bin`` diagnostic (one averaged frame, one value), every step reads
    NaN, is never told, and the run spends its budget repeating one point.
    """
    for name, spec in cfg.measurements.items():
        if spec.reduce != "sem":
            continue
        if shots_per_step < 2:
            raise GeecsConfigurationError(
                f"measurement {name}: reduce sem needs at least two shots per step,"
                f" not {shots_per_step}"
            )
        if isinstance(spec, DiagnosticMeasurement) and spec.frames == "per_bin":
            raise GeecsConfigurationError(
                f"measurement {name}: reduce sem needs frames: per_shot"
                " (a per_bin diagnostic analyzes one averaged frame)"
            )


def compile_measurements(  # noqa: C901, PLR0912
    cfg: OptimizerConfig,
    *,
    namespace: GeecsNamespace,
    resolver: ConfigsRepoResolver,
    shots_per_step: int,
    source_factory: Callable[..., FrameSource] = LiveFrameSource,
) -> CompiledMeasurements:
    """Resolve signals, diagnostics, output references and imports before a run opens."""
    from geecs_analysis.recipe import compile_document
    from geecs_bluesky.namespace import capture_streams

    _refuse_unreachable_sem(cfg, shots_per_step)
    measurements = []
    sources = {}
    diagnostic_devices = {}
    names = set()
    try:
        for name, spec in cfg.measurements.items():
            if isinstance(spec, SignalMeasurement):
                device, variable = split_device_variable(spec.signal)
                signal = namespace.resolve(spec.signal)
                m = CompiledMeasurement(
                    name,
                    spec,
                    device,
                    getattr(signal, "reading_key", signal.name),
                    frozenset(),
                    readable=signal,
                )
                names.add(name)
            else:
                diag = resolver.resolve_diagnostic(
                    spec.diagnostic, overrides=spec.overrides
                )
                # a .himg job has no input kind: not an analysis at all
                if getattr(diag, "input_kind", None) != "camera":
                    raise ValueError(
                        f"{name}: diagnostic {spec.diagnostic} is not supported on live camera frames"
                    )
                recipe = compile_document(diag)
                keys = recipe.analysis.measure.emitted_scalars()
                if not keys:
                    raise ValueError(f"{name}: diagnostic declares no scalar outputs")
                device = diag.device
                detector = namespace.resolve(device)
                images = capture_streams(
                    namespace.roster.variables[device],
                    namespace.roster.types.get(device, ""),
                    device,
                )
                if not images:
                    raise ValueError(
                        f"{device}: no image variable in the device roster"
                    )
                diagnostic_devices[spec.diagnostic] = device
                if device not in sources:
                    sources[device] = source_factory(
                        pv_name(namespace.experiment, device, images[0]),
                        keep=max(64, shots_per_step * 3 + 8),
                    )
                m = CompiledMeasurement(
                    name, spec, device, detector.acq_timestamp.name, keys, recipe
                )
                names.update(f"{name}.{key}" for key in keys)
            measurements.append(m)
        derived = {}
        for name, expression in cfg.derived.items():
            if isinstance(expression, PythonDerived):
                module, function = expression.python.split(":")
                evaluate = getattr(importlib.import_module(module), function)
                if not callable(evaluate):
                    raise ValueError(f"{expression.python} is not callable")
            else:
                compiled_expression = compile_expression(
                    expression, names, MEASUREMENT_MATH
                )
                refs = expression_references(expression)

                def evaluate(
                    values, compiled_expression=compiled_expression, refs=refs
                ):
                    if any(not math.isfinite(values[r]) for r in refs):
                        return math.nan
                    return compiled_expression.evaluate(values)

            derived[name] = evaluate
            names.add(name)
        for name in [
            *cfg.vocs.objectives,
            *cfg.vocs.observables,
            *cfg.vocs.constraints,
        ]:
            if name not in names:
                raise ValueError(
                    f"unknown reference {name!r}; emitted names: {sorted(names)}"
                )
        return CompiledMeasurements(
            tuple(measurements),
            derived,
            sources,
            optimizer_required_devices(cfg, diagnostic_devices),
            tuple(sorted(names)),
        )
    except Exception as exc:
        raise GeecsConfigurationError(f"optimizer measurements: {exc}") from exc
