"""Predetermined motion through scan_nd, with relative cleanup inside the run."""

from collections.abc import Callable, Mapping
from typing import Any

from bluesky import plans as bp, preprocessors as bpp
from bluesky.protocols import Movable, Readable
from geecs_schemas import Sweep
from geecs_schemas.sweep import AxisSweep

from geecs_bluesky.devices.native_setpoint import NativeSetpoint
from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.trajectory import (
    axis_positions,
    sweep_to_cycler,
    visit_order,
    with_seed,
)

from .strict import name_failed_status


def axis_resolver(namespace: Mapping[str, Any]) -> Callable[[str], Movable]:
    """The one lookup of an expanded axis name (``U_S1H.current``) in *namespace*.

    ``namespace`` may be a GeecsNamespace or a mapping in hermetic tests.
    """

    def resolve(name: str) -> Movable:
        parts = name.split(".")
        if any(not p.isidentifier() or p.startswith("_") for p in parts):
            raise GeecsConfigurationError(f"Invalid expanded axis binding: {name!r}")
        try:
            obj = namespace[parts[0]]
            for part in parts[1:]:
                obj = getattr(obj, part)
        except (KeyError, AttributeError, TypeError) as exc:
            raise GeecsConfigurationError(f"Unknown sweep axis: {name!r}") from exc
        if not isinstance(obj, Movable) or not isinstance(obj, Readable):
            raise GeecsConfigurationError(
                f"Sweep axis {name!r} is not movable/readable"
            )
        return obj

    return resolve


def sweep_movers(payload: Any, namespace: Mapping[str, Any]) -> list[Movable]:
    """The motors a Sweep payload moves, resolved in *namespace* — the plan's own lookup.

    For the background probe, which decides the run's membership before
    the run opens.  Nothing is raised: a payload the plan would refuse
    resolves to no movers here, and the plan refuses it when it runs, so
    that error keeps its place.
    """
    try:
        resolve = axis_resolver(namespace)
        refs = Sweep.model_validate(payload).axis_references()
        return [resolve(ref.axis) for ref in refs]
    except Exception:  # noqa: BLE001 - the plan's own validation names it
        return []


def _bins_by_position(per_step: Callable | None, order: list[int]) -> Callable:
    """Wrap the GEECS ``per_step`` so each visited step keeps its authored bin.

    *order* lists the authored indices in visit order; the step visited
    ``k``-th is bin ``order[k] + 1``. Only the GEECS hook counts bins
    (``per_step.bins``, a ``BinCounter``): any other hook is refused, since
    its rows would carry time-order bins under a reordered trajectory.
    """
    bins = getattr(per_step, "bins", None)
    if per_step is None or bins is None:
        raise GeecsConfigurationError(
            "A reordered sweep needs the GEECS per_step hook, which numbers "
            "each step's bin by its authored position."
        )
    visits = iter(order)

    def per_step_by_position(detectors, step, pos_cache, *args, **kwargs):
        bins.assign(next(visits) + 1)
        return (yield from per_step(detectors, step, pos_cache, *args, **kwargs))

    per_step_by_position.__name__ = getattr(per_step, "__name__", "per_step")
    return per_step_by_position


def sweep_plan(namespace: Mapping[str, Any]) -> Callable:
    """Bind expanded axis names to the worker's existing namespace objects.

    ``namespace`` may be a GeecsNamespace or a mapping in hermetic tests.
    Device protocols and heterogeneous RunEngine metadata require Any here.
    """
    resolve = axis_resolver(namespace)

    # Deliberately not a generator function: validation and expansion run when
    # the acquisition binder constructs the plan, BEFORE its first box move.
    def sweep(detectors, *, sweep: dict, per_step=None, md=None):
        """Run a validated JSON Sweep with the worker's acquisition hook."""
        # A random order is fixed here, once, and recorded below as it ran.
        payload = with_seed(Sweep.model_validate(sweep))
        trajectory = sweep_to_cycler(payload, resolve)
        shuffled = payload.order == "random"
        if payload.order != "authored":
            per_step = _bins_by_position(
                per_step, visit_order(payload, len(trajectory))
            )
        refs = payload.axis_references()
        motors = [resolve(ref.axis) for ref in refs]
        relative = [motor for motor, ref in zip(motors, refs) if ref.relative]
        trusted = [
            ref.axis
            for motor, ref in zip(motors, refs)
            if ref.relative and isinstance(motor, NativeSetpoint) and motor.open_loop
        ]
        if trusted:
            # Its baseline would be the record, not the hardware: after an IOC
            # restart the record reads 0 until written while the output holds,
            # and the reset would then write that 0.
            raise GeecsConfigurationError(
                f"sweep: {', '.join(trusted)} is open loop (nothing reads it back), "
                "so it cannot be swept relative: its baseline would be the record's "
                "last write, not the hardware's output. Sweep it absolute"
            )
        points = trajectory.by_key()
        spec = payload.trajectory
        # A shuffled grid is no raster: no shape or per-axis dimension hints.
        grid = (
            isinstance(spec, AxisSweep) and spec.combine == "product" and not shuffled
        )
        # The first axis in authored order, as the bins number it: a shuffled
        # pattern's points are re-expanded unshuffled for this projection.
        if isinstance(spec, AxisSweep):
            first = axis_positions(spec.axes[0])
        elif shuffled:
            authored = payload.model_copy(update={"order": "authored", "seed": None})
            first = sweep_to_cycler(authored, resolve).by_key()[motors[0]]
        else:
            first = points[motors[0]]
        shape = (
            [len(axis_positions(a)) for a in spec.axes] if grid else [len(trajectory)]
        )
        fields = [getattr(m, "hints", {}).get("fields", []) for m in motors]
        dimensions = (
            [(f, "primary") for f in fields] if grid else [(sum(fields, []), "primary")]
        )
        metadata = dict(md or {})
        hints = {"dimensions": dimensions} if all(fields) else {}
        # No rectilinear hint: LiveGrid assumes uniform axes and one primary
        # event per cell. Lists/logs and shots_per_step do not promise either.
        metadata.update(
            plan_name="sweep",
            # The payload's dump omits an unset order, seed or center; the
            # start document records all three.
            sweep={
                **payload.model_dump(mode="json"),
                "order": payload.order,
                "seed": payload.seed,
                "center": payload.center,
            },
            sweep_first_axis=[
                first[0],
                first[-1],
                first[1] - first[0] if len(first) > 1 else 0.0,
            ],
            # A shot-table run lists its streamed devices here (the binder).
            detectors=metadata.get("detectors") or [d.name for d in detectors],
            motors=[m.name for m in motors],
            num_points=len(trajectory),
            num_intervals=len(trajectory) - 1,
            shape=shape,
            extents=[[min(points[m]), max(points[m])] for m in motors],
            snaking=[False, *([spec.snake] * (len(motors) - 1))]
            if grid
            else [False] * len(motors),
            hints=hints,
        )
        # Retain Bluesky's traversal and hook invocation. Own the lifecycle so
        # reset happens in the staged coordinate frame, before close_run. An
        # outer reset_positions_wrapper(scan_nd(...)) would reset AFTER unstage.
        inner = bpp.stub_wrapper(bp.scan_nd(detectors, trajectory, per_step=per_step))
        if relative:
            inner = bpp.relative_set_wrapper(inner, relative)
            inner = bpp.reset_positions_wrapper(inner, relative)
        inner = bpp.run_wrapper(name_failed_status(inner), md=metadata)
        return bpp.stage_wrapper(inner, [*detectors, *motors])

    return sweep
