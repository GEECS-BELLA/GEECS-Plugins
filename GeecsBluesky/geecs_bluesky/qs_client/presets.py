"""Expand a preset into the queue item it stands for — client-side, import-light.

A :class:`geecs_schemas.Preset` is a saved scan (device group plus plan
call); submission translates its names into the namespace bindings the
worker's plans (:data:`~geecs_bluesky.plan_names.GEECS_PLAN_NAMES`) take:

- each device becomes its namespace binding (``UC_Amp4_IR_input``, or
  ``.scalars`` without images); the ``required`` per-shot ones ride as
  ``required``, the plan keyword of the same name;
- ``acquisition`` and ``shot_period`` ride in ``plan.kwargs``;
- each scan-variable string in ``plan.args`` / ``plan.kwargs`` (a
  ``Device:Variable`` pair or a catalog name) becomes the namespace's
  Movable child, ``U_S1H.current``; a ``kind: pseudo`` entry is a noun of
  its own under its catalog name;
- ``trigger_profile``, ``native_image_save`` and ``background_telemetry``
  ride as keywords only when set (unset = the experiment default; a copy
  in ``plan.kwargs`` is refused, :data:`RUN_LEVEL_FIELDS`); the description,
  the preset name and the submission record ride in the run metadata.

The manager passes an unknown device name through to the plan, so the
expansion records every reference (:attr:`QueueItem.references`) for the
preflight to check against the manager's device tree
(:func:`~geecs_bluesky.qs_client.submit_preflight.run_submit_preflight`).
A preset must name a scan verb; ``mv`` and ``apply_setup`` go through
``submit_plan``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from geecs_schemas import Preset
    from geecs_bluesky.config_resolver import ConfigsRepoResolver

from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.native_scope import (
    NOT_OPTIMIZE,
    free_run_refusal,
    native_refusal,
)
from geecs_bluesky.plan_names import (
    ACQUISITION_MODES,
    GEECS_PLAN_NAMES,
    NON_SCAN_PLAN_NAMES,
    acquisition_refusal,
)
from geecs_bluesky.utils import device_reference, identifier_name

#: Preset fields that become the bound plan's keyword of the same name.  Each
#: is set at the preset's top level only; a copy inside ``plan.kwargs`` is
#: refused by :func:`expand_preset`, never merged.
RUN_LEVEL_FIELDS: tuple[str, ...] = (
    "trigger_profile",
    "native_image_save",
    "background_telemetry",
)


#: The plans a preset may name: the scan verbs.  ``mv`` and ``apply_setup``
#: are queue items of their own (``submit_plan("mv", ["U_S1H.current",
#: 0.0])``, ``submit_plan("apply_setup", ["Amp4_DUMP_HP"])``), never a
#: preset — neither takes a detector list.
PRESET_PLAN_NAMES: tuple[str, ...] = tuple(
    n for n in GEECS_PLAN_NAMES if n not in NON_SCAN_PLAN_NAMES
)


@dataclass(frozen=True)
class QueueItem:
    """A plan call ready for ``QueueClient.submit_plan``.

    ``references`` are the device references the expansion created (the
    detector bindings and the resolved scan variables) — what the preflight
    checks against the manager's device tree.  A literal string argument
    (an enum value in a ``list_scan`` point list, say) is never one.
    ``devices`` contains the final device group, including optimizer-required
    devices, for gateway liveness checks.  ``needed`` names the GEECS devices
    whose being down refuses the run worker-side (``registry.drop_down_devices``):
    the required per-shot devices and a sweep's axis devices (every device
    of an ``optimize``); any other listed device down is left out of the run.
    ``left_out`` names the preset's devices the manager's device tree does
    not have and the run does not require (expanded with ``device_tree``):
    their rows are dropped from the item, so the manager is never handed a
    device it does not know.
    """

    name: str
    args: list[Any] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)
    references: list[str] = field(default_factory=list)
    devices: tuple[str, ...] = ()
    needed: tuple[str, ...] = ()
    left_out: tuple[str, ...] = ()


def scan_variable_reference(
    target: str, catalog: Mapping[str, Any] | None = None
) -> str:
    """The queue-item spelling of a scan variable.

    *target* is ``"Device:Variable"`` or a name from the experiment's
    scan-variable catalog (``catalog``: name → ``ScanVariableSpec``); a
    plain device name passes through as the device itself.  A catalog
    pseudo is its own namespace noun: the reference is the catalog name
    as an identifier (the namespace's :func:`identifier_name` rule).
    """
    spec = (catalog or {}).get(target)
    if spec is not None:
        if getattr(spec, "kind", None) == "pseudo":
            return identifier_name(target)
        target = str(spec.target)
    device, sep, variable = target.partition(":")
    return device_reference(device, variable if sep else None)


def merge_required_devices(preset: Preset, required_devices: frozenset[str]) -> Preset:
    """Copy a preset with optimizer-required devices saved and required."""
    from geecs_schemas import PresetDevice

    if preset.plan is None or preset.plan.name != "optimize":
        return preset
    required = {name.casefold(): name for name in required_devices}
    devices = [
        d.model_copy(update={"required": True, "save_images": True})
        if d.device.casefold() in required
        else d
        for d in preset.devices
    ]
    present = {d.device.casefold() for d in devices}
    devices.extend(
        PresetDevice(device=name, required=True, save_images=True)
        for key, name in sorted(required.items())
        if key not in present
    )
    return preset.model_copy(update={"devices": devices})


def prepare_optimizer_preset(preset: Preset, resolver: ConfigsRepoResolver) -> Preset:
    """Resolve optimizer defaults and merge its devices before client preflight."""
    from geecs_schemas import optimizer_required_devices
    from geecs_schemas.optimizer_config import DiagnosticMeasurement

    if preset.plan is None or preset.plan.name != "optimize":
        return preset
    kwargs = dict(preset.plan.kwargs)
    name = kwargs.get("optimizer_config")
    if not isinstance(name, str) or not name:
        raise GeecsConfigurationError("choose an optimizer config")
    cfg = resolver.resolve_optimizer_config(name)
    diagnostic_devices = {
        m.diagnostic: resolver.diagnostic_device(m.diagnostic)
        for m in cfg.measurements.values()
        if isinstance(m, DiagnosticMeasurement)
    }
    preset = merge_required_devices(
        preset, optimizer_required_devices(cfg, diagnostic_devices)
    )
    if kwargs.pop("acquisition", "strict") != "strict":
        raise GeecsConfigurationError("optimization requires strict acquisition")
    kwargs.setdefault("shots_per_step", cfg.run.shots_per_step)
    kwargs.setdefault("max_iterations", cfg.run.max_iterations)
    for key in ("shots_per_step", "max_iterations"):
        value = kwargs[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise GeecsConfigurationError(f"{key} must be a positive integer")
    return preset.model_copy(
        update={"plan": preset.plan.model_copy(update={"kwargs": kwargs})}
    )


def expand_preset(  # noqa: C901, PLR0912, PLR0915
    preset: Any,
    *,
    catalog: Mapping[str, Any] | None = None,
    md: Mapping[str, Any] | None = None,
    required_devices: frozenset[str] = frozenset(),
    resolver: ConfigsRepoResolver | None = None,
    native_devices: Collection[str] | Mapping[str, Any] | None = None,
    device_tree: Collection[str] | None = None,
) -> QueueItem:
    """The queue item a preset submits.

    Parameters
    ----------
    preset :
        A :class:`geecs_schemas.Preset` (with a ``plan``).
    catalog :
        The experiment's scan-variable catalog (name → spec), for catalog
        names inside the plan arguments.
    md :
        Extra run metadata (the submission record under ``geecs``).
    resolver : ConfigsRepoResolver, optional
        Required for optimize presets; resolves defaults and required devices.
    native_devices :
        The experiment's native-devices registry — its ``devices`` (name →
        entry, judged by kind: :func:`_detector_names`) or bare names (every
        one a detector).  A native detector (a camera or a scope) has no
        ``.scalars`` view, so a ``save_images: false`` entry for one is
        refused here; a positioner takes none of the detector rules.  Unset =
        the resolver's registry (none without a resolver).
    device_tree :
        The manager's device tree as dotted names
        (``QueueClient.allowed_device_names``).  A device with neither an
        ``acq_timestamp`` nor an ``hdf`` child there is a condition, read in
        every row: never passed as ``required``, whatever its ``required``
        says.  Unset, every non-native device counts as per-shot (the
        binder refuses a condition named in ``required``).  A row whose
        device is not in the tree at all and is not ``required`` is left
        out of the item (:attr:`QueueItem.left_out`), except in an
        ``optimize``, which reads every device; a required one stays, and
        the preflight refuses it as unknown.

    Raises
    ------
    GeecsConfigurationError
        No plan call, a plan that is not a scan verb the worker registers,
        ``save_images: false`` on a native detector, a native detector in a
        run shape the worker refuses at bind (``optimize``, a free-running
        scope in a strict run — :func:`_native_run_refusal`), or an
        acquisition mode the worker
        does not run (the retired ``gated`` by name —
        :func:`~geecs_bluesky.plan_names.acquisition_refusal`).
    """
    if preset.plan is not None and preset.plan.name == "optimize":
        if resolver is None:
            raise GeecsConfigurationError(
                "an optimize preset requires a configs resolver"
            )
        preset = prepare_optimizer_preset(preset, resolver)
    plan = preset.plan
    if plan is None:
        raise GeecsConfigurationError(
            f"preset {preset.name!r} is a device group with no plan call — add a "
            "plan (name/args/kwargs) before submitting it"
        )
    if plan.name not in PRESET_PLAN_NAMES:
        raise GeecsConfigurationError(
            f"preset {preset.name!r} names plan {plan.name!r}; a preset runs a "
            f"scan verb: {', '.join(PRESET_PLAN_NAMES)}"
            + (
                f" ({plan.name!r} is a queue item of its own: "
                f"submit_plan({plan.name!r}, …))"
                if plan.name in NON_SCAN_PLAN_NAMES
                else ""
            )
        )
    # First: a retired mode is refused by name before any device rule could
    # refuse the preset for a reason that is not the real one.
    acquisition_refused = acquisition_refusal(plan.kwargs.get("acquisition", "strict"))
    if acquisition_refused is not None:
        raise GeecsConfigurationError(f"preset {preset.name!r}: {acquisition_refused}")
    detectors: list[str] = []
    required: list[str] = []
    per_shot: list[str] = []
    devices = merge_required_devices(preset, required_devices).devices
    left_out: tuple[str, ...] = ()
    if device_tree is not None and plan.name != "optimize":
        # Known: the device itself or anything under it is in the tree.
        tree = {name.split(".", 1)[0] for name in device_tree}
        unknown = [
            d
            for d in devices
            if not d.required and device_reference(d.device) not in tree
        ]
        if unknown and len(unknown) == len(devices):
            raise GeecsConfigurationError(
                f"preset {preset.name!r}: the worker knows none of its devices "
                f"({', '.join(d.device for d in unknown)}) — check that the DB "
                "lists them for the experiment"
            )
        left_out = tuple(d.device for d in unknown)
        devices = [d for d in devices if d not in unknown]
    if native_devices is None:
        # A stand-in resolver (the scanner's demo) has no registry.
        read = getattr(resolver, "resolve_native_devices", None)
        native_devices = read().devices if read is not None else ()
    native = _detector_names(native_devices)
    scalars_only = [
        d.device for d in devices if not d.save_images and d.device.casefold() in native
    ]
    if scalars_only:
        raise GeecsConfigurationError(
            f"preset {preset.name!r}: {', '.join(scalars_only)} is a native EPICS "
            "detector and has no scalars-only view — set save_images: true (its "
            "frames and stamps go to its stack)"
        )
    refusal = _native_run_refusal(
        plan.name,
        [d for d in devices if d.device.casefold() in native],
        free_running=_free_running_names(native_devices),
        fly=str(plan.kwargs.get("acquisition") or "strict") == "fly",
    )
    if refusal is not None:
        raise GeecsConfigurationError(refusal)
    for d in devices:
        reference = (
            device_reference(d.device)
            if d.save_images
            else device_reference(d.device) + ".scalars"
        )
        detectors.append(reference)
        owner = device_reference(d.device)  # the tree's spelling, as the preflight's
        if (
            d.device.casefold() in native
            or device_tree is None
            or {f"{owner}.acq_timestamp", f"{owner}.hdf"} & set(device_tree)
        ):
            per_shot.append(reference)
        if d.required and reference in per_shot:
            required.append(reference)
    by_reference = {device_reference(d.device): d.device for d in devices}
    needed: dict[str, None] = {}
    references: list[str] = list(detectors)
    args = [_resolve(a, catalog, references) for a in plan.args]
    kwargs = {k: _resolve(v, catalog, references) for k, v in plan.kwargs.items()}
    if plan.name == "sweep":
        from geecs_schemas import Sweep
        from pydantic import ValidationError

        if args:
            raise GeecsConfigurationError("sweep takes its trajectory in kwargs.sweep")
        try:
            payload = Sweep.model_validate(kwargs.get("sweep"))
            for axis in payload.axis_references():
                for owner in _axis_devices(axis.axis, catalog, by_reference):
                    needed.setdefault(owner)
                if (
                    ":" in axis.axis
                    or (catalog and axis.axis in catalog)
                    or "." not in axis.axis
                ):
                    axis.axis = scan_variable_reference(axis.axis, catalog)
                references.append(axis.axis)
            # Two catalog entries may resolve to one axis.
            kwargs["sweep"] = Sweep.model_validate(payload.model_dump()).model_dump(
                mode="json"
            )
        except ValidationError as exc:
            raise GeecsConfigurationError(
                f"preset {preset.name!r}: invalid sweep: {exc}"
            ) from exc
    if len(required) < len(per_shot):
        # Explicit whenever a device is not required, an empty list included.
        kwargs["required"] = required
    if plan.name == "optimize":
        needed.update(dict.fromkeys(d.device for d in devices))
    else:
        for d in devices:
            reference = (
                device_reference(d.device)
                if d.save_images
                else device_reference(d.device) + ".scalars"
            )
            if reference in required or (
                "required" not in kwargs and reference in per_shot
            ):
                needed.setdefault(d.device)
    # The run-level preset fields are the one source of truth for the plan
    # keyword of the same name: a copy in plan.kwargs is refused rather
    # than merged.  Unset stays absent — the worker's default applies.
    for name in RUN_LEVEL_FIELDS:
        if name in kwargs:
            raise GeecsConfigurationError(
                f"preset {preset.name!r}: {name} is a preset field, not a plan "
                "keyword — set it at the top level of the preset and drop it "
                "from plan.kwargs"
            )
        value = getattr(preset, name)
        if value is not None:
            kwargs[name] = value
    run_md: dict[str, Any] = dict(kwargs.pop("md", None) or {})
    run_md.update(md or {})
    run_md.setdefault("description", preset.description)
    geecs = dict(run_md.get("geecs") or {})
    geecs.setdefault("preset", preset.name)
    if preset.scan_type:
        # the worker writes it into ScanInfo's [Scan Type]; a client may
        # name another in md (the page's own choice), never a second key
        geecs.setdefault("scan_type", preset.scan_type)
    if left_out:
        geecs["devices_left_out"] = list(left_out)
    run_md["geecs"] = geecs
    kwargs["md"] = run_md
    return QueueItem(
        name=plan.name,
        args=[detectors, *args],
        kwargs=kwargs,
        references=references,
        devices=tuple(d.device for d in devices),
        needed=tuple(needed),
        left_out=left_out,
    )


def expand_against_tree(
    preset: Any,
    read_tree: Callable[[], Collection[str]],
    **kwargs: Any,
) -> QueueItem:
    """:func:`expand_preset`, then again over the manager's device tree when it matters.

    The tree matters only when some device is not required: it tells the
    conditions (no shot stamp, never required) apart and leaves out a
    device it does not have (:attr:`QueueItem.left_out`).  *read_tree* is
    asked only then; one that raises leaves the first expansion (the
    manager then answers the submit itself).  The one copy the submit and
    the scanner's preview expand through; the preflight, which judges and
    never submits, expands over the tree it already holds every time, so
    its needed set tells conditions apart as the worker does.
    """
    item = expand_preset(preset, **kwargs)
    if "required" not in item.kwargs:
        return item
    tree: list[str] | None = None
    with contextlib.suppress(Exception):  # no tree: the plain expansion stands
        tree = list(read_tree())
    if tree is None:
        return item
    return expand_preset(preset, device_tree=tree, **kwargs)


def _axis_devices(
    axis: str, catalog: Mapping[str, Any] | None, by_reference: Mapping[str, str]
) -> list[str]:
    """The GEECS devices a sweep axis moves: one, or a catalog pseudo's components.

    *axis* as the preset spells it: ``Device:Variable``, a catalog name, or
    an expanded reference (``U_S1H.current``, mapped back to the listed
    device's GEECS spelling when it is one).  The worker's rule is
    ``plans/strict.mover_roots``.
    """
    spec = (catalog or {}).get(axis)
    if spec is not None:
        if getattr(spec, "kind", None) == "pseudo":
            devices: list[str] = []
            for component in spec.targets:
                for device in _axis_devices(str(component.target), None, by_reference):
                    if device not in devices:
                        devices.append(device)
            return devices
        axis = str(spec.target)
    if ":" in axis:
        return [axis.partition(":")[0]]
    base = axis.partition(".")[0]
    return [by_reference.get(base, base)]


def _field(entry: Any, key: str) -> Any:
    """A registry entry's *key*: a model, a raw mapping, or a stand-in's ``None``."""
    return entry.get(key) if isinstance(entry, Mapping) else getattr(entry, key, None)


def _detector_names(native_devices: Collection[str] | Mapping[str, Any]) -> set[str]:
    """The registry names the native-detector rules bind, case-folded: detector kinds only.

    A positioner (``epics_motor``) is a scan axis, never a detector — it
    has no stack, no stamp and no run-shape refusal.  A bare collection of
    names (a stand-in resolver without kinds, the tests) counts every name
    as a detector, as does an entry without a ``kind``.
    """
    from geecs_schemas import DETECTOR_KINDS

    if isinstance(native_devices, Mapping):
        return {
            name.casefold()
            for name, entry in native_devices.items()
            if _field(entry, "kind") in (None, *DETECTOR_KINDS)
        }
    return {name.casefold() for name in native_devices}


def _free_running_names(
    native_devices: Collection[str] | Mapping[str, Any],
) -> set[str]:
    """The registry's free-running array detectors, case-folded (none from bare names)."""
    if not isinstance(native_devices, Mapping):
        return set()
    return {
        name.casefold()
        for name, entry in native_devices.items()
        if _field(entry, "kind") == "array_detector"
        and _field(entry, "trigger_source") == "free_run"
    }


def _native_run_refusal(
    plan_name: str,
    natives: list[Any],
    *,
    free_running: Collection[str] = (),
    fly: bool = False,
) -> str | None:
    """The worker's bind-time refusal of a native detector's run shape, said here first.

    *natives* are the preset's device entries the registry names;
    *free_running* the registry's ``free_run`` array detectors (case-folded).
    The worker refuses these shapes at bind
    (:func:`~geecs_bluesky.plans.registry.refuse_native_run`: ``optimize``,
    and a free-running scope unless the run is ``fly``) in the same words
    (:mod:`geecs_bluesky.native_scope`); saying so at expansion keeps the
    preflight's device rules — which read a native detector as a device
    with no ``acq_timestamp`` — from refusing for a reason that is not the
    real one.  The shapes needing the worker's state (a scan-mode profile,
    a gateway plugin camera beside it) are left to the bind.
    """
    if not natives:
        return None
    if plan_name == "optimize":
        return native_refusal((d.device for d in natives), NOT_OPTIMIZE)
    clocked = [d.device for d in natives if d.device.casefold() in free_running]
    if clocked and not fly:
        return free_run_refusal(clocked)
    return None


def _resolve(
    value: Any, catalog: Mapping[str, Any] | None, references: list[str]
) -> Any:
    """Turn a scan-variable string into its namespace reference; pass the rest through.

    A string is a scan variable when it is a ``Device:Variable`` pair or a
    catalog name; the reference it becomes is recorded in *references*.
    Anything else — a number, a point list, a literal such as ``"on"`` — is
    the plan's own value.
    """
    if isinstance(value, str) and (":" in value or (catalog and value in catalog)):
        reference = scan_variable_reference(value, catalog)
        references.append(reference)
        return reference
    return value


__all__ = [
    "ACQUISITION_MODES",
    "PRESET_PLAN_NAMES",
    "QueueItem",
    "expand_preset",
    "scan_variable_reference",
]
