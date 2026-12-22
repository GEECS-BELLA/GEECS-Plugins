"""The GEECS device namespace: every device of an experiment as a long-lived noun.

Built once at queue-server ``environment open`` (or by a headless session)
from the GEECS DB roster and exported into the worker namespace, so plans
take devices by name: ``count([UC_Amp4_IR_input], 10)``,
``mv(U_S1H.current, 0.5)``, a sweep axis ``U_S1H.current``.

* a per-shot acquirer (:func:`looks_triggerable`) is a
  :class:`~geecs_bluesky.devices.detector.GeecsDetector`, with
  ``native_save`` iff the DB lists both ``save`` and ``localsavingpath``;
* any other device is a
  :class:`~geecs_bluesky.devices.ca.snapshot.CaSnapshotReadable`;
* each served settable variable is a child Movable:
  :class:`~geecs_bluesky.devices.ca.motor.CaMotor` when the DB gives it a
  tolerance or the catalog says ``kind: motor``, else
  :class:`~geecs_bluesky.devices.ca.settable.CaSettable`;
* a native registry entry is a native noun by kind (one owner);
* a catalog ``kind: pseudo`` entry becomes a
  :class:`~geecs_bluesky.devices.ca.pseudo.CaPseudoPositioner` under the
  catalog name (:meth:`GeecsNamespace.add_pseudos`).

Reads follow ``get='yes'``; children follow :func:`served_variables`.
Construction touches no hardware (connection is
:func:`geecs_bluesky.preprocessors.connect_on_demand`).  A DB failure at
build raises: an empty roster would fail every plan with "unknown device".
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from bluesky.protocols import Movable, Readable
from ophyd_async.core import Device, PathProvider

from geecs_core.db.device_streams import (
    gated_off_variables,
    capture_variables,
    served_array_variables,
)
from geecs_core.db.served_set import served_variables
from geecs_core.pv_naming import native_device_prefix
from geecs_core.db.variable_types import (
    VARTYPE_TO_DTYPE,
    effective_vartype,
    image_variables,
    is_scalar_vartype,
    has_set_tolerance,
)

from geecs_bluesky.data_paths import native_ioc_save_path
from geecs_bluesky.db_runtime import GeecsDbDeviceTypes
from geecs_bluesky.devices.ca.motor import DEFAULT_TOLERANCE, CaMotor
from geecs_bluesky.devices.ca.pseudo import CaPseudoPositioner, build_pseudo
from geecs_bluesky.devices.ca.settable import CaSettable
from geecs_bluesky.devices.ca.snapshot import CaSnapshotReadable
from geecs_bluesky.devices.detector import GeecsDetector
from geecs_bluesky.devices.hdf_plugin import PluginPathProvider
from geecs_bluesky.devices.hdf_plugin import file_plugin_hosts as _hosts_from_config
from geecs_bluesky.devices.native import (
    ArrayTriggerSource,
    NativeAreaDetector,
    NativeArrayDetector,
    NativeCamera,
    NativeTriggerSource,
)
from geecs_bluesky.devices.native_motor import NativeMotor
from geecs_bluesky.devices.native_setpoint import NativeSensor, NativeSetpointDevice
from geecs_bluesky.devices.witness import Witness
from geecs_schemas import (
    AravisCamera,
    ArrayDetector,
    EpicsMotor,
    SetpointDevice,
    load_families,
)
from geecs_schemas import Sensor as SensorEntry
from geecs_schemas import Witness as WitnessEntry
from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.plan_names import GEECS_PLAN_NAMES
from geecs_bluesky.utils import identifier_name, safe_name, settable_attribute

if TYPE_CHECKING:
    from geecs_schemas import NativeDevices

logger = logging.getLogger(__name__)

#: GEECS variable that advances once per shot (the shot join key).
ACQ_TIMESTAMP_VARIABLE = "acq_timestamp"

#: Devicetypes that carry ``Trigger.*`` variables because they *generate* or
#: *route* triggers (delay generators, a bipolar supply with a trigger input)
#: — never acquirers.  :func:`looks_triggerable` excludes them.
TRIGGER_SOURCE_DEVICETYPES: frozenset[str] = frozenset(
    {"dg645", "dg535", "highland t564 ddg", "tdk-lambda z bipolar"}
)

#: Devicetypes that acquire per shot with no trigger-named DB variable:
#: they consume other triggered devices' frames and push ``acq_timestamp``
#: in lockstep (the MagSpec stitcher stamps its stitched image with the
#: cameras' stamp), so the name rule alone would read them as snapshot
#: devices and nothing would drive their native saving.  Whole devicetype,
#: lower-cased; :func:`looks_triggerable` includes them.
TRIGGERED_DEVICETYPES: frozenset[str] = frozenset({"magspecstitcher"})

#: Served scalar dtype (the gateway's vocabulary) → the Python type ophyd-async
#: declares.  ``str`` on an enum PV reads the label with the choices as
#: metadata; ``str`` on a char-array (path) PV is the long-string convention.
_DTYPE_TO_PYTHON: dict[str, type] = {
    "float": float,
    "string": str,
    "path": str,
    "enum": str,
}

#: Variables the gateway synthesises for every device that are never children.
_SYNTHESIZED: frozenset[str] = frozenset({"connected", ACQ_TIMESTAMP_VARIABLE})

#: The two LabVIEW-native saving controls.  A triggerable device whose DB
#: rows list both as **settable** (only settable variables get a gateway
#: ``:SP``, PV_CONTRACT.md §1) gets ``native_save`` and the detector owns
#: them (``localsavingpath`` / ``save`` children driven by its data logic) —
#: they are never bound as scan-settable children, so no plan can write
#: them behind the lifecycle.
NATIVE_SAVE_VARIABLES: frozenset[str] = frozenset({"save", "localsavingpath"})

_TRIGGER_VARIABLE = re.compile("trig", re.IGNORECASE)

#: The image variable a camera's frames are: what LabVIEW saves natively.
PRIMARY_IMAGE_VARIABLE = "image"


def primary_image_variable(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The one-image guess for a devicetype that declares no capture streams.

    A camera's DB rows can list several image-typed variables
    (``UC_Amp4_IR_input``: ``image``, ``bakground image``, ``processed
    image``), but only the primary one is pushed on
    every acquisition — the others exist when an operation produces them,
    so a plugin armed on one waits forever.  ``image`` when the DB lists
    it, else the first image variable.  This is the *default* behind
    :func:`capture_streams`; a devicetype whose pushed variable is not
    ``image`` (the FROG's ``frogTrace``), or which pushes more than one,
    declares them in :mod:`geecs_core.db.device_streams` instead.
    """
    names = image_variables(rows)
    if not names:
        return []
    for name in names:
        if name.lower() == PRIMARY_IMAGE_VARIABLE:
            return [name]
    return names[:1]


def capture_streams(
    rows: Sequence[Mapping[str, Any]], devicetype: str = "", device: str = ""
) -> list[str]:
    """The variables the file plugin captures for one device, in capture order.

    The devicetype's declared capture streams
    (:func:`geecs_core.db.device_streams.capture_variables`), restricted
    twice:

    - to what the gateway **serves** — the device's image-typed variables
      and its served ``1darray`` variables (typed minus the devicetype's
      exclusions, :func:`~geecs_core.db.device_streams.served_array_variables`).
      A declared name that is neither is logged and skipped: a declaration
      error to fix in the table, never an arm on a PV that does not exist.
    - to what **this instance** has enabled — a gated stream (a scope
      channel) whose gate variable is not configured ``on``
      (:func:`~geecs_core.db.device_streams.gated_off_variables`) is not
      captured, so a four-channel scope with two wired arms two plugins
      instead of timing out on the other two.

    Both are the same kind of restriction, so they belong in the one answer
    to "what does this device capture"; no caller should have to subtract a
    second list afterwards.  *device* only names the instance in the logs.

    A devicetype that declares nothing keeps
    :func:`primary_image_variable`'s guess, so every camera type nobody has
    looked at behaves exactly as before.
    """
    declared = capture_variables(devicetype, rows)
    if declared is None:
        return primary_image_variable(rows)
    served = {name.lower() for name in image_variables(rows)}
    served |= {name.lower() for name in served_array_variables(devicetype, rows)}
    named = device or devicetype
    unserved = [name for name in declared if name.lower() not in served]
    if unserved:
        logger.warning(
            "%s: declared capture stream(s) %s are neither image variables nor "
            "served array variables; not captured (fix the declaration)",
            named,
            unserved,
        )
    captured = [name for name in declared if name.lower() in served]
    off = gated_off_variables(devicetype, rows)
    if off:
        disabled = [name for name in captured if name in off]
        if disabled:
            logger.info(
                "%s: not capturing %s — disabled in the DB", named, ", ".join(disabled)
            )
        captured = [name for name in captured if name not in off]
    return captured


# --------------------------------------------------------------------- rules
def looks_triggerable(rows: Sequence[Mapping[str, Any]], devicetype: str = "") -> bool:
    """Whether a device acquires per shot (so it gets a Bluesky ``trigger()``).

    ``acq_timestamp`` is generated inside LabVIEW and is not (yet) a DB
    variable, so this is the agreed shortcut: a device
    whose devicetype variables mention a trigger (``trigger``,
    ``TriggerDelay``, ``EnableTrigger``, …) is a triggered acquirer —
    cameras, spectrometers, ICT scopes, DAQ pads — unless its devicetype is a
    trigger *source* (:data:`TRIGGER_SOURCE_DEVICETYPES`), or its devicetype
    is a known frame consumer (:data:`TRIGGERED_DEVICETYPES`) — the one miss
    the name rule has: a device that acquires per shot off other devices'
    frames has no trigger variable of its own.  A DB row named
    ``acq_timestamp`` is authoritative once the DB grows it.  Checked live
    against every Undulator device pushing ``acq_timestamp``: the extras were
    idle acquirers and the excluded sources.
    """
    names = [str(r["name"]) for r in rows]
    if any(n.lower() == ACQ_TIMESTAMP_VARIABLE for n in names):
        return True
    kind = devicetype.strip().lower()
    if kind in TRIGGERED_DEVICETYPES:
        return True
    if any(source in kind for source in TRIGGER_SOURCE_DEVICETYPES):
        return False
    return any(_TRIGGER_VARIABLE.search(n) for n in names)


def python_type(row: Mapping[str, Any]) -> type | None:
    """The ophyd datatype for a DB variable row, or ``None`` for a non-scalar."""
    effective = effective_vartype(row.get("variabletype"), row.get("choices"))
    if not is_scalar_vartype(effective):
        return None
    return _DTYPE_TO_PYTHON[VARTYPE_TO_DTYPE.get(effective, "float")]


# -------------------------------------------------------------------- roster
def motor_targets(catalog: Mapping[str, Any]) -> set[str]:
    """The ``"Device:Variable"`` targets a scan-variable catalog declares ``kind: motor``.

    *catalog* is the catalog's ``variables`` mapping.  Plain entries only —
    a pseudo's components take whatever the namespace bound for them
    (per-component kind is a later addition).  Lower-cased, the spelling
    :meth:`GeecsNamespace._movable` compares against.
    """
    return {
        str(spec.target).lower()
        for spec in catalog.values()
        if getattr(spec, "kind", None) == "motor" and getattr(spec, "target", None)
    }


@dataclass(frozen=True)
class DeviceRoster:
    """What the GEECS DB says about one experiment's devices.

    ``variables``: ``{device: [row, ...]}`` in the
    ``GeecsDb.get_experiment_device_variables`` shape (``name``, ``settable``,
    ``variabletype``, ``choices``, ``tolerance`` …).  ``types``: device →
    devicetype.  ``subscribed``: device → the ``get='yes'`` variables (what
    ``read()`` returns).  ``served``: device → the gateway's served set;
    ``None`` means "compute it from the rows" (:func:`served_variables`,
    without the endpoint filter).  ``triggered``: explicit per-device
    overrides of :func:`looks_triggerable`.  ``endpoints``: device → the GEECS endpoint
    IP (the camera server that would serve its file plugin).
    ``command_ports``: device → its GEECS command port (where the device
    acknowledges a scan-mode ``ScanStart``; ``devices/scan_mode.py``).
    """

    experiment: str
    variables: Mapping[str, list[Mapping[str, Any]]]
    types: Mapping[str, str] = field(default_factory=dict)
    subscribed: Mapping[str, list[str]] = field(default_factory=dict)
    served: Mapping[str, set[str]] | None = None
    triggered: Mapping[str, bool] = field(default_factory=dict)
    endpoints: Mapping[str, str] = field(default_factory=dict)
    command_ports: Mapping[str, int] = field(default_factory=dict)

    @property
    def device_endpoints(self) -> dict[str, tuple[str, int]]:
        """Device → ``(ip, command port)`` for every device with both known."""
        return {
            device: (ip, self.command_ports[device])
            for device, ip in self.endpoints.items()
            if device in self.command_ports
        }

    @classmethod
    def from_geecs_db(
        cls, experiment: str, *, geecs_db: Any | None = None
    ) -> DeviceRoster:
        """Load the roster, each DB query once.

        Raises :class:`GeecsConfigurationError` on any DB failure — see the
        module docstring for why this is loud rather than empty.
        """
        if geecs_db is None:
            try:
                from geecs_core.db.geecs_db import GeecsDb as geecs_db
            except Exception as exc:  # pragma: no cover - environment-dependent
                raise GeecsConfigurationError(
                    "device namespace: geecs_core (the GEECS DB client) is not "
                    "importable — install GEECS-Core or build from a DeviceRoster"
                ) from exc
        try:
            variables = geecs_db.get_experiment_device_variables(experiment)
            subscribed = geecs_db.get_subscribed_variables(experiment)
            endpoints = geecs_db.get_experiment_devices(experiment)
        except Exception as exc:
            raise GeecsConfigurationError(
                f"device namespace: could not load the {experiment!r} device "
                f"roster from the GEECS DB ({type(exc).__name__}: {exc}). The "
                "worker cannot register devices without it — check the DB "
                "configuration ([Database] in config.ini) and connectivity."
            ) from exc
        served = served_variables(variables, subscribed, devices=endpoints)
        return cls(
            experiment=experiment,
            variables=variables,
            types=GeecsDbDeviceTypes(experiment, db=geecs_db).by_device(),
            subscribed=subscribed,
            served={d: {sv.name for sv in vs} for d, vs in served.items()},
            endpoints={device: ip for device, (ip, _port) in endpoints.items()},
            command_ports={
                device: int(port) for device, (_ip, port) in endpoints.items()
            },
        )

    def served_for(self, device: str) -> set[str]:
        """The served variable names for *device* (lower-cased)."""
        served = self.served
        if served is None:
            rows = {device: self.variables.get(device, [])}
            computed = served_variables(rows, self.subscribed).get(device, ())
            return {sv.name.lower() for sv in computed}
        return {v.lower() for v in served.get(device, ())}


# ----------------------------------------------------------------- namespace
_HOSTS_FROM_CONFIG = object()


def _setpoint_device(
    device: str, prefix: str, entry: SetpointDevice, name: str
) -> NativeSetpointDevice:
    """A ``setpoint_device`` entry's noun: each settable written, and its set tolerance read, where the family's one rule says."""
    family = load_families().get(entry.family_template)
    try:
        if family is None:
            raise ValueError(f"family {entry.family_template!r} is not installed")
        setpoints = entry.setpoint_records(family)
        tolerances = entry.tolerance_records(family)
    except ValueError as exc:  # validated against the installed families: not expected
        raise GeecsConfigurationError(f"device namespace: {device}: {exc}") from exc
    return NativeSetpointDevice(
        device,
        prefix,
        entry.settables,
        setpoints=setpoints,
        tolerances=tolerances,
        readbacks=entry.readbacks,
        status=entry.status,
        name=name,
    )


class GeecsNamespace:
    """The experiment's devices as ophyd-async objects, addressable by name.

    Parameters
    ----------
    roster :
        What the DB says.
    path_provider :
        The run-scoped provider every file-writing detector shares (the
        claim preprocessor points it at each run's folder).
    file_plugin_hosts :
        Camera-server IPs whose gateway serves the file plugin: a
        triggerable device with an image-typed variable on one of them is
        plugin-backed (``GeecsHdfDataLogic`` over the plugin's PVs); the
        same device elsewhere keeps LabVIEW-native saving.  Defaults to
        ``config.ini [pva] file_plugin_addr_list``; absent or ``None``
        means no host (opt-in per box).
    drain_offsets :
        Ophyd object name → that device's measured edge-to-stamp latency in
        seconds (the experiment's ``shot_offsets.yaml``, written by the
        ``measure_shot_offsets`` plan).  Seeded into each
        detector's ``drain_offset`` config signal at construction, so it
        rides in every descriptor and the s-file join corrects by it.  A
        device the mapping does not name keeps ``0.0``.  Read once at build: a
        re-measurement reaches the worker when its environment is reopened.
    motor_targets :
        ``"Device:Variable"`` targets the scan-variable catalog declares
        ``kind: motor`` (:func:`motor_targets`): each binds a ``CaMotor``
        even where the DB tolerance is ``0``/NULL — with the class default
        tolerance and a WARNING naming the DB row to curate.  The
        catalog never *downgrades*: a DB tolerance still binds a motor.
    native_devices :
        The experiment's native device registry (``native_devices.yaml``,
        ``ConfigsRepoResolver.resolve_native_devices``): per entry, by its
        kind, a :class:`~geecs_bluesky.devices.native.NativeCamera`
        (``aravis_camera``) or a
        :class:`~geecs_bluesky.devices.native.NativeArrayDetector`
        (``array_detector``, a scope behind its contract) or a
        :class:`~geecs_bluesky.devices.native_motor.NativeMotor`
        (``epics_motor``: one stock motor record per axis, each a Movable
        child ``Device.axis``) or a
        :class:`~geecs_bluesky.devices.native_setpoint.NativeSetpointDevice`
        (``setpoint_device``: each settable a Movable child
        ``Device.record`` confirmed on its readback) or a
        :class:`~geecs_bluesky.devices.native_setpoint.NativeSensor`
        (``sensor``: its readbacks, row columns, nothing settable).  A name that is also a
        DB roster device raises — one owner per device.
    """

    def __init__(
        self,
        roster: DeviceRoster,
        *,
        path_provider: PathProvider | None = None,
        file_plugin_hosts: set[str] | None | object = _HOSTS_FROM_CONFIG,
        drain_offsets: Mapping[str, float] | None = None,
        motor_targets: Iterable[str] | None = None,
        native_devices: NativeDevices | None = None,
    ) -> None:
        self.experiment = roster.experiment
        self.roster = roster
        self._path_provider = path_provider
        self._motor_targets: set[str] = {t.lower() for t in (motor_targets or ())}
        self._bound_motors: set[str] = set()  # "device:variable" bound as CaMotor
        hosts = (
            _hosts_from_config()
            if file_plugin_hosts is _HOSTS_FROM_CONFIG
            else file_plugin_hosts
        )
        self._file_plugin_hosts: set[str] = set(hosts or ())
        self._drain_offsets: dict[str, float] = {
            str(k): float(v) for k, v in (drain_offsets or {}).items()
        }
        self._devices: dict[str, Any] = {}
        self._witnesses: dict[str, Witness] = {}  # trigger domain → its witness
        self._by_geecs_name: dict[str, Any] = {}
        self._attrs: dict[str, dict[str, str]] = {}  # ns name → {lower var → attr}
        skipped: list[str] = []
        for device, rows in roster.variables.items():
            built = self._build(device, rows, roster)
            if built is None:
                skipped.append(device)
                continue
            ns_name, dev = built
            clash = self._devices.get(ns_name)
            if clash is not None:
                raise GeecsConfigurationError(
                    f"device namespace: GEECS devices {clash._geecs_device_name!r} "
                    f"and {device!r} both normalise to the name {ns_name!r}"
                )
            self._devices[ns_name] = dev
            self._by_geecs_name[device.lower()] = dev
        natives = self._add_native_devices(native_devices) if native_devices else []
        detectors = [d for d in self._devices.values() if isinstance(d, GeecsDetector)]
        plugin = sorted(d._geecs_device_name for d in detectors if d.plugin_backed)
        saving = sorted(
            d._geecs_device_name
            for d in detectors
            if d.native_save and not d.plugin_backed
        )
        logger.info(
            "device namespace: %d device(s) registered for %s (%d detectors, "
            "%d on the file plugin: %s; %d with native saving: %s)",
            len(self._devices),
            roster.experiment,
            len(detectors),
            len(plugin),
            ", ".join(plugin) or "none",
            len(saving),
            ", ".join(saving) or "none",
        )
        if skipped:
            logger.info(
                "device namespace: %d device(s) without served scalars not registered: %s",
                len(skipped),
                ", ".join(sorted(skipped)),
            )
        self._log_drain_offsets(
            [*detectors, *(n for n in natives if isinstance(n, NativeAreaDetector))]
        )
        self._log_unhonoured_motor_targets()

    def _log_unhonoured_motor_targets(self) -> None:
        """Warn about catalog ``kind: motor`` targets no motor was bound for.

        Same reason as the drain offsets: the failure is silent downstream —
        a target the gateway does not serve, a typo, a non-numeric or
        read-only row — scans as whatever was bound (or refuses at
        preflight) while the operator assumes the catalog's word was kept.
        """
        unhonoured = sorted(self._motor_targets - self._bound_motors)
        if unhonoured:
            logger.warning(
                "device namespace: %d catalog 'kind: motor' target(s) bound no "
                "motor (not served, not settable, not numeric, or misspelled): %s",
                len(unhonoured),
                ", ".join(unhonoured),
            )

    def _log_drain_offsets(self, detectors: Sequence[Any]) -> None:
        """Say what the calibration did — including the names it could not place.

        An offset naming a device this namespace does not build is a *stale
        calibration*: a renamed or retired camera, or a document measured
        against another experiment.  It is warned about rather than ignored
        because the failure it causes downstream is silent — the device it
        meant to correct is simply left at ``0.0`` and its rows misjoin at a
        tight rep rate.
        """
        if not self._drain_offsets:
            logger.info(
                "device namespace: no measured drain offsets (every device at "
                "0.0) — run the measure_shot_offsets plan to calibrate"
            )
            return
        applied = {
            d.name: self._drain_offsets[d.name]
            for d in detectors
            if d.name in self._drain_offsets
        }
        logger.info(
            "device namespace: drain offsets applied to %d detector(s): %s",
            len(applied),
            ", ".join(f"{n} {v * 1e3:+.1f} ms" for n, v in sorted(applied.items()))
            or "none",
        )
        unplaced = sorted(set(self._drain_offsets) - {d.name for d in detectors})
        if unplaced:
            logger.warning(
                "device namespace: %d measured drain offset(s) name no detector "
                "in this namespace and were NOT applied: %s — the calibration "
                "is stale (renamed or retired device), re-run "
                "measure_shot_offsets",
                len(unplaced),
                ", ".join(unplaced),
            )

    @classmethod
    def from_experiment(
        cls,
        experiment: str,
        *,
        geecs_db: Any | None = None,
        path_provider: PathProvider | None = None,
        file_plugin_hosts: set[str] | None | object = _HOSTS_FROM_CONFIG,
        drain_offsets: Mapping[str, float] | None = None,
        motor_targets: Iterable[str] | None = None,
        native_devices: NativeDevices | None = None,
    ) -> GeecsNamespace:
        """Build from the GEECS DB (loud on failure)."""
        return cls(
            DeviceRoster.from_geecs_db(experiment, geecs_db=geecs_db),
            path_provider=path_provider,
            file_plugin_hosts=file_plugin_hosts,
            drain_offsets=drain_offsets,
            motor_targets=motor_targets,
            native_devices=native_devices,
        )

    def _add_native_devices(self, registry: NativeDevices) -> list[Any]:
        """One noun per registry entry, by kind; a DB-owned name refuses to open.

        Names are compared after :func:`safe_name` — the normalization both
        the PV prefix and the event keys use — so a registry entry differing
        from a roster device only in case or punctuation is the same device.
        """
        owners = {safe_name(d): d for d in self.roster.variables}
        built: list[Any] = []
        for device, entry in registry.devices.items():
            owner = owners.get(safe_name(device))
            if owner is not None:
                raise GeecsConfigurationError(
                    f"device namespace: {device!r} is in native_devices.yaml and "
                    f"{owner!r} is an enabled GEECS DB device of {self.experiment!r} "
                    "— one owner per device: disable it in the DB or drop it "
                    "from the registry"
                )
            twin = next((c for c in built if c.name == safe_name(device)), None)
            if twin is not None:
                raise GeecsConfigurationError(
                    f"device namespace: native devices {twin._geecs_device_name!r} "
                    f"and {device!r} both normalise to {safe_name(device)!r}"
                )
            name = safe_name(device)
            prefix = native_device_prefix(self.experiment, device)
            dev, attrs = self._native_noun(device, entry, name, prefix)
            dev._geecs_namespace_member = True  # connect_on_demand's marker
            self._devices[identifier_name(device)] = dev
            self._by_geecs_name[device.lower()] = dev
            self._attrs[name] = attrs  # a camera has no scalar children
            built.append(dev)
        if built:
            cameras = [d for d in built if isinstance(d, NativeCamera)]
            scopes = [d for d in built if isinstance(d, NativeArrayDetector)]
            motors = [d for d in built if isinstance(d, NativeMotor)]
            sensors = [d for d in built if isinstance(d, NativeSensor)]
            supplies = [
                d
                for d in built
                if isinstance(d, NativeSetpointDevice)
                and not isinstance(d, NativeSensor)
            ]
            logger.info(
                "device namespace: %d native EPICS camera(s): %s; %d array "
                "detector(s): %s; %d positioner(s): %s; %d setpoint device(s): %s; "
                "%d sensor(s): %s",
                len(cameras),
                ", ".join(c._geecs_device_name for c in cameras) or "none",
                len(scopes),
                ", ".join(
                    f"{d._geecs_device_name} ({d.trigger_source.value})" for d in scopes
                )
                or "none",
                len(motors),
                ", ".join(
                    f"{m._geecs_device_name} ({', '.join(a._variable for a in m.axes)})"
                    for m in motors
                )
                or "none",
                len(supplies),
                ", ".join(
                    f"{d._geecs_device_name} "
                    f"({', '.join(c._variable for c in d.settables)})"
                    for d in supplies
                )
                or "none",
                len(sensors),
                ", ".join(
                    f"{d._geecs_device_name} ({', '.join(d._readbacks)})"
                    for d in sensors
                )
                or "none",
            )
        return built

    def _native_noun(
        self, device: str, entry: Any, name: str, prefix: str
    ) -> tuple[Any, dict[str, str]]:
        """One registry entry's noun by kind, and its lookups (lower name → attribute)."""
        dev: Any
        attrs: dict[str, str] = {}
        if isinstance(entry, EpicsMotor):
            dev = NativeMotor(device, prefix, entry.axes, name=name)
            for axis in entry.axes:
                attr = settable_attribute(axis)  # the Movable child
                attrs[axis.lower()] = attr
                attrs[attr.lower()] = attr
                # A catalog ``kind: motor`` opt-in on a native axis is
                # redundant, never unhonoured.
                self._bound_motors.add(f"{device}:{axis}".lower())
        elif isinstance(entry, (SetpointDevice, SensorEntry)):
            dev, attrs = self._records_noun(device, entry, name, prefix)
        elif isinstance(entry, WitnessEntry):  # one per domain: the schema's rule
            count, epoch = entry.records(load_families()[entry.family_template])
            dev = Witness(
                device,
                prefix,
                count_record=count,
                epoch_record=epoch,
                domain=entry.domain,
                name=name,
            )
            self._witnesses[entry.domain] = dev
            if entry.domain != "main":
                logger.warning(
                    "device namespace: witness %s counts domain %r — strict runs "
                    "record only the 'main' domain's witness",
                    device,
                    entry.domain,
                )
        elif isinstance(entry, (AravisCamera, ArrayDetector)):
            dev = self._native_detector(device, entry, name, prefix)
        else:  # a kind the schema knows and this namespace does not build yet
            raise GeecsConfigurationError(
                f"device namespace: {device!r} is a native {entry.kind!r}, a "
                "kind this worker does not build — drop it from "
                "native_devices.yaml until its noun lands"
            )
        return dev, attrs

    def _records_noun(
        self, device: str, entry: SetpointDevice | SensorEntry, name: str, prefix: str
    ) -> tuple[NativeSetpointDevice, dict[str, str]]:
        """A setpoint device's or a sensor's noun, and its records' lookups: each settable's child, each readback's column."""
        if isinstance(entry, SensorEntry):
            dev: NativeSetpointDevice = NativeSensor(
                device, prefix, entry.readbacks, name=name
            )
            settables: list[str] = []
        else:
            dev = _setpoint_device(device, prefix, entry, name)
            settables = list(entry.settables)
        attrs: dict[str, str] = {}
        for record in [*settables, *entry.readbacks]:
            attr = settable_attribute(record)  # the child or the column
            attrs[record.lower()] = attr
            attrs[attr.lower()] = attr
        for record in settables:
            # Confirmed on its readback: a catalog ``kind: motor`` opt-in is
            # redundant, never unhonoured.  An open-loop one confirms nothing,
            # so such an opt-in on it is not honoured (and warned as one).
            if isinstance(entry, SetpointDevice) and entry.settables[record].open_loop:
                continue
            self._bound_motors.add(f"{device}:{record}".lower())
        return dev, attrs

    def _native_detector(
        self, device: str, entry: AravisCamera | ArrayDetector, name: str, prefix: str
    ) -> NativeAreaDetector:
        """A camera or scope entry's detector, its stack in the run's folder."""
        offset = self._drain_offsets.get(name, 0.0)
        if isinstance(entry, AravisCamera):
            return NativeCamera(
                device,
                prefix,
                trigger_source=NativeTriggerSource[entry.trigger_source.upper()],
                path_provider=self._native_path_provider(device, "camera"),
                name=name,
                drain_offset=offset,
            )
        if entry.family_template != "scope_contract":
            # The spectrometer contract's driver (SPEC1:) and trigger states
            # (Internal / External, no source) are not built.
            raise GeecsConfigurationError(
                f"device namespace: {device!r} is a native array detector on the "
                f"{entry.family_template!r} template; this worker builds only "
                "scope_contract's — drop it from native_devices.yaml until its "
                "template is built"
            )
        return NativeArrayDetector(
            device,
            prefix,
            trigger_source=ArrayTriggerSource(entry.trigger_source),
            path_provider=self._native_path_provider(device, "array detector"),
            name=name,
            drain_offset=offset,
        )

    def _native_path_provider(self, device: str, noun: str) -> PluginPathProvider:
        """Where a native detector's IOC writes its stack: the run's folder, as a POSIX path."""
        if self._path_provider is None:
            raise GeecsConfigurationError(
                f"device namespace: native {noun} {device!r} needs the run's "
                "path provider"
            )
        return PluginPathProvider(
            self._path_provider,
            device,
            plugin_path=native_ioc_save_path,
            path_type=PurePosixPath,
        )

    # ------------------------------------------------------------------ build
    def _build(  # noqa: C901, PLR0912
        self, device: str, rows: Sequence[Mapping[str, Any]], roster: DeviceRoster
    ) -> tuple[str, Any] | None:
        served = roster.served_for(device)
        candidates = served_variables(
            {device: rows}, {device: roster.subscribed.get(device, ())}
        )
        typed: dict[str, tuple[Mapping[str, Any], type]] = {}
        for sv in candidates.get(device, ()):
            if sv.name.lower() not in served or sv.name.lower() in _SYNTHESIZED:
                continue
            py = python_type(sv.row)
            if py is not None:
                typed[sv.name] = (sv.row, py)
        devicetype = roster.types.get(device, "")
        triggered = (
            bool(roster.triggered[device])
            if device in roster.triggered
            else looks_triggerable(rows, devicetype)
        )
        if not typed and not triggered:
            return None
        ns_name = identifier_name(device)
        ophyd_name = safe_name(device)  # event keys per EVENT_SCHEMA.md
        settable_names = {
            n.lower() for n, (row, _) in typed.items() if row.get("settable")
        }
        native_save = triggered and NATIVE_SAVE_VARIABLES <= settable_names
        if native_save:
            # The detector owns the saving controls, not the namespace.
            typed = {
                n: v for n, v in typed.items() if n.lower() not in NATIVE_SAVE_VARIABLES
            }
        settables = {
            n: (row, py) for n, (row, py) in typed.items() if row.get("settable")
        }
        # A GEECS name mangles into an attribute / event-column component
        # through safe_name — lowercased, runs of punctuation and whitespace
        # collapsed to one underscore — so 'Trigger'/'trigger' AND
        # 'Position.Axis 1'/'Position Axis 1' all land on one attribute.
        # Refuse rather than silently drop one, the way both gateways raise on
        # a PV-name collision after normalization (gateway.py, PVA server.py).
        by_lower: dict[str, str] = {}
        by_attr: dict[str, str] = {}
        for n in typed:
            attr = safe_name(n)
            if attr in by_attr:
                raise GeecsConfigurationError(
                    f"device namespace: {device}: variables {by_attr[attr]!r} and "
                    f"{n!r} both normalise to {attr!r}"
                )
            by_attr[attr] = n
            by_lower[n.lower()] = n
        # Readable columns: the subscribed list, minus settables (their
        # Movable child carries the readback) — the same subscribed list the
        # scan path's scalar policy resolves for a db_scalars save-set entry.
        readables = [
            by_lower[v.lower()]
            for v in roster.subscribed.get(device, ())
            if v.lower() in by_lower and by_lower[v.lower()] not in settables
        ]
        datatypes = {n: py for n, (_, py) in typed.items()}
        dev: Any
        if triggered:
            # Plugin-backed iff the devicetype's capture streams include a
            # served (image) variable and the device's camera server serves
            # the file plugin.  The LabVIEW-native path stays on beside it
            # (PNG dual-write).
            plugin_vars = (
                capture_streams(rows, devicetype, device)
                if self._path_provider is not None
                and roster.endpoints.get(device) in self._file_plugin_hosts
                else []
            )
            dev = GeecsDetector(
                device,
                readables,
                experiment=roster.experiment,
                name=ophyd_name,
                datatypes=datatypes,
                path_provider=self._path_provider if native_save else None,
                native_save=native_save,
                # One folder per stream: the primary keeps ``<device>/``,
                # a second stream gets ``<device>-<variable>/`` (two plugins
                # on one path would truncate each other's file).
                hdf_plugins=[
                    (
                        var,
                        PluginPathProvider(
                            self._path_provider,
                            device,
                            variable=None if index == 0 else var,
                        ),
                    )
                    for index, var in enumerate(plugin_vars)
                ],
                drain_offset=self._drain_offsets.get(ophyd_name, 0.0),
            )
        else:
            dev = CaSnapshotReadable(
                device,
                readables,
                experiment=roster.experiment,
                name=ophyd_name,
                datatypes=datatypes,
            )
        dev._geecs_namespace_member = True  # connect_on_demand's marker
        attrs: dict[str, str] = {safe_name(v).lower(): safe_name(v) for v in readables}
        for var, (row, py) in settables.items():
            attr = self._attribute_for(dev, var)
            if attr.lower() in attrs.values() or attr.lower() in attrs:
                raise GeecsConfigurationError(
                    f"device namespace: {device}: variable {var!r} collides on "
                    f"attribute {attr!r}"
                )
            child = self._movable(device, var, row, py, roster.experiment)
            setattr(dev, attr, child)  # ophyd-async registers + names the child
            # The parent carries every child's "Device Variable" header too
            # (the scalar_headers preprocessor walks descendants anyway).
            dev._column_headers.update(child._column_headers)
            if var.lower() in {v.lower() for v in roster.subscribed.get(device, ())}:
                dev.add_readables([child])  # subscribed settable: log its readback
            attrs[var.lower()] = attr
            attrs[attr.lower()] = attr
        for var in readables:
            attrs[var.lower()] = safe_name(var)
        self._attrs[dev.name] = attrs  # keyed by the ophyd name variable() sees
        return ns_name, dev

    @staticmethod
    def _attribute_for(dev: Any, variable: str) -> str:
        """The attribute a settable binds to; a Bluesky/ophyd name gets a trailing ``_``.

        The Amp4 camera has a settable enum called ``trigger`` (external
        trigger on/off) — bound verbatim it would overwrite ``trigger()``.
        :func:`~geecs_bluesky.utils.settable_attribute` is the rule (a frozen
        set of the detector class's names, pinned by a test, so the client
        seam spells the same attribute).  A name already bound to a *child* of this
        device (a readable signal, ``acq_timestamp``, ``connected_status``) is
        a real collision and raises rather than being renamed (review N1).
        """
        attr = settable_attribute(variable)  # the shared rule (utils)
        existing = getattr(dev, attr, None)
        if isinstance(existing, Device):
            raise GeecsConfigurationError(
                f"device namespace: {dev._geecs_device_name}: settable {variable!r} "
                f"collides with the child already bound as {attr!r}"
            )
        if existing is not None:
            return attr + "_"
        return attr

    def _movable(
        self, device: str, var: str, row: Mapping[str, Any], py: type, experiment: str
    ) -> Any:
        """One served settable → ``CaMotor`` (DB tolerance or catalog opt-in) or ``CaSettable``."""
        tolerance = row.get("tolerance")
        if py is float and has_set_tolerance(tolerance):
            # A positive DB tolerance means "confirm the readback converged";
            # the gateway gives the same variables its long set ceiling.
            self._bound_motors.add(f"{device}:{var}".lower())
            return CaMotor(
                device, var, experiment=experiment, tolerance=float(tolerance)
            )
        if py is float and f"{device}:{var}".lower() in self._motor_targets:
            # The catalog says this is a real positioner but the DB carries
            # no tolerance to confirm with: confirm within the class
            # default and say which row to curate.
            logger.warning(
                "device namespace: %s:%s is a catalog 'kind: motor' but its DB "
                "tolerance is %s — bound as a motor with the default tolerance "
                "%g (set the DB tolerance to make it the device's own; until "
                "then the gateway waits only its plain set ceiling for a reply)",
                device,
                var,
                tolerance,
                DEFAULT_TOLERANCE,
            )
            self._bound_motors.add(f"{device}:{var}".lower())
            return CaMotor(
                device, var, experiment=experiment, tolerance=DEFAULT_TOLERANCE
            )
        # 0 / NULL and not opted in → a plain setpoint: many numeric settables
        # (exposure, command-like values) never echo within a tolerance.
        return CaSettable(device, var, experiment=experiment, datatype=py)

    # -------------------------------------------------------------- pseudos
    def add_pseudos(self, catalog: Mapping[str, Any]) -> list[str]:
        """Bind every ``kind: pseudo`` entry of *catalog* as a namespace noun.

        *catalog* is the scan-variable catalog's ``variables`` mapping
        (friendly name → spec).  Each pseudo is built by
        :func:`~geecs_bluesky.devices.ca.pseudo.build_pseudo` over the
        Movable children this namespace already holds for its targets,
        with each target's DB tolerance as its agreement tolerance, and
        bound under :func:`identifier_name` of the friendly name.

        Returns the bindings made.  **An entry that cannot be built is
        logged at ERROR and skipped** — a formula that does not compile, a
        target the gateway does not serve, a name that collides with a
        device — so one bad catalog line never keeps the worker from
        opening; the submit preflight then reports the missing reference
        before anything is claimed.  Plain entries are ignored here (they
        expand to the device children directly).
        """
        bound: list[str] = []
        reserved = {*GEECS_PLAN_NAMES, "RE"}  # the profile binds these after us
        for friendly, spec in catalog.items():
            if getattr(spec, "kind", None) != "pseudo":
                continue
            ns_name = identifier_name(friendly)
            try:
                if ns_name in reserved:
                    raise GeecsConfigurationError(
                        f"the name {ns_name!r} is a plan name (or the RunEngine) "
                        "in the worker namespace — rename the catalog entry"
                    )
                # Case-insensitively, like the lookups: a key differing from a
                # device only by case would share its ophyd name and event keys.
                clash = self._devices.get(ns_name) or self._by_geecs_name.get(
                    friendly.lower()
                )
                if clash is None:
                    clash = next(
                        (
                            d
                            for d in self._devices.values()
                            if d.name == safe_name(friendly)
                        ),
                        None,
                    )
                if clash is not None:
                    raise GeecsConfigurationError(
                        f"the name {friendly!r} is already bound to "
                        f"{clash._geecs_device_name!r}"
                    )
                pseudo = build_pseudo(
                    friendly, spec, self._settable_for, tolerance=self._db_tolerance
                )
            except (GeecsConfigurationError, TypeError, ValueError) as exc:
                # TypeError/ValueError: the derived-signal factory refusing a
                # non-float component (an enum settable in a pseudo).
                logger.error(  # noqa: TRY400 — expected refusal, short
                    "device namespace: pseudo scan variable %r not registered: %s",
                    friendly,
                    exc,
                )
                continue
            pseudo._geecs_device_name = friendly  # the lookup/clash vocabulary
            pseudo._geecs_namespace_member = True  # connect_on_demand's marker
            self._devices[ns_name] = pseudo
            self._by_geecs_name[friendly.lower()] = pseudo
            bound.append(ns_name)
        if bound:
            logger.info(
                "device namespace: %d pseudo scan variable(s) registered: %s",
                len(bound),
                ", ".join(bound),
            )
        return bound

    def _settable_for(self, target: str) -> Any:
        """The Movable child for a ``"Device:Variable"`` pseudo target (loud when absent)."""
        device, _, variable = target.partition(":")
        return self.get_settable(device, variable)

    def _db_tolerance(self, target: str) -> float | None:
        """The DB ``tolerance`` of a ``"Device:Variable"`` target (``None`` when unset).

        Read from the roster row on purpose, not from the bound child's
        ``_tolerance``: a catalog ``kind: motor`` opt-in binds a ``CaMotor``
        with the class default where the DB says 0, and the pseudo's
        agreement fallback must stay the DB fact, not inherit that guess.
        """
        device, _, variable = target.partition(":")
        for dev, rows in self.roster.variables.items():
            if dev.lower() != device.lower():
                continue
            for row in rows:
                if str(row["name"]).lower() == variable.lower():
                    tolerance = row.get("tolerance")
                    return None if tolerance is None else float(tolerance)
        return None

    # ---------------------------------------------------------------- lookups
    @property
    def devices(self) -> Mapping[str, Any]:
        """Namespace name → device, in roster order."""
        return self._devices

    def __len__(self) -> int:
        """The number of registered devices."""
        return len(self._devices)

    def __iter__(self) -> Iterator[Any]:
        """Iterate the devices in roster order."""
        return iter(self._devices.values())

    def __contains__(self, name: object) -> bool:
        """Whether *name* (GEECS or namespace spelling) is a registered device."""
        return isinstance(name, str) and self._lookup(name) is not None

    def __getitem__(self, name: str) -> Any:
        """The device for *name* (GEECS or namespace spelling); ``KeyError`` if absent."""
        dev = self._lookup(name)
        if dev is None:
            raise KeyError(
                f"device namespace: no device {name!r} in {self.experiment!r} "
                f"({len(self._devices)} registered)"
            )
        return dev

    def _lookup(self, name: str) -> Any | None:
        return self._devices.get(name) or self._by_geecs_name.get(name.lower())

    def variable(self, device: str, variable: str) -> Any:
        """The child for a variable: the Movable for a settable, the signal otherwise."""
        dev = self[device]
        attrs = self._attrs[dev.name]
        try:
            return getattr(dev, attrs[variable.lower()])
        except KeyError:
            raise KeyError(
                f"device namespace: {dev._geecs_device_name}: no served scalar "
                f"variable {variable!r}"
            ) from None

    def resolve(self, target: str) -> Any:
        """The object for ``"Device"`` or ``"Device:Variable"`` (either spelling)."""
        device, sep, variable = target.partition(":")
        return self.variable(device, variable) if sep else self[device]

    # apply_setup's SettableFactory (plans/apply_setup.py): a setup
    # step's (device, variable) is the child the namespace already
    # built — the Movable for a settable, the readback signal otherwise.
    def get_settable(self, device: str, variable: str) -> Movable:
        """The Movable child for a ``set`` step; loud when the variable is read-only."""
        owner = self._lookup(device)
        if variable.lower() in NATIVE_SAVE_VARIABLES and getattr(
            owner, "native_save", False
        ):
            raise GeecsConfigurationError(
                f"device namespace: {device}:{variable} is owned by the detector's "
                "native saving (opened and closed by the run) — not settable "
                "from a setup"
            )
        child = self._child_for_step(device, variable)
        if not isinstance(child, Movable):
            raise GeecsConfigurationError(
                f"device namespace: {device}:{variable} is not settable (the "
                "gateway serves it read-only) — a setup cannot set it"
            )
        return child

    def get_readable(self, device: str, variable: str) -> Readable:
        """The readable for a ``check`` step: a settable's child, else its signal."""
        return self._child_for_step(device, variable)

    def _child_for_step(self, device: str, variable: str) -> Any:
        try:
            return self.variable(device, variable)
        except KeyError as exc:
            raise GeecsConfigurationError(str(exc.args[0])) from None

    def column_aliases(self) -> dict[str, str]:
        """``"Device Variable"`` → the DB's alias, for every variable that has one.

        The s-file names such a column ``Device Variable Alias:<alias>``, as
        Master Control does (:func:`~geecs_bluesky.preprocessors.scalar_headers`).
        """
        return {
            f"{device} {row['name']}": alias
            for device, rows in self.roster.variables.items()
            for row in rows
            # Whitespace folded: a tab or newline would break the s-file's
            # header line.
            if (alias := " ".join(str(row.get("alias") or "").split()))
        }

    def telemetry(self) -> list[Any]:
        """Every subscribed scalar of the experiment, readable without a trigger.

        The background telemetry's candidates
        (:class:`~geecs_bluesky.devices.background.BackgroundSnapshot`): each
        scalar-only device whole, and each detector's scalar **signals**
        individually — a detector itself is ``Triggerable`` and a read of it
        would wait for a shot that ARMED never delivers.  Which of them a
        run reads is decided per run: the run's own devices are left to the
        row.
        """
        objects: list[Any] = []
        for dev in self._devices.values():
            if isinstance(dev, GeecsDetector):
                objects.extend(dev._scalar_signals())
            elif isinstance(dev, (CaPseudoPositioner, NativeAreaDetector, Witness)):
                # a pseudo derives from components the baseline already
                # carries; a native detector has no scalars and reads only per
                # shot; a witness is read by the strict shot alone
                continue
            else:
                # a scalar-only device, or a native positioner (its axes'
                # readbacks: a read costs no shot)
                objects.append(dev)
        return objects

    def witnesses(self) -> dict[str, Witness]:
        """The registry's witnesses, by the trigger domain each counts."""
        return dict(self._witnesses)

    # ----------------------------------------------------------------- export
    def export_into(self, namespace: dict[str, Any]) -> list[str]:
        """Bind every device into *namespace* (a module's ``globals()``).

        Returns the bound names, for the profile's ``__all__``.  Refuses to
        overwrite an existing binding — a device named like a plan or the
        RunEngine would silently shadow it otherwise.
        """
        clashes = [n for n in self._devices if n in namespace]
        if clashes:
            raise GeecsConfigurationError(
                "device namespace: these device names already exist in the "
                f"startup namespace and would shadow them: {', '.join(clashes)}"
            )
        namespace.update(self._devices)
        return list(self._devices)
