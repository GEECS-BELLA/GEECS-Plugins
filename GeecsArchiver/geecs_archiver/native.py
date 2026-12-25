"""The registry pass: the archive set of the devices native EPICS IOCs serve.

A migrated device is disabled in the GEECS DB, so the DB pass
(:func:`geecs_archiver.archive_set.derive_candidates`) never sees it.  This
pass reads the configs repository instead — ``native_devices.yaml`` (the
worker's registry, :class:`~geecs_schemas.NativeDevices`) and
``panel_devices.yaml`` (:class:`~geecs_schemas.PanelDevices`, the panel data)
— and the installed family files (:func:`~geecs_schemas.load_families`).
It never needs the DB: given the DB roster it also refuses doubled
ownership, without it it says it did not check.

Per device (``NATIVE_DEVICES.md`` §10; the join and the role rule are
:mod:`geecs_schemas.epics.archived`, which the scan worker reads too):

* the device's **family**: a registry device's ``family_template`` (its
  ``template``, else the kind's :data:`~geecs_schemas.REGISTRY_KIND_FAMILIES`
  default), which its ``panel_devices.yaml`` entry must name too — the rule
  GeecsCanopy's ``NativeSource`` applies; a bench device's panel ``family``;
* its **archived roles**: the family's ``archive: true`` roles, or — for a
  family that marks none — the kind's own rule (:func:`~geecs_schemas.epics.archived.default_archive_roles`);
  then the device's ``archive`` opt-ins added and ``no_archive`` /
  ``omit`` removed (``PanelDevice.resolve``);
* scalars only: never an array, an image, a command or a char-array text
  role, whatever a file says;
* a role whose record is its own write target (a motor's ``.VAL``, a
  supply's ``current:SP``) is a **setpoint**, under ``include_setpoints``;
  every other role is a readback (an ``_RBV`` of a setting, a bit, a
  switch);
* under ``include_status``: the kind's liveness record
  (:data:`LIVENESS_SUFFIXES`) and, once per IOC a device names (``ioc``),
  devIocStats' heartbeat (:func:`geecs_core.pv_naming.ioc_heartbeat_pv`) —
  the analogue of the gateway's ``cagateway:heartbeat``.

PV name = the device's prefix (:func:`geecs_core.pv_naming.native_device_prefix`,
or a bench device's own ``prefix``) + the role's suffix, per axis for a
per-axis family (``<prefix><axis><suffix>``).

Who is archived: every registry device, and every ``panel_devices.yaml``
device the DB does not own (a bench device whose DB twin is enabled is the
gateway's, and the DB pass has it).  A registry device the DB also owns is
a **conflict**: reported, and left to the DB pass — never archived twice.
A registry device the pass cannot resolve (panel data naming another
family or prefix than the registry's, a positioner without axes) is **unresolved**; both are drift,
never a silent drop.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

from geecs_core.pv_naming import (
    ioc_heartbeat_pv,
    native_device_prefix,
    normalize_component,
)
from geecs_schemas import (
    ArchivePolicy,
    FamilyFile,
    NativeDevices,
    PanelDevices,
    Role,
    role_pv,
)
from geecs_schemas.epics.archived import ServedDevice, served_devices

from geecs_archiver.archive_set import ArchiveCandidate, Kind

#: Per family kind: the records that say whether the IOC reaches the
#: hardware, archived under ``include_status`` like the gateway's
#: ``<device>:connected``.  The camera's is the asyn port's connection
#: (``NATIVE_DEVICES.md`` §3 "Liveness"), which its family file has no
#: role for; the scope contract's ``Connected_RBV`` is a role, archived by
#: its family.
LIVENESS_SUFFIXES: Mapping[str, tuple[str, ...]] = {
    "aravis_camera": ("cam1:AsynIO.CNCT",),
}


def role_kind(role: Role) -> Kind:
    """``setpoint`` for a role whose record is its own write target, else ``readback``."""
    return "setpoint" if role.write_suffix == role.suffix else "readback"


def role_dtype(role: Role) -> str:
    """The candidate's dtype, from the role's type."""
    if role.text is not None:
        return "string"
    if role.type == "enum":
        return "enum"
    if role.type in ("bit", "counter"):
        return "int"
    return "float"


@dataclass
class RegistryPass:
    """What the registry pass derived, and what it left out and why."""

    candidates: list[ArchiveCandidate] = field(default_factory=list)
    #: Registry devices the DB also owns (enabled): reported, left to the DB pass.
    conflicts: list[str] = field(default_factory=list)
    #: Registry devices the pass cannot archive (no family of their kind, no
    #: axes): drift, like a conflict — a migrated device must never drop silently.
    unresolved: list[str] = field(default_factory=list)
    #: Panel devices left out on purpose (a bench device the DB owns), or unresolvable.
    skipped: list[str] = field(default_factory=list)
    #: Whether the DB roster was consulted (``False``: ``--no-db``).
    db_checked: bool = True

    @property
    def drift(self) -> bool:
        """A registry device doubled with the DB or not archivable: the CLI exits 1."""
        return bool(self.conflicts or self.unresolved)


def _device_candidates(
    device: ServedDevice, policy: ArchivePolicy
) -> list[ArchiveCandidate]:
    """One device's candidates: its archived roles at every place each is served, then its kind's liveness record."""
    out: list[ArchiveCandidate] = []
    for axis, role in device.archived_places():
        kind = role_kind(role)
        if kind == "setpoint" and not policy.include_setpoints:
            continue
        out.append(
            ArchiveCandidate(
                role_pv(device.prefix, axis, role),
                device.name,
                f"{axis}:{role.name}" if axis else role.name,
                kind,
                role_dtype(role),
                "registry",
            )
        )
    if policy.include_status:
        out.extend(
            ArchiveCandidate(
                device.prefix + suffix,
                device.name,
                suffix,
                "status",
                "enum",
                "registry",
            )
            for suffix in LIVENESS_SUFFIXES.get(device.family.kind, ())
        )
    return out


def derive_native_candidates(
    experiment: str,
    registry: NativeDevices,
    panels: PanelDevices,
    *,
    policy: ArchivePolicy,
    db_devices: Collection[str] | None,
    families: Mapping[str, FamilyFile],
) -> RegistryPass:
    """Apply the per-kind rule to the registry and the panel data (no DB, no network).

    Parameters
    ----------
    experiment : str
        GEECS experiment name; the PV namespace prefix.
    registry : NativeDevices
        The experiment's ``native_devices.yaml`` (empty when absent).
    panels : PanelDevices
        The experiment's ``panel_devices.yaml`` (empty when absent).
    policy : ArchivePolicy
        The overlay: ``include_setpoints`` and ``include_status`` apply here;
        the ``exclude`` globs apply where both passes meet
        (:func:`~geecs_archiver.archive_set.derive_candidates`).
    db_devices : collection of str, optional
        The DB's enabled devices; ``None`` when the DB was not read.
    families : mapping
        The family files by template (:func:`~geecs_schemas.load_families`).

    Returns
    -------
    RegistryPass
        Candidates tagged ``source="registry"``, in device order, before the
        policy's ``exclude`` globs.
    """
    owned = (
        None
        if db_devices is None
        else {normalize_component(name): name for name in db_devices}
    )
    served = served_devices(
        registry,
        panels,
        prefix_of=lambda name: native_device_prefix(experiment, name),
        db_owner=lambda name: (owned or {}).get(normalize_component(name)),
        families=families,
    )
    out = RegistryPass(
        conflicts=[f"{why}; archived from the DB only" for why in served.conflicts],
        unresolved=served.unresolved,
        skipped=served.skipped,
        db_checked=owned is not None,
    )
    devices = served.devices
    for device in devices:
        out.candidates.extend(_device_candidates(device, policy))
    if policy.include_status:
        # One heartbeat per IOC, however many devices it serves.
        iocs = {
            d.entry.ioc.upper(): d.entry.ioc for d in devices if d.entry and d.entry.ioc
        }
        out.candidates.extend(
            ArchiveCandidate(
                ioc_heartbeat_pv(ioc), ioc, "HEARTBEAT", "status", "int", "registry"
            )
            for ioc in iocs.values()
        )
    return out
