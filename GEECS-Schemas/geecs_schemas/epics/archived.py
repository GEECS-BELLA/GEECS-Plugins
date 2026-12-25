"""Which of a native device's values are kept: the one rule the archiver and the scan worker share.

A GEECS DB device says what is logged in the DB's ``get`` column.  A native
device has no DB row; its family file's ``archive: true`` roles say it — or,
for a family marking none, the kind's own rule (:func:`default_archive_roles`)
— plus the device's ``archive`` and minus its ``no_archive`` and ``omit``
(``panel_devices.yaml``, ``PanelDevice.resolve``).  Scalars only.

- **The archiver** keeps every one (:func:`archived_roles`).
- **A scan** reads the numeric readbacks among them on every shot
  (:func:`read_every_shot`).

:func:`served_devices` joins the registry, the panel data and the family
files into the devices the rule applies to.  This package mints no PV prefix
and reads no DB: both are the caller's, passed in.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from geecs_schemas.epics import EpicsMotor, NativeDevice, NativeDevices
from geecs_schemas.epics.family import FamilyFile, Role, role_places, role_pv
from geecs_schemas.epics.panel_devices import PanelDevice, PanelDevices

#: Role types that are never CA scalars the appliance can keep.
UNARCHIVABLE_ROLE_TYPES: frozenset[str] = frozenset({"array", "image", "command"})

#: The motor record's fields archived when its family marks none.
_MOTOR_DEFAULT_SUFFIXES = frozenset({".RBV", ".VAL", ".DMOV", ".HLS", ".LLS"})
#: The run lock's record (geecs-epics ``run_lock.db``).
_RUN_LOCK_SUFFIX = "RUN:Lock"


def default_archive_roles(family: FamilyFile) -> set[str]:
    """The roles the per-kind rule archives, for a family whose file marks none.

    A motor: ``.RBV``, ``.VAL``, ``.DMOV`` and the limit switches.  A
    setpoint device or a sensor: its readbacks, setpoints and bits.  A detector (camera
    or scope): its settings' readbacks (the ``_RBV`` beside a written
    record) and the run lock.
    """
    if family.kind == "epics_motor":
        return {r.name for r in family.roles if r.suffix in _MOTOR_DEFAULT_SUFFIXES}
    if family.kind in ("setpoint_device", "sensor"):
        return {
            r.name for r in family.roles if r.type in ("readback", "setpoint", "bit")
        }
    return {
        r.name
        for r in family.roles
        if r.write is not None or r.suffix == _RUN_LOCK_SUFFIX
    }


def archived_roles(family: FamilyFile, entry: PanelDevice | None) -> list[Role]:
    """The device's roles the archiver takes: the family's (or the kind's) defaults, then the device's opt-ins and opt-outs."""
    if not any(role.archive for role in family.roles):
        defaults = default_archive_roles(family)
        family = family.model_copy(
            update={
                "roles": [
                    r.model_copy(update={"archive": r.name in defaults})
                    for r in family.roles
                ]
            }
        )
    roles = entry.resolve(family) if entry is not None else list(family.roles)
    return [r for r in roles if r.archive and is_archivable(r)]


def is_archivable(role: Role) -> bool:
    """Whether the appliance can keep the role: a scalar, never a char array."""
    return role.type not in UNARCHIVABLE_ROLE_TYPES and role.text != "char_array"


def read_every_shot(role: Role) -> bool:
    """Whether a scan reads the archived *role* on every shot: what the device reports, not what it is asked.

    A numeric role of type ``readback``, whatever it reads back (a current,
    a filter's position, a current limit, a HASO camera's region of interest);
    or a setpoint whose record is its own and which no readback reports (a
    DAQ's commanded output), the only word there is on that quantity — not a
    measurement but what the IOC last wrote, or its start value until it
    writes (the gas jet's 0 V, with no alarm).  Any other ``setpoint`` role
    (a camera's exposure among them), an enum and a bit are not.
    """
    if role.text is not None:
        return False
    if role.type == "readback":
        return True
    return (
        role.type == "setpoint"
        and role.readback is None
        and role.write_suffix == role.suffix
    )


@dataclass(frozen=True)
class ServedDevice:
    """One device a native IOC serves: its family as it has it, where its records are."""

    name: str
    entry: PanelDevice | None
    family: FamilyFile
    prefix: str
    axes: tuple[str, ...]

    def archived_places(self) -> list[tuple[str | None, Role]]:
        """Every (axis, archived role), in role order, a per-axis family's shared role once with no axis."""
        axes = self.axes if self.family.per_axis else ()
        return [
            place
            for role in archived_roles(self.family, self.entry)
            for place in role_places([role], axes)
        ]

    def shot_records(self) -> list[str]:
        """The records a scan reads on every shot (:func:`read_every_shot`), as named under the prefix."""
        return [
            role_pv("", axis, role)
            for axis, role in self.archived_places()
            if read_every_shot(role)
        ]


@dataclass
class ServedDevices:
    """The devices :func:`served_devices` joined, and what it left out and why."""

    devices: list[ServedDevice] = field(default_factory=list)
    #: Registry devices the DB also owns (enabled): one owner per device.
    conflicts: list[str] = field(default_factory=list)
    #: Registry devices that do not resolve (no family of their kind, no axes).
    unresolved: list[str] = field(default_factory=list)
    #: Panel devices left out on purpose (a bench device the DB owns), or unresolvable.
    skipped: list[str] = field(default_factory=list)


def _device(
    name: str,
    entry: PanelDevice | None,
    family: FamilyFile,
    prefix: str,
    axes: tuple[str, ...],
) -> ServedDevice | str:
    """The device, or why it is skipped (a per-axis family with no axes)."""
    if family.per_axis and not axes:
        return f"{name}: a {family.template} device names no axes"
    return ServedDevice(name, entry, family, prefix, axes)


def _registry_device(
    name: str,
    native: NativeDevice,
    entry: PanelDevice | None,
    derived: str,
    families: Mapping[str, FamilyFile],
) -> ServedDevice | str:
    """A ``native_devices.yaml`` device: its ``family_template``, which the panel data must match; the *derived* prefix."""
    template = native.family_template
    if entry is not None and entry.family != template:
        return (
            f"{name}: native_devices.yaml names family {template!r}, "
            f"panel_devices.yaml {entry.family!r} (one family per device)"
        )
    family = families.get(template)
    if family is None or not native.accepts_family_kind(family.kind):
        return f"{name}: no family {template!r} of a kind a {native.kind!r} entry takes"
    if entry is not None and entry.prefix not in (None, derived):
        return (
            f"{name}: panel_devices.yaml sets prefix {entry.prefix!r} on a "
            f"registry device, whose prefix is {derived!r}"
        )
    if isinstance(native, EpicsMotor):
        axes = tuple(native.axes)
    else:
        axes = tuple((entry.axes if entry is not None else None) or ())
    return _device(name, entry, family, derived, axes)


def _panel_device(
    name: str, entry: PanelDevice, derived: str, families: Mapping[str, FamilyFile]
) -> ServedDevice | str:
    """A ``panel_devices.yaml`` device the registry does not list: its own prefix, else the *derived* one."""
    family = families.get(entry.family)
    if family is None:
        return f"{name}: no family {entry.family!r}"
    return _device(
        name, entry, family, entry.prefix or derived, tuple(entry.axes or ())
    )


def served_devices(
    registry: NativeDevices,
    panels: PanelDevices,
    *,
    prefix_of: Callable[[str], str],
    db_owner: Callable[[str], str | None],
    families: Mapping[str, FamilyFile],
) -> ServedDevices:
    """Every device a native IOC serves: the registry's, then the panel data's the DB does not own.

    Parameters
    ----------
    registry : NativeDevices
        The experiment's ``native_devices.yaml``.
    panels : PanelDevices
        The experiment's ``panel_devices.yaml``.
    prefix_of : callable
        Device name → its derived PV prefix
        (``geecs_core.pv_naming.native_device_prefix``).
    db_owner : callable
        Device name → the enabled GEECS DB device it names, or ``None``.
    families : mapping
        The family files by template (:func:`~geecs_schemas.load_families`).
    """
    out = ServedDevices()
    for name, native in registry.devices.items():
        twin = db_owner(name)
        if twin is not None:
            out.conflicts.append(
                f"{name}: in native_devices.yaml and enabled in the GEECS DB as "
                f"{twin!r} — one owner per device"
            )
            continue
        device = _registry_device(
            name, native, panels.devices.get(name), prefix_of(name), families
        )
        if isinstance(device, str):
            out.unresolved.append(device)
        else:
            out.devices.append(device)
    for name, entry in panels.devices.items():
        if name in registry.devices:
            continue
        twin = db_owner(name)
        found = (
            f"{name}: a bench device the GEECS DB owns ({twin!r})"
            if twin is not None
            else _panel_device(name, entry, prefix_of(name), families)
        )
        if isinstance(found, str):
            out.skipped.append(found)
        else:
            out.devices.append(found)
    return out
