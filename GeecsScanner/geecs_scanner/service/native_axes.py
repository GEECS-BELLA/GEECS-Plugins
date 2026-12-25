"""The native EPICS devices' scan axes: what a scan or a move may name on them.

A device served by its own IOC is scanned as the experiment's
``native_devices.yaml`` (GEECS-Schemas ``NativeDevices``) says, the document
the worker binds its axes from, so what is offered is what the worker binds.

Every record name comes from the device's family file (GEECS-Schemas, the
one home for device facts), never from a per-kind table here.  An axis's
**set role** is the family's setpoint role confirmed on a readback within
a set tolerance (a ``readback`` and a ``tolerance_by``): for a
``setpoint_device`` the role for each ``settables`` key
(:meth:`FamilyFile.setpoint_role_for`, the rule the registry validates
by), for an ``epics_motor`` — a per-axis family — its one such role, under
each axis.  So a supply's ``current`` is read back at ``current``; a motor
axis ``m1`` at ``m1.RBV``.
An open-loop settable (``confirm: none``) has no such role: its set role is
:meth:`FamilyFile.open_loop_role`, read back at the record it writes.
Cameras and witnesses have no axes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from geecs_core.exceptions import GeecsError

logger = logging.getLogger(__name__)

#: What an unreadable registry raises: the resolver's configuration error
#: (GEECS-Core's base), a file it cannot read, a document that does not validate.
REGISTRY_ERRORS = (GeecsError, OSError, ValueError)


@dataclass(frozen=True)
class NativeAxis:
    """One scan axis of a native device: the name a scan gives it, and the role a set of it writes."""

    device: str
    variable: str  #: a motor's axis, or a settable by its registry record
    axis: Optional[str]  #: the motor axis; ``None`` for a device without axes
    role: str
    readback_pv: str


def _set_role(family: Any, record: Optional[str]) -> Any:
    """The family's setpoint role confirmed on a readback within a tolerance: *record*'s, or a per-axis family's one."""
    if record is not None:
        return family.setpoint_role_for(record)
    roles = [
        r
        for r in family.roles
        if r.type == "setpoint" and r.readback and r.tolerance_by and not r.shared
    ]
    return roles[0] if len(roles) == 1 else None


def native_axes(registry: Any, experiment: str) -> list[NativeAxis]:
    """Every scan axis of the registry, in registry order (cameras and witnesses have none)."""
    from geecs_core.pv_naming import native_device_prefix
    from geecs_schemas import load_families, role_pv
    from geecs_schemas.epics import EpicsMotor, SetpointDevice

    families = load_families()
    axes: list[NativeAxis] = []
    for device, entry in registry.devices.items():
        if isinstance(entry, EpicsMotor):
            places = [(f"{axis}", axis, None) for axis in entry.axes]
        elif isinstance(entry, SetpointDevice):
            places = [("", record, record) for record in entry.settables]
        else:
            continue
        family = families.get(entry.family_template)
        prefix = native_device_prefix(experiment, device)
        for under, variable, record in places:
            role = _set_role(family, record) if family is not None else None
            readback = None if role is None else family.role(role.readback)
            if (
                role is None
                and family is not None
                and isinstance(entry, SetpointDevice)
                and entry.settables[variable].open_loop
            ):
                # Open loop: the settable is the setpoint record itself, which
                # no role reads back; its "readback" is the record written.
                role = readback = family.open_loop_role(record)
            if role is None:  # the registry validated against the same families
                logger.warning(
                    "native axes: %s:%s: family %r gives no set role; not listed",
                    device,
                    variable,
                    entry.family_template,
                )
                continue
            axes.append(
                NativeAxis(
                    device,
                    variable,
                    under or None,
                    role.name,
                    role_pv(prefix, under, readback),
                )
            )
    return axes
