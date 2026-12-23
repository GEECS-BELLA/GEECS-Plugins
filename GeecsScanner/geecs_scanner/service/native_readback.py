"""Which PV reads ``device:variable`` back when a native IOC serves the device.

A setup, the configurator's capture and the page name a native device's
variable several ways, and all of them read here:

- a scan axis, as the registry and the picker name it (``m1``, a supply's
  ``current``): the axis's readback, a motor's ``.RBV``;
- a family role (``exposure``), or an axis's role (``m1.val``): GEECS-Schemas'
  ``step_role``, the match Canopy's module writes a setup by. A role with a
  ``readback`` (a setpoint, an output's on/off request) reads at that role,
  never at the request record; any other at its own read record;
- a role by its record's own name (``enable_output``), which a GEECS variable
  often keeps when its device moves to an IOC. Read only: a setup's write
  takes role names alone.

A device either file names is native, whatever the GEECS DB still says of it
(the module's rule), so a name that is none of these is refused rather than
read at the gateway's PV.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from geecs_scanner.service.native_settables import REGISTRY_ERRORS, native_axes

logger = logging.getLogger(__name__)


class NoReadback(LookupError):
    """The device is native, and the variable names nothing on it that can be read back."""


class DeviceFiles:
    """The experiment's two device files, read per call; one that cannot be read keeps its last good copy.

    Parameters
    ----------
    resolver : ConfigsRepoResolver-like
        Its ``resolve_native_devices()`` and ``resolve_panel_devices()``; one
        without them (the demo's) has no native devices.
    """

    def __init__(self, resolver: Any) -> None:
        self._resolver = resolver
        self._kept: dict[str, Any] = {}  # Any: the document each verb resolves

    def read(self) -> tuple[Any, Any, list[str]]:
        """``(NativeDevices, PanelDevices, why)``: each ``None`` until a read of it succeeds; *why* names each file not read now."""
        (native, why), (panel, more) = self.native(), self.panel()
        return native, panel, [w for w in (why, more) if w]

    def native(self) -> tuple[Any, str]:
        """The ``NativeDevices``, as :meth:`document` answers."""
        return self.document("resolve_native_devices", "native device registry")

    def panel(self) -> tuple[Any, str]:
        """The ``PanelDevices``, as :meth:`document` answers."""
        return self.document("resolve_panel_devices", "panel devices")

    def document(self, verb: str, what: str) -> tuple[Any, str]:
        """The document the resolver's *verb* answers, else its last good copy (``None``: none yet), and why it was not read now."""
        read = getattr(self._resolver, verb, None)
        if read is None:
            return None, ""
        try:
            self._kept[verb] = read()
        except (*REGISTRY_ERRORS, RuntimeError) as exc:  # RuntimeError: no configs root
            logger.warning("%s not read: %s", what, exc)
            kept = "; its last good copy is used" if verb in self._kept else ""
            return self._kept.get(verb), f"{what}: {exc}{kept}"
        return self._kept[verb], ""


def device_prefix(
    experiment: str,
    name: str,
    panel: Any,  # Any: PanelDevices
) -> str:
    """A native device's PV prefix: its panel row's own (a bench device), else the derived one."""
    from geecs_core.pv_naming import native_device_prefix

    row = panel.devices.get(name)
    return (row and row.prefix) or native_device_prefix(experiment, name)


def readback_pv(
    prefix: str,
    axis: Optional[str],
    role: Any,  # Any: geecs_schemas.Role
    roles: Mapping[str, Any],
    axes: Sequence[str],
) -> str:
    """The PV that reads *role* back: its ``readback`` role's record (a request of any type), else its own.

    Raises
    ------
    NoReadback
        The role is no single value (an array, long text, a record never
        read), or *axis* is not how the device names it.
    """
    from geecs_schemas import role_pv

    if role.readback:
        role = roles.get(role.readback, role)
    if role.read_mode == "never" or role.type == "array" or role.text == "char_array":
        raise NoReadback(f"{role.name} is no single value to read back")
    if role.shared and axis is not None:
        raise NoReadback(f"{role.name} is the device's own and takes no axis")
    if axes and not role.shared and axis is None:
        raise NoReadback(f"{role.name} needs an axis of {list(axes)}")
    return role_pv(prefix, axis, role)


@dataclass(frozen=True)
class _Files:
    """The two device files as last read, and the registry's axes by casefolded name."""

    axes: dict[tuple[str, str], str] = field(default_factory=dict)
    native: Any = None  # Any: NativeDevices, None until a read succeeds
    panel: Any = None  # Any: PanelDevices, None until a read succeeds


class NativeReadbacks:
    """The readback PV of a native device's variable, from the experiment's device files.

    Parameters
    ----------
    resolver : ConfigsRepoResolver-like
        Its ``resolve_native_devices()`` and ``resolve_panel_devices()``; one
        without them (the demo's) has no native devices.
    experiment : str
        The PV prefix's experiment.
    """

    def __init__(self, resolver: Any, experiment: str) -> None:
        self._resolver = resolver
        self._experiment = experiment
        self._source = DeviceFiles(resolver)
        self._files = _Files()
        self._reading: Optional[asyncio.Task[None]] = None

    async def pv(self, device: str, variable: str) -> Optional[str]:
        """The PV to read, or ``None`` when the device is not native.

        Called on the app's loop. The files are read on a thread for every
        call, so a readback follows a registry change without waiting for a
        list request (a stale map would read a new motor axis at its bare
        record, the setpoint ``.VAL``); calls made together, a setup's diff,
        share one read. A file that cannot be read keeps its last good copy.

        Raises
        ------
        NoReadback
            The device is native, but *variable* names nothing readable on it.
        """
        if self._reading is None or self._reading.done():
            self._reading = asyncio.ensure_future(asyncio.to_thread(self._read))
        await asyncio.shield(self._reading)
        axis_pv = self._files.axes.get((device.casefold(), variable.casefold()))
        return axis_pv or self._role_pv(device, variable)

    def _read(self) -> None:
        native, panel, _why = self._source.read()
        axes = {
            (a.device.casefold(), a.variable.casefold()): a.readback_pv
            for a in (native_axes(native, self._experiment) if native else ())
        }
        self._files = _Files(axes, native, panel)

    def _role_pv(self, device: str, variable: str) -> Optional[str]:
        from geecs_schemas import NativeDevices, PanelDevices, load_families, step_role
        from geecs_schemas.screens import device_roles

        native = self._files.native or NativeDevices()
        panel = self._files.panel or PanelDevices()
        name = next(
            (
                n
                for n in (*native.devices, *panel.devices)
                if n.casefold() == device.casefold()
            ),
            None,
        )
        if name is None:
            return None
        try:
            _, roles, axes = device_roles(name, load_families(), panel, native)
        except KeyError as exc:  # the two files disagree, or give no axes
            raise NoReadback(str(exc.args[0])) from exc
        role, axis = step_role(variable, axes=axes, roles=list(roles.values()))
        if (
            role is None
        ):  # the record's own name, a GEECS variable's from before the move
            role = next((r for r in roles.values() if r.suffix.casefold() == variable.casefold()), None)  # fmt: skip
        if role is None:
            raise NoReadback(f"{name} has no role or axis {variable!r}")
        prefix = device_prefix(self._experiment, name, panel)
        try:
            return readback_pv(prefix, axis, role, roles, axes)
        except NoReadback as exc:
            raise NoReadback(f"{name}: {exc}") from exc
