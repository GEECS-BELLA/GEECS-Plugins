"""PanelDevices — per-device panel data, one document per experiment (layer 0b of the web estate).

The configs repository's ``<experiment>/panel_devices.yaml``: for each
device a page is drawn for, the family (record template) it instantiates
and what differs from that family on this device — what the device is
(``description``), the operators' short names for its scan axes
(``aliases``), its own PV names for a
role (the two supplies have no shared record set), a bit's label, the
actions the page may take on it (``allow``), the line the page shows
(``note``), the roles it does not have (``omit``), the roles that need a
hazard confirm on it alone (``hazard``), the roles the archiver takes
beyond the family's (``archive``) or leaves out on this device
(``no_archive``), and the IOC serving it (``ioc``, whose devIocStats
heartbeat the archiver keeps).

Read by GeecsCanopy, by GeecsControlRoom (the home and the screens), and
by the archiver's registry pass for the device's
archived roles, prefix, axes and IOC.
The scan worker reads it to resolve a trigger
profile's writes to a native device (its omissions and suffixes) and for
the measurements a scan records on every shot (those among the archived
roles, :mod:`geecs_schemas.epics.archived`); it binds nothing from it, so a
device listed here may still be owned by the GEECS DB (a bench device on a
bench prefix): ``native_devices.yaml`` stays what the worker binds, and a
device in both takes its axes from the registry and its panel data from
here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Optional

from pydantic import (
    AfterValidator,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel
from geecs_schemas.epics.family import (
    FamilyFile,
    Role,
    RoleName,
    Suffix,
    TemplateName,
    check_suffixes,
    families_from,
)

if TYPE_CHECKING:  # pragma: no cover
    from geecs_schemas.epics import NativeDevices

#: The document's file name in the experiment's configs folder.
PANEL_DEVICES_FILENAME = "panel_devices.yaml"

#: What a URL path segment cannot carry as itself: the path and its ends
#: (``/``, ``?``, ``#``), the escape (``%``), and ``\`` (a browser's ``/``).
_NOT_IN_A_SEGMENT = frozenset("/?#%\\")


def _one_path_segment(name: str) -> str:
    """Refuse a name a page's URL cannot carry as one segment (``/devices/<name>``)."""
    if set(name) <= {"."} or any(
        c in _NOT_IN_A_SEGMENT or c.isspace() or not c.isprintable() for c in name
    ):
        raise ValueError(
            f"{name!r} is not one URL path segment: no / ? # % \\ or whitespace, "
            "and not . or .."
        )
    return name


#: A device's name: one URL path segment.
DeviceName = Annotated[str, AfterValidator(_one_path_segment)]

#: The longest alias a picker row or a table column holds without wrapping.
ALIAS_MAX = 40

#: The longest description a device page's header or a picker's tooltip holds.
DESCRIPTION_MAX = 160


def check_name_text(what: str, text: str, longest: int) -> None:
    """Refuse an operator-facing name that is blank or padded, longer than *longest*, or holds a hidden character.

    Spaces and punctuation are fine; a control or invisible character (a tab,
    a newline, a non-breaking or zero-width space) is not, since it cannot be
    seen or typed back.
    """
    if not text.strip() or text != text.strip():
        raise ValueError(f"{what} is blank or padded: {text!r}")
    if len(text) > longest:
        raise ValueError(f"{what} is {len(text)} characters, over {longest}: {text!r}")
    hidden = [c for c in text if not c.isprintable()]
    if hidden:
        raise ValueError(
            f"{what} holds a control or invisible character "
            f"(U+{ord(hidden[0]):04X}; a tab, newline, non-breaking or "
            f"zero-width space): {text!r}"
        )


@dataclass
class DeviceNames:
    """What operators call a device and its parts: :meth:`PanelDevices.names`.

    Display only: a request, a setup or a screen stores ``Device:axis`` and
    role names, never these, so renaming one breaks nothing.
    """

    #: What the device is, in a sentence; ``""`` when none is written.
    description: str = ""
    #: Scan axis (a motor's axis, a setpoint device's settable) → its alias.
    aliases: Mapping[str, str] = field(default_factory=dict)
    #: Role → this device's own label for it; a role absent here takes its family's.
    labels: Mapping[str, str] = field(default_factory=dict)


class PanelDevice(SchemaModel):
    """One device's panel data: its family and what differs from it on this device."""

    family: TemplateName = Field(
        description="The record template the device instantiates (a family file's name)."
    )
    description: str = Field(
        "",
        description=(
            "What the device is, in a sentence an operator reads beside its "
            "name: 'Alignment camera on the input to the compressor.' Display "
            f"only. At most {DESCRIPTION_MAX} characters, none of them a "
            "control or invisible character. Older readers refuse the key: "
            "write it only once every reader has this schema."
        ),
    )
    aliases: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Operators' short names for the device's scan axes, by axis (a "
            "motor's axis, a setpoint device's settable): {'m3': 'Jet_Z (mm)'}. "
            "Display only: a picker lists an aliased axis first and shows the "
            "name beside 'Device:axis', which is what a request stores, so "
            "renaming one breaks nothing. The native counterpart of the GEECS "
            "DB's per-instance variable alias; unique in the file, ignoring "
            "case. Each must name a scan axis of the device: the registry "
            "entry's, else this row's 'axes' (alias_axis_problems). Spaces and "
            f"punctuation are fine; at most {ALIAS_MAX} characters, none of "
            "them a control or invisible character (a tab, a newline, a "
            "non-breaking or zero-width space). Older readers refuse the key: "
            "write it only once every reader has this schema."
        ),
    )
    prefix: Optional[str] = Field(
        None,
        pattern=r"^[^\s:]+(:[^\s:]+)*:$",
        description=(
            "The device's PV prefix, ending in ':', for a device on a bench IOC "
            "(not in native_devices.yaml). Absent: '<experiment>:<device>:'."
        ),
    )
    axes: Optional[list[Suffix]] = Field(
        None,
        min_length=1,
        description=(
            "A per-axis family's axes (the motor record names under the prefix), "
            "for a device the registry does not list."
        ),
    )
    roles: dict[RoleName, Suffix] = Field(
        default_factory=dict,
        description=(
            "Role → this device's own record suffix, where it differs from the "
            "family's (a supply's IOC names its own PVs)."
        ),
    )
    labels: dict[RoleName, str] = Field(
        default_factory=dict,
        description="Role → what this device's page calls it (a bit's label: 'chiller flow').",
    )
    allow: Optional[list[RoleName]] = Field(
        None,
        description=(
            "The family actions the page may take on this device (no homing for "
            "actuators on a mirror mount). Absent: every action."
        ),
    )
    note: str = Field("", description="A line the device's page shows.")
    omit: list[RoleName] = Field(
        default_factory=list,
        description=(
            "Family roles this device does not have or use (an unwired "
            "interlock): never read, never shown, and their actions are unavailable."
        ),
    )
    hazard: list[RoleName] = Field(
        default_factory=list,
        description=(
            "Writable roles that need the hazard confirm on this device, beyond "
            "the family's own (one stage's move)."
        ),
    )
    archive: list[RoleName] = Field(
        default_factory=list,
        description=(
            "Roles the archiver takes on this device beyond the family's own; "
            "scans record the measurements among them on every shot."
        ),
    )
    no_archive: list[RoleName] = Field(
        default_factory=list,
        description=(
            "Roles the family archives that the archiver leaves out on this device "
            "(a readback too noisy to keep), and scans with it unless "
            "native_devices.yaml lists it; the page still shows them."
        ),
    )
    camera: Optional[DeviceName] = Field(
        None,
        description=(
            "A feedback loop's, a live wavefront's or a live FROG's alone: the GEECS name of "
            "the camera its page shows. On a loop, the camera whose raw frame "
            "is drawn with the loop's measured position and target on it (the "
            "loop's first two axes are the frame's x and y, in raw pixels), "
            "for a loop whose sensor is a live analysis of that camera. On a "
            "live wavefront, the sensor's own camera: its raw spots and its "
            "acquisition controls. On a live FROG, the camera of the trace it "
            "reads. Absent: the page draws neither."
        ),
    )
    beam_camera: Optional[DeviceName] = Field(
        None,
        description=(
            "A live FROG's alone: the GEECS name of the GRENOUILLE's other "
            "camera, which sees the beam. Absent: the page draws the trace's "
            "camera only."
        ),
    )
    analysis: Optional[DeviceName] = Field(
        None,
        description=(
            "A feedback loop's alone: the GEECS name of the live analysis whose "
            "values the loop steers on, a device of this file whose family is a "
            "live analysis. The loop's page shows that analysis beside the loop "
            "(its health, its recipe, its values, the steps running), read only. "
            "Absent: the page shows no analysis."
        ),
    )
    ioc: Optional[str] = Field(
        None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
        description=(
            "The IOC serving the device, as its host's compose file names it "
            "(IOC_NAME, e.g. 'adtest-cam1'): the archiver keeps that IOC's "
            "devIocStats heartbeat. Absent: no heartbeat for it."
        ),
    )

    @model_validator(mode="after")
    def _names_are_readable(self) -> "PanelDevice":
        if self.description:
            check_name_text("description", self.description, DESCRIPTION_MAX)
        for axis, alias in self.aliases.items():
            check_name_text(f"alias of {axis!r}", alias, ALIAS_MAX)
        return self

    def names(self) -> DeviceNames:
        """The device's description, aliases and own labels."""
        return DeviceNames(self.description, dict(self.aliases), dict(self.labels))

    def resolve(self, family: FamilyFile) -> list[Role]:
        """The family's roles as this device has them: omissions, suffixes, labels, hazards and archive applied."""
        return [
            role.model_copy(
                deep=True,
                update={
                    "suffix": self.roles.get(role.name, role.suffix),
                    "label": self.labels.get(role.name, role.label),
                    "confirm": "hazard" if role.name in self.hazard else role.confirm,
                    "archive": (role.archive or role.name in self.archive)
                    and role.name not in self.no_archive,
                },
            )
            for role in family.roles
            if role.name not in self.omit
        ]

    def allowed_actions(self, family: FamilyFile) -> list[str]:
        """The family's actions available on this device (none of its roles omitted), within ``allow``, in order."""
        return [
            a
            for a, action in family.actions.items()
            if (self.allow is None or a in self.allow)
            and not set(action.roles) & set(self.omit)
        ]

    def _check_camera(self, name: str, family: FamilyFile) -> None:
        """Refuse a ``camera`` on anything but a live wavefront, a live FROG or a feedback loop of two axes or more, a ``beam_camera`` on anything but a live FROG, and a device naming itself."""
        if self.beam_camera is not None:
            if family.kind != "live_frog":
                raise ValueError(
                    f"device {name!r}: only a live FROG names a beam camera "
                    f"(family {family.template!r} is a {family.kind})"
                )
            if self.beam_camera in (name, self.camera):
                raise ValueError(
                    f"device {name!r}: its beam camera is another device than "
                    "itself and the trace's camera"
                )
        if self.camera is None:
            return
        if family.kind not in ("feedback_loop", "live_wavefront", "live_frog"):
            raise ValueError(
                f"device {name!r}: only a feedback loop, a live wavefront or a live FROG "
                f"names a camera (family {family.template!r} is a {family.kind})"
            )
        if family.kind == "feedback_loop" and len(self.axes or ()) < 2:
            raise ValueError(
                f"device {name!r}: a camera's frame needs two axes (its x and "
                "y), in that order"
            )
        if self.camera == name:
            what = {"feedback_loop": "loop", "live_frog": "live FROG"}.get(
                family.kind, "live wavefront"
            )
            raise ValueError(f"device {name!r}: a {what} is not its own camera")

    def _check_analysis(self, name: str, family: FamilyFile) -> None:
        """Refuse an ``analysis`` on anything but a feedback loop, and a loop naming itself."""
        if self.analysis is None:
            return
        if family.kind != "feedback_loop":
            raise ValueError(
                f"device {name!r}: only a feedback loop names an analysis "
                f"(family {family.template!r} is a {family.kind})"
            )
        if self.analysis == name:
            raise ValueError(f"device {name!r}: a loop is not its own analysis")

    def check_against(self, name: str, family: FamilyFile) -> None:
        """Refuse panel data naming a role, an action or an axis the family does not have.

        Raises
        ------
        ValueError
            Naming the device and what it names that the family lacks.
        """
        known = set(family.role_names())
        for what, names in (
            ("roles", self.roles),
            ("labels", self.labels),
            ("omit", self.omit),
            ("hazard", self.hazard),
            ("archive", self.archive),
            ("no_archive", self.no_archive),
        ):
            unknown = sorted(set(names) - known)
            if unknown:
                raise ValueError(
                    f"device {name!r}: {what} names role(s) {unknown} that family "
                    f"{family.template!r} does not have"
                )
        if self.axes is not None and not family.per_axis:
            raise ValueError(f"device {name!r}: family {family.template!r} has no axes")
        self._check_camera(name, family)
        self._check_analysis(name, family)
        self._check_roles(name, family)
        if self.allow is not None:
            self._check_allow(name, family)
        available = set(self.allowed_actions(family))
        for action in available:
            missing = sorted(set(family.actions[action].requires) - available)
            if missing:
                raise ValueError(
                    f"device {name!r}: {action!r} would be available without "
                    f"{missing} (omitted or not allowed)"
                )
        check_suffixes(f"{family.template} on {name}", self.resolve(family))

    def _check_roles(self, name: str, family: FamilyFile) -> None:
        """Refuse a hazard on a read-only role, a split record overridden, an omission a kept role links to."""
        read_only = sorted(r for r in self.hazard if not family.role(r).writable)
        if read_only:
            raise ValueError(
                f"device {name!r}: hazard on read-only role(s) {read_only}"
            )
        both = sorted(
            set(self.omit)
            & {*self.roles, *self.labels, *self.hazard, *self.archive, *self.no_archive}
        )
        if both:
            raise ValueError(
                f"device {name!r}: omits role(s) {both} it also configures"
            )
        twice = sorted(set(self.archive) & set(self.no_archive))
        if twice:
            raise ValueError(
                f"device {name!r}: role(s) {twice} both archived and not archived"
            )
        split = sorted(r for r in self.roles if family.role(r).write is not None)
        if split:
            raise ValueError(
                f"device {name!r}: roles {split} read and write two records; an "
                "override of one would leave the other on the family's record"
            )
        for role in family.roles:
            if role.name in self.omit:
                continue
            for link in ("settled_by", "readback", "fresh_by", "computed_by"):
                if getattr(role, link) in self.omit:
                    raise ValueError(
                        f"device {name!r}: omits {getattr(role, link)!r}, which "
                        f"{role.name!r} needs ({link})"
                    )

    def _check_allow(self, name: str, family: FamilyFile) -> None:
        """Refuse an ``allow`` the family cannot honour on this device."""
        if not family.actions:
            raise ValueError(
                f"device {name!r}: family {family.template!r} has no actions "
                "to allow (each writable role is its own permission)"
            )
        allow = self.allow or []
        unknown = sorted(set(allow) - set(family.actions))
        if unknown:
            raise ValueError(
                f"device {name!r}: unknown action(s) {unknown}; family "
                f"{family.template!r} has {list(family.actions)}"
            )
        for action in allow:
            missing = sorted(set(family.actions[action].requires) - set(allow))
            if missing:
                raise ValueError(
                    f"device {name!r}: allowing {action!r} needs {missing} too"
                )
            gone = sorted(set(family.actions[action].roles) & set(self.omit))
            if gone:
                raise ValueError(
                    f"device {name!r}: allows {action!r} but omits its role(s) {gone}"
                )


class PanelDevices(VersionedSchemaModel):
    """The experiment's devices with a panel: each one's family and per-device panel data.

    ``<experiment>/panel_devices.yaml`` in the configs repository, read by
    the native-device readers (module docstring). A device here may still be owned by the GEECS DB
    (a bench device): the scan worker reads ``native_devices.yaml``, and
    this file only to resolve a trigger profile's writes to a native device
    (its omissions and suffixes).
    """

    tier: ClassVar[Tier] = "maintainer"

    schema_version: Literal[1] = Field(
        1,
        description=(
            "Format version of this config file. Leave at 1 — tools update "
            "this automatically when the file format changes."
        ),
    )
    devices: dict[DeviceName, PanelDevice] = Field(
        default_factory=dict,
        description="GEECS device name → its family and panel data.",
    )

    def families(self) -> Mapping[str, str]:
        """Device name → its family's template name."""
        return {name: device.family for name, device in self.devices.items()}

    def names(self, device: str) -> DeviceNames:
        """What operators call *device* and its parts; empty for a device this file does not list.

        The one lookup for every picker and list (the scanner's device list, the
        configurator's setup editor), so no two read the file their own way.
        """
        row = self.devices.get(device)
        return row.names() if row is not None else DeviceNames()

    @field_validator("devices")
    @classmethod
    def _an_alias_names_one_axis(
        cls, devices: dict[str, PanelDevice]
    ) -> dict[str, PanelDevice]:
        seen: dict[str, str] = {}
        for name, device in devices.items():
            for axis, alias in device.aliases.items():
                key = alias.casefold()
                if key in seen:
                    raise ValueError(
                        f"alias {alias!r} names both {seen[key]} and "
                        f"{name}:{axis}: an alias names one axis"
                    )
                seen[key] = f"{name}:{axis}"
        return devices

    @model_validator(mode="after")
    def _devices_fit_their_families(self, info: ValidationInfo) -> "PanelDevices":
        families = families_from(info)
        for name, device in self.devices.items():
            family = families.get(device.family)
            if family is None:
                raise ValueError(
                    f"device {name!r}: no family {device.family!r}; the families "
                    f"are {sorted(families)}"
                )
            device.check_against(name, family)
            if device.analysis is not None:
                self._check_names_an_analysis(name, device.analysis, families)
        return self

    def _check_names_an_analysis(self, name: str, analysis: str, families: Mapping[str, FamilyFile]) -> None:  # fmt: skip
        """Refuse a loop's ``analysis`` that is no device of this file, or one whose family is no live analysis."""
        named = self.devices.get(analysis)
        if named is None:
            raise ValueError(
                f"device {name!r}: its analysis {analysis!r} is not a device of this file"
            )
        family = families.get(named.family)
        if family is not None and family.kind != "live_analysis":
            raise ValueError(
                f"device {name!r}: its analysis {analysis!r} is no live analysis "
                f"(family {family.template!r} is a {family.kind})"
            )


def writable_roles(
    family: FamilyFile, panel: Optional[PanelDevice] = None
) -> frozenset[str]:
    """The roles a write may name on a device: its available actions' roles, or every writable role it has when the family has no actions."""
    if family.actions:
        actions = panel.allowed_actions(family) if panel else list(family.actions)
        return frozenset(r for a in actions for r in family.actions[a].roles)
    omitted = panel.omit if panel else ()
    return frozenset(r.name for r in family.roles if r.writable and r.name not in omitted)  # fmt: skip


def scan_axes_of(
    device: str, native: "NativeDevices", panel: PanelDevices
) -> tuple[str, ...]:
    """*device*'s scan axes: its registry entry's (a motor's axes, a setpoint device's settables), else its panel row's ``axes``; none otherwise."""
    entry = native.devices.get(device)
    if entry is not None:
        return tuple(getattr(entry, "scan_axes", ()))
    row = panel.devices.get(device)
    return tuple(row.axes or ()) if row is not None else ()


def alias_axis_problems(native: "NativeDevices", panel: PanelDevices) -> list[str]:
    """One line per panel device whose ``aliases`` name an axis the device does not have.

    The cross-file half of the aliases' validation: the axes are the
    registry's (``scan_axes_of``), which ``PanelDevices`` alone cannot see.
    The configurator runs it whenever either file changes; a reader that
    meets such an alias shows it on no axis.
    """
    problems = []
    for name, row in panel.devices.items():
        if not row.aliases:
            continue
        axes = scan_axes_of(name, native, panel)
        unknown = sorted(set(row.aliases) - set(axes))
        if unknown:
            have = f"its axes are {', '.join(axes)}" if axes else "it has no scan axes"
            problems.append(
                f"device {name!r}: aliases name no scan axis: {unknown} ({have})"
            )
    return problems
