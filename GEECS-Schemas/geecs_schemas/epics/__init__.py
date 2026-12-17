"""NativeDevices — the experiment's devices served by native EPICS IOCs.

A device can be served by its own EPICS IOC (geecs-epics) instead of a
LabVIEW device app.  This registry names those devices, per experiment, in
the configs repository::

    scanner_configs/experiments/<Experiment>/native_devices.yaml

One owner per device: a name listed here must not also be an enabled device
of the experiment in the GEECS DB (the scan worker refuses to open
otherwise).  The registry carries names, kind and the kind's few options
only, a scan axis's display alias among them (``aliases``: the scanner's
picker shows it, the worker binds by name alone) — the PV prefix is derived from the experiment and device name
(``<experiment>:<device>:``, GEECS normalization), the record names under it
are the kind's own, and hosts and paths are facility values with a home of
their own.  An absent file means the experiment has no native devices.

Six kinds so far: ``aravis_camera`` (an areaDetector camera, a detector
of the scan), ``array_detector`` (a scope or spectrometer behind its
contract's areaDetector chain, a detector of the scan), ``epics_motor`` (one or more EPICS motor records, scan axes),
``setpoint_device`` (a supply's plain records: settables confirmed on
their readbacks, extra readbacks, status bits), ``sensor`` (a read-only
device's plain readbacks, recorded in every row, nothing written) and
``witness`` (a hardware count of one trigger domain's edges, recorded in
every strict row).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Annotated, Any, ClassVar, Literal, Optional, Union

from pydantic import (
    Field,
    PositiveFloat,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel
from geecs_schemas.epics.family import (
    REGISTRY_KIND_FAMILIES,
    FamilyFile,
    TemplateName,
    families_from,
)

#: The registry's file name in the experiment's configs folder.
NATIVE_DEVICES_FILENAME = "native_devices.yaml"


class _NativeEntry(SchemaModel):
    """What every registry entry carries beside its kind: the family it instantiates."""

    kind: str
    #: The family kinds a ``template`` of this entry may be: the entry's own kind, unless widened.
    FAMILY_KINDS: ClassVar[frozenset[str]] = frozenset()
    template: Optional[TemplateName] = Field(
        None,
        description=(
            "The family file the device instantiates, of a kind the entry "
            "accepts (its own kind; a sensor also a wavefront sensor's); "
            "absent: the kind's default (REGISTRY_KIND_FAMILIES). A device also "
            "in panel_devices.yaml names the same family there. Older readers "
            "refuse the key: write it only once every reader has this schema."
        ),
    )

    @model_validator(mode="after")
    def _a_family_of_this_kind(self, info: ValidationInfo) -> "_NativeEntry":
        if self.template is None:
            return self
        families = families_from(info)
        family = families.get(self.template)
        if family is None:
            raise ValueError(
                f"template {self.template!r} is not an installed family "
                f"({', '.join(sorted(families))})"
            )
        if not self.accepts_family_kind(family.kind):
            raise ValueError(
                f"template {self.template!r} is a {family.kind!r} family, "
                f"not {' or '.join(repr(k) for k in sorted(self.family_kinds))}"
            )
        return self

    @model_serializer(mode="wrap")
    def _absent_stays_absent(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        # The deployed worker refuses unknown keys: never write a 'template'
        # or 'aliases' nobody set.
        data = handler(self)
        if self.template is None:
            data.pop("template", None)
        if "aliases" in data and not data["aliases"]:
            data.pop("aliases")
        return data

    @property
    def family_kinds(self) -> frozenset[str]:
        """The family kinds this entry may instantiate: its own kind, unless the entry's class widens it (``FAMILY_KINDS``)."""
        return self.FAMILY_KINDS or frozenset({self.kind})

    def accepts_family_kind(self, kind: str) -> bool:
        """Whether a family of *kind* may be this entry's: every reader checks through here, never ``family.kind == entry.kind``."""
        return kind in self.family_kinds

    @property
    def family_template(self) -> str:
        """The family this device instantiates: ``template``, else its kind's default (a sensor always names its own)."""
        return self.template or REGISTRY_KIND_FAMILIES[self.kind]


class AravisCamera(_NativeEntry):
    """A GigE Vision camera behind ADAravis, writing HDF5 through its IOC's own file plugin."""

    kind: Literal["aravis_camera"] = Field(
        description="Device kind: 'aravis_camera' (an areaDetector ADAravis camera)."
    )
    trigger_source: Literal["line0", "line1", "software"] = Field(
        description=(
            "Where each frame comes from. 'line0' / 'line1': the camera's "
            "hardware input on that line (a Basler's opto-isolated input is "
            "Line1, a FLIR Blackfly's Line0), wired to a timing-system output "
            "gated by the trigger box; the line must be one of the camera's "
            "own TriggerSource choices. 'software': the scan worker presses "
            "the camera's software trigger at each shot (exposed when the "
            "worker says go, not when the laser fires)."
        )
    )


class ArrayDetector(_NativeEntry):
    """A scope or spectrometer behind its contract's areaDetector chain (``NATIVE_DEVICES.md`` §9).

    The camera's path over the contract's alias records: one capture per
    shot, all channels in one frame, written to the run's HDF5 stack by the
    IOC's own file plugin. The family is the device's contract
    (``template``: ``scope_contract``, the kind's default, or
    ``spectrometer_contract``); its settings are the IOC's records, never
    the entry's.

    The scan worker builds a scope (``scope_contract``); a
    ``spectrometer_contract`` entry still refuses its environment until the
    worker builds that template. Readers on an older schema refuse the whole
    file over the unknown kind: list one only once the readers that see the
    file (the worker, Canopy, the archiver) are deployed with this kind.
    """

    kind: Literal["array_detector"] = Field(
        description=(
            "Device kind: 'array_detector' (a scope or spectrometer behind its "
            "contract's areaDetector chain)."
        )
    )
    trigger_source: Literal["external", "free_run"] = Field(
        description=(
            "Where each capture comes from. 'external': an edge at the "
            "device's trigger input (the scope contract's TriggerMode Normal, "
            "the spectrometer contract's External), wired to a timing-system "
            "output gated by the trigger box, as a camera's line is. "
            "'free_run': the device captures on its own clock, answering no "
            "edge (the scope contract's Free run, the spectrometer's Internal, "
            "the simulator), so a capture is matched to a row by its stamp "
            "alone; the scan worker admits it in fly runs only (a strict run "
            "is trigger-gated). The worker builds the scope_contract template "
            "(a spectrometer_contract entry refuses its environment until "
            "built); readers on an older schema refuse the whole file."
        )
    )


def _normalised(name: str) -> str:
    """The GEECS normalization a name binds by: runs outside ``[A-Za-z0-9_]`` → ``'_'``, stripped, lowercase.

    A copy of ``geecs_core.pv_naming.normalize_component`` (this package
    sits below GEECS-Core); ``tests/test_native_devices.py`` pins the two
    to agree where GEECS-Core is importable.
    """
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()


#: The setpoint record beside a readback by the gateway contract (``current`` → ``current:SP``).
SETPOINT_SUFFIX = ":SP"


def _record_names(
    what: str, names: Iterable[str], seen: dict[str, str], *, same: str = "record"
) -> None:
    """Refuse a name that is no record name, or one that normalises like another.

    *seen* maps each normalised name already taken to its spelling: the
    worker binds every name to an attribute by the GEECS normalization
    (:func:`_normalised`), so two that normalise alike would be one attribute.
    """
    for name in names:
        if not name or name != name.strip() or any(c.isspace() for c in name):
            raise ValueError(
                f"{what} {name!r} is not a record name (no blanks, no whitespace)"
            )
        key = _normalised(name)
        if key in seen:
            raise ValueError(
                f"{seen[key]!r} and {name!r} are the same {same} after normalization"
            )
        seen[key] = name


def _aliases_field() -> Any:
    """The ``aliases`` field of a kind with scan axes (a motor's axes, a setpoint device's settables)."""
    return Field(
        default_factory=dict,
        description=(
            "Operators' short names for the device's scan axes, by axis: "
            "{'m3': 'Jet_Z (mm)'}. Display only: a picker lists an aliased axis "
            "first and shows the name beside 'Device:axis', which is what a "
            "request stores, so renaming one breaks nothing. The native "
            "counterpart of the GEECS DB's per-instance variable alias. Older "
            "readers refuse the key: write it only once every reader has this "
            "schema. Spaces and punctuation are fine; at most 40 characters, "
            "none of them a control or invisible character (a tab, a newline, "
            "a non-breaking or zero-width space)."
        ),
    )


#: The longest alias a picker row or a table column holds without wrapping.
ALIAS_MAX = 40


def _check_aliases(aliases: dict[str, str], axes: Iterable[str]) -> None:
    """Refuse an alias naming no scan axis, a blank or padded one, a long one, one with a hidden character."""
    axes = list(axes)
    unknown = sorted(set(aliases) - set(axes))
    if unknown:
        raise ValueError(
            f"aliases name no scan axis of this device: {unknown} "
            f"(axes: {', '.join(axes)})"
        )
    for axis, alias in aliases.items():
        if not alias.strip() or alias != alias.strip():
            raise ValueError(f"alias of {axis!r} is blank or padded: {alias!r}")
        if len(alias) > ALIAS_MAX:
            raise ValueError(
                f"alias of {axis!r} is {len(alias)} characters, over {ALIAS_MAX}: {alias!r}"
            )
        hidden = [c for c in alias if not c.isprintable()]
        if hidden:
            raise ValueError(
                f"alias of {axis!r} holds a control or invisible character "
                f"(U+{ord(hidden[0]):04X}; a tab, newline, non-breaking or "
                f"zero-width space): {alias!r}"
            )


class EpicsMotor(_NativeEntry):
    """A positioner: one device, one EPICS motor record per axis.

    The axes are the record names under the device's prefix
    (``<experiment>:<device>:<axis>``), so the entry still carries names
    only; tolerance, units and limits live in the record (``.RDBD``,
    ``.EGU``, ``.HLM``/``.LLM``), the one home for device facts.  Each axis
    binds as a scan axis ``Device:axis`` (the same spelling as a DB
    device's settable), and the device as a whole is a per-row scalar
    device (every axis's readback).
    """

    kind: Literal["epics_motor"] = Field(
        description="Device kind: 'epics_motor' (EPICS motor records, one per axis)."
    )
    axes: list[str] = Field(
        min_length=1,
        description=(
            "The axes, as the motor record names under the device's prefix "
            "(e.g. ['x', 'y', 'z'] for '<experiment>:<device>:x' …). Each is "
            "a scan axis 'Device:axis'. The record owns the axis's limits, "
            "units and deadband."
        ),
    )

    aliases: dict[str, str] = _aliases_field()

    @property
    def scan_axes(self) -> tuple[str, ...]:
        """Each axis is a scan axis ``Device:axis``."""
        return tuple(self.axes)

    @model_validator(mode="after")
    def _aliases_name_axes(self) -> "EpicsMotor":
        _check_aliases(self.aliases, self.scan_axes)
        return self

    @field_validator("axes")
    @classmethod
    def _axes_are_distinct_names(cls, axes: list[str]) -> list[str]:
        _record_names("axis", axes, {}, same="axis")
        return axes


class SetpointSettable(SchemaModel):
    """One settable of a setpoint device: how a scan knows a set arrived.

    Confirmed (``confirm: readback``, the default): the scan waits up to
    ``timeout`` for the readback to come within the IOC's set tolerance, a
    device fact the IOC holds as a record (the family's ``tolerance_by`` role
    for the settable's setpoint, a supply's ``current:TOL``), read at every
    set; a settable that still gives a ``tolerance`` is refused as an unknown
    field.

    Open loop (``confirm: none``): nothing in EPICS measures what the write
    does (a DAQ's analog output with no readback driving a pressure
    controller), so the set is the put, checked as far as a put can be
    (drive limits, status bits, the record not INVALID after the write),
    then ``settle`` seconds of waiting before the scan goes on.  Allowed only
    on a record the family writes with no readback at all: a settable that
    could be confirmed is never trusted instead.
    """

    # Finite: an infinite timeout removes the deadline (PositiveFloat
    # alone admits +inf).
    timeout: PositiveFloat = Field(
        10.0,
        allow_inf_nan=False,
        description=(
            "Seconds the scan worker waits for the readback to arrive within the "
            "IOC's set tolerance after the write, before the set fails: the "
            "client's patience, not a device fact. Size it for the slowest ramp "
            "plus the readback's scan period. The tolerance itself is the IOC's "
            "record (the family's tolerance_by role, e.g. current:TOL), never "
            "written here. On an open-loop settable it bounds the put alone."
        ),
    )
    confirm: Literal["readback", "none"] = Field(
        "readback",
        description=(
            "How a set is known to have arrived: 'readback' (the default: the "
            "readback within the IOC's set tolerance) or 'none' (open loop: the "
            "put, then 'settle' seconds). 'none' is allowed only on a record the "
            "family writes with no readback (a DAQ's analog output): a settable "
            "that has one is confirmed."
        ),
    )
    settle: Optional[float] = Field(
        None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Open loop only, and required there: seconds the scan waits after an "
            "accepted write before going on, the time the driven hardware takes "
            "to follow (e.g. a pressure controller's ~1 s). 0 says no wait."
        ),
    )

    @model_validator(mode="after")
    def _settle_goes_with_open_loop(self) -> "SetpointSettable":
        if self.confirm == "none" and self.settle is None:
            raise ValueError(
                "an open-loop settable (confirm: none) names its settle time in "
                "seconds: what the scan waits after the write (0 for no wait)"
            )
        if self.confirm == "readback" and self.settle is not None:
            raise ValueError(
                "settle is for an open-loop settable (confirm: none); a confirmed "
                "one waits for its readback"
            )
        return self

    @model_serializer(mode="wrap")
    def _confirmed_writes_no_new_keys(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        # A reader on an older schema refuses unknown keys: a confirmed
        # settable is written exactly as before this field existed.
        data = handler(self)
        if not self.open_loop:
            data.pop("confirm", None)
            data.pop("settle", None)
        return data

    @property
    def open_loop(self) -> bool:
        """Whether a set is the put alone (``confirm: none``)."""
        return self.confirm == "none"


def _no_set_tolerance(family: FamilyFile, record: str) -> Optional[str]:
    """Why *family* gives the settable *record* no set-tolerance record, naming the family and role; ``None`` if it does."""
    setpoint = family.setpoint_role_for(record)
    if setpoint is None:
        role = next((r for r in family.roles if r.suffix == record), None)
        what = (
            f"has it as {role.type} role {role.name!r}"
            if role
            else "names no such record"
        )
        hint = (
            " (nothing reads it back: declare it open loop, confirm: none with a "
            "settle time)"
            if role is not None
            and role.type == "setpoint"
            and role.readback is None
            and role.tolerance_by is None
            else ""
        )
        return (
            f"settable {record!r}: family {family.template!r} {what} and no "
            "setpoint role for it, so no set-tolerance record: a scan could not "
            f"confirm a set on it{hint}"
        )
    if setpoint.tolerance_by is None:
        return (
            f"settable {record!r}: family {family.template!r}'s setpoint role "
            f"{setpoint.name!r} names no set-tolerance record (tolerance_by): a "
            "scan could not confirm a set on it"
        )
    return None


def _not_open_loop(family: FamilyFile, record: str) -> Optional[str]:
    """Why *family* refuses *record* as an open-loop settable; ``None`` if it may be one.

    An open-loop settable is a record a setpoint role writes with no
    readback and no set-tolerance record: nothing measures the write.  A
    record the family reads back (directly, or as the readback of a setpoint
    role) could be confirmed, so it is refused here, never trusted.
    """
    confirming = family.setpoint_role_for(record)
    if confirming is not None:
        return (
            f"settable {record!r} (confirm: none): family {family.template!r} reads "
            f"it back for setpoint role {confirming.name!r}, so a set on it can be "
            "confirmed: drop confirm: none"
        )
    role = next((r for r in family.roles if r.suffix == record), None)
    if role is None or role.type != "setpoint" or role.write_suffix is None:
        what = (
            f"has it as {role.type} role {role.name!r}"
            if role
            else "names no such record"
        )
        return (
            f"settable {record!r} (confirm: none): family {family.template!r} {what}, "
            "not a writable setpoint"
        )
    if role.readback is not None or role.tolerance_by is not None:
        return (
            f"settable {record!r} (confirm: none): family {family.template!r}'s setpoint "
            f"role {role.name!r} has a readback, so a set on it can be confirmed: name "
            "the readback record and drop confirm: none"
        )
    return None


class SetpointDevice(_NativeEntry):
    """A setpoint device: a supply's plain records (``NATIVE_DEVICES.md`` §8).

    The entry names the records under the device's prefix
    (``<experiment>:<device>:<record>``), since the worker has no DB rows to
    enumerate them: each settable is its readback record, written at its
    setpoint record (``<record>:SP``, or the family's setpoint role for that
    readback) and confirmed on the readback within the IOC's set tolerance
    (the record the family's ``tolerance_by`` role names for that setpoint);
    readbacks are extra row columns; status bits are two-state records that
    fail a set when they read 1. Limits, units and the set tolerance live in
    the records (``DRVH``/``DRVL``, ``EGU``, ``current:TOL``), the one home
    for device facts: a settable the family gives no setpoint role with a
    ``tolerance_by`` is refused, unless it is open loop (``confirm: none``):
    named by the setpoint record it writes, one the family reads back in no
    way, read into the row as the value commanded.
    """

    kind: Literal["setpoint_device"] = Field(
        description=(
            "Device kind: 'setpoint_device' (a supply's plain records: "
            "setpoint, readback, status bits)."
        )
    )
    settables: dict[str, SetpointSettable] = Field(
        min_length=1,
        description=(
            "The settables, by readback record name under the device's prefix "
            "(e.g. {'current': {timeout: 10}} for "
            "'<experiment>:<device>:current', written at the family's setpoint "
            "role for it, 'current:SP', and confirmed within the IOC's set "
            "tolerance, 'current:TOL'). Each must be a readback the family "
            "writes through a setpoint role with a 'tolerance_by', or, open loop "
            "(confirm: none), a setpoint record the family reads back in no way "
            "(e.g. {'Ao2': {confirm: none, settle: 1}}). Each is a "
            "scan axis 'Device:record' and a setup's set target."
        ),
    )
    readbacks: list[str] = Field(
        default_factory=list,
        description=(
            "Further numeric readback records, read into each row beside the "
            "settables' own (e.g. ['voltage'])."
        ),
    )
    status: list[str] = Field(
        default_factory=list,
        description=(
            "Status bits, two-state records that read 1 when tripped (e.g. "
            "['fault', 'interlock']): a set is refused while one reads 1 and "
            "fails if one rises while it waits."
        ),
    )

    aliases: dict[str, str] = _aliases_field()

    @property
    def scan_axes(self) -> tuple[str, ...]:
        """Each settable is a scan axis ``Device:record``."""
        return tuple(self.settables)

    @model_validator(mode="after")
    def _names_are_distinct_records(self, info: ValidationInfo) -> "SetpointDevice":
        seen: dict[str, str] = {}
        _record_names("settable", self.settables, seen)
        _record_names("readback", self.readbacks, seen)
        _record_names("status bit", self.status, seen)
        _check_aliases(self.aliases, self.scan_axes)
        for record in self.settables:
            if record.endswith(SETPOINT_SUFFIX):
                raise ValueError(
                    f"settable {record!r} is a setpoint record: name its "
                    f"readback ({record[: -len(SETPOINT_SUFFIX)]!r})"
                )
        family = families_from(info).get(self.family_template)
        if family is None:  # an unknown template is _NativeEntry's refusal
            return self
        self._check_against(family)
        written = set(self.setpoint_records(family).values())
        clash = sorted(written & {*self.readbacks, *self.status})
        if clash:
            raise ValueError(f"{clash} are setpoint records of this device's settables")
        return self

    def _check_against(self, family: FamilyFile) -> None:
        """Refuse a settable the family gives no set tolerance, a record it knows as something else, a status bit it lacks.

        A settable must be a readback the family writes through a setpoint
        role with a ``tolerance_by`` (the IOC's set-tolerance record): the
        scan worker confirms a set within that record's value and has no
        other.  A family lists every bit its template has but may omit a
        readback (the Easy-Driver's ``temperature``): a readback the family
        does not name is the template's own business.
        """
        by_suffix = {r.suffix: r for r in family.roles}
        for record, spec in self.settables.items():
            check = _not_open_loop if spec.open_loop else _no_set_tolerance
            refusal = check(family, record)
            if refusal is not None:
                raise ValueError(refusal)
        for record in self.readbacks:
            role = by_suffix.get(record)
            # A setpoint role that names itself as its readback reads the readback
            # record and writes elsewhere (a delay generator's <CH>:Delay_RBV).
            reads_itself = (
                role is not None
                and role.type == "setpoint"
                and role.readback == role.name
            )
            if role is not None and role.type != "readback" and not reads_itself:
                raise ValueError(
                    f"readback {record!r}: family {family.template!r} has it as a "
                    f"{role.type}, not a readback"
                )
        faults = sorted(r.suffix for r in family.roles if r.type == "bit" and r.fault)
        for record in self.status:
            if record not in faults:
                raise ValueError(
                    f"status bit {record!r} is not a fault bit of family "
                    f"{family.template!r} ({', '.join(faults) or 'none'})"
                )

    def setpoint_records(self, family: FamilyFile) -> dict[str, str]:
        """Each settable's setpoint record: the family's setpoint role for it.

        The one rule every reader writes or archives by (the worker, and
        later the scanner's list, the panel and the archiver); *family* is
        the device's (``load_families()[entry.family_template]``), against
        which the entry validated, so every settable has one.  An open-loop
        settable is named by the record it writes, so it is its own.
        """
        return {
            record: self._family_record(family, record)[0] for record in self.settables
        }

    def open_loop_settles(self) -> dict[str, float]:
        """Each open-loop settable (``confirm: none``) → its settle time in seconds."""
        return {
            record: spec.settle
            for record, spec in self.settables.items()
            if spec.open_loop and spec.settle is not None
        }

    def tolerance_records(self, family: FamilyFile) -> dict[str, str]:
        """Each settable's set-tolerance record: its setpoint role's ``tolerance_by`` role's suffix.

        The record the IOC holds the settable's set tolerance in (a
        supply's ``current:TOL``, geecs-epics decision 21), by the family's
        one rule (:meth:`FamilyFile.tolerance_for`); *family* as for
        :meth:`setpoint_records`.
        An open-loop settable has none and is left out.
        """
        return {
            record: self._family_record(family, record)[1]
            for record, spec in self.settables.items()
            if not spec.open_loop
        }

    def _family_record(self, family: FamilyFile, record: str) -> tuple[str, str]:
        # Validation refuses this against the same families; a family other
        # than the one validated against is the caller's error.
        if self.settables[record].open_loop:
            refusal = _not_open_loop(family, record)
            if refusal is not None:
                raise ValueError(refusal)
            role = next(r for r in family.roles if r.suffix == record)
            return role.write_suffix, ""  # type: ignore[return-value]
        refusal = _no_set_tolerance(family, record)
        if refusal is not None:
            raise ValueError(refusal)
        return family.setpoint_for(record), family.tolerance_for(record)  # type: ignore[return-value]


class Sensor(_NativeEntry):
    """A sensor: a read-only device's plain readbacks, recorded in every row (a gaussmeter's field).

    Nothing is written: the device has no settable, so it is no scan axis
    and no setup's target, and its IOC may refuse every client write.  The
    entry names the readback records under the device's prefix
    (``<experiment>:<device>:<record>``) a row reads, each a numeric
    readback role of the family; the units are the record's ``EGU``.  The
    device is judged down when one of them reads INVALID, a setpoint
    device's rule. ``template`` is required: the kind has no default
    family (a gaussmeter and a pressure gauge share no records). It names a
    ``sensor`` family, or a ``wavefront_sensor`` one: a Shack-Hartmann
    sensor's results (its RoC, curvature, spots) are a sensor's readbacks in
    a scan, while the family keeps its own kind for its page, so nothing keyed
    by the kind (the page, the archiver's defaults) changes. Readers on an older schema refuse the whole file over
    the unknown kind: list one only once the readers that see the file (the
    worker, Canopy, the archiver, the Control Room) are deployed with this
    kind.
    """

    FAMILY_KINDS: ClassVar[frozenset[str]] = frozenset({"sensor", "wavefront_sensor"})
    kind: Literal["sensor"] = Field(
        description=(
            "Device kind: 'sensor' (a read-only device's readbacks, one row "
            "column each; nothing written)."
        )
    )
    template: TemplateName = Field(
        description=(
            "The family file the device instantiates, a sensor family "
            "(e.g. 'ls455') or a wavefront sensor's ('wfs_contract'). Required: "
            "the kind has no default family. A "
            "device also in panel_devices.yaml names the same family there."
        ),
    )
    readbacks: list[str] = Field(
        min_length=1,
        description=(
            "The numeric readback records read into each row, by record name "
            "under the device's prefix (e.g. ['rawfield', 'field'] for "
            "'<experiment>:<device>:rawfield' …). Each must be a numeric "
            "readback role of the family."
        ),
    )

    @model_validator(mode="after")
    def _the_familys_numeric_readbacks(self, info: ValidationInfo) -> "Sensor":
        _record_names("readback", self.readbacks, {})
        family = families_from(info).get(self.family_template)
        if family is None:  # an unknown template is _NativeEntry's refusal
            return self
        by_suffix = {r.suffix: r for r in family.roles}
        for record in self.readbacks:
            role = by_suffix.get(record)
            if role is None or role.type != "readback" or role.text is not None:
                what = (
                    "names no such record"
                    if role is None
                    else f"has it as a {'text ' if role.text else ''}{role.type}"
                )
                raise ValueError(
                    f"readback {record!r}: family {family.template!r} {what}, "
                    "not a numeric readback"
                )
        return self


class Witness(_NativeEntry):
    """A trigger domain's witness: a hardware count of its edges, the count's stamp, an epoch.

    Recorded, never waited on: each strict row reads the count (the
    family's ``count`` role, ``<counter>Counts``), the count record's own
    timestamp and the epoch (the family's ``epoch`` role, a string that
    changes whenever the count restarts). At most one witness per domain.
    Names only, as every entry: the records are the family's.
    """

    kind: Literal["witness"] = Field(
        description="Device kind: 'witness' (a counter of a trigger domain's edges)."
    )
    counter: str = Field(
        "Counter1",
        pattern=r"^[A-Za-z][A-Za-z0-9_]*$",
        description=(
            "The counter record's name stem under the device's prefix: the "
            "count is '<counter>Counts'. It must be the family's count record."
        ),
    )
    domain: str = Field(
        "main",
        pattern=r"^[a-z][a-z0-9_]*$",
        description=(
            "The trigger domain it counts (a plain word): the edges every "
            "synchronous device of that domain sees. One witness per domain; "
            "strict runs record the 'main' domain's."
        ),
    )

    @model_validator(mode="after")
    def _the_familys_records(self, info: ValidationInfo) -> "Witness":
        family = families_from(info).get(self.family_template)
        if family is None:  # an unknown template is _NativeEntry's refusal
            return self
        roles = {r.name: r for r in family.roles}
        count, epoch = roles.get("count"), roles.get("epoch")
        if count is None or epoch is None or epoch.text != "string":
            raise ValueError(
                f"family {family.template!r} needs a 'count' role and a string "
                "'epoch' role to serve a witness"
            )
        if count.suffix != f"{self.counter}Counts":
            raise ValueError(
                f"counter {self.counter!r}: family {family.template!r} counts at "
                f"{count.suffix!r}, not '{self.counter}Counts'"
            )
        return self

    def records(self, family: FamilyFile) -> tuple[str, str]:
        """The count and epoch records under the device's prefix, from *family* (its own)."""
        roles = {r.name: r.suffix for r in family.roles}
        return roles["count"], roles["epoch"]


#: Every native device kind, discriminated by ``kind`` (a new kind is one more member).
NativeDevice = Annotated[
    Union[AravisCamera, ArrayDetector, EpicsMotor, SetpointDevice, Sensor, Witness],
    Field(discriminator="kind"),
]

#: The kinds that are detectors of the scan — they acquire per shot (a
#: stack, a stamp) and take the detector rules (``save_images``, the run
#: shapes a native camera is refused in).  A positioner and a setpoint
#: device are settables and a sensor a row's scalars: never in this set.
DETECTOR_KINDS: frozenset[str] = frozenset({"aravis_camera", "array_detector"})


class NativeDevices(VersionedSchemaModel):
    """The experiment's devices served by native EPICS IOCs, by GEECS device name."""

    tier: ClassVar[Tier] = "maintainer"

    schema_version: Literal[1] = Field(
        1,
        description=(
            "Format version of this config file. Leave at 1 — tools update "
            "this automatically when the file format changes."
        ),
    )
    devices: dict[str, NativeDevice] = Field(
        default_factory=dict,
        description=(
            "GEECS device name (e.g. 'UC_ExampleCam') → its kind and "
            "settings. The IOC serves it under the derived prefix "
            "'<experiment>:<device>:'; the device must not also be enabled "
            "in the GEECS DB."
        ),
    )

    @field_validator("devices")
    @classmethod
    def _names_are_names(
        cls, devices: dict[str, NativeDevice]
    ) -> dict[str, NativeDevice]:
        blank = [name for name in devices if not name.strip()]
        if blank:
            raise ValueError("a native device name must not be blank")
        domains: dict[str, str] = {}
        aliases: dict[str, str] = {}
        for name, entry in devices.items():
            for axis, alias in getattr(entry, "aliases", {}).items():
                key = alias.casefold()
                if key in aliases:
                    raise ValueError(
                        f"alias {alias!r} names both {aliases[key]} and "
                        f"{name}:{axis}: an alias names one axis"
                    )
                aliases[key] = f"{name}:{axis}"
            if isinstance(entry, Witness):
                if entry.domain in domains:
                    raise ValueError(
                        f"witnesses {domains[entry.domain]!r} and {name!r} both "
                        f"count domain {entry.domain!r}: one witness per domain"
                    )
                domains[entry.domain] = name
        return devices
