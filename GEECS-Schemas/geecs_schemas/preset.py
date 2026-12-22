"""Preset — a saved scan: the device group plus the plan call.

The same scan is run often, so it is saved once: which devices record
(and whether each saves its images), which stock plan runs with which
arguments, under which trigger profile.  A preset **is** a queue item in
waiting — the client expands it into ``plan(detectors, *args, **kwargs)``
against the worker's device namespace at submission and the plan's
arguments are the scan's one description (GEECS-Plugins#807).  You would
edit one when a routine measurement changes
shape: a new diagnostic joins the group, the sweep range moves, a camera's
frames stop being worth the disk.

Successor of the save set (the device grouping) and the scan request (the
plan parameters): both concepts survive, folded into one document.  What
did **not** survive, deliberately: per-scalar selection (every subscribed
scalar of every device in the run is recorded, and the s-file carries all
of them), and setup/closeout rituals and the ``SaveRole`` enum (an
explicit setup is its own queue item).  What phase 2 added
(GEECS-Plugins#807): ``required`` on each
device (``essential`` until the shot-table layout; the old name is
refused, not aliased: presets are regenerated) — a required device is
waited on every shot, the others stream for the run like it but never
hold a shot — and the
acquisition mode as a plan keyword (``acquisition: fly`` in
``plan.kwargs``, beside ``shots_per_step``), not a preset field; the
schema carries plan keywords as written, and the worker's client
expansion refuses a mode it does not run (the retired ``gated``, by name).
``native_image_save`` (0.31.0) is the run-level switch for LabVIEW's
per-shot files: one value per scan, reaching only the cameras whose
frames the PVA gateway's file plugin captures (GEECS-Plugins#738); unset
defers to the experiment default, which the worker reads at every scan.
``background_telemetry`` (0.41.0) is the run-level switch for the
background columns — every logged scalar of the experiment outside the
scan's own devices, read softly into every row, as Master Control logged
it (GEECS-Plugins#1016, #929); unset defers to the experiment default
the same way.

Device references
-----------------
``devices[].device`` is the GEECS device name; the client turns it into the
namespace binding (``UC_Amp4_IR_input``, or ``UC_Amp4_IR_input.scalars``
when ``save_images`` is off — the detector's scalars-only view).  Inside
``plan.args`` / ``plan.kwargs`` a scan variable is a **string**: a
``Device:Variable`` pair, or a name from the experiment's scan-variable
catalog; the client resolves it to the namespace's Movable child
(``U_S1H.current``) at submission.  Everything else is a plain JSON value.
"""

from __future__ import annotations

from typing import ClassVar, Optional

from pydantic import (
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel
from geecs_schemas.scan_type import scan_type_tag

#: Where an experiment's scan presets live: ``presets/<name>.yaml``.
PRESETS_FOLDER = "presets"


class PresetDevice(SchemaModel):
    """One device of the group: it records every shot of the scan.

    Every per-shot device (a camera, any device with a shot stamp) streams
    what it produces for the run into its own stream, joined to the shots
    by stamp.  ``required`` (default on) means the scan also waits for this
    device on every shot and refires a shot it missed — a shot is not
    complete without it.  Off, the device never holds a shot or aborts a
    run: the choice for a slow or unreliable device whose data are welcome
    but not required.  A device without a shot stamp is a condition, read
    in every row, whatever this says.  ``essential``, the field's old name,
    is refused with a message naming ``required``.
    """

    @model_validator(mode="before")
    @classmethod
    def _refuse_the_old_name(cls, data: object) -> object:
        if isinstance(data, dict) and "essential" in data:
            raise ValueError(
                "'essential' was renamed 'required' (the same meaning: wait "
                "for this device on every shot); regenerate the preset with "
                "'required'"
            )
        return data

    device: str = Field(
        min_length=1,
        description=(
            "GEECS device name exactly as it appears in the GEECS experiment "
            "database (MySQL), e.g. 'UC_ALineEbeam1'."
        ),
    )
    save_images: bool = Field(
        True,
        description=(
            "Save the device's images / non-scalar files (camera frames, "
            "traces) beside the scalar data. Off records the device's "
            "scalars only — its per-shot readings still land in every row; "
            "the frames stay off the disk. Meaningless for a scalar-only "
            "device (nothing to save either way)."
        ),
    )
    required: bool = Field(
        True,
        description=(
            "Wait for this device on every shot (on, the default) and refire "
            "a shot it missed — a shot is not complete without its record. "
            "Off, the device still records every shot it takes into its own "
            "stream, joined to the shots by its timestamp, but never holds a "
            "shot or aborts the scan: use it for a slow or unreliable device "
            "whose data are welcome but not required. Only a device with a "
            "shot timestamp (acq_timestamp) or a native camera can be "
            "required; any other device is a condition, read in every row."
        ),
    )


class PlanCall(SchemaModel):
    """The stock plan the preset runs, with its arguments.

    ``detectors`` (the plan's first argument) is **not** listed here: the
    client builds it from ``devices``.  ``args`` and ``kwargs`` are the
    rest of the stock signature — ``scan``'s ``[motor, start, stop, num]``,
    ``count``'s ``{num: 100}`` — plus the GEECS keyword arguments the
    worker adds to every scan verb: ``shots_per_step`` (rows per position),
    ``acquisition``, ``shot_period``.  The run-level fields
    ``trigger_profile``, ``native_image_save`` and ``background_telemetry``
    are preset fields, never
    kwargs: the client refuses a copy here.
    """

    name: str = Field(
        min_length=1,
        description=(
            "The stock bluesky plan to run, e.g. 'count', 'scan', 'list_scan', "
            "'grid_scan' — one of the names the worker registers."
        ),
    )
    args: list[JsonValue] = Field(
        default_factory=list,
        description=(
            "Positional arguments after the detectors, in the plan's own "
            "order — e.g. ['EMQ1 Current', 1.2, 1.7, 6] for scan (motor, "
            "start, stop, number of points). A scan variable is a string: "
            "'Device:Variable' or a scan-variable catalog name."
        ),
    )
    kwargs: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Keyword arguments — e.g. {num: 100} for count, {shots_per_step: "
            "10} for the scan verbs (rows recorded at every position)."
        ),
    )


class Preset(VersionedSchemaModel):
    """A saved scan: the device group plus the plan call.

    Submitting a preset runs ``plan.name`` with the group as its detectors
    and ``plan.args`` / ``plan.kwargs`` as the rest — a single queue item.
    A preset without a ``plan`` is a device group waiting for one: it is
    listed and editable but cannot be submitted as is.
    """

    tier: ClassVar[Tier] = "operator"

    name: str = Field(description="The name clients use to pick this preset.")
    description: str = Field(
        "",
        description=(
            "What this scan is for — becomes the run's description "
            "(ScanStartInfo in the legacy ScanInfo file)."
        ),
    )
    trigger_profile: Optional[str] = Field(
        None,
        description=(
            "Name of the trigger profile driving the shots. Leave unset to "
            "use the experiment default (experiment_defaults.yaml)."
        ),
    )
    native_image_save: Optional[bool] = Field(
        None,
        description=(
            "Whether cameras whose frames the PVA gateway's file plugin "
            "captures also write their LabVIEW per-shot files (PNGs) this "
            "scan. Leave unset for the experiment default "
            "(experiment_defaults.yaml). Off keeps the plugin's HDF5 stack "
            "as those cameras' only record. A device without a file plugin "
            "(no PVA stream, a proprietary format) always writes its native "
            "files whatever this says, and a scalars-only entry (save_images "
            "off) is unaffected."
        ),
    )
    background_telemetry: Optional[bool] = Field(
        None,
        description=(
            "Whether every other logged scalar of the experiment — the "
            "variables the GEECS experiment database marks for scan logging "
            "(expt_device_variable, get='yes') on the devices not in this "
            "scan — is read into every row as well, softly: from the "
            "gateway's monitor cache, never waited on; a device that does "
            "not answer when the scan starts is left out of that scan with "
            "a log line, and one the gateway marks INVALID reads NaN. Leave "
            "unset for the experiment default (experiment_defaults.yaml). "
            "Off records this scan's own devices alone."
        ),
    )
    scan_type: Optional[str] = Field(
        None,
        description=(
            "The scan type this scan is, by its file's name in scan_types/ "
            "(e.g. 'electron-beams-standard'). Recorded in the scan's ScanInfo "
            "file; when the scan finishes, the type's plots are posted to its "
            "logbook entry. Leave unset for none: a type can still be set on "
            "the logbook card afterwards."
        ),
    )
    devices: list[PresetDevice] = Field(
        default_factory=list,
        description=(
            "The devices recording this scan, one entry per device. Every "
            "subscribed scalar of each is a column of every row; each entry "
            "chooses whether its images are saved. An empty list scans with "
            "the motors' readbacks only."
        ),
    )
    plan: Optional[PlanCall] = Field(
        None,
        description=(
            "The stock plan call this preset submits. Unset means a device "
            "group with no scan attached yet."
        ),
    )

    @field_validator("scan_type")
    @classmethod
    def _a_scan_types_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None or value == "":
            return None
        scan_type_tag(value)  # raises with the rule's wording
        return value

    @model_serializer(mode="wrap")
    def _absent_stays_absent(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        # A reader on an older schema refuses unknown keys: never write a
        # 'scan_type' nobody set.
        data = handler(self)
        if self.scan_type is None:
            data.pop("scan_type", None)
        return data

    @model_validator(mode="after")
    def _no_duplicate_devices(self) -> "Preset":
        """Reject two entries for the same device.

        Returns
        -------
        Preset
            The validated model.

        Raises
        ------
        ValueError
            If the same device name appears in more than one entry.
        """
        seen: set[str] = set()
        for entry in self.devices:
            if entry.device in seen:
                raise ValueError(
                    f"Device {entry.device!r} appears more than once in preset "
                    f"{self.name!r} — keep one entry."
                )
            seen.add(entry.device)
        return self
