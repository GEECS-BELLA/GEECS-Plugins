"""Render schema models as plain-language Markdown reference sections.

The field descriptions and class docstrings on the models are written for
operators and are the single source of truth for documentation: this module
turns them into Markdown so the published reference can never drift from the
code.  GUI tooltips are expected to consume the same descriptions.

Dependency-free by design (standard library + Pydantic introspection only) —
no mkdocs plugins, no YAML library.  ``render_reference()`` emits one big
Markdown string; the docs build decides where to put it.

The published copy lives at ``docs/geecs_schemas/schema_reference.md`` and is
regenerated with ``python -m geecs_schemas.docgen`` (or
``tests/generate_schema_reference.py``).  ``tests/test_schema_reference.py`` is
a no-drift guard: it fails CI if the committed page falls out of step with the
schemas, so the reference can never silently rot.
"""

from __future__ import annotations

import argparse
import inspect
import types
import typing
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, cast

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from geecs_schemas import KIND_STORAGE, SCHEMA_REGISTRY, FileStorage

# Marker line that prefixes the committed Markdown page so a reader (or a stray
# editor) knows not to hand-edit it.  The no-drift test compares the file with
# this header line stripped, so wording changes here never break the guard.
GENERATED_HEADER = (
    "<!-- GENERATED FILE — do not edit by hand.\n"
    "     Regenerate with:  python -m geecs_schemas.docgen\n"
    "     (or GEECS-Schemas/tests/generate_schema_reference.py).\n"
    "     A no-drift test (tests/test_schema_reference.py) fails CI if this\n"
    "     file falls out of step with the schema field descriptions. -->"
)

# Path to the committed docs page, relative to the repo root.  Kept here so the
# generator, the regenerator script, and the no-drift test all agree on it.
REFERENCE_PAGE = Path("docs/geecs_schemas/schema_reference.md")

# Hand-written example YAML per registry kind, shown under each top-level
# model's reference section. Kept here (not in docstrings) so examples can
# be longer than a docstring comfortably allows.
EXAMPLES: dict[str, str] = {
    "optimizer_config": """\
schema_version: 1
vocs:
  variables: {"Motor:Current": [-1, 1]}
  objectives: {camera.image_total: MAXIMIZE}
measurements:
  camera: {diagnostic: ExampleCamera, frames: per_bin}
generator: {name: bayes_turbo_standard}
run: {shots_per_step: 5, max_iterations: 20}
""",
    "scan_request": """\
schema_version: 4
mode: step
axes:
  - variable: jet_z
    positions: {start: 4.0, end: 6.0, step: 0.5}
  # add more axes to scan a grid — the first axis is the outermost
  # (slowest) loop, the last the innermost (fastest), e.g.:
  # - variable: gas_pressure
  #   positions: {values: [1.5, 2.0, 2.5]}
capture:
  shots_per_step: 10
  acquisition: free_run
  save_sets: [undulator_baseline, aux_diagnostics]  # unioned; a bare string also works
  trigger_profile: htu_shot_control
description: "jet z scan with probe"
# v1 documents (the capture fields flat at the top level) still validate —
# they are lifted into this shape automatically.
""",
    "preset": """\
schema_version: 1
name: emq1_scan
description: emq1 scan after bax alignment
trigger_profile: HTU-Normal          # omit to use the experiment default
devices:
  - device: UC_ALineEBeam3           # frames saved (the default)
  - device: UC_VisaEBeam1
    save_images: false               # scalars only, no frames on disk
  - device: U_BCaveICT
plan:
  name: scan                         # a stock bluesky plan the worker registers
  args: ["EMQ1 Current", 1.2, 1.7, 6]  # motor (catalog name or Device:Variable), start, stop, points
  kwargs: {shots_per_step: 20}       # rows recorded at every position
""",
    "scan_variables": """\
schema_version: 1
variables:
  jet_z:
    target: "U_ESP_JetXYZ:Position.Axis 3"
    kind: motor
  gas_pressure:
    target: "U_HP_Daq:AnalogOutput.Channel 1"
  e_beam_angle_x:
    kind: pseudo
    mode: relative
    targets:
      - target: "U_S3H:Current"
        forward: "composite_var * 1"
      - target: "U_S4H:Current"
        forward: "composite_var * -2"
""",
    "trigger_profile": """\
schema_version: 2
name: htu_shot_control
# each state lists its writes IN ORDER (top to bottom); a transition may
# touch several devices
states:
  OFF:
    - {device: U_DG645_ShotControl, variable: Amplitude.Ch AB, value: "0.5"}
    - {device: U_DG645_ShotControl, variable: Trigger.Source,
       value: Single shot external rising edges}
  STANDBY:
    - {device: U_DG645_ShotControl, variable: Amplitude.Ch AB, value: "0.5"}
    - {device: U_DG645_ShotControl, variable: Trigger.Source,
       value: External rising edges}
  SCAN:
    - {device: U_DG645_ShotControl, variable: Amplitude.Ch AB, value: "4.0"}
    - {device: U_DG645_ShotControl, variable: Trigger.Source,
       value: External rising edges}
    - {device: U_GasJetPLC, variable: DO.Jet, value: "on"}
  ARMED:
    - {device: U_DG645_ShotControl, variable: Amplitude.Ch AB, value: "4.0"}
    - {device: U_DG645_ShotControl, variable: Trigger.Source,
       value: Single shot external rising edges}
  SINGLESHOT:
    - {device: U_DG645_ShotControl, variable: Trigger.ExecuteSingleShot,
       value: "on"}
""",
    "experiment_defaults": """\
schema_version: 1
# applied only where a scan request is silent
trigger_profile: htu_shot_control
background_telemetry: true   # soft-log every live device not in the save set
description: "HTU standing defaults"
""",
    "interlocks": """\
schema_version: 1
# interlocks/<name>.yaml: one named configuration. An interlock is unsafe
# while any of its conditions is; a disconnected device, or one silent
# for stale_after_s, is always unsafe
stale_after_s: 5
interlocks:
  - name: chamber vacuum
    conditions:
      - kind: threshold
        device: U_HP_Vacuum
        variable: Pressure
        operator: ">"
        limit: 1.0e-5
        hysteresis: 2.0e-6
    settle_s: 5
  - name: tape camera
    description: saturation and pointing, reported as one
    conditions:
      - {kind: threshold, device: UC_TapeCam, variable: MaxCounts, operator: ">=", limit: 4095}
      - {kind: alignment, device: UC_TapeCam, variable: CentroidX, target_variable: TargetX, tolerance: 5}
      - {kind: alignment, device: UC_TapeCam, variable: CentroidY, target_variable: TargetY, tolerance: 5}
  - name: stage motion
    conditions:
      - {kind: external, port: 5050, source: stage motion controller, sender: 10.0.0.5}
  - name: windmill settings
    conditions:
      - {kind: config_change, device: U_Windmill, variables: [Position, Speed]}
""",
    "archive_policy": """\
schema_version: 1
# the archive set is derived from the DB (served readbacks, :SP, connected,
# derived channels); this file lists the exceptions
exclude:
  - "undulator:uc_*:image_size*"
include:
  - "undulator:cagateway:uptime"   # beyond the rule; never paused
include_setpoints: true
sampling_overrides:
  - match: "undulator:u_vacuumgauge:*"
    sampling_period: 10             # slow-moving: one stored sample per 10 s
""",
    "derived_channels": """\
schema_version: 1
derived_channels:
  - device: TargetChamberPressure
    variable: Pressure
    expression: "10**(v - 6)"
    inputs:
      - symbol: v
        device: U_VacuumGauge
        variable: "AI_mean.Channel 0"
    egu: Torr
    precision: 6
    description: "Convectron pressure from U_VacuumGauge analog input 0"
""",
    "shot_offsets": """\
schema_version: 1
# Written by the measure_shot_offsets calibration plan, not by hand.
reference: uc_amp3_ir_input   # stamped first; its own offset is 0.0 by definition
devices:
  uc_amp3_ir_input:
    offset_s: 0.0             # seconds after the reference that this device stamps
    scatter_s: 0.004          # peak-to-peak over the shots (host clock dither)
    shots: 10                 # complete shots that contributed to the mean
    geecs_device: UC_Amp3_IR_input
  uc_amp4_ir_input:
    offset_s: 0.036
    scatter_s: 0.009
    shots: 10
    geecs_device: UC_Amp4_IR_input
measured_at: "2026-09-13T18:22:04-07:00"
trigger_profile: HTU-LaserOFF
description: "after the Amp4 server rebuild"
# Only DIFFERENCES matter: the join subtracts each device's offset from its
# stamp before matching frames to rows, so adding a constant to every entry
# changes nothing. A device absent here keeps 0.0.
""",
    "native_devices": """\
schema_version: 1
# Devices served by native EPICS IOCs (geecs-epics), not the GEECS DB.
# The PV prefix is derived: <experiment>:<device>: (GEECS normalization).
devices:
  UC_ExampleCam: {kind: aravis_camera, trigger_source: software}
  UC_OtherCam: {kind: aravis_camera, trigger_source: line1}
  UC_FlirCam: {kind: aravis_camera, trigger_source: line0}
  # A scope (or, with template: spectrometer_contract, a spectrometer): one
  # capture per shot, every channel in one frame of the run's HDF5 stack.
  # The scan worker builds the scope; a spectrometer refuses its environment.
  U_ExampleScope: {kind: array_detector, trigger_source: external}
  # A positioner: one motor record per axis, <experiment>:u_examplestage:x …
  U_ExampleStage: {kind: epics_motor, axes: [x, y, z]}
  # A supply: each settable is its readback record, written at the family's
  # setpoint role for it (current:SP) and confirmed on the readback within
  # the IOC's set tolerance (current:TOL); the timeout is the scan's patience.
  U_ExampleSupply: {kind: setpoint_device,
                    settables: {current: {timeout: 10}},
                    readbacks: [voltage], status: [fault, interlock]}
  # A sensor: a read-only device's readbacks, one row column each; nothing
  # written (no scan axis). Each must be a numeric readback of its family.
  U_ExampleProbe: {kind: sensor, template: ls455, readbacks: [rawfield, field]}
  # A witness: the hardware count of one trigger domain's edges (Counter1Counts),
  # recorded in every strict row; at most one per domain.
  U_ExampleWitness: {kind: witness, counter: Counter1, domain: main}
  # An entry may name its family ('template', one of its kind's); absent,
  # the kind's default. Older readers refuse the key.
""",
    "family_file": """\
schema_version: 1
# Package data (geecs_schemas/epics/families/<template>.json; JSON there,
# shown here as YAML). One file per IOC record template.
template: example_supply
kind: setpoint_device
description: A supply's StreamDevice template, trimmed to four roles.
roles:
  - {name: current_sp, suffix: "current:SP", type: setpoint, label: current setpoint,
     writable: true, readback: current, fields: [DRVH, DRVL], archive: true}
  - {name: current, suffix: current, type: readback, label: current, archive: true}
  - {name: output_sp, suffix: "enable_output:SP", type: bit, label: output,
     writable: true, confirm: hazard}
  - {name: fault, suffix: fault, type: bit, label: fault, fault: true}
actions:
  current: {label: current, roles: [current_sp]}
  output: {label: output, roles: [output_sp]}
""",
    "panel_devices": """\
schema_version: 1
# Read by the native-device readers; a device here may still be owned by the GEECS DB.
devices:
  U_ESP302_01:
    family: motor_record
    prefix: "undulator:esptest1:"   # a bench IOC; absent: <experiment>:<device>:
    axes: [m1, m2, m3]
    allow: [move, tweak, stop]      # actuators on mirror mounts: no home
    note: The driver polls only during a move it started.
  U_ChicaneInner:
    family: fastps
    prefix: "undulator:fpstest1:"
    labels: {interlock_1: chiller flow}
    allow: [current, output, reset]
""",
    "operator_policy": """\
schema_version: 1
# <experiment>/operator_policy.yaml; an operator no grant names may write nothing.
grants:
  - operators: [A. Operator, B. Operator]
    families: [motor_record]        # every motor, whatever its allow list permits
  - operators: [A. Operator]
    devices: [U_ChicaneInner]
    roles: [current_sp, reset]      # not the output
  - operators: [A. Operator]
    families: [PLC Digital Output]  # a GEECS DB device type: every DB device of it
    roles: [DO.Ch1, DO.Ch2]         # a DB device's role is its GEECS variable name
  - operators: ["*"]                # alone: every operator who gives a name
    families: [scope_contract]
hazards:                            # the hazard confirm for DB devices' roles
  - devices: [U_ShutterPLC]
    roles: [DO.Ch1]
""",
    "journal_entry": """\
schema_version: 1
id: 41
time: "2026-10-28T21:14:03+00:00"
operator: A. Operator
key_name: display
device: U_ChicaneInner
role: current_sp
value: 12.5
outcome: refused                    # accepted / denied / refused
canopy_code: out_of_bounds
detail: 12.5 is outside the record's limits [0.0, 10.0]
""",
    "screen": """\
schema_version: 1
# <experiment>/screens/<name>.yaml: groups on a grid, each widget a label and a binding.
title: Bench
groups:
  - title: Stage
    at: [1, 1]                      # row, column
    size: [1, 2]                    # rows, columns spanned
    tone: trace-1                   # a kit token, never a colour
    widgets:
      - {kind: setpoint, label: Stage X, bind: {device: U_Stage, role: val, axis: m1}}
      - {kind: button, label: Tweak +, bind: {device: U_Stage, role: twf, axis: m1}}
      - {kind: annotation, label: Home only with the beam off.}
  - title: Magnet
    at: [1, 3]
    widgets:
      - kind: toggle
        label: Output
        bind: {device: U_Supply, role: output_sp}
        confirm: Shutter the laser before switching.
      - {kind: readout, label: Gauge, bind: {pv: "U_Gauge:pressure"}}   # a DB device: read only
""",
    "home_layout": """\
schema_version: 1
# <experiment>/home.yaml: the Control Room's launcher. URLs are settings, never here.
areas:
  - title: Laser
    screens: [control_center, compressor]   # files in the screens folder
device_pages:
  - title: Cameras
    families: [ad_camera_chain]             # the picker lists the roster's devices of these
links: [scanner, portal, logbook, config_editor]
""",
    "camera_panel": """\
schema_version: 1
# <experiment>/camera_panels/<name>.yaml: cameras the Control Room shows together, by name.
# Up to 8, four to a row; each camera's frames come from its relay, never a URL here.
title: Amplifier chain
cameras:
  - {camera: UC_Amp2_IR_input, label: Amp 2 input}
  - {camera: UC_Amp3_IR_input, label: Amp 3 input}
  - {camera: UC_Amp4_IR_input}                   # no label: the tile reads the name
  - camera: UC_Amp4_IR_output
    label: Amp 4 output
    display: {colormap: inferno, scale: log, black: 40, white: 1800}   # how the panel opens it; saved from the viewer
""",
    "column_descriptions": """\
schema_version: 1
# <experiment>/column_descriptions.yaml: what each data column means, shown by the Data Portal.
# The key is the column's device name (without " Alias:...") or its alias alone. An analysis recipe's
# columns need no entry: the measure carries their meaning (an entry here overrides it).
columns:
  "1BL energy on target [J]":
    description: Energy of 1BL in the target chamber, from the beamsplitter reflection and the compressor's loss.
  "1BL FWHM [fs]":
    description: Was computed from the compressor position; the stages were rehomed, so the equation is wrong.
    status: outdated
""",
    "plot_settings": """\
schema_version: 1
# <experiment>/plot_settings/<name>.yaml: a set of the portal's Plot and Images pages.
# Every field has a default; a field this portal does not know is kept, not refused.
day: 2026-11-23                  # the scan the set reopens
scan: 12
x_auto: true                     # X is the open scan's variable
y: U_BCaveICT Python Results.ChA Beam Charge (pC)
y_fit: gaussian
xy_view: bin
extra_scans:
  - {day: 2026-11-22, scan: 4}
image_device: UC_TopView
image_zscale: shared
image_rois: {UC_TopView: [100, 80, 500, 400]}   # x0, y0, x1, y1 in pixels
""",
    "scan_type": """\
schema_version: 1
# <experiment>/scan_types/<name>.yaml: a kind of scan; its logbook tag is #type-<name>.
label: Energy scan
description: Gas-jet energy scans; magnetic spectrometer and charge.
recipes:                         # their summary figures are posted, in this order
  - py-magspec
  - ict-charge
plot_sets:                       # shared Plot-page sets (plot_settings/<set>.yaml), drawn on the scan
  - {set: charge-vs-param}              # page: plot (the XY plot or 2-D map, as the set's view says)
  - {set: magspec-strip, page: images}  # the Images page's grid
""",
    "analysis_recipe": """\
schema_version: 3
device: UC_TopView               # the device folder under scans/ScanNNN/; stems the products
output_name: UC_TopView_left     # optional: label outputs differently from the device
input: {kind: camera}            # or kind: line, with loading/x_scale/x_unit/label/storage_dtype
inputs:                          # frames the scan host loads and binds by name
  camera_background: {path: "{scan_dir}/computed_background.npy", fallback_level: 0}
steps:                           # in order, repeats allowed; the core's registry validates each
  - {step: background_frame, source: camera_background, alignment: samples}
  - {step: roi, bounds: [[350, 650], [0, 650]]}
  - {step: median, kernel: 3}
measure: {kind: beam, enabled_stats: [image_total, x_CoM, y_CoM]}
scan: {priority: 10, average_frames_first: false, save: true}
figure:                          # the per-frame draw: matplotlib keyword groups, overlays by id
  imshow: {cmap: plasma, vmin: 0}
  axes: {xlabel: x (px)}
  overlays: {projection_y: {hidden: true}}
summaries:                       # scan-level figures, each a frozen kind with its own options
  - {kind: image_grid, columns: 3}
  - {kind: average}
""",
    "analysis_group": """\
schema_version: 1
name: HTU_baseline
analyzers:
  - UC_TopView                   # bare ID: enabled, the diagnostic's own priority
  - {ref: U_FROG, enabled: false}
  - {ref: U_BCaveICT, priority: 1}
""",
    "himg_job": """\
schema_version: 1
kind: himg_compact               # or himg_to_stack / himg_restore
device: U_HasoLift               # the HASO device folder under scans/ScanNNN/
output_name: HasoLift_compact    # the portal lists the job under this label
scan: {priority: 6}
""",
    "scalar_job": """\
schema_version: 1
kind: scalar_columns             # new s-file columns from existing ones
columns:
  - name: UC_TopView x (mm)      # the new column; never a scanner column
    expr: x * 0.0244             # numbers, + - * / ** %, sqrt, log, ...
    inputs: {x: UC_TopView centroid_x}
  - name: charge ratio
    expr: a * b / c
    inputs: {a: U_BCaveICT charge, b: U_ICT2 charge, c: U_ICT3 charge}
""",
    "setup": """\
schema_version: 1
# <experiment>/setups/low_power.yaml: one setup per file, the file stem its name.
name: low_power
description: Amp4 off, the jet at its standby pressure
steps:
  - {do: set, device: U_HP_Daq, variable: AnalogOutput.Channel 1, value: 0.5}
  - {do: wait, seconds: 3}
  - {do: check, device: U_HP_Daq, variable: AnalogInput.Channel 1, expected: 0.5,
     tolerance: 0.02}               # a number matches within tolerance, a word exactly
  - {do: apply, setup: shutters_closed}   # another setup, inlined here; loops refused
captured:
  by: A. Operator
  at: "2026-11-07T18:02:00-08:00"
  readbacks:
    - {device: U_HP_Daq, variable: AnalogOutput.Channel 1}
""",
    "log_entry": """\
schema_version: 1
entry_id: 7f3a9c2b1d04
day: "2026-09-11"
book: scans                      # or ops: the operations log, day-level only
scan: 12                         # omit both scan and after for a day-level entry
author: S. Barber
tags: [jet]                      # parsed from the body's #jet at save
kind: note                       # or agent_analysis / agent_draft: written by an agent
status: kept
template: scan_note
body_md: |
  Charge rolloff onset moved to 4.1 mm after the #jet realignment.
  ![top view](attachments/7f3a9c2b1d04/topview.png)
payload:
  kind: analysis                 # optional machine-readable half
  analyzer: Array1DScanAnalyzer
  metrics: {onset_mm: 4.1}
attachments:
  - {id: 7f3a9c2b1d04, filename: topview.png, content_type: image/png,
     size_bytes: 48213, uploaded_at: "2026-09-11T17:42:10+00:00"}
created_at: "2026-09-11T17:40:02+00:00"
updated_at: "2026-09-11T17:42:10+00:00"   # moves on every change; edited_at only on text
version: 2
""",
}


def _kind_line(kind: str, model: type[BaseModel]) -> str:
    """The reference's line under a kind's heading: its tier and where it is kept.

    Parameters
    ----------
    kind : str
        The registry kind.
    model : type of pydantic.BaseModel
        Its document model (``tier`` ClassVar, when declared).

    Returns
    -------
    str
        ``Tier: `operator` · File: `<path>``` or the not-a-file reason; empty
        for a kind the storage table does not know (a test registry).
    """
    parts = []
    tier = getattr(model, "tier", None)
    if tier is not None:
        parts.append(f"Tier: `{tier}`")
    storage = KIND_STORAGE.get(kind)
    if isinstance(storage, FileStorage):
        parts.append(f"File: `{storage.path_pattern()}`")
    elif storage is not None:
        parts.append(f"Not a file: {storage.reason}")
    return " · ".join(parts)


def _type_name(annotation: Any) -> str:
    """Render a type annotation as a compact human-readable string.

    Parameters
    ----------
    annotation : Any
        A type annotation from a Pydantic field.

    Returns
    -------
    str
        A readable name such as ``list[str]`` or ``PositionRange | PositionList``.
    """
    if annotation is None or annotation is type(None):
        return "None"
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    # Unwrap Annotated[T, ...] (Pydantic discriminated unions arrive as
    # Annotated[Union[...], FieldInfo(discriminator=...)]) to the underlying
    # type — the metadata is noise in an operator reference.
    if origin is not None and getattr(origin, "__name__", "") == "Annotated":
        return _type_name(args[0])
    if hasattr(annotation, "__metadata__"):  # typing.Annotated instance
        return _type_name(annotation.__origin__)
    if origin in (typing.Union, types.UnionType):
        parts = [_type_name(a) for a in args if a is not type(None)]
        rendered = " | ".join(parts)
        if type(None) in args:
            rendered += " (optional)"
        return rendered
    if origin is typing.Literal:
        return " | ".join(repr(a) for a in args)
    if origin is not None:
        inner = ", ".join(_type_name(a) for a in args)
        name = getattr(origin, "__name__", str(origin))
        return f"{name}[{inner}]" if inner else name
    return getattr(annotation, "__name__", str(annotation))


def _default_repr(field: FieldInfo) -> str:
    """Render a field's default for the reference table.

    Parameters
    ----------
    field : pydantic.fields.FieldInfo
        The field to describe.

    Returns
    -------
    str
        ``"—"`` for required fields, otherwise a short default description.
    """
    if field.is_required():
        return "—"
    if field.default_factory is not None:
        produced = cast(Callable[[], Any], field.default_factory)()
        return "empty" if produced in ({}, [], "") else repr(produced)
    if field.default is PydanticUndefined:
        return "—"
    if isinstance(field.default, Enum):
        return repr(field.default.value)
    return repr(field.default)


def _operator_paragraph(model: type[BaseModel]) -> str:
    """Extract the first (operator-language) paragraph of a model docstring.

    Parameters
    ----------
    model : type of pydantic.BaseModel
        The model whose docstring to read.

    Returns
    -------
    str
        The first paragraph, whitespace-normalized; empty if undocumented.
    """
    doc = inspect.getdoc(model) or ""
    first = doc.split("\n\n", 1)[0]
    return " ".join(first.split())


def iter_nested_models(
    model: type[BaseModel], _seen: Optional[set[type[BaseModel]]] = None
) -> Iterator[type[BaseModel]]:
    """Yield *model* and every Pydantic model reachable from its fields.

    Parameters
    ----------
    model : type of pydantic.BaseModel
        The root model to walk.
    _seen : set, optional
        Internal recursion guard; leave unset.

    Yields
    ------
    type of pydantic.BaseModel
        Each distinct model class, depth-first, root first.
    """
    seen = _seen if _seen is not None else set()
    if model in seen:
        return
    seen.add(model)
    yield model

    def _walk(annotation: Any) -> Iterator[type[BaseModel]]:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            yield from iter_nested_models(annotation, seen)
            return
        for arg in typing.get_args(annotation):
            yield from _walk(arg)

    for field in model.model_fields.values():
        yield from _walk(field.annotation)


def _escape_cell(text: str) -> str:
    r"""Escape a Markdown table cell so pipes don't split columns.

    A ``|`` inside a cell (common in union types like ``A | B`` and in
    ``Literal`` renderings) must be escaped as ``\|`` or it is read as a
    column separator and breaks the table.

    Parameters
    ----------
    text : str
        Raw cell text.

    Returns
    -------
    str
        Cell text safe to place between table pipes.
    """
    return text.replace("|", "\\|")


def render_model_markdown(model: type[BaseModel], example: str | None = None) -> str:
    """Render one model as a Markdown reference section.

    Parameters
    ----------
    model : type of pydantic.BaseModel
        The model to document.
    example : str, optional
        Example YAML to include under the field table.

    Returns
    -------
    str
        Markdown: a heading, the operator paragraph, a field table, and the
        example (when given).
    """
    lines = [f"### {model.__name__}", ""]
    intro = _operator_paragraph(model)
    if intro:
        lines += [intro, ""]
    lines += [
        "| Field | Type | Required | Default | What it does |",
        "|---|---|---|---|---|",
    ]
    for name, field in model.model_fields.items():
        description = _escape_cell(" ".join((field.description or "").split()))
        extra = field.json_schema_extra
        if isinstance(extra, dict) and extra.get("tier"):
            description = f"*Tier: {extra['tier']}.* {description}"
        required = "yes" if field.is_required() else "no"
        type_name = _escape_cell(_type_name(field.annotation))
        default = _escape_cell(_default_repr(field))
        lines.append(
            f"| `{name}` | `{type_name}` | {required} | {default} | {description} |"
        )
    lines.append("")
    if example:
        lines += ["Example:", "", "```yaml", example.rstrip("\n"), "```", ""]
    return "\n".join(lines)


def render_reference(
    registry: Optional[Mapping[str, type[BaseModel]]] = None,
) -> str:
    """Render the full Markdown reference for every registered schema.

    Parameters
    ----------
    registry : mapping, optional
        kind → model mapping; defaults to
        :data:`geecs_schemas.SCHEMA_REGISTRY`.

    Returns
    -------
    str
        One Markdown document: a section per config kind, each covering the
        top-level model and every nested model it uses.
    """
    registry = SCHEMA_REGISTRY if registry is None else registry
    documented: set[type[BaseModel]] = set()
    out: list[str] = ["# GEECS config schema reference", ""]
    for kind, model in registry.items():
        out += [f"## `{kind}`", ""]
        kind_line = _kind_line(kind, model)
        if kind_line:
            out += [kind_line, ""]
        out.append(render_model_markdown(model, example=EXAMPLES.get(kind)))
        for nested in iter_nested_models(model):
            if nested is model or nested in documented:
                continue
            documented.add(nested)
            out.append(render_model_markdown(nested))
        documented.add(model)
    return "\n".join(out)


def render_page(
    registry: Optional[Mapping[str, type[BaseModel]]] = None,
) -> str:
    """Render the committed docs page: the generated-header line plus reference.

    Parameters
    ----------
    registry : mapping, optional
        kind → model mapping; defaults to
        :data:`geecs_schemas.SCHEMA_REGISTRY`.

    Returns
    -------
    str
        The full Markdown page (header comment + reference body), the exact
        text written to :data:`REFERENCE_PAGE`.
    """
    return f"{GENERATED_HEADER}\n\n{render_reference(registry)}\n"


def _repo_root() -> Path:
    """Return the repository root (three levels above this module).

    Returns
    -------
    pathlib.Path
        ``<repo>/`` — the parent of ``GEECS-Schemas/``.
    """
    # docgen.py → geecs_schemas/ → GEECS-Schemas/ → <repo root>
    return Path(__file__).resolve().parents[2]


def write_page(path: Optional[Path] = None) -> Path:
    """Write the reference page to disk and return where it was written.

    Parameters
    ----------
    path : pathlib.Path, optional
        Destination file; defaults to ``<repo>/`` + :data:`REFERENCE_PAGE`.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    destination = path if path is not None else _repo_root() / REFERENCE_PAGE
    destination.write_text(render_page(), encoding="utf-8")
    return destination


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point: regenerate the committed schema-reference page.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Destination file (default: <repo>/docs/geecs_schemas/schema_reference.md).",
    )
    args = parser.parse_args(argv)
    written = write_page(args.output)
    print(f"wrote {written}")


if __name__ == "__main__":
    main()
