<!-- GENERATED FILE — do not edit by hand.
     Regenerate with:  python -m geecs_schemas.docgen
     (or GEECS-Schemas/tests/generate_schema_reference.py).
     A no-drift test (tests/test_schema_reference.py) fails CI if this
     file falls out of step with the schema field descriptions. -->

# GEECS config schema reference

## `optimizer_config`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/optimizer_configs/<name>.yaml`

### OptimizerConfig

An optimization: search space, live measurements, derived outputs and generator.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `vocs` | `VOCS` | yes | — | GEST variables, objectives, constraints, constants and observables; compact input and typed canonical output are accepted. |
| `measurements` | `dict[str, SignalMeasurement \| DiagnosticMeasurement]` | yes | — | Named live scalar or diagnostic measurements. |
| `derived` | `dict[str, str \| PythonDerived]` | no | empty | Expressions or worker callables, in dependency order. |
| `generator` | `OptimizerGenerator` | yes | — | The generator recipe used to propose positions. |
| `run` | `OptimizationRun` | no | OptimizationRun(on_finish='best', seed_dumps=[], shots_per_step=5, max_iterations=None) | Run defaults and finish policy. |

Example:

```yaml
schema_version: 1
vocs:
  variables: {"Motor:Current": [-1, 1]}
  objectives: {camera.image_total: MAXIMIZE}
measurements:
  camera: {diagnostic: ExampleCamera, frames: per_bin}
generator: {name: bayes_turbo_standard}
run: {shots_per_step: 5, max_iterations: 20}
```

### VOCS

Variables, Objectives, Constraints, and other Settings (VOCS) data structure to describe optimization problems.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `variables` | `VariableDict` | yes | — | variable names with bounds or discrete sets |
| `objectives` | `ObjectiveDict` | no | {} | objective names with type of objective |
| `constraints` | `ConstraintDict` | no | {} | constraint names with a list of constraint type and value |
| `constants` | `ConstantDict` | no | {} | constant names and values passed to evaluate function |
| `observables` | `ObservableDict` | no | {} | observables tracked alongside objectives and constraints |

### SignalMeasurement

A subscribed scalar in the shot reading.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `reduce` | `'mean' \| 'median' \| 'min' \| 'max' \| 'sum' \| 'std' \| 'sem'` | no | 'mean' | Reduction of valid per-shot scalar values; sem is the mean's standard error, std(ddof=1)/sqrt(n), NaN under two shots (the worker refuses it under two shots a step, or on a per_bin diagnostic). |
| `min_shots` | `int` | no | 1 | Minimum valid shots needed for a finite measurement. |
| `signal` | `str` | yes | — | Device:Variable to read on every shot. |

### DiagnosticMeasurement

A diagnostic document applied to live frames.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `reduce` | `'mean' \| 'median' \| 'min' \| 'max' \| 'sum' \| 'std' \| 'sem'` | no | 'mean' | Reduction of valid per-shot scalar values; sem is the mean's standard error, std(ddof=1)/sqrt(n), NaN under two shots (the worker refuses it under two shots a step, or on a per_bin diagnostic). |
| `min_shots` | `int` | no | 1 | Minimum valid shots needed for a finite measurement. |
| `diagnostic` | `str` | yes | — | Diagnostic document ID (file stem). |
| `frames` | `'per_bin' \| 'per_shot'` | no | 'per_bin' | Analyze the mean frame, or analyze each frame before reducing scalars. |
| `overrides` | `dict[str, JsonValue]` | no | empty | Steps/measure overrides deep-merged into the diagnostic's recipe. |

### PythonDerived

Worker callable over the reduced scalars, for non-expressible objectives.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `python` | `str` | yes | — | Importable module:function accepting a scalar mapping and returning a float. |

### OptimizerGenerator

Generator recipe and its algorithm-specific settings.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `name` | `str` | yes | — | Worker generator recipe name. |
| `options` | `dict[str, JsonValue]` | no | empty | Recipe-specific options validated by the worker before opening a run. |

### OptimizationRun

Run defaults; queue-item arguments may override the iteration and shot budgets.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `on_finish` | `'best' \| 'hold'` | no | 'best' | Move to the best feasible observation, or hold; no best restores initial positions, except an open-loop settable, left at its last command. Relative pseudos always restore on unstage. |
| `seed_dumps` | `list[str]` | no | empty | Previous xopt_dump.yaml files; relative paths resolve beside this config. |
| `shots_per_step` | `int` | no | 5 | Successful strict acquisitions per iteration. |
| `max_iterations` | `int (optional)` | no | None | Iteration limit; required here or in the submitted plan arguments. |

## `preset`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/presets/<name>.yaml`

### Preset

A saved scan: the device group plus the plan call.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `name` | `str` | yes | — | The name clients use to pick this preset. |
| `description` | `str` | no | '' | What this scan is for — becomes the run's description (ScanStartInfo in the legacy ScanInfo file). |
| `trigger_profile` | `str (optional)` | no | None | Name of the trigger profile driving the shots. Leave unset to use the experiment default (experiment_defaults.yaml). |
| `native_image_save` | `bool (optional)` | no | None | Whether cameras whose frames the PVA gateway's file plugin captures also write their LabVIEW per-shot files (PNGs) this scan. Leave unset for the experiment default (experiment_defaults.yaml). Off keeps the plugin's HDF5 stack as those cameras' only record. A device without a file plugin (no PVA stream, a proprietary format) always writes its native files whatever this says, and a scalars-only entry (save_images off) is unaffected. |
| `background_telemetry` | `bool (optional)` | no | None | Whether every other logged scalar of the experiment — the variables the GEECS experiment database marks for scan logging (expt_device_variable, get='yes') on the devices not in this scan — is read into every row as well, softly: from the gateway's monitor cache, never waited on; a device that does not answer when the scan starts is left out of that scan with a log line, and one the gateway marks INVALID reads NaN. Leave unset for the experiment default (experiment_defaults.yaml). Off records this scan's own devices alone. |
| `scan_type` | `str (optional)` | no | None | The scan type this scan is, by its file's name in scan_types/ (e.g. 'electron-beams-standard'). Recorded in the scan's ScanInfo file; when the scan finishes, the type's plots are posted to its logbook entry. Leave unset for none: a type can still be set on the logbook card afterwards. |
| `devices` | `list[PresetDevice]` | no | empty | The devices recording this scan, one entry per device. Every subscribed scalar of each is a column of every row; each entry chooses whether its images are saved. An empty list scans with the motors' readbacks only. |
| `plan` | `PlanCall (optional)` | no | None | The stock plan call this preset submits. Unset means a device group with no scan attached yet. |

Example:

```yaml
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
```

### PresetDevice

One device of the group: it records every shot of the scan.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `device` | `str` | yes | — | GEECS device name exactly as it appears in the GEECS experiment database (MySQL), e.g. 'UC_ALineEbeam1'. |
| `save_images` | `bool` | no | True | Save the device's images / non-scalar files (camera frames, traces) beside the scalar data. Off records the device's scalars only — its per-shot readings still land in every row; the frames stay off the disk. Meaningless for a scalar-only device (nothing to save either way). |
| `required` | `bool` | no | True | Wait for this device on every shot (on, the default) and refire a shot it missed — a shot is not complete without its record. Off, the device still records every shot it takes into its own stream, joined to the shots by its timestamp, but never holds a shot or aborts the scan: use it for a slow or unreliable device whose data are welcome but not required. Only a device with a shot timestamp (acq_timestamp) or a native camera can be required; any other device is a condition, read in every row. |

### PlanCall

The stock plan the preset runs, with its arguments.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `name` | `str` | yes | — | The stock bluesky plan to run, e.g. 'count', 'scan', 'list_scan', 'grid_scan' — one of the names the worker registers. |
| `args` | `list[JsonValue]` | no | empty | Positional arguments after the detectors, in the plan's own order — e.g. ['EMQ1 Current', 1.2, 1.7, 6] for scan (motor, start, stop, number of points). A scan variable is a string: 'Device:Variable' or a scan-variable catalog name. |
| `kwargs` | `dict[str, JsonValue]` | no | empty | Keyword arguments — e.g. {num: 100} for count, {shots_per_step: 10} for the scan verbs (rows recorded at every position). |

## `scan_request`

Not a file: a plan parameter: built per submit from a preset, never saved

### ScanRequest

One complete scan, ready to submit: what to do, what to save, how to trigger.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 4 | Format version of this config file. Leave at 4 — tools update this automatically when the file format changes. |
| `mode` | `ScanRequestMode` | yes | — | What kind of scan: 'step' sweeps one or more axes, 'noscan' collects shots without moving anything. |
| `axes` | `list[ScanAxis]` | no | empty | For step scans: what to sweep. One entry is a simple 1-D scan; several entries form a grid visiting every combination, with the first axis as the outermost (slowest) loop and the last as the innermost (fastest). Leave empty for noscan. |
| `capture` | `CaptureSettings` | no | CaptureSettings(shots_per_step=1, acquisition=<AcquisitionMode.STRICT: 'strict'>, save_sets=[], background_telemetry=None, trigger_profile=None) | How shots are taken and what gets recorded: shots per step, acquisition discipline, save sets, the telemetry toggle and the trigger profile. Omit for a one-shot strict capture with no named save sets. |
| `description` | `str` | no | '' | Free-text note about this scan; it ends up in the scan's metadata and the experiment log. |

Example:

```yaml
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
```

### ScanAxis

One swept variable and the positions it visits.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `variable` | `str` | yes | — | The friendly name of the variable this axis sweeps (from the experiment's scan-variables catalog). |
| `positions` | `PositionRange \| PositionList` | yes | — | The positions this axis visits, either as {start, end, step} or as {values: [...]}. |

### PositionRange

Scan positions given as start / end / step size.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `start` | `float` | yes | — | First position of the sweep. |
| `end` | `float` | yes | — | Last position of the sweep. |
| `step` | `float` | yes | — | Spacing between positions. Its sign is ignored — the sweep direction comes from start and end. |

### PositionList

Scan positions given as an explicit list of values.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `values` | `list[float]` | yes | — | The exact positions to visit, in the order given. |

### CaptureSettings

How shots are taken and what gets recorded — the capture concern.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `shots_per_step` | `int` | no | 1 | How many shots to take at each scan position / grid point (or in total for a noscan). |
| `acquisition` | `AcquisitionMode` | no | 'strict' | 'strict' fires shot by shot and guarantees every device is in every row; 'free_run' lets the trigger run at the machine rate and matches devices up by timestamp. |
| `save_sets` | `list[str]` | no | empty | Names of the save sets — reusable named device groups — recorded for this scan; devices are unioned across them. Each names the devices that get guarantees (completeness, dialogs, images, rituals). A bare string is accepted and stored as a one-element list. Empty means no required devices beyond scan bookkeeping. |
| `background_telemetry` | `bool (optional)` | no | None | Also log every other live experiment device as best-effort snapshot columns — the variables the GEECS experiment database marks for scan logging (MySQL table expt_device_variable, get='yes') — read from the gateway's always-on monitor cache: read-only and never waited on, so it cannot slow or stall the scan; dead devices are dropped with a log line, never a dialog or abort. Leave unset to inherit the experiment default; set true/false to override for this scan. |
| `trigger_profile` | `str (optional)` | no | None | Name of the trigger profile that drives the shot trigger. Unset means the scan does not manage the trigger. |

## `scan_variables`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/scan_devices/scan_variables.yaml`

### ScanVariables

The experiment's catalog of scannable variables, keyed by friendly name.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `variables` | `dict[str, ScanVariable \| PseudoScanVariable]` | yes | — | All scannable variables, keyed by the friendly name shown when setting up a scan. |

Example:

```yaml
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
```

### ScanVariable

A friendly name for one device variable you can scan.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `target` | `str` | yes | — | The device variable this name moves, written as 'Device:Variable', e.g. 'U_ESP_JetXYZ:Position.Axis 3'. |
| `kind` | `'motor' \| 'setpoint'` | no | 'setpoint' | 'setpoint' = write the value and wait for the device to accept it (the default). 'motor' = additionally poll the readback until the device reports it arrived — use for real positioners. |
| `description` | `str (optional)` | no | None | Free text for the people who edit this file: what the variable is for, units, anything the name does not say. |
| `confirm` | `str (optional)` | no | None | Optional 'Device:Variable' that *measures* the result when it differs from the variable being set — e.g. set a supply's current limit but confirm on its measured current. Leave unset when the set variable is also the readback (the common case). Declared but not yet enforced by the engine in v1. |

### PseudoScanVariable

A friendly name that moves several devices together from one number.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'pseudo'` | yes | — | Variable type. 'pseudo' moves several devices from one number. |
| `targets` | `list[PseudoComponent]` | yes | — | The devices this variable moves, each with its own formula. |
| `mode` | `CompositeMode` | yes | — | 'absolute' = each device goes exactly where its formula says. 'relative' = each device is offset from where it was when the scan started. |
| `description` | `str (optional)` | no | None | Free text for the people who edit this file — for a steering bump, the geometry and assumptions behind the coefficients (drift lengths, equal kick per ampere), so the numbers can be audited later. |
| `inverse` | `str (optional)` | no | None | Formula recovering the scanned number from the components' positions. Name a component by its device name when only one target uses that device ('U_ChicaneInner'), or always by its full target with every non-alphanumeric character replaced by '_' ('U_ESP302_02_Position_Axis_3'): e.g. '560968.636 * U_ChicaneInner**2 / 100**2'. Required when a 'forward' is not linear in the scanned value; leave unset for linear relations, which the software inverts itself. |

### PseudoComponent

One device a pseudo variable moves, and the formula for its value.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `target` | `str` | yes | — | The device variable to move, written as 'Device:Variable', e.g. 'U_S1H:Current'. |
| `forward` | `str` | yes | — | Formula for this device's value in terms of the scanned number: plain arithmetic with 'composite_var' (or its short alias 'x') as the scanned value — e.g. 'composite_var * -2', 'x * -2', or '8.5 + (composite_var-10)*2.5'. |

## `trigger_profile`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/shot_control_configurations/<name>.yaml`

### TriggerProfile

The device writes that drive the machine through its trigger states.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `2` | no | 2 | Format version of this config file. Leave at 2 — tools update this automatically when the file format changes. |
| `name` | `str` | yes | — | The name scans use to refer to this trigger profile. |
| `states` | `dict[TriggerState, list[TriggerWrite]]` | no | empty | For each trigger state, the writes that put the machine into it, applied in order from top to bottom. A transition may write several devices. Omit a device variable from a state to leave it untouched. |
| `description` | `str` | no | '' | Optional note about what setup this profile is for. |
| `use_scan_mode` | `bool` | no | False | Run scans under this profile in GEECS scan mode, as Master Control drives the devices: the worker announces the scan to the experiment's devices (ScanStart), pushes each shot's save path to them before the fire, and ends the scan (ScanEnd) when the run closes. A device then acquires once per announced shot, saves shot-numbered files and applies its own database start/end values. Off by default. Strict acquisition only: a fly run and the calibration plans refuse such a profile. A profile with this flag and no writes at all is the box-less case — the shot message is the only trigger. |
| `shot_gate` | `ShotGateSpec (optional)` | no | None | A permission-to-fire service the worker waits on before every shot: a 'safe' received after the previous shot permits the next; unreachable or not safe holds it, and a long hold pauses the scan. Leave empty for no gate. |

Example:

```yaml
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
```

### TriggerWrite

One device variable set during a state transition.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `device` | `str` | yes | — | The device to write to, e.g. 'U_DG645_ShotControl' or a gas-jet controller — any settable device can take part in a transition. |
| `variable` | `str` | yes | — | Which variable on the device to set, e.g. 'Trigger.Source'; on a device served by its own EPICS IOC (native_devices.yaml), one of its family's roles, e.g. 'trigger_source'. |
| `value` | `str` | yes | — | The value to send, exactly as the device expects it — a number as text ('4.0'), a word ('on'), or a device option name ('External rising edges'). |

### ShotGateSpec

A software interlock server the worker waits on before every shot.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `host` | `str` | yes | — | The service's host name or IP address on the facility network. |
| `port` | `int` | yes | — | The service's TCP port. |
| `hold_pause_s` | `float` | no | 60.0 | Seconds a shot waits for permission before the scan pauses with the service's reason (resuming waits again; a pause never fires). |
| `holdoff_s` | `float` | no | 0.0 | Seconds added to the time a shot is fired before a safe verdict counts as the next shot's permission: its data must be taken that much after the fire (or, for a verdict with no data stamp, received that much after it). Covers a device clock ahead of the worker's, and, for interlocks with no data stamp, the time the server takes to see a shot. A device clock behind the worker's cannot be covered here: the clocks must agree. |

## `experiment_defaults`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/experiment_defaults.yaml`

### ExperimentDefaults

Per-experiment fallbacks applied where a scan request is silent.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `trigger_profile` | `str (optional)` | no | None | Name of the trigger profile to use when a scan doesn't name one. Leave unset if scans must always choose explicitly. |
| `native_image_save` | `bool` | no | True | Whether cameras whose frames the PVA gateway's file plugin captures also write their LabVIEW per-shot files (PNGs) when a scan does not say (the preset's 'native_image_save' unset). On by default: the dual-write is the rollout's parity evidence until PNG retirement (GEECS-Plugins#738). Set false to run the experiment on the plugin's HDF5 stacks alone; a device without a file plugin always keeps its native files. The worker reads this at every scan, so an edit takes effect at the next scan without reopening its environment. |
| `apply_db_scan_defaults` | `bool` | no | True | RESERVED AND NOT HONORED. The DB's scan start/end writes (MySQL table expt_device_variable: rows with set='yes', their startvalue/endvalue) are applied by the DEVICE itself on the ScanStart/ScanEnd commands of GEECS scan mode, never by the engine: under a trigger profile with use_scan_mode they take effect exactly as under Master Control, and without one they do not. This flag changes neither. Kept for a possible future engine-side application. This is the set-side only: the get-side 'db_scalars' (standard telemetry) and 'background_telemetry' are separate and remain active. |
| `background_telemetry` | `bool` | no | True | Read every logged scalar of the experiment that is not in a scan's device group — the variables the GEECS experiment database marks for scan logging (MySQL table expt_device_variable, get='yes') — into every row of the scan as well, the way Master Control did: softly, from the gateway's monitor cache, never waited on. A device that does not answer when the scan starts is left out of that scan with a log line (and named in the run's start document), one the gateway marks INVALID reads NaN; nothing here can stall or fail a scan. On by default so no data is silently lost; a preset can override it with its own 'background_telemetry'. The worker reads this at every scan, so an edit takes effect at the next scan without reopening its environment. |
| `ecs_live_dump` | `bool` | no | False | Write Master Control's ECS live dump at every scan's start: 'ECS Live dumps/Scan<N>.txt' beside the day's scans folder, every settable variable of the experiment read once before the scan's first move, in Master Control's file format (a variable that cannot be read is left out). Where Master Control still runs, its own Scan<N>.txt is moved aside to Scan<N>.master_control.txt. Off by default; when the defaults cannot be read it stays off. The worker reads this at every scan, so an edit takes effect at the next scan without reopening its environment. |
| `description` | `str` | no | '' | Optional note about what these defaults are for. |

Example:

```yaml
schema_version: 1
# applied only where a scan request is silent
trigger_profile: htu_shot_control
background_telemetry: true   # soft-log every live device not in the save set
description: "HTU standing defaults"
```

## `interlocks`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/interlocks/<name>.yaml`

### InterlockSet

The experiment's software interlocks, watched by the interlock server.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `interlocks` | `list[Interlock]` | no | empty | The interlocks, in display order. |
| `stale_after_s` | `float (optional)` | no | 5.0 | Seconds without an update from a device before every interlock reading it trips. Leave empty for devices that publish only on a change (a disconnect still trips). |

Example:

```yaml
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
```

### Interlock

One interlock: a name and the conditions that make it unsafe (any one is enough).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `name` | `str` | yes | — | Short name shown to operators and on the status stream. |
| `description` | `str` | no | '' | Optional note on what this interlock protects. |
| `enabled` | `bool` | no | True | Set false to keep the entry without arming it (shown as not armed, never counted in the verdict). |
| `conditions` | `list[ThresholdCondition \| AlignmentCondition \| StaleCondition \| ExternalCondition \| ConfigChangeCondition]` | yes | — | The conditions watched; the interlock is unsafe while any one of them is. List several to report them under one name. |
| `settle_s` | `float` | no | 0.0 | Seconds every condition must stay safe after a trip before the interlock reports OK again. |

### ThresholdCondition

Unsafe when a variable crosses a limit.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'threshold'` | yes | — | Condition type. 'threshold' compares one variable to a limit. |
| `device` | `str` | yes | — | Device to watch, e.g. 'U_HP_Vacuum'. |
| `variable` | `str` | yes | — | Variable on the device, e.g. 'Pressure'. |
| `operator` | `'<' \| '<=' \| '>' \| '>=' \| '==' \| '!='` | yes | — | The reading is UNSAFE when 'value <operator> limit' holds, e.g. '>' trips above the limit. |
| `limit` | `float` | yes | — | The limit the reading is compared against (a finite number). |
| `hysteresis` | `float` | no | 0.0 | How far back past the limit the reading must come before the interlock counts as safe again (0 = resume as soon as it is back). |

### AlignmentCondition

Unsafe when a variable strays from a target variable by ``tolerance`` or more.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'alignment'` | yes | — | Condition type. 'alignment' compares a variable with a target variable. |
| `device` | `str` | yes | — | Device carrying the watched variable. |
| `variable` | `str` | yes | — | The watched variable, e.g. 'CentroidX'. |
| `target_device` | `str (optional)` | no | None | Device carrying the target variable (default: the same device). |
| `target_variable` | `str` | yes | — | The target variable, e.g. 'TargetX'. |
| `tolerance` | `float` | yes | — | UNSAFE when \|value - target\| is this large or larger (in the variable's units). |
| `hysteresis` | `float` | no | 0.0 | How much closer than the tolerance the value must come before the interlock counts as safe again. |

### StaleCondition

Unsafe when a device stops publishing.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'stale'` | yes | — | Condition type. 'stale' trips when a device stops publishing. |
| `device` | `str` | yes | — | Device to watch. |
| `max_age_s` | `float (optional)` | no | None | Seconds without a new update before the device counts as stale. Leave empty to trip only on a disconnect. |

### ExternalCondition

Unsafe while an external program says so over UDP.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'external'` | yes | — | Condition type. 'external' follows UDP status packets. |
| `port` | `int` | yes | — | UDP port the interlock server listens on for this signal. Conditions naming the same port share one signal. |
| `source` | `str` | no | '' | Optional name of the sending program, shown to operators. |
| `sender` | `str` | yes | — | The sending computer's IPv4 address. Only its packets count: a packet from any other address is unsafe, so no other host can clear the signal. |
| `max_age_s` | `float (optional)` | no | None | Seconds without a packet before the signal counts as lost. Leave empty when the sender transmits only on a change (silence is normal). |

### ConfigChangeCondition

Unsafe when device settings change from the values they had when armed.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'config_change'` | yes | — | Condition type. 'config_change' trips when settings move from their armed values. |
| `device` | `str` | yes | — | Device carrying the settings. |
| `variables` | `list[str]` | yes | — | The settings to hold, e.g. ['Exposure', 'Gain']. |

## `derived_channels`

Tier: `maintainer` · File: `scanner_configs/experiments/<experiment>/gateway/derived_channels.yaml`

### DerivedChannels

A file of computed read-only PVs for the CA gateway.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `derived_channels` | `list[DerivedChannel]` | no | empty | Derived PVs to expose. Each entry computes one read-only float PV from numeric push-frame values. Cross-device entries use latest-value semantics with stale_after. |

Example:

```yaml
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
```

### DerivedChannel

One read-only float PV computed from a numeric expression.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `device` | `str` | yes | — | Device component of the output PV, e.g. 'U_ChamberVac' for 'undulator:u_chambervac:pressure'. This may be semantic and does not need to be a real GEECS hardware device. |
| `variable` | `str` | yes | — | Variable component of the output PV, e.g. 'Pressure'. The gateway normalizes it using the same rules as raw GEECS variables. |
| `expression` | `str` | yes | — | Numeric formula for the output value, using input symbols and the gateway's restricted arithmetic subset. Example: '10**(v - 5)'. |
| `inputs` | `list[DerivedInput]` | yes | — | Input variables available to the expression. Inputs from one source device are frame-coherent; inputs spanning devices use latest-value semantics and require stale_after. |
| `stale_after` | `float (optional)` | no | None | Maximum input age in seconds for latest-value derived channels. Required when inputs span more than one source device. Leave unset for same-device frame-coherent expressions. |
| `experiment` | `str (optional)` | no | None | Optional experiment prefix override for the output PV. Leave unset to use the gateway's launched experiment. |
| `pv` | `str (optional)` | no | None | Optional explicit output PV variable component. Leave unset to use the 'variable' field. |
| `egu` | `str` | no | '' | Engineering units displayed by CA clients, e.g. 'Torr'. |
| `precision` | `int` | no | 3 | Number of decimal places CA clients should display. |
| `lo` | `float (optional)` | no | None | Optional lower display limit for the output PV. This is metadata only; it is not an alarm or control limit. |
| `hi` | `float (optional)` | no | None | Optional upper display limit for the output PV. This is metadata only; it is not an alarm or control limit. |
| `deadband` | `float` | no | 0.0 | Monitor deadband for the computed float value. Leave at 0.0 to post every changed value and suppress only exact repeats. |
| `description` | `str` | no | '' | Operator-facing note describing what the derived PV represents, for example the gauge model or calibration provenance. |

### DerivedInput

One source variable bound to a symbol in a derived-channel formula.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `symbol` | `str` | yes | — | Python-style symbol used in the expression, e.g. 'v' for a voltage input. Must be a valid identifier and must not shadow a reserved math function or constant. |
| `device` | `str` | yes | — | GEECS source device that provides this input variable, e.g. 'U_DaqPad1'. Inputs may span devices only when the derived channel declares stale_after. |
| `variable` | `str` | yes | — | GEECS source variable on the input device, e.g. 'Analog Input 10'. The gateway subscribes to it even if it is not exposed as its own raw readback PV. |

## `archive_policy`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/archiver/archive_policy.yaml`

### ArchivePolicy

The experiment's archive-set exceptions and sampling defaults.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `exclude` | `list[str]` | no | empty | *Tier: maintainer.* fnmatch globs over full lowercase PV names that the derived rule would include but this experiment does not archive. |
| `include` | `list[str]` | no | empty | *Tier: maintainer.* Full PV names to archive beyond what the rule derives: a gateway diagnostic such as 'undulator:cagateway:uptime', or a record of a native IOC no registry describes, such as a live analysis's 'undulator:bcaveict_charge:charge_pC_RBV'. Listed PVs are never paused by onboarding; 'exclude' does not apply to them. |
| `include_setpoints` | `bool` | no | True | *Tier: maintainer.* Archive the ':SP' setpoint PV of every settable variable. They change only on puts and carry the operator's intent and the refused-write alarm history. |
| `include_status` | `bool` | no | True | *Tier: maintainer.* Archive every device's 'connected' status PV (state changes only) and the gateway's own heartbeat and devices_connected. |
| `include_derived` | `bool` | no | True | *Tier: maintainer.* Archive the gateway's derived channels declared in the experiment's gateway/derived_channels.yaml. |
| `default_sampling_period` | `float` | no | 1.0 | Sampling period (seconds) for PVs no override matches. |
| `default_sampling_method` | `'MONITOR' \| 'SCAN'` | no | 'MONITOR' | Sampling method for PVs no override matches. |
| `sampling_overrides` | `list[SamplingOverride]` | no | empty | Per-glob sampling rules; the last matching entry wins per field. |

Example:

```yaml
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
```

### SamplingOverride

A sampling rule for the PVs matching one glob.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `match` | `str` | yes | — | fnmatch glob over the full lowercase PV name. |
| `sampling_period` | `float (optional)` | no | None | Sampling period in seconds (the appliance's samplingperiod). |
| `sampling_method` | `'MONITOR' \| 'SCAN' (optional)` | no | None | MONITOR (store every change the appliance is sent; the period only sizes its buffer) or SCAN (store the latest value once per period). |

## `shot_offsets`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/shot_offsets.yaml`

### ShotOffsets

The experiment's measured per-device drain offsets.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `reference` | `str` | yes | — | The ophyd object name of the device the offsets are measured against — the one that stamped first. Its own offset_s is 0.0. Only differences matter, so which device this is carries no meaning beyond anchoring the numbers. |
| `devices` | `dict[str, DeviceOffset]` | no | empty | Ophyd object name (e.g. 'uc_amp3_ir_input') → that device's measured offset. A device absent from this mapping keeps the 0.0 default, which is correct only if it really stamps with the reference. |
| `measured_at` | `str (optional)` | no | None | ISO-8601 timestamp of the measurement, with offset. Informational, but the thing to look at when a join goes wrong: a calibration older than the last camera or server change is suspect. |
| `trigger_profile` | `str (optional)` | no | None | Trigger profile the measurement fired through. Recorded because a profile that drives a different trigger box would measure different latencies. |
| `trigger_rate_hz` | `float (optional)` | no | None | Rep rate the measurement was taken at, Hz. Load-bearing provenance, not decoration: a camera that pipelines — exposing the next frame while draining the last — has a rate-DEPENDENT offset. Measured on HTU 2026-09-12: an un-ROI'd camera's offset shifted 11.3 ms between 1 Hz and 5 Hz while an ROI'd one moved 0.2 ms. Calibrate at the rate you intend to run at, and compare this field against it before trusting the numbers. |
| `description` | `str` | no | '' | Optional note about this measurement. |

Example:

```yaml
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
```

### DeviceOffset

One device's measured edge-to-stamp latency, relative to the reference.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `offset_s` | `float` | yes | — | Seconds after the reference device that this device stamps the same shot — the mean over the shots that contributed. The reference device's own value is 0.0. Subtracted from this device's acq_timestamp before frames are matched to shot rows. |
| `scatter_s` | `float` | no | 0.0 | Peak-to-peak spread of this device's per-shot offset across the measurement, seconds. Expect up to ~10 ms from ordinary host clock dither; markedly more than the other devices in the set means this machine's timekeeping is worth looking at. |
| `shots` | `int` | no | 1 | How many complete shots were averaged into this offset. A shot counts only when every device in the set delivered, so this is the same for every device of one measurement; shots that some device missed were discarded and retaken, and appear only in the calibration plan's log. |
| `geecs_device` | `str` | no | '' | GEECS device name this offset was measured for, e.g. 'UC_Amp3_IR_input'. Informational: the mapping key is the ophyd object name the runtime uses. |

## `native_devices`

Tier: `maintainer` · File: `scanner_configs/experiments/<experiment>/native_devices.yaml`

### NativeDevices

The experiment's devices served by native EPICS IOCs, by GEECS device name.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `devices` | `dict[str, AravisCamera \| ArrayDetector \| EpicsMotor \| SetpointDevice \| Sensor \| Witness]` | no | empty | GEECS device name (e.g. 'UC_ExampleCam') → its kind and settings. The IOC serves it under the derived prefix '<experiment>:<device>:'; the device must not also be enabled in the GEECS DB. |

Example:

```yaml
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
```

### AravisCamera

A GigE Vision camera behind ADAravis, writing HDF5 through its IOC's own file plugin.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'aravis_camera'` | yes | — | Device kind: 'aravis_camera' (an areaDetector ADAravis camera). |
| `template` | `str (optional)` | no | None | The family file the device instantiates, of a kind the entry accepts (its own kind; a sensor also a wavefront sensor's); absent: the kind's default (REGISTRY_KIND_FAMILIES). A device also in panel_devices.yaml names the same family there. Older readers refuse the key: write it only once every reader has this schema. |
| `trigger_source` | `'line0' \| 'line1' \| 'software'` | yes | — | Where each frame comes from. 'line0' / 'line1': the camera's hardware input on that line (a Basler's opto-isolated input is Line1, a FLIR Blackfly's Line0), wired to a timing-system output gated by the trigger box; the line must be one of the camera's own TriggerSource choices. 'software': the scan worker presses the camera's software trigger at each shot (exposed when the worker says go, not when the laser fires). |

### ArrayDetector

A scope or spectrometer behind its contract's areaDetector chain (``NATIVE_DEVICES.md`` §9).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'array_detector'` | yes | — | Device kind: 'array_detector' (a scope or spectrometer behind its contract's areaDetector chain). |
| `template` | `str (optional)` | no | None | The family file the device instantiates, of a kind the entry accepts (its own kind; a sensor also a wavefront sensor's); absent: the kind's default (REGISTRY_KIND_FAMILIES). A device also in panel_devices.yaml names the same family there. Older readers refuse the key: write it only once every reader has this schema. |
| `trigger_source` | `'external' \| 'free_run'` | yes | — | Where each capture comes from. 'external': an edge at the device's trigger input (the scope contract's TriggerMode Normal, the spectrometer contract's External), wired to a timing-system output gated by the trigger box, as a camera's line is. 'free_run': the device captures on its own clock, answering no edge (the scope contract's Free run, the spectrometer's Internal, the simulator), so a capture is matched to a row by its stamp alone; the scan worker admits it in fly runs only (a strict run is trigger-gated). The worker builds the scope_contract template (a spectrometer_contract entry refuses its environment until built); readers on an older schema refuse the whole file. |

### EpicsMotor

A positioner: one device, one EPICS motor record per axis.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'epics_motor'` | yes | — | Device kind: 'epics_motor' (EPICS motor records, one per axis). |
| `template` | `str (optional)` | no | None | The family file the device instantiates, of a kind the entry accepts (its own kind; a sensor also a wavefront sensor's); absent: the kind's default (REGISTRY_KIND_FAMILIES). A device also in panel_devices.yaml names the same family there. Older readers refuse the key: write it only once every reader has this schema. |
| `axes` | `list[str]` | yes | — | The axes, as the motor record names under the device's prefix (e.g. ['x', 'y', 'z'] for '<experiment>:<device>:x' …). Each is a scan axis 'Device:axis'. The record owns the axis's limits, units and deadband. |
| `aliases` | `dict[str, str]` | no | empty | Operators' short names for the device's scan axes, by axis: {'m3': 'Jet_Z (mm)'}. Display only: a picker lists an aliased axis first and shows the name beside 'Device:axis', which is what a request stores, so renaming one breaks nothing. The native counterpart of the GEECS DB's per-instance variable alias. Older readers refuse the key: write it only once every reader has this schema. Spaces and punctuation are fine; at most 40 characters, none of them a control or invisible character (a tab, a newline, a non-breaking or zero-width space). |

### SetpointDevice

A setpoint device: a supply's plain records (``NATIVE_DEVICES.md`` §8).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'setpoint_device'` | yes | — | Device kind: 'setpoint_device' (a supply's plain records: setpoint, readback, status bits). |
| `template` | `str (optional)` | no | None | The family file the device instantiates, of a kind the entry accepts (its own kind; a sensor also a wavefront sensor's); absent: the kind's default (REGISTRY_KIND_FAMILIES). A device also in panel_devices.yaml names the same family there. Older readers refuse the key: write it only once every reader has this schema. |
| `settables` | `dict[str, SetpointSettable]` | yes | — | The settables, by readback record name under the device's prefix (e.g. {'current': {timeout: 10}} for '<experiment>:<device>:current', written at the family's setpoint role for it, 'current:SP', and confirmed within the IOC's set tolerance, 'current:TOL'). Each must be a readback the family writes through a setpoint role with a 'tolerance_by', or, open loop (confirm: none), a setpoint record the family reads back in no way (e.g. {'Ao2': {confirm: none, settle: 1}}). Each is a scan axis 'Device:record' and a setup's set target. |
| `readbacks` | `list[str]` | no | empty | Further numeric readback records, read into each row beside the settables' own (e.g. ['voltage']). |
| `status` | `list[str]` | no | empty | Status bits, two-state records that read 1 when tripped (e.g. ['fault', 'interlock']): a set is refused while one reads 1 and fails if one rises while it waits. |
| `aliases` | `dict[str, str]` | no | empty | Operators' short names for the device's scan axes, by axis: {'m3': 'Jet_Z (mm)'}. Display only: a picker lists an aliased axis first and shows the name beside 'Device:axis', which is what a request stores, so renaming one breaks nothing. The native counterpart of the GEECS DB's per-instance variable alias. Older readers refuse the key: write it only once every reader has this schema. Spaces and punctuation are fine; at most 40 characters, none of them a control or invisible character (a tab, a newline, a non-breaking or zero-width space). |

### SetpointSettable

One settable of a setpoint device: how a scan knows a set arrived.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `timeout` | `float` | no | 10.0 | Seconds the scan worker waits for the readback to arrive within the IOC's set tolerance after the write, before the set fails: the client's patience, not a device fact. Size it for the slowest ramp plus the readback's scan period. The tolerance itself is the IOC's record (the family's tolerance_by role, e.g. current:TOL), never written here. On an open-loop settable it bounds the put alone. |
| `confirm` | `'readback' \| 'none'` | no | 'readback' | How a set is known to have arrived: 'readback' (the default: the readback within the IOC's set tolerance) or 'none' (open loop: the put, then 'settle' seconds). 'none' is allowed only on a record the family writes with no readback (a DAQ's analog output): a settable that has one is confirmed. |
| `settle` | `float (optional)` | no | None | Open loop only, and required there: seconds the scan waits after an accepted write before going on, the time the driven hardware takes to follow (e.g. a pressure controller's ~1 s). 0 says no wait. |

### Sensor

A sensor: a read-only device's plain readbacks, recorded in every row (a gaussmeter's field).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'sensor'` | yes | — | Device kind: 'sensor' (a read-only device's readbacks, one row column each; nothing written). |
| `template` | `str` | yes | — | The family file the device instantiates, a sensor family (e.g. 'ls455') or a wavefront sensor's ('wfs_contract'). Required: the kind has no default family. A device also in panel_devices.yaml names the same family there. |
| `readbacks` | `list[str]` | yes | — | The numeric readback records read into each row, by record name under the device's prefix (e.g. ['rawfield', 'field'] for '<experiment>:<device>:rawfield' …). Each must be a numeric readback role of the family. |

### Witness

A trigger domain's witness: a hardware count of its edges, the count's stamp, an epoch.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'witness'` | yes | — | Device kind: 'witness' (a counter of a trigger domain's edges). |
| `template` | `str (optional)` | no | None | The family file the device instantiates, of a kind the entry accepts (its own kind; a sensor also a wavefront sensor's); absent: the kind's default (REGISTRY_KIND_FAMILIES). A device also in panel_devices.yaml names the same family there. Older readers refuse the key: write it only once every reader has this schema. |
| `counter` | `str` | no | 'Counter1' | The counter record's name stem under the device's prefix: the count is '<counter>Counts'. It must be the family's count record. |
| `domain` | `str` | no | 'main' | The trigger domain it counts (a plain word): the edges every synchronous device of that domain sees. One witness per domain; strict runs record the 'main' domain's. |

## `family_file`

Tier: `code` · Not a file: package data (geecs_schemas/epics/families/): shown read-only as 'code', changed by a PR to GEECS-Plugins

### FamilyFile

The records of one IOC record template, by role: what every device of the family serves.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `template` | `str` | yes | — | The record template's name (the file's stem), e.g. 'motor_record'. |
| `kind` | `'aravis_camera' \| 'epics_motor' \| 'setpoint_device' \| 'array_detector' \| 'sensor' \| 'witness' \| 'live_analysis' \| 'live_wavefront' \| 'live_frog' \| 'feedback_loop' \| 'wavefront_sensor'` | yes | — | The native-device kind whose devices instantiate the template; 'live_analysis', 'live_wavefront', 'live_frog', 'feedback_loop' and 'wavefront_sensor' are kinds of a panel device only. |
| `description` | `str` | yes | — | One line: what the template is and where it comes from. |
| `per_axis` | `bool` | no | False | The records repeat per axis (the motor record): every suffix is under '<prefix><axis>' for each axis the device names, but a role marked shared, which is the device's own, at the prefix. |
| `roles` | `list[Role]` | yes | — | The template's records, by role, in the page's order. |
| `actions` | `dict[str, FamilyAction]` | no | empty | The page's actions and the roles each writes; a device may permit a subset. When there are actions, every writable role belongs to one. Empty: every writable role is its own permission. |
| `panel` | `Panel (optional)` | no | None | How the kind's device page lays the roles out (the rail's groups, the readings strip); absent: the page's own default. |

Example:

```yaml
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
```

### Role

One record of the template, by what it does for a page.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `name` | `str` | yes | — | The role's name: a plain word, unique in the family; it keys the device stream. |
| `suffix` | `str` | yes | — | The record (or record field, e.g. '.RBV') under the device's prefix that the role reads; for a command, the record pressed. |
| `type` | `'readback' \| 'setpoint' \| 'enum' \| 'bit' \| 'command' \| 'array' \| 'image' \| 'counter'` | yes | — | What the value is and the widget a page draws: readback, setpoint, enum (shown by its state name), bit (0/1), command (a press), array (read on request), image (the frame source), counter (a plugin's frame counter, which judges freshness). |
| `label` | `str` | yes | — | What a page calls it. |
| `units` | `str (optional)` | no | None | The units the value travels in, where the record carries none (a record's EGU wins when it has one). |
| `level` | `'operator' \| 'expert'` | no | 'operator' | 'operator': on the page by default; 'expert': in the expert view only. |
| `writable` | `bool` | no | False | Whether a page may write it. Setpoints and commands always are; readbacks, counters, arrays and images never are; an enum or a bit says. |
| `write` | `str (optional)` | no | None | The record a write goes to, when it is not 'suffix' (the setpoint beside an _RBV readback). Implies writable. |
| `confirm` | `'hazard' (optional)` | no | None | 'hazard': the page asks the operator to confirm the write, naming device, role and value (a supply's output, a motor's home). |
| `archive` | `bool` | no | False | The archiver takes it: the history an engineer reads later (readbacks, setpoints, limit switches, fault bits). |
| `autosaved` | `bool` | no | False | The IOC's autosave restores this setting's last value at boot (its request files in geecs-epics); descriptive only, not a power-on default an operator chooses. False also where no request file documents it. |
| `locked` | `bool` | no | False | Refused while a run holds the device (the run lock), or while the lock cannot be read: what a scan saves. |
| `settled_by` | `str (optional)` | no | None | A write whose put completes only when the work ends (an acquire, a move) is dispatched without waiting and settles when this role says so: the readback that confirms it, or the motor's done flag. |
| `readback` | `str (optional)` | no | None | A setpoint's readback, shown beside it (a motor's .RBV beside .VAL). |
| `tolerance` | `float (optional)` | no | None | On a setpoint: how far its measured value may sit from the setpoint, in the role's units, before a page marks them as differing once a write has settled. Absent: 'tolerance_by', else the record's precision (one unit in the last digit shown), else exact. |
| `tolerance_by` | `str (optional)` | no | None | On a setpoint: the readback whose value is that tolerance, where the IOC keeps one (the motor record's retry deadband, RDBD; a supply's constant <readback>:TOL, read once). It is a tolerance only while connected, not INVALID and above zero; anything else is none, never exact, and a page judges nothing. |
| `fresh_by` | `str (optional)` | no | None | The counter role whose advance makes this value fresh (the producing plugin's ArrayCounter_RBV): statistics post only on change, so a steady value is judged by its producer. Absent: fresh while connected. |
| `computed_by` | `str (optional)` | no | None | The flag that must be on for the value to be computed at all (ComputeCentroid): with it off the value reads 'off', not fresh. |
| `text` | `'string' \| 'char_array' (optional)` | no | None | Read as text: a string record, or a char-array record longer than a string's 40 characters. Enums are read by state name regardless. |
| `fields` | `list[str]` | no | empty | Record fields read beside the value and carried with it, e.g. ['DRVH', 'DRVL'] for a setpoint's drive limits. |
| `limits` | `tuple[float, float] (optional)` | no | None | The bridge's own bounds on a write, low then high, where the record enforces none (a pixel, an exposure). A motor's soft limits and a supply's drive limits are the record's, read at put time. |
| `integer` | `bool` | no | False | A write takes a whole number. |
| `choices` | `list[str] (optional)` | no | None | The values a write may take, where the page offers fewer than the record's own (an enum's choices are otherwise read from the PV). |
| `fault` | `bool` | no | False | A bit that reads 1 when tripped: any tripped fault makes the device 'failed'. |
| `axis_of` | `list[str] (optional)` | no | None | On an array: the array role (or the list of them) this one is the x axis of, one value per sample of each of its channels (a scope's time axis beside its capture, a spectrometer's wavelengths beside its raw and its processed spectrum). A single name is read as a list of one. All are arrays; an array has one axis at most, and an axis is no array's trace. |
| `channels_by` | `str (optional)` | no | None | On an array of several channels: the readback that counts them. The array is then [channels, samples], channels fastest (a scope's ARR capture, a disabled channel NaN). Absent: one channel. |
| `shared` | `bool` | no | False | In a per-axis family: the device's one record, read at '<prefix><suffix>' and not under each axis (a loop's mode beside each axis's setpoint). It takes no axis in a binding, a put or a step. A shared role links only to shared roles. A per-axis role's fresh_by and computed_by may name a shared one (an axis's value judged by the device's one counter); its readback, settled_by and tolerance_by may not: a page reads those beside the control, on its axis. |
| `read` | `'monitor' \| 'on_request' \| 'once' \| 'never' (optional)` | no | None | How the bridge reads it, when not the type's own: monitored (scalars), on request (arrays), once (the image's URL, or a constant record such as a camera's FullScale or a supply's set tolerance: read, never judged), never (a command's record, or an array the bridge never reads because a route of its own serves it: a camera's raw frame). |

### FamilyAction

One thing a page does to a device of the family, and the roles it writes.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `label` | `str` | yes | — | What the page's control is called. |
| `roles` | `list[str]` | yes | — | The writable roles the action writes. |
| `requires` | `list[str]` | no | empty | Actions a device permitting this one must permit too (a motion needs stop). |

### Panel

How a device page lays out the family's roles: the control rail, the readings strip and the trends.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `rail` | `list[PanelGroup]` | no | empty | The rail's control groups, in order; a role sits in one group at most. |
| `readings` | `list[str]` | no | empty | The roles of the readings strip, in order, each with its freshness word. |
| `buttons` | `dict[str, tuple[str, str]]` | no | empty | A two-state rail role drawn as a pair of buttons, its labels for 0 then 1 (an acquire as Stop / Start), in place of its type's control. The role is writable, in the rail, and a bit or a whole number limited to [0, 1]. |
| `tweak` | `dict[str, TweakHint]` | no | empty | A rail setpoint drawn with its step and step buttons beside it, in place of three separate controls: the key is the setpoint, the hint its step setpoint and its forward and reverse commands, all writable and in the key's rail group. |
| `show_while` | `dict[str, str]` | no | empty | An array an axis draws, shown by default while a monitored role reads 1 (a processed spectrum while background subtraction is on); otherwise the axis' first array. A viewer's own choice wins. |
| `trends` | `list[PanelTrend]` | no | empty | The time plots the settables page draws under the readings, in order: each a title, unique in the panel, and the monitored numeric roles it draws against wall-clock time (a loop's value beside its setpoint). Four at most: each is a plot of its own height between the readings and the role tables, redrawn every second (five times a second on a window of 30 s or less). A role may sit in several trends and need not be a reading. A kind whose page has a data pane of its own (a camera's image, a trace's plot) draws no trends. |

### PanelGroup

One titled group of a device page's control rail: the roles it draws, in order.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `title` | `str` | yes | — | The group's heading on the rail. |
| `roles` | `list[str]` | yes | — | The family roles the group draws, in order; the page picks each control by the role's type. |
| `layout` | `'fields' \| 'grid'` | no | 'fields' | 'fields': one labelled control per row; 'grid': a compact labelled grid of short controls (a PLC's channels), for a group of bits, enums and two-state whole numbers only. |

### TweakHint

A setpoint drawn with a step and a pair of step buttons beside it (the motor record's tweak).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `step` | `str` | yes | — | The setpoint holding the step size (the motor record's 'twv'). |
| `forward` | `str` | yes | — | The command that steps forward by it ('twf'): the record moves, the page computes nothing. |
| `reverse` | `str` | yes | — | The command that steps back by it ('twr'). |

### PanelTrend

One time plot under a device page's readings: a few roles' values against wall-clock time.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `title` | `str` | yes | — | The plot's heading on the page. |
| `roles` | `list[str]` | yes | — | The family roles the plot draws, one line each, in order: one to four monitored roles whose value is a number (a readback, a setpoint, a bit or a counter; never text, an enum, a command, an array or an image). The page labels each line by the role's label and the y axis by the roles' unit when they share one. |

## `panel_devices`

Tier: `maintainer` · File: `scanner_configs/experiments/<experiment>/panel_devices.yaml`

### PanelDevices

The experiment's devices with a panel: each one's family and per-device panel data.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `devices` | `dict[str, PanelDevice]` | no | empty | GEECS device name → its family and panel data. |

Example:

```yaml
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
```

### PanelDevice

One device's panel data: its family and what differs from it on this device.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `family` | `str` | yes | — | The record template the device instantiates (a family file's name). |
| `prefix` | `str (optional)` | no | None | The device's PV prefix, ending in ':', for a device on a bench IOC (not in native_devices.yaml). Absent: '<experiment>:<device>:'. |
| `axes` | `list[str] (optional)` | no | None | A per-axis family's axes (the motor record names under the prefix), for a device the registry does not list. |
| `roles` | `dict[str, str]` | no | empty | Role → this device's own record suffix, where it differs from the family's (a supply's IOC names its own PVs). |
| `labels` | `dict[str, str]` | no | empty | Role → what this device's page calls it (a bit's label: 'chiller flow'). |
| `allow` | `list[str] (optional)` | no | None | The family actions the page may take on this device (no homing for actuators on a mirror mount). Absent: every action. |
| `note` | `str` | no | '' | A line the device's page shows. |
| `omit` | `list[str]` | no | empty | Family roles this device does not have or use (an unwired interlock): never read, never shown, and their actions are unavailable. |
| `hazard` | `list[str]` | no | empty | Writable roles that need the hazard confirm on this device, beyond the family's own (one stage's move). |
| `archive` | `list[str]` | no | empty | Roles the archiver takes on this device beyond the family's own. |
| `no_archive` | `list[str]` | no | empty | Roles the family archives that the archiver leaves out on this device (a readback too noisy to keep); the page still shows them. |
| `camera` | `str (optional)` | no | None | A feedback loop's, a live wavefront's or a live FROG's alone: the GEECS name of the camera its page shows. On a loop, the camera whose raw frame is drawn with the loop's measured position and target on it (the loop's first two axes are the frame's x and y, in raw pixels), for a loop whose sensor is a live analysis of that camera. On a live wavefront, the sensor's own camera: its raw spots and its acquisition controls. On a live FROG, the camera of the trace it reads. Absent: the page draws neither. |
| `beam_camera` | `str (optional)` | no | None | A live FROG's alone: the GEECS name of the GRENOUILLE's other camera, which sees the beam. Absent: the page draws the trace's camera only. |
| `analysis` | `str (optional)` | no | None | A feedback loop's alone: the GEECS name of the live analysis whose values the loop steers on, a device of this file whose family is a live analysis. The loop's page shows that analysis beside the loop (its health, its recipe, its values, the steps running), read only. Absent: the page shows no analysis. |
| `ioc` | `str (optional)` | no | None | The IOC serving the device, as its host's compose file names it (IOC_NAME, e.g. 'adtest-cam1'): the archiver keeps that IOC's devIocStats heartbeat. Absent: no heartbeat for it. |

## `operator_policy`

Tier: `maintainer` · File: `scanner_configs/experiments/<experiment>/operator_policy.yaml`

### OperatorPolicy

Which operators may write what (``<experiment>/operator_policy.yaml``); default deny.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version. Leave at 1. |
| `grants` | `list[OperatorGrant]` | no | [] | Nobody else writes. |
| `hazards` | `list[HazardRule]` | no | [] | Roles that need the hazard confirm. |

Example:

```yaml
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
```

### OperatorGrant

Some operators may write some roles of some devices, named or by family.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `families` | `list[str]` | no | [] | Every device of these. |
| `devices` | `list[str]` | no | [] | These GEECS devices. |
| `operators` | `list[str]` | yes | — | Operators, by name; or ["*"] alone: every named operator. |
| `roles` | `list[str]` | no | [] | Only these; empty: all allowed. |

### HazardRule

These roles of these devices need the hazard confirm, as a family role with ``confirm: hazard`` does.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `families` | `list[str]` | no | [] | Every device of these. |
| `devices` | `list[str]` | no | [] | These GEECS devices. |
| `roles` | `list[str]` | yes | — | The roles a write confirms. |

## `journal_entry`

Not a file: a database row: the device module's record of a write attempt

### JournalEntry

One journal row: a request's outcome, or the ``attempted`` row a dispatched write leaves first (its outcome names it in ``attempt``).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version. Leave at 1. |
| `id` | `int (optional)` | no | None | Row number, oldest first. |
| `time` | `datetime` | yes | — | When it was decided (UTC). |
| `operator` | `str` | yes | — | The operator the request named. |
| `key_name` | `str (optional)` | no | None | The Canopy key's name. |
| `device` | `str` | yes | — | The GEECS device name. |
| `role` | `str` | yes | — | The family role written. |
| `axis` | `str (optional)` | no | None | The axis, if per-axis. |
| `value` | `float \| int \| bool \| str \| list[float \| int \| bool \| str] (optional)` | yes | — | Value requested. |
| `outcome` | `'attempted' \| 'accepted' \| 'denied' \| 'refused'` | yes | — | attempted: written before Hare is called; denied: the module's guards; refused: bounds, IOC or Hare. |
| `attempt` | `int (optional)` | no | None | The row of this write's attempted row, once dispatched. |
| `canopy_code` | `str (optional)` | no | None | Canopy's or our slug. |
| `detail` | `str (optional)` | no | None | Why; or what a clamp took. |
| `run` | `str (optional)` | no | None | The action run this row belongs to. |

Example:

```yaml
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
```

## `screen`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/screens/<name>.yaml`

### Screen

A control GUI: a title and groups of widgets, drawn by one renderer.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version. Leave at 1. |
| `title` | `str` | yes | — | The screen's title. |
| `groups` | `list[Group]` | yes | — | Its groups, placed on the grid. |

Example:

```yaml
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
```

### Group

A titled block of widgets on the screen's grid, worn in a kit colour token.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `title` | `str` | yes | — | The group's heading. |
| `at` | `tuple[int, int]` | yes | — | Its top-left grid cell: row, column (from 1). |
| `size` | `tuple[int, int]` | no | (1, 1) | Rows and columns it spans. |
| `columns` | `int` | no | 1 | Widgets side by side inside it, filled row by row. |
| `tone` | `'accent' \| 'slate' \| 'muted' \| 'trace-1' \| 'trace-2' \| 'trace-3' \| 'trace-4'` | no | 'slate' | Its colour, a kit token (never a literal). |
| `widgets` | `list[Widget]` | yes | — | Its controls, in order. |

### Widget

One control: its kind, the label a person reads, and what it is bound to.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'setpoint' \| 'toggle' \| 'flipper' \| 'button' \| 'select' \| 'readout' \| 'annotation' \| 'image' \| 'group'` | yes | — | The widget, one of the nine. |
| `label` | `str` | no | '' | Free text shown beside it (an annotation's text); empty: the role's label (a group's: its title). |
| `bind` | `Binding (optional)` | no | None | What it shows and writes; none for an annotation or an image. |
| `indicators` | `list[Binding]` | no | [] | A flipper's in and out indicators, in that order. |
| `confirm` | `str (optional)` | no | None | A hazard note the operator confirms before the write. |
| `values` | `ToggleValues (optional)` | no | None | A toggle's or flipper's on and off numbers: with them it binds a numeric setpoint role. |
| `units` | `str (optional)` | no | None | Units shown, where the record carries none. |
| `precision` | `int (optional)` | no | None | Digits after the point. |
| `src` | `str (optional)` | no | None | An image's file name in the screens folder. |

### Binding

What a widget shows and writes: a device's role (on an axis), or a bare PV.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `device` | `str (optional)` | no | None | The GEECS device name. |
| `role` | `str (optional)` | no | None | The device family's role; a DB device's GEECS variable name. |
| `axis` | `str (optional)` | no | None | The axis, for a per-axis family (a motor's m1). |
| `pv` | `str (optional)` | no | None | A bare PV, read only: a writing kind on one is drawn disabled. |
| `action` | `str (optional)` | no | None | A setup's name (its file stem in setups/): a button applies it. |
| `group` | `str (optional)` | no | None | A rail group's title in the device's family panel, or 'settings' for the automatic layout: a group widget draws it. |

### ToggleValues

The two numbers a toggle writes to a numeric role (a LabVIEW boolean kept as a number).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `on` | `float` | yes | — | Written to switch it on; a readback equal to it reads on. |
| `off` | `float` | yes | — | Written to switch it off; a readback equal to it reads off. Any other readback reads unknown. |

## `home_layout`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/home.yaml`

### HomeLayout

The launcher: screens by area, device pages by family, the named links.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version. Leave at 1. |
| `areas` | `list[Area]` | no | [] | Screens grouped by area, in order. |
| `device_pages` | `list[DevicePages]` | no | [] | Device-page entries, each with a device picker. |
| `links` | `list['scanner' \| 'portal' \| 'logbook' \| 'config_editor' \| 'transport']` | no | [] | Services to link to, in order; their URLs are settings. |

Example:

```yaml
schema_version: 1
# <experiment>/home.yaml: the Control Room's launcher. URLs are settings, never here.
areas:
  - title: Laser
    screens: [control_center, compressor]   # files in the screens folder
device_pages:
  - title: Cameras
    families: [ad_camera_chain]             # the picker lists the roster's devices of these
links: [scanner, portal, logbook, config_editor]
```

### Area

A titled set of screens, e.g. the laser's or the vacuum's.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `title` | `str` | yes | — | The area's heading. |
| `screens` | `list[str]` | yes | — | Screen names, the stems of files in the screens folder, in order. |

### DevicePages

A device-page entry: a picker over the roster's devices of these families.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `title` | `str` | yes | — | What the entry reads, e.g. 'Cameras'. |
| `families` | `list[str]` | yes | — | Family file names whose devices the picker lists. |

## `camera_panel`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/camera_panels/<name>.yaml`

### CameraPanel

A named set of cameras, shown together in the Control Room's camera panel viewer.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version. Leave at 1. |
| `title` | `str` | yes | — | The panel's heading and its window's title. |
| `cameras` | `list[CameraTile]` | yes | — | The cameras, in order: left to right, 4 to a row, at most 8. |

Example:

```yaml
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
```

### CameraTile

One camera of the panel, by its registry name.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `camera` | `str` | yes | — | The camera's GEECS name, as in the experiment's device files. |
| `label` | `str (optional)` | no | None | What its tile reads. Absent: the camera's name. |
| `display` | `TileDisplay (optional)` | no | None | How the panel opens its tile. Absent: as each browser last showed the camera. |

### TileDisplay

How the panel opens a camera's tile: its colour map, scale and levels. Nothing here reaches the camera.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `colormap` | `str (optional)` | no | None | The colour map, by the viewers' name for it (grey, viridis, inferno, ...). Absent, or one the viewer does not know: grey. |
| `scale` | `'linear' \| 'sqrt' \| 'log'` | no | 'linear' | How values are bent between the levels. |
| `black` | `int (optional)` | no | None | The black level, in counts. Only beside a white level; absent there: 0. |
| `white` | `int (optional)` | no | None | The white level, in counts. Absent: both levels from each frame (auto). |

## `plot_settings`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/plot_settings/<name>.yaml`

### PlotterSettings

Every control of the Plot and Images pages, each with its default.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version. Leave at 1. |
| `x` | `str (optional)` | no | None | The X column; empty: the scan variable; '' the shot number. |
| `y` | `str (optional)` | no | None | Y1's column; empty: the first measurement. |
| `y2` | `str (optional)` | no | None | Y2's column, on its own axis; empty: not picked. |
| `y3` | `str (optional)` | no | None | Y3's column, on its own axis; empty: not picked. |
| `y_count` | `int` | no | 1 | How many of Y1, Y2, Y3 are shown; the others keep their picks. |
| `x_filter` | `str` | no | '' | The X list's filter text. |
| `y_filter` | `str` | no | '' | Y1's list filter text. |
| `y2_filter` | `str` | no | '' | Y2's list filter text. |
| `y3_filter` | `str` | no | '' | Y3's list filter text. |
| `x_alias` | `bool` | no | True | Show X's columns by their aliases. |
| `y_alias` | `bool` | no | True | Show Y1's columns by their aliases. |
| `y2_alias` | `bool` | no | True | Show Y2's columns by their aliases. |
| `y3_alias` | `bool` | no | True | Show Y3's columns by their aliases. |
| `x_auto` | `bool` | no | True | X follows the open scan's variable (GEECSplotter's autofill par1). |
| `y_fit` | `str` | no | 'none' | Y1's fit ('none': no fit). |
| `y2_fit` | `str` | no | 'none' | Y2's fit ('none': no fit). |
| `y3_fit` | `str` | no | 'none' | Y3's fit ('none': no fit). |
| `y_fit_order` | `int` | no | 2 | Y1's polynomial fit order. |
| `y2_fit_order` | `int` | no | 2 | Y2's polynomial fit order. |
| `y3_fit_order` | `int` | no | 2 | Y3's polynomial fit order. |
| `day` | `date (optional)` | no | None | The day of the scan last opened. |
| `scan` | `int (optional)` | no | None | The number of the scan last opened. |
| `extra_scans` | `list[ScanRef]` | no | empty | Scans plotted beside the main one, from any day. |
| `scan_view` | `str` | no | 'overlay' | Several scans: one trace each ('overlay') or pooled ('merged'). |
| `overlay_y` | `int` | no | 1 | Which Y list the overlay draws (1-3). |
| `tab` | `str` | no | 'xy' | The Plot page's view: the XY plot or the 2-D map. |
| `image_device` | `str (optional)` | no | None | The first camera; empty: the scan's first. |
| `image_device_filter` | `str` | no | '' | The camera picker's filter text. |
| `image_strip` | `str` | no | 'bins' | One tile per bin, per shot, or one picked shot per bin. |
| `image_pick` | `str` | no | 'first' | The picked shot of a bin: its first, or highest Y1. |
| `image_hits` | `str` | no | 'none' | The X-ray-hit filter applied to each shot. |
| `image_centre` | `float (optional)` | no | None | Centre each shot on its peak above this threshold (1 or more: counts; below 1: a fraction of the peak); empty: not centred. |
| `image_layout` | `str` | no | 'grid' | The strip as a grid or one row. |
| `image_columns` | `int` | no | 5 | Tiles across. |
| `image_cmap` | `str` | no | 'white_blue_yellow' | The colour map's name. |
| `image_zscale` | `str` | no | 'shared' | The z scale: per tile, shared by the row, or fixed. |
| `image_zmin` | `float (optional)` | no | None | The fixed z scale's black. |
| `image_zmax` | `float (optional)` | no | None | The fixed z scale's white. |
| `image_cbar` | `bool` | no | True | Draw colour bars. |
| `image_axes` | `bool` | no | False | The first camera draws a calibrated output (a magspec image) on its physical axes (momentum, angle) as charge density; off: pixels. |
| `image_bg` | `ScanRef (optional)` | no | None | The background scan, whose average comes off each shot; empty: none. |
| `image_bgsub` | `bool` | no | True | The first camera subtracts the background. |
| `image_channels` | `list[int]` | no | [0] | The first row's scope channels (from 0), overlaid on each trace tile; a device with one channel reads it whatever is named. |
| `image_xmin` | `float (optional)` | no | None | The first trace row's x window, low side; empty: no limit. |
| `image_xmax` | `float (optional)` | no | None | The first trace row's x window, high side; empty: no limit. |
| `image_rois` | `dict[str, list[int]]` | no | empty | Each camera's region of interest, [x0, y0, x1, y1] in pixels. |
| `image_more` | `list[ImageCamera]` | no | empty | The cameras stacked under the first, one row each. |
| `image_scalars` | `list[str]` | no | empty | The scan scalars summarized on the Images page, in order. |
| `image_tile_max` | `int (optional)` | no | None | The widest a tile is drawn, in CSS pixels; empty: no limit. |
| `image_scalar_stat` | `str` | no | 'mean_std' | The statistic the scan scalars share. |
| `image_scalar_filter` | `str` | no | '' | The scalar picker's filter text. |
| `merge_tolerance` | `float (optional)` | no | None | Merged scans: bins this close in X are one bin; empty: half the smallest step of any one scan. |
| `xy_view` | `str` | no | 'shot' | The XY plot per shot or binned. |
| `shot_filters` | `str` | no | '' | The shot filters, as JSON; empty: none. |
| `bin_config` | `str` | no | '' | The bin settings, as JSON; empty: defaults. |
| `display` | `str` | no | '' | The plot cosmetics, as JSON; empty: defaults. |
| `map_value` | `str (optional)` | no | None | The 2-D map's scalar; empty: Y1. |
| `map_x` | `str (optional)` | no | None | The 2-D map's X; empty: the scan's first variable. |
| `map_y` | `str (optional)` | no | None | The 2-D map's Y; empty: the scan's second variable. |
| `map_filter` | `str` | no | '' | The map scalar picker's filter text. |
| `map_config` | `str` | no | '' | The 2-D map's statistics, as JSON; empty: defaults. |

Example:

```yaml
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
```

### ScanRef

One scan named by its day and its scan number.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `day` | `date` | yes | — | The scan's day. |
| `scan` | `int` | yes | — | The scan's number on that day. |

### ImageCamera

A camera stacked under the first on the Images page, and how its row looks.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `device` | `str (optional)` | no | None | The camera's device folder. |
| `device_filter` | `str` | no | '' | The camera picker's filter text. |
| `cmap` | `str` | no | 'white_blue_yellow' | The colour map's name. |
| `zscale` | `str` | no | 'shared' | The z scale: per tile, shared by the row, or fixed. |
| `zmin` | `float (optional)` | no | None | The fixed z scale's black. |
| `zmax` | `float (optional)` | no | None | The fixed z scale's white. |
| `hits` | `str` | no | 'none' | The X-ray-hit filter applied to each shot. |
| `centre` | `float (optional)` | no | None | Centre each shot on its peak above this threshold (1 or more: counts; below 1: a fraction of the peak); empty: not centred. |
| `cbar` | `bool` | no | True | Draw colour bars. |
| `axes` | `bool` | no | False | Draw a calibrated output (a magspec image) on its physical axes (momentum, angle) as charge density; off: pixels and raw values. |
| `bgsub` | `bool` | no | True | Subtract the set's background scan. |
| `channels` | `list[int]` | no | [0] | The row's scope channels (from 0), overlaid on each trace tile; a device with one channel reads it whatever is named. |
| `xmin` | `float (optional)` | no | None | A trace row's x window, low side; empty: no limit. |
| `xmax` | `float (optional)` | no | None | A trace row's x window, high side; empty: no limit. |

## `column_descriptions`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/column_descriptions.yaml`

### ColumnDescriptions

An experiment's data columns, each with what it means.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `columns` | `dict[str, ColumnDescription]` | no | empty | The column's device name ('Device Variable', without Master Control's ' Alias:…' suffix) or its alias alone → its meaning. |

Example:

```yaml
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
```

### ColumnDescription

One column's meaning.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `description` | `str` | yes | — | What the column means, for a person reading a plot: what is measured or computed, from what, and its units when the name does not carry them. |
| `status` | `'current' \| 'outdated' \| 'unused'` | no | 'current' | 'current' (the default); 'outdated' when the column is still written but its value is no longer right (say why in the description); 'unused' when nothing meaningful is written to it. |

## `scan_type`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/scan_types/<name>.yaml`

### ScanType

A kind of scan, and the analysis figures it posts to the scan's logbook entry.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `1` | no | 1 | Format version. Leave at 1. |
| `label` | `str` | no | '' | What operators pick, e.g. 'Energy scan'; empty: the file's name. |
| `description` | `str (optional)` | no | None | When a scan is of this type. |
| `recipes` | `list[str]` | no | [] | The analyses whose summary figures are posted, by their id in the analyzers tree, in the order the figures appear. |
| `plot_sets` | `list[PlotSetRef]` | no | [] | Plot and Images page pictures, each a shared settings set drawn on the scan as the page draws it; posted after the recipes' figures. |

Example:

```yaml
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
```

### PlotSetRef

A shared settings set of the Data Portal's Plot pages, drawn on the scan.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `set` | `str` | yes | — | The shared set's file stem in plot_settings/ (the portal shows it as 'shared/<stem>'); drawn with its own settings, on this scan. |
| `page` | `'plot' \| 'images'` | no | 'plot' | Which page draws it: 'plot' (the XY plot or the 2-D map, as the set's own view says) or 'images' (the image strip's grid). |

## `analysis_recipe`

Tier: `operator` · File: `scan_analysis_configs/analyzers/**/<name>.yaml`

### AnalysisRecipe

One device's analysis: input, ordered steps, a measure, the draw, the summaries.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 3 | Format version of this recipe. Leave at 3 — tools update this automatically when the file format changes. |
| `device` | `str` | yes | — | The device whose data folder under scans/ScanNNN/ is analyzed. |
| `output_name` | `str (optional)` | no | None | Label for everything this recipe writes (s-file column prefix, output folder). Defaults to device; set it to run two recipes over one device with distinct outputs. |
| `scalar_suffix` | `str (optional)` | no | None | Suffix appended to every s-file column name; scalars only, never files or folders. |
| `description` | `str (optional)` | no | None | Free-text note about this recipe. |
| `metadata` | `dict[str, Any] (optional)` | no | None | Free-form documentary fields; nothing reads them. |
| `input` | `CameraInput \| LineInput` | yes | — | Where the frames come from and how one is read. |
| `inputs` | `dict[str, FrameInput]` | no | empty | Inputs loaded before the run and bound by name: frames for steps that take one (a background image) or a measure that compares against one (the haso reference), and tables for a measure that reads one (the magspec calibration surveys). |
| `steps` | `list[StepRef]` | no | empty | Processing steps in order; any order, repeats allowed. |
| `measure` | `MeasureRef` | no | MeasureRef(kind='none') | What is measured on each processed frame. |
| `scan` | `RecipeRuntime` | no | RecipeRuntime(priority=100, average_frames_first=False, save=True, workers=1) | How the recipe runs over a scan. |
| `figure` | `FigureStyle` | no | FigureStyle(imshow={}, pcolormesh={}, plot={}, colorbar={}, axes={}, fig={}, overlays={}) | The per-frame draw, reused by every summary kind. |
| `summaries` | `list[ImageGridSummary \| WaterfallSummary \| AverageSummary \| BandSummary \| ScalarFitSummary \| FrogCompressorSummary \| FocalScanSummary]` | no | empty | Scan-level figures, each a frozen kind with its own options; an empty list draws no summary. |

Example:

```yaml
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
```

### CameraInput

Frames are camera images (2D).

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'camera'` | no | 'camera' | Image input. |
| `folder` | `str (optional)` | no | None | Data subfolder under scans/ScanNNN/ when it differs from the device (stitched or post-processed outputs in a sibling folder), or analysis:<folder> to read the per-shot files an earlier analysis wrote under analysis/ScanNNN/<folder>/ (analysis:<folder>/<series> when the folder holds several). |
| `file_tail` | `str (optional)` | no | None | Filename suffix that identifies this device's files ('.png', '.txt', '_postprocessed.tsv'); unset uses the kind's default. |
| `format` | `'per_shot_files' \| 'device_hdf5' (optional)` | no | None | 'device_hdf5' reads the per-device frame stack the PVA gateway's file plugin writes; a camera falls back to per-shot files when no stack can be mapped, a 'pva_stack' trace does not. |
| `sensor_offset` | `bool` | no | False | Place each frame where its capture stack says it sits on the sensor (areaDetector's NDArrayDimOffset: the driver's MinX, MinY), so the frame's coordinates, an axis-unit roi and a measure's pixel coordinates are the sensor's whatever the camera's crop. Needs format device_hdf5 and a host that reads the scan's stack (a scan run, or a preview of a scan); any other host refuses the recipe. The origin is the selected frames': a stack's recorded offset (none recorded: 0, 0); per-shot files in a folder with no stack, (0, 0); per-shot files the run fell back to beside a stack are refused. The analysis allows only the steps that keep sensor coordinates (levels, clips, gaussian, median, object_filter, and roi and circular_mask in units: axis) and the measures that read the frame's coordinates (magspec_columns, none). Near the crop's edge a filter sees the edge, as on any crop. |

### LineInput

Frames are traces (1D): how one file is read and scaled.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'line'` | no | 'line' | Trace input. |
| `folder` | `str (optional)` | no | None | Data subfolder under scans/ScanNNN/ when it differs from the device (stitched or post-processed outputs in a sibling folder), or analysis:<folder> to read the per-shot files an earlier analysis wrote under analysis/ScanNNN/<folder>/ (analysis:<folder>/<series> when the folder holds several). |
| `file_tail` | `str (optional)` | no | None | Filename suffix that identifies this device's files ('.png', '.txt', '_postprocessed.tsv'); unset uses the kind's default. |
| `format` | `'per_shot_files' \| 'device_hdf5' (optional)` | no | None | 'device_hdf5' reads the per-device frame stack the PVA gateway's file plugin writes; a camera falls back to per-shot files when no stack can be mapped, a 'pva_stack' trace does not. |
| `loading` | `Data1DLoading` | yes | — | How to read one trace file. |
| `x_scale` | `float` | no | 1.0 | Multiply the file's x values by this before processing. |
| `y_scale` | `float` | no | 1.0 | Multiply the file's y values by this before processing. |
| `x_unit` | `str` | no | '' | Unit of the scaled x axis (axis labels). |
| `y_unit` | `str` | no | '' | Unit of the scaled y values (axis labels). |
| `label` | `str` | no | '' | What the trace is (the y-axis label). |
| `storage_dtype` | `'float32' \| 'float64'` | no | 'float32' | Precision of the stored processed trace; statistics are taken from the stored values, so this rounds them too. |
| `siblings` | `list[str] (optional)` | no | None | Stitch: data folders of other devices whose same-shot traces are joined to this input's and sorted by x before processing (the segments of a multi-camera spectrometer). A shot missing from a sibling is stitched without it. |
| `stitch_at` | `list[float] (optional)` | no | None | Stitch cuts in the files' own x (before x_scale), one per sibling, increasing: the input's trace and its siblings, in the order listed, are the segments from low x to high, and each keeps only its own window — the first x < stitch_at[0], the k-th stitch_at[k-1] <= x < stitch_at[k], the last x >= its cut — so where two cameras overlap only one is kept. Unset joins every sample of every segment. |

### Data1DLoading

How to read one trace file into an x-vs-y array.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `data_type` | `Data1DType` | yes | — | File format: 'tek_scope_hdf5' or 'tdms_scope' for scope captures, 'csv' / 'tsv' for delimited text, 'npy' for a saved array, 'pva_stack' for one shot of the per-device capture stack a Bluesky scan writes (traces and spectra alike; the reader takes its axis from the stack and hands back the trace at its true length, never the padded one), 'thorlabs_fts' for a Thorlabs FTS spectrometer's export (a '#Thorlabs FTS' header, then '[Data]' rows of wavelength;intensity). |
| `trace_index` | `int` | no | 0 | Which trace / channel holds the y values (scope formats). |
| `x_trace_index` | `int (optional)` | no | None | Which trace holds the x values; unset derives x from the waveform properties (scope formats). |
| `delimiter` | `str (optional)` | no | None | Column delimiter for csv/tsv; unset uses the format's default. |
| `x_column` | `int` | no | 0 | Column index of x (text formats). |
| `y_column` | `int` | no | 1 | Column index of y (text formats). |
| `auxiliary_columns` | `dict[str, int]` | no | empty | Extra named columns to load alongside y, for analyzers that need them (name -> column index; for 'tek_scope_hdf5', name -> trace index of another channel on the same time axis). |

### FrameInput

An input the source layer loads (or computes) before the run and binds by name.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `path` | `str (optional)` | no | None | File to load ('{scan_dir}' stands for the device's data directory under the scan). |
| `from_scan` | `ScanStatistic (optional)` | no | None | Compute the frame from a scan's frames (a dark scan's mean, or this scan's median/percentile) instead of loading a file. |
| `fallback_level` | `float (optional)` | no | None | When the file cannot be read, or no scan of a from_scan's scan_type is found, subtract this constant instead of the frame and warn; unset makes either an error. |
| `table` | `str (optional)` | no | None | Tab-delimited table to read (a calibration survey), relative to the analysis-configs root or absolute; bound for a measure that names it as a table input, never as a frame. |

### ScanStatistic

A frame computed from a scan's own frames of this device, before the run.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `scan` | `int (optional)` | no | None | Scan number of the same day to take the frames from; unset takes them from the scan being analyzed. |
| `scan_type` | `str (optional)` | no | None | Take the frames from the latest earlier scan of the same day stamped with this scan type (its file's stem, e.g. 'background'), instead of a fixed scan number. |
| `statistic` | `'mean' \| 'median' \| 'percentile'` | no | 'mean' | Per-pixel statistic across the scan's frames. |
| `percentile` | `float (optional)` | no | None | The percentile (0-100) when statistic is 'percentile'. |

### StepRef

One processing step by its registered name, parameters as written.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `step` | `str` | yes | — | Registered step name ('roi', 'median', 'background_constant', ...). The remaining keys are that step's parameters. |

### MeasureRef

The measure by its registered kind, parameters as written.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `str` | no | 'none' | Registered measure kind ('beam', 'line', 'none'). The remaining keys are that measure's parameters. |

### RecipeRuntime

How the recipe runs over a scan.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `priority` | `int` | no | 100 | Run order within a group: lower runs first. 100 is the background default. |
| `average_frames_first` | `bool` | no | False | Average each bin's frames before processing and measure once per bin, for metrics that are not linear in the image; default measures every frame. |
| `save` | `bool` | no | True | Write per-shot / per-bin products and the summary figures into the analysis tree. S-file scalar columns are written regardless. |
| `workers` | `int` | no | 1 | Worker processes a scan run may use to read and measure frames in parallel; 1 (the default) runs in the calling process. The host caps it at its own limit and runs small scans serially; the outputs are identical either way. |

### FigureStyle

The per-frame draw: matplotlib keyword groups and overlay styles by id.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `imshow` | `dict[str, Any]` | no | empty | Axes.imshow keywords (cmap, vmin, vmax, ...). |
| `pcolormesh` | `dict[str, Any]` | no | empty | Axes.pcolormesh keywords, used for nonuniform image axes. |
| `plot` | `dict[str, Any]` | no | empty | Axes.plot keywords for traces. |
| `colorbar` | `dict[str, Any]` | no | empty | Figure.colorbar keywords (label, ...); show: false hides it. |
| `axes` | `dict[str, Any]` | no | empty | Axes.set keywords (xlabel, ylabel, title). |
| `fig` | `dict[str, Any]` | no | empty | Figure keywords (figsize, dpi). |
| `overlays` | `dict[str, dict[str, Any]]` | no | empty | Style per overlay id the measure emits (projection_x, projection_y, com): Axes.plot keywords, plus hidden and scale. |

### ImageGridSummary

One panel per bin (the bin-averaged image), one shared colour scale.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'image_grid'` | no | 'image_grid' | One panel per bin, one shared colour scale. |
| `columns` | `int (optional)` | no | None | Panels per row; unset squares the grid. |
| `panel_size` | `tuple[float, float] (optional)` | no | None | Panel (width, height) in inches; unset uses the renderer default. |

### WaterfallSummary

Every bin's (or, on a noscan, every shot's) trace as one row of a heat map.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'waterfall'` | no | 'waterfall' | Every row a bin's (or shot's) trace. |
| `sort_key` | `str (optional)` | no | None | On a noscan, order rows by this s-file column instead of shot number ('Device:Var' or a substring); also skips bin averaging. |
| `sort_sigma` | `float` | no | 3.0 | Drop rows whose sort-key value lies outside mean ± this many standard deviations. |
| `sort_bounds` | `tuple[float, float] (optional)` | no | None | Explicit (low, high) bounds on the sort key; overrides the sigma cut. |
| `even_spacing` | `bool (optional)` | no | None | Draw rows at equal height regardless of position spacing; unset means yes when sorting by a key, no otherwise. |
| `scale` | `'auto' \| 'sequential' \| 'diverging' \| 'custom'` | no | 'auto' | 'sequential' runs 0 to max; 'diverging' is symmetric about zero; 'auto' centres on zero when the data crosses it; 'custom' uses vmin/vmax as given. |
| `cmap` | `str (optional)` | no | None | Matplotlib colormap name. |
| `vmin` | `float (optional)` | no | None | Colour scale minimum. |
| `vmax` | `float (optional)` | no | None | Colour scale maximum. |

### AverageSummary

The scan's averaged frame (a noscan or count scan), drawn with ``figure``.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'average'` | no | 'average' | The scan's averaged frame. |

### BandSummary

A centre line with the shot-to-shot spread as a band, per bin or per scan.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'band'` | no | 'band' | A centre line with the shot-to-shot spread as a band. |
| `statistic` | `'mean' \| 'median'` | no | 'mean' | 'mean' draws mean ± sigma standard deviations; 'median' draws the median between the percentiles. |
| `sigma` | `float` | no | 1.0 | Band half-width in standard deviations (statistic: mean). |
| `percentiles` | `tuple[float, float]` | no | (0.25, 0.75) | Band (low, high) as fractions in [0, 1] (statistic: median); the default is the quartiles. |
| `layout` | `'overlay' \| 'panels'` | no | 'overlay' | On a parameter scan: 'overlay' draws every bin on one axes, a colour per bin; 'panels' one panel per bin with a shared y axis. |
| `columns` | `int (optional)` | no | None | Panels per row (layout: panels); unset squares the grid. |
| `band_color` | `str (optional)` | no | None | Band colour (any matplotlib colour); unset is gray, except overlay bands, which take their line's colour. |
| `band_alpha` | `float` | no | 0.3 | Band opacity, 0 to 1. |
| `min_shots` | `int` | no | 2 | Draw a bin only when at least this many shots reached it. |

### ScalarFitSummary

A straight-line fit of measured scalars against the scan position.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'scalar_fit'` | no | 'scalar_fit' | Fit measured scalars against the scan position. |
| `scalars` | `list[str]` | yes | — | Scalar keys to fit, bare as the measure emits them (e.g. kick_1); one fitted line each. |
| `model` | `'linear'` | no | 'linear' | The fitted model: 'linear' (slope and intercept). |

### FrogCompressorSummary

A compressor scan's SHG-FROG traces fitted together with one model.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'frog_compressor'` | no | 'frog_compressor' | Fit a compressor scan's FROG traces with one grating-pair model. |
| `stage_variable` | `str` | yes | — | The compressor stage's scan variable as the scan names it (e.g. STAGE-1BL-Compression Position.Axis 1); other scans skip the fit. |
| `stage_scale` | `float` | no | 1.0 | Millimetres of stage per unit of the scan variable. |
| `spectrum` | `str` | yes | — | Input key of the measured fundamental spectrum (a table with columns wavelength_nm and intensity): the model's amplitude. |
| `groove_density_per_mm` | `float` | yes | — | Groove density of both gratings, lines per mm. |
| `alpha_deg` | `float` | yes | — | Incidence angle on the first grating from its normal, degrees. |
| `separation_m` | `float` | yes | — | Perpendicular grating separation at the nulled stage reading, m. |
| `design_wavelength_nm` | `float` | yes | — | Wavelength the slant path is referenced to (the design point), nm. |
| `passes` | `int` | no | 2 | Passes through the grating pair. |
| `beta_offset_deg` | `float` | yes | — | Angle such that the separation moves cos(alpha_deg - beta_offset_deg) per unit stage travel (the stage's angle to the grating normal), degrees. |
| `stage_shortens_separation` | `bool` | no | True | Whether a larger stage reading shortens the grating separation. |
| `max_order` | `int` | no | 4 | Highest order of the shared input phase left free (from the third); higher orders lower the error but move the stage reading. |
| `min_positions` | `int` | no | 3 | Fewest distinct stage positions with a trace before the fit runs. |

### FocalScanSummary

A focal scan: the peak against the position with a fit, the spot at the peak and at half of it, the widths.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'focal_scan'` | no | 'focal_scan' | Peak versus position with a fit, the spots at peak and half peak, the widths. |
| `peak` | `str` | no | 'peak_counts' | Scalar key of the peak signal that locates the focus. |
| `fit` | `'supergaussian' \| 'gaussian'` | no | 'supergaussian' | Curve fitted to the peak against the position. |
| `level` | `float` | no | 0.5 | The side images are where the fitted peak falls to this fraction of its maximum. |
| `widths` | `str` | no | 'core_2sigma' | Prefix of the width scalars to plot: '<prefix>_x', '_y', '_x45' and '_y45' (core_2sigma, or full_2sigma for the halo-inclusive widths). |
| `width_unit` | `str` | no | 'µm' | Unit of the widths, for the axis label. |

## `analysis_group`

Tier: `operator` · File: `scan_analysis_configs/groups/**/<name>.yaml`

### AnalysisGroup

A named set of diagnostics to run after each scan, in priority order.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `name` | `str` | yes | — | Display name, conventionally <facility>_<purpose>. |
| `description` | `str (optional)` | no | None | Free-text note about when this group is used. |
| `upload_to_scanlog` | `bool` | no | True | Retired upload option; accepted for existing configs and ignored. |
| `analyzers` | `list[AnalyzerRef]` | no | empty | The diagnostics to run; a bare ID means enabled with the diagnostic's own priority. |

Example:

```yaml
schema_version: 1
name: HTU_baseline
analyzers:
  - UC_TopView                   # bare ID: enabled, the diagnostic's own priority
  - {ref: U_FROG, enabled: false}
  - {ref: U_BCaveICT, priority: 1}
```

### AnalyzerRef

One diagnostic in a group, optionally disabled or re-prioritised for this group.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `ref` | `str` | yes | — | The diagnostic's ID (its YAML file stem). |
| `enabled` | `bool` | no | True | False keeps the entry listed but skips it when the group runs. |
| `priority` | `int (optional)` | no | None | Run order within this group; unset uses the diagnostic's own scan.priority. |

## `himg_job`

Tier: `operator` · File: `scan_analysis_configs/analyzers/**/<name>.yaml`

### HimgJob

One ``.himg`` data-management job over a HASO device folder.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this job file. Leave at 1 — tools update this automatically when the file format changes. |
| `kind` | `'himg_to_stack' \| 'himg_compact' \| 'himg_restore'` | yes | — | Which job: himg_to_stack (folder → capture stack), himg_compact (verify, then delete the .himg files — destructive) or himg_restore (rebuild the .himg files from the stack). |
| `device` | `str` | yes | — | The HASO device whose folder under scans/ScanNNN/ holds the .himg files. |
| `output_name` | `str (optional)` | no | None | Label the portal's Analysis tab lists the job under. Defaults to device; the job writes nothing under analysis/. |
| `description` | `str (optional)` | no | None | Free-text note about this job. |
| `scan` | `HimgJobRuntime` | no | HimgJobRuntime(priority=100) | How the job runs among a group's analyses. |

Example:

```yaml
schema_version: 1
kind: himg_compact               # or himg_to_stack / himg_restore
device: U_HasoLift               # the HASO device folder under scans/ScanNNN/
output_name: HasoLift_compact    # the portal lists the job under this label
scan: {priority: 6}
```

### HimgJobRuntime

How the job runs among a group's analyses.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `priority` | `int` | no | 100 | Run order within a group: lower runs first. 100 is the background default. |

## `scalar_job`

Tier: `operator` · File: `scan_analysis_configs/analyzers/**/<name>.yaml`

### ScalarJob

New s-file columns computed from existing ones, shot by shot.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this job file. Leave at 1 — tools update this automatically when the file format changes. |
| `kind` | `'scalar_columns'` | yes | — | scalar_columns: compute new s-file columns from existing ones. |
| `columns` | `list[ScalarColumn]` | yes | — | The new columns, evaluated in this order. |
| `output_name` | `str (optional)` | no | None | Label the portal's Analysis tab lists the job under. Defaults to the file name. |
| `description` | `str (optional)` | no | None | Free-text note about this job. |
| `scan` | `ScalarJobRuntime` | no | ScalarJobRuntime(priority=1000) | How the job runs among a group's analyses. |

Example:

```yaml
schema_version: 1
kind: scalar_columns             # new s-file columns from existing ones
columns:
  - name: UC_TopView x (mm)      # the new column; never a scanner column
    expr: x * 0.0244             # numbers, + - * / ** %, sqrt, log, ...
    inputs: {x: UC_TopView centroid_x}
  - name: charge ratio
    expr: a * b / c
    inputs: {a: U_BCaveICT charge, b: U_ICT2 charge, c: U_ICT3 charge}
```

### ScalarColumn

One new s-file column: a formula, or condition rules, over existing columns.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `name` | `str` | yes | — | The new column's name in the s-file, units included if you like, e.g. 'UC_TopView x (mm)'. It must not be one of the scanner's own columns: a job never overwrites raw data. |
| `inputs` | `dict[str, str]` | no | empty | The columns this column reads, each under a short symbol: symbol → existing s-file column, e.g. {x: 'UC_TopView centroid_x'}. Both kinds use them: a formula's expr and a condition's rules name the symbols. A column made earlier in this job may be used by its name. |
| `expr` | `str (optional)` | no | None | The formula, e.g. 'x * 0.0244' or 'a * b / c'. Numbers, the symbols in inputs, + - * / ** %, comparisons (1 where true, 0 where false), and/or/not, the shot-by-shot functions abs, sqrt, exp, log, log10, sin, cos, tan, arcsin, arccos, arctan, arctan2, hypot, minimum, maximum (and pi, e), and the column functions mean, median, std, min, max (one input, over all the scan's shots: x - mean(x)). For a column of kind formula; a condition has cases instead. |
| `cases` | `list[ScalarCase] (optional)` | no | None | For a column of kind condition: rules checked in order, each with a label, e.g. when '4.0 <= x <= 6.5' → 'Al foil'. The first rule that holds wins; a shot missing an input is unknown. The Images page lists the scan's label at the top. |
| `otherwise` | `str (optional)` | no | None | With cases: the label for a shot no rule matches (stored as the number after the last case). Defaults to 'other'. |
| `description` | `str (optional)` | no | None | Free-text note. |

### ScalarCase

One rule of a condition column: when it holds, the shot gets its label.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `when` | `str` | yes | — | The rule, over the symbols in inputs: comparisons < <= > >= == !=, ranges like '4.0 <= x <= 6.5', and/or/not, e.g. 'x > 10 and y < 2'. Rules are checked top to bottom; the first one that holds wins. |
| `label` | `str` | yes | — | What it means, as pages show it, e.g. 'Al foil in beam'. The s-file stores the case's number (0 for the first case, 1 for the next, ...). |

### ScalarJobRuntime

How the job runs among a group's analyses.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `priority` | `int` | no | 1000 | Run order within a group: lower runs first. The default, 1000, runs after the recipes whose columns a formula may read. |

## `log_entry`

Not a file: a database row: the logbook's store

### LogEntry

One entry in the scan logbook.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Entry format revision. |
| `entry_id` | `str` | yes | — | Stable id; also the attachment directory. |
| `day` | `str` | yes | — | Run day, as YYYY-MM-DD. |
| `book` | `'scans' \| 'ops'` | no | 'scans' | Campaign record or operations. |
| `scan` | `int (optional)` | no | None | Scan annotated; none for a day-level entry. |
| `after` | `int (optional)` | no | None | For an interscan entry, the scan it follows. |
| `section` | `'summary' \| 'calibrations' (optional)` | no | None | Day-level section; none for the Day intro. |
| `author` | `str` | yes | — | Who wrote it. |
| `kind` | `'note' \| 'agent_analysis' \| 'agent_draft'` | no | 'note' | Human note, or which agent output. |
| `status` | `'kept' \| 'draft'` | no | 'kept' | Drafts await a human. |
| `tags` | `list[str]` | no | empty | #tags parsed from the body at save. |
| `template` | `str` | no | 'blank' | Seed template it started from. |
| `body_md` | `str` | no | '' | The entry. Opaque markdown. |
| `payload` | `AnalysisPayload \| ProblemPayload (optional)` | no | None | Machine-authored structure, never human prose. |
| `attachments` | `list[Attachment]` | no | empty | Files uploaded with the entry. |
| `created_at` | `datetime` | yes | — | First saved. |
| `edited_at` | `datetime (optional)` | no | None | Text last changed. |
| `edited_by` | `str (optional)` | no | None | Who last changed the text. |
| `updated_at` | `datetime` | yes | — | Anything last changed. |
| `deleted_at` | `datetime (optional)` | no | None | Tombstone. |
| `version` | `int` | no | 1 | Optimistic-lock counter. |

Example:

```yaml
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
```

### AnalysisPayload

Structured results an analysis wants to make queryable.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'analysis'` | no | 'analysis' | Payload type tag. |
| `analyzer` | `str` | yes | — | Which analyzer produced this, e.g. Array1DScanAnalyzer. |
| `metrics` | `dict[str, float]` | no | empty | Named scalar results. Free-form by design: an analyzer names its own. |
| `figures` | `list[str]` | no | empty | Paths to figures in the analysis tree, referenced not copied. |

### ProblemPayload

A problem worth finding again later.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `kind` | `'problem'` | no | 'problem' | Payload type tag. |
| `severity` | `'note' \| 'degraded' \| 'blocked'` | no | 'note' | How much it stopped the run. |
| `devices` | `list[str]` | no | empty | Devices implicated, by GEECS name. |
| `issue_url` | `str (optional)` | no | None | Tracker link, when one was filed. |

### Attachment

One file uploaded with an entry — a pasted screenshot, a PDF.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `id` | `str` | yes | — | Opaque id of this upload. |
| `filename` | `str` | yes | — | Name as stored on disk. |
| `content_type` | `str` | yes | — | Media type, e.g. image/png. |
| `size_bytes` | `int` | yes | — | Stored size in bytes. |
| `uploaded_at` | `datetime` | yes | — | When the file was stored. |

## `setup`

Tier: `operator` · File: `scanner_configs/experiments/<experiment>/setups/<name>.yaml`

### Setup

A named device state: the steps that put the machine in it, in order.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `schema_version` | `int` | no | 1 | Format version of this config file. Leave at 1 — tools update this automatically when the file format changes. |
| `name` | `str` | yes | — | The setup's name, also its file stem, e.g. 'low_power'. |
| `description` | `str` | no | '' | What this state is and when to use it. |
| `steps` | `list[SetupSetStep \| WaitStep \| SetupCheckStep \| SetupApplyStep]` | yes | — | The steps to perform, in order from top to bottom. |
| `captured` | `SetupCapture (optional)` | no | None | Where the values came from; absent for a hand-written setup. |

Example:

```yaml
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
```

### SetupSetStep

One step that sets a device variable and waits for the device to finish.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `do` | `'set'` | yes | — | Step type. 'set' writes a value and waits for the device. |
| `device` | `str` | yes | — | The device, e.g. 'U_S1H'. |
| `variable` | `str` | yes | — | The variable, e.g. 'Current'. |
| `value` | `str \| int \| float` | yes | — | The value to write: a number, or a word such as 'on'. |

### WaitStep

One step that simply pauses for a number of seconds.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `do` | `'wait'` | yes | — | Step type. 'wait' pauses for a fixed time. |
| `seconds` | `float` | yes | — | How long to pause, in seconds (must be greater than 0). |

### SetupCheckStep

One step that reads a device variable and stops the setup on a mismatch.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `do` | `'check'` | yes | — | Step type. 'check' reads a variable and stops on a mismatch. |
| `device` | `str` | yes | — | The device to read. |
| `variable` | `str` | yes | — | The variable to read. |
| `expected` | `str \| int \| float` | yes | — | The value the reading must match: a number or a word. |
| `tolerance` | `float` | no | 0.0 | How far a numeric reading may be from 'expected' and still match. Only for a numeric 'expected'; a word matches exactly. |

### SetupApplyStep

One step that applies another setup, inlined where it sits.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `do` | `'apply'` | yes | — | Step type. 'apply' runs another setup's steps here. |
| `setup` | `str` | yes | — | The other setup's name (its file stem). |

### SetupCapture

Where a setup's values came from: who captured them, when, from which readbacks.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `by` | `str` | yes | — | The operator who captured it. |
| `at` | `datetime` | yes | — | When it was captured. |
| `readbacks` | `list[CapturedReadback]` | no | empty | The readbacks the values were read from. |

### CapturedReadback

One readback a captured value was read from.

| Field | Type | Required | Default | What it does |
|---|---|---|---|---|
| `device` | `str` | yes | — | The device read. |
| `variable` | `str` | yes | — | The variable read. |
