# GEECS-Schemas

The shared configuration vocabulary. Runtime dependencies are Pydantic, GEST's VOCS model and jsonschema for
Canopy Screen IR validation; importing schemas must not require numerical libraries,
Bluesky, devices, Xopt or analysis execution. YAML is serialization, not a
second schema language.

All models inherit `SchemaModel` (`_base.py`), which rejects unknown fields.
The one exception is a wire request body, which may set `extra="ignore"` so a
client one field ahead of its server can still write: `EntryCreate` (the
logbook's create body, `log_entry.py`) is the one, pinned by
`tests/test_log_entry_create.py`.
Standalone config documents inherit `VersionedSchemaModel`; nested payloads
inherit the enclosing document's version. Export public vocabulary from
`__init__.py`. `SCHEMA_REGISTRY` contains only standalone document kinds,
not every nested model. Changes to registered documents also regenerate the
published JSON schemas and Markdown references through existing tooling.

## Tiers and storage

A document kind that is a file people edit declares its `tier`
(`_base.Tier`: operator, maintainer, parameter, sudo, code) as a
`ClassVar` on its model, and only there: `VersionedSchemaModel`'s
`model_config` stamps it into `model_json_schema()`, which is what an
editor draws from. A field stricter than its document carries
`json_schema_extra={"tier": ...}` on its `Field` (the archive policy's
membership rules). A kind whose delete must be stricter than its saves
declares `delete_tier` beside it (`InterlockSet`: saves operator, deletes
maintainer, by the maintainer's ruling; not a safety guarantee, since a
save can empty or loosen the set). A kind with no file has no tier (`None`); family files
are `code`. `storage.py`'s `KIND_STORAGE` names every `SCHEMA_REGISTRY`
kind exactly once: a `FileStorage` (root `experiment` or `analysis`, the
folder, the file pattern) or a `NotAFile` with its reason. The folder and
file names are constants beside each kind's model (`PRESETS_FOLDER`,
`TRIGGER_PROFILES_FOLDER`, ...), the one copy every reader imports, the
scanner's resolver included. A new document kind adds its registry
entry, its tier, its storage row and, as a file kind, its published JSON
schema (`schema_export` publishes every file kind); `tests/test_storage.py`
fails until all four agree.

## Setups

`setup.py`: `Setup`, a named device state (`<experiment>/setups/<name>.yaml`,
the file stem its name): ordered `set` / `wait` / `check` / `apply` steps and
an optional `captured` record. A `check` matches as the confirm settable
does (`setup_value_matches`: a number within `tolerance`, a word exactly);
`flatten_setup` inlines `apply` steps and refuses unknown names and loops.
`setup_digest` hashes the flattened steps (nested setups included): Canopy's
module binds an operator's confirm to it, and the worker refuses an
`apply_setup` item whose `md` digest moved. `setup_hazards` names the `set` steps that need
the hazard confirm from the device module's two sources (a family role's
`confirm: hazard`, as `panel_devices.yaml` amends it, and the operator
policy's `hazards` by device or family), reading a step's variable widely
(role name, record suffix, axis, the setpoint a readback is written at) and
asking whenever a device's family cannot be told. `step_variable` /
`split_step_variable` are the one grammar of a step's variable on a native
device (`<role>`, `<axis>.<role>`, a bare axis its setpoint; a per-axis
family's shared role is `<role>`, with no axis): the device
module's executor writes and reads by it (GeecsCanopy's `actions.target()`
adds the worker's spellings: case, and a settable named by its readback),
and `setup_hazards` reads a
step's variable as a superset of it (the worker's spellings too). Setups succeeded the action
library (`action_library/actions.yaml`, converted once, one setup per plan),
and with it went `ExperimentDefaults.actions` and the scan request's action
bindings, which named plans nothing executed.

## Analysis documents

Three documents share `scan_analysis_configs/analyzers/`: the
`AnalysisRecipe` (`analysis/recipe.py`, format 3, the analysis core's
native shape), the `HimgJob` (`analysis/himg.py`: the `.himg`
data-management jobs, not analyses — a top-level `kind`, its own
`schema_version: 1`) and the `ScalarJob` (`analysis/scalar.py`, `kind:
scalar_columns`: new s-file columns, one formula each over existing
columns, in the `restricted_expr` language — syntax checked at load, the
function names in `SCALAR_FUNCTIONS` (shot by shot) and `SCALAR_REDUCTIONS`
(`mean median std min max`: one input, over all the scan's shots — the
one-input rule checked here), bound to numpy by the runner,
comparisons and `and`/`or`/`not` allowed; or a **condition** instead of a
formula, `cases` (`ScalarCase`: `when` + `label`, first match wins) +
`otherwise`, stored as the case's number with `ScalarColumn.labels` the
words; no device, so `data_folder` is empty). `load_analysis_document` reads a
top-level `kind` starting `scalar` as a scalar job, any other `kind` as a
`.himg` job (a recipe has none), else validates a recipe, which refuses
another `schema_version` and the retired v2 layout (`analyzer:` +
`image:`); every loader goes through it. `processing_1d` keeps only
`Data1DType` / `Data1DLoading`, the line input's loading section. A recipe's
`input.folder` may name an earlier analysis's per-shot outputs,
`analysis:<folder>[/<series>]` (`ANALYSIS_OUTPUT_PREFIX`, data-utils'
`OUTPUT_PREFIX` by test; `reads_analysis_output`); its rules are the
recipe's validator (`_analysis_output_input`), its reading ScanAnalysis'.
Every document carries
the same neutral names (`device`, `data_folder`, `effective_output_name`,
`destructive`, `scan.priority`, `source_id`) so a host lists them
without asking which it holds. The recipe types the document's frame —
naming, `input`, `inputs`, `scan`, `figure` (`FigureStyle`, the per-frame
draw) and the summary kinds' option models (`image_grid`, `waterfall`,
`average`, `band`, `scalar_fit`, `frog_compressor`, `focal_scan`, each declaring the frame dimensionality it draws,
which the document checks against the input) — and carries `steps` /
`measure` as registry references (`StepRef` / `MeasureRef`, extra keys
allowed on purpose): the numerical vocabulary is GEECS-Analysis' registry and is
never duplicated here. Add a summary kind's option model here and its
layout in GEECS-Analysis; add a step or measure in GEECS-Analysis alone.

## EPICS device data (the web estate)

`epics/` holds the native-device registry (`NativeDevices`, in
`__init__.py`) and the web estate's device data. `epics/family.py`: `FamilyFile`, one per IOC record template, its
records by role (`REGISTRY_KIND_FAMILIES`: a registry kind's default
family, for the bridge and the archiver alike) and its `panel` (how a
device page lays the roles out: the rail's groups, the readings, the
button, tweak and `show_while` hints, and `trends`, the time plots of
monitored numeric roles the Control Room's settables page draws); the files are **package data**,
`epics/families/<template>.json`, read by `load_families()` — JSON so the
runtime stays free of PyYAML. `epics/panel_devices.py`: `PanelDevices`,
the configs repo's `<experiment>/panel_devices.yaml` (per-device family,
suffix overrides, labels, `allow`, `note`, `omit`, `hazard`, the archive
opt-ins and opt-outs, the serving `ioc`). Read by GeecsCanopy, the
archiver's registry pass and the scan worker. `epics/archived.py`: which of a
native device's values are kept, one rule for the archiver (every one) and the
scan worker (the measurements, on every shot). A `NativeDevices` entry may name its family (`template`, one of
its kind's; `family_template` falls back to the kind's default; a `sensor` has none and must name one). Both validate against the installed families; tests
pass tiny ones through the validation context (`context={"families":
...}`). The installed families are frozen and shared process-wide; a
family with actions puts every writable role in one, so `allow` decides
every write. A family file changes when its IOC template does;
the pin that held the camera, scope, motor and supply files to the deleted
GeecsPanels' suffix tables (web estate S2) is kept at the tag `web-estate-final`, not here.
A per-axis family (`per_axis`, the motor record: every record under
`<prefix><axis>`) may mark roles `shared`: the device's own records, at
`<prefix><suffix>` (a loop's mode beside each axis's setpoint). `role_pv` is
the one place a role's record is named and `role_places` the one list of
(axis, role) a device serves; the module, the archiver and the scanner go
through them, never joining prefix, axis and suffix themselves. A shared
role links only to shared roles, takes no axis in a binding, a put or a
step, and a rail group or a trend is all shared or all per-axis. A family's
`kind` is a registry kind or one of five kinds no registry entry has, each
with a page kind of its own: `live_analysis`, `live_wavefront` and `live_frog` (below), `wavefront_sensor` (a
Shack-Hartmann sensor: an image as a camera serves one, none of the camera
chain) and `feedback_loop`. A `sensor` entry may still name a
`wavefront_sensor` family (`Sensor.FAMILY_KINDS`): its results become a
scan's row columns while the family keeps its kind and its page; readers
check an entry's family through `accepts_family_kind`, never by equal kinds. A loop's panel row may name a `camera`
(the device whose raw frame the loop's page draws its position and target
on; it needs two axes, the frame's x and y), and so may a live wavefront's
(the sensor's own camera, no axes); a loop's alone may name an `analysis` (the live
analysis it steers on, a device of the same file whose family is a
`live_analysis`: the loop's page shows it beside the loop, read only).

**A HASO is two devices.** Its camera is `haso_camera` (kind `aravis_camera`:
a native entry names it, `template: haso_camera`, and the worker and the
archiver treat it as any camera), the camera chain's records less the
display chain its IOC does not run, role for role, with the crop read only
(the reconstruction places every microlens by its pixel). Its wavefront is
`live_wavefront` (`GeecsLiveAnalysis/WAVEFRONT_CONTRACT.md`), a panel device
alone, whose row's `camera` names the first. The ten maps are `read: never`
(the Control Room's map route reads one at a time); no `lift_` role is a
counter or judged by one, since LIFT runs only when asked; a sensor without
LIFT omits every `lift_` role in its panel row. `test_family_file.py` pins
both, the contract's records included.

**A GRENOUILLE is three devices.** Its cameras are two ordinary camera entries;
its pulse is `live_frog`, a panel device alone, whose row's `camera` names the
trace's camera and `beam_camera` the beam's. It is a `live_analysis` instance whose
measure is `frog_quick`, so the roles both serve are the same roles, and since
every such instance computes the same numbers they are roles too, and so are the
numbers of its measure that its page changes (`Measure:<name>`, its `live_measure`).

Of the five family kinds that are no registry kind, `live_analysis`
(`live_analysis.json`, a GeecsLiveAnalysis soft IOC, a `panel_devices.yaml`
device only) is the one whose family describes no instance's values. Its
family names the records every instance serves (`PV_CONTRACT.md`'s health,
identity, sample and steps), read only, archived by none (the archive
policy's native includes keep them), and **never an instance's outputs**:
no recipe-specific record is a role, and no panel entry describes an
output's shape. The IOC names its values itself (`SampleLayout_RBV` beside
`Sample_RBV`, which is `read: never`, read by the Control Room's own route).

A role's `read` decides who reads it, and the camera's raw-frame roles
(`ad_camera_chain.json`, legacy CA camera roles) are the case that
needs it. `ARR` (`NDStdArrays`, `USHORT`) sits on the driver's own port, so
its frame is before `TRANS1` and before background subtraction:

| role | suffix | type | read |
|---|---|---|---|
| `raw_frame` | `ARR:ArrayData` | `array` | `never` |
| `raw_width`, `raw_height` | `ARR:ArraySize0_RBV`, `ArraySize1_RBV` | `readback`, expert | `on_request` |
| `raw_counter` | `ARR:ArrayCounter_RBV` | `counter`, expert | `on_request` |

`raw_frame` is `read: never`. The module bridge leaves its pixels alone,
and the Control Room’s `/arrays` route serves only `on_request` roles of
type `array`. Browsers obtain camera frames from the host relay. The three
scalars are `on_request`, never `monitor`: the module judges and
subscribes only `monitor` roles, so none of the four is judged or
subscribed on Hare, the device's state does not depend on `ARR` (an `ARR`
with callbacks off cannot make a live camera stale), and Hare's
subscriptions per camera are unchanged. None sets `archive` either; read
mode does not decide archiving (the archiver keeps `archive: true` roles),
so the flag is what keeps them out. `tests/test_family_file.py` pins the read modes
and that none of the four is archived; the Control Room's contract test
pins `verdict: null` on them. A family change reaches Canopy only through its image's copy of this
package, so it rebuilds Canopy's image at deploy.

A setpoint's tolerance is a number (`tolerance`) or a link (`tolerance_by`),
never both. The link names a readback that is monitored (the motor's `rdbd`,
which an engineer may change) or, for this link alone, read `once`: a
supply's `current_tol` (`current:TOL`, the IOC's constant set tolerance,
geecs-epics decision 21; the Easy-Driver and the FAST-PS, whose ramped
`current_ramp:SP` it judges too). `once` keeps it out of the module's
verdicts, so an IOC not yet serving it never degrades the device's word; it
is `expert`, not archived, not writable, in no action and no panel, so the
archiver, Squirrel's registry and `setpoint_for` never take it. Its readers
are the page (the setpoint role's `tolerance_by`, from the module's route)
and the scan worker (the same rule in Python: `FamilyFile.tolerance_for`,
through `SetpointDevice.tolerance_records`), and both treat it as a
tolerance only while it is connected, not INVALID and above zero. A `setpoint_device` settable must be a readback the family
writes through a setpoint role with a `tolerance_by`: the registry holds no
tolerance of its own (`SetpointSettable` keeps the scan's `timeout`), so an
entry the family gives none is refused when it loads, and a settable that
still gives a `tolerance` of its own is refused as an unknown field. The
one way past it is **open loop** (`confirm: none` + `settle` seconds): a
setpoint record the family reads back in no way (no `readback`, no
`tolerance_by`, and no setpoint role reading it), named by itself; any
record that could be confirmed is refused as open loop. A confirmed
settable serializes without `confirm`/`settle`, so a re-saved registry
stays readable by a reader that predates them; a registry that uses
`confirm: none` waits until every reader of `native_devices.yaml` (the
worker, Canopy's image, the archiver, the Control Room, the configurator)
runs this schema.

## Screens

`screens.py`: `Screen`, a control GUI as a document (`<experiment>/screens/<name>.yaml`,
drawn by GeecsControlRoom): titled groups on a grid, each a kit colour
token (`GroupTone`, never a literal), of widgets of exactly nine kinds
(`WidgetKind`), each a free label and a `Binding` (device + family role +
axis, or a bare PV). No expressions, scripts or conditions, ever. What
depends on the families and instance data (the role exists, the kind fits
its type) is `resolve_screen`, not the model. On a DB device a role is its
GEECS variable name, and `resolve_screen(..., deferred=<the module's roster>)`
binds it without a `Role` (`Bound.deferred`, `Bound.fits`): the page judges
it by the module's word. A device in neither the files nor the roster is
refused. A bare PV is read only; it may carry a writing kind or a flipper's
indicators, drawn disabled. A button may bind `{action: <setup>}` instead,
a setup of the experiment (`resolve_screen(...,
actions=<the setup names>)` refuses another). A `select` binds an enum
role only; a toggle or flipper with `values: {on, off}` (`ToggleValues`)
also binds a numeric setpoint role (a LabVIEW boolean kept as a number).
A `group` binds `{device, group}` (and an axis on a per-axis family, but
for a group of its shared roles, which takes none, as a binding to one
shared role does) and nothing else does: a rail group's title in the family's `panel`, or
`AUTO_GROUP` (`settings`) for a family without a panel and for a DB device
(deferred: its one group). It takes no units, precision or confirm (its
controls are the device's); `resolve_screen` checks the title against the
installed families (a repeated heading names every group so headed) and
refuses a group the device serves none of (`omit`; for `settings`, no
writable role), and the renderer draws the group as the
device page does.

## Home layout

`home_layout.py`: `HomeLayout`, the Control Room home's screens and links
(`<experiment>/home.yaml`): areas of screen names, device-page entries by
family, and the named links (`HomeLink`: scanner, portal, logbook,
transport, config_editor). A link is a word; its URL is a deployment setting, never in
the file. Whether a screen file exists or a family is installed is the
page's check (a disabled entry with the reason), not the model's.

## Camera panels

`camera_panel.py`: `CameraPanel`, a named set of 1 to 8 cameras the Control
Room shows together (`<experiment>/camera_panels/<name>.yaml`, operator
tier): a title and the cameras in order, each by registry name with an
optional tile label, each once. The viewer lays them out from the count,
`CAMERA_PANEL_COLUMNS` (4) to a row. A panel names cameras, never relay
URLs: a camera's frames come from its configured relay, and one without a
relay is shown unavailable. Whether a name is a camera of the experiment is
`registry_cameras` (the device catalogue's join: a device of the
`aravis_camera` family kind in either registry file, the native entry's
family first, a device the two files give different families none; a
wavefront sensor is its own kind, not a camera), which the configurator's
gate asks on a save and on a registry change, not the model: a camera is
registered before a panel names it. A camera's optional `display`
(`TileDisplay`: colour map by the viewers' name, unvalidated here as
`PlotSettings`' cmap; scale; a white level, a black level only beside it and
below it) is how the panel opens its tile, saved from the viewer; it never
reaches the camera. Panels replaced the Control Room's
JSON-configured camera wall (#1669).

## Plot settings

`plot_settings.py`: `PlotterSettings`, a named settings set of the Data
Portal's Plot and Images pages (`<experiment>/plot_settings/<name>.yaml`,
operator tier): every control, each with its default, with `ScanRef` and
`ImageCamera` nested. All three **keep unknown fields** (`extra="allow"`,
as `StepRef` / `MeasureRef` keep extra keys) instead of refusing them: a portal must load and
re-save, without dropping, a set a newer portal wrote (a rollback, two hosts
on different versions against one configs repo). Choice fields are plain
strings for the same reason; the portal checks the choices where its page
posts them (`geecs_portal.plotter.settings.CHOICES`), never here.

## Column descriptions

`column_descriptions.py`: `ColumnDescriptions`, what each of an
experiment's data columns means (`<experiment>/column_descriptions.yaml`,
operator tier): a column's device name without Master Control's
` Alias:…` suffix, or the alias alone (a reader tries the device name
first; a key carrying the suffix is refused) → a `description` and a
`status` (`current`, `outdated`, `unused`). An analysis recipe's columns need no entry: each measure's `scalar_docs` is their
meaning, paired with the recipe's column prefix by the reader; an entry
here overrides it. The Data Portal reads it.

## Scan types

`scan_type.py`: `ScanType`, what kind of scan this was and the analysis
figures it posts to the scan's logbook entry
(`<experiment>/scan_types/<name>.yaml`, operator tier): a `label`, a
`description`, `recipes`, analysis ids in the order their figures
appear (each once; `references()` reports them, so a recipe a type names
is not deleted under it), and `plot_sets` (`PlotSetRef`: a shared plot
settings set's file stem, `PLOT_SETTINGS_STEM`, and the `page` that draws
it, `plot` or `images`; a set and page once each; `references()` reports
the sets as `plot_settings`). The file's stem is the type's identity, and its
logbook tag `#type-<stem>` is derived (`scan_type_tag`), never stored, so
the stem keeps to the tag's alphabet and length (`SCAN_TYPE_STEM`: at most
27 characters). The Data Portal posts the figures (its `type_plots`).

## Sweep payload

`sweep.py` owns the validated JSON payload, not numerical trajectory
construction. `Sweep.trajectory` discriminates axis sweeps and typed patterns
by `kind`; individual axis spacing is another discriminated union. Count is
separate and an empty moving sweep is invalid. Do not impose an arbitrary
axis-count ceiling: five correlated lists are an explicit operator use case.
Correlated axes require equal point counts across range/list/log spacing;
grids allow unequal counts. Lists preserve order and repeats.

`relative` is per axis. The executing plan must restore relative axes after completion/abort;
schema validation does not read baselines or perform restoration. The x2x
variant retains stock semantics: two relative axes, Y traversing half X.

`axis_references()` preserves authored order. `n_steps()` is exact without
allocating positions for axis/square/x2x trajectories and returns `None`
for curved spirals. Never copy Bluesky's geometry here to compute their
count; `geecs_bluesky.trajectory` expands them and owns the exact result.

`order` is `authored` (the default) or `random`: the same positions visited
in a shuffled order, `seed` fixing it (absent: the executing plan draws one
and records it in the run's `sweep` metadata). A position's bin is its index
in the authored order, so analysis bins a shuffled scan as an ordered one.
A random grid refuses `snake`; a seed without `random` is refused. The
shuffle itself is `geecs_bluesky.trajectory`'s, never re-derived here.
`center_out` (with a required finite `center`, refused under any other
order) visits the position nearest the center first, then alternates
outward by the first axis's values: the nearest below, the nearest above,
and so on, one side's remainder last. It is for one axis or a `zip` sweep
(a grid or a pattern has no single nearest-first order: refused), and
refuses `snake` as every non-authored order does; bins stay authored.

## Tests

Use the root Poetry environment (`scripts/check.sh GEECS-Schemas`), not a
separate package environment. Test JSON round trips, discriminators,
validation refusals and cheap count behavior. Numerical parity with Bluesky
is tested in GeecsBluesky, which owns those dependencies.
