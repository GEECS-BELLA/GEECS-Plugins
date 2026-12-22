# GeecsBluesky — Developer Context for Claude

Bridges the GEECS hardware control system to the
[Bluesky](https://blueskyproject.io/) experiment orchestration ecosystem
as a **native Bluesky application**: ophyd-async devices over the CA
gateway's PVs (LabVIEW devices) and native EPICS IOCs' own PVs
(`NATIVE_DEVICES.md`), a stock `RunEngine` with GEECS preprocessors and
callbacks, and a queueserver worker that registers a small set of plans.
This file is the design of record: a PR that changes one of the rules
below edits it in the same PR.

## The two rules

1. **One description of a scan** — the plan's arguments.  Nothing
   worker-side re-derives detectors or points from a request; the client
   expands a preset into a plan call and the request rides in
   `md["geecs"]` as provenance only.
2. **Devices own their per-run state** through the standard lifecycle
   (`stage → prepare → trigger/kickoff → unstage`).  Nothing outside a
   device configures it for a run — no preamble writes `save` or
   `localsavingpath`.  The one carve-out is a **run-level switch the
   device exposes as a property** (`GeecsDetector.native_image_save`):
   the plan flips it before `stage` and restores it after, and the
   device's own lifecycle still does every PV write.  It is a precedent
   for a flag the lifecycle honours, never for a write from outside it.

## The plans the worker registers

`plan_names.GEECS_PLAN_NAMES` is the one spelling of the roster; the
registry (`plans/registry.py::bind_plans`) binds every name and the
readiness check asserts the manager lists them all.

| Name | What it is | Opens a run |
|---|---|---|
| `count` | stock `bp.count`, bound strict (`strict_plan`) | yes |
| `sweep` | `plans/sweep.py`: a `geecs_schemas.Sweep` trajectory through stock `scan_nd`, bound strict | yes |
| `optimize` | `plans/optimize.py`: native Xopt ask/tell, one bin per iteration | yes |
| `mv` | the stock stub with its failure named | no |
| `apply_setup` | `plans/apply_setup.py`: a named setup (`setups/<name>.yaml`) as plain stubs over the namespace; refused before the first write when its digest differs from the one the client's `md` says was confirmed, or when a device it writes or checks is judged down (the run's liveness rule, `plans/strict.py::down_devices`); a `check` judges its device again when it runs, so a judged device's retained readback never passes it (a `NativeMotor` has no judge yet, as in the run's gate); a failure names the step and the writes already made | no |
| `measure_shot_offsets`, `check_shot_sync` | the once-run calibration and its preflight (`plans/calibration.py`) | no |
| `release_scan_mode` | `plans/scan_mode.py`: end GEECS scan mode on the devices of a run that never ended it (a halt skips the finalizers) | no |

The moving stock verbs (`scan`, `list_scan`, `rel_scan`, …) are **not**
registered: `sweep` is the one moving plan, and it uses `scan_nd`
internally.  A preset can name only the three scan plans
(`qs_client.presets.PRESET_PLAN_NAMES`); the utilities take no detector
list or no positions.  `apply_setup` walks a setup with
`geecs_schemas.flatten_setup`, the walk the scanner's diff and Canopy's module run.

Every bound scan verb takes, keyword-only, `trigger_profile`,
`shots_per_step`, `acquisition` (`strict` default, or `fly`; the retired
`gated` is refused by name, `plan_names.acquisition_refusal`),
`required` (`count`, `sweep`, `optimize`; a preset's `required` field
passed through),
`shot_period` (the strict rep-rate throttle),
`native_image_save` and `background_telemetry`; all ride in the start
document (`EVENT_SCHEMA.md`).  Every GEECS-defined registered plan
hands the manager resolved annotation objects — the calibration plans
and `apply_setup` through `utils.resolve_annotations`, the bound stock
plans through the signature `strict_plan` rebuilds, `optimize` through
`inspect.signature(..., eval_str=True)`: the manager evaluates a plan's
annotations in its own namespace, so postponed (string) annotations
fail at `queue add`.

**Every argument of every GEECS plan is annotated** (`mv`, the stock
stub, excepted).  The manager turns each device and plan name inside an
*unannotated* argument into the object, at any depth, so an argument
left bare converts whatever text it carries: a preset named like a
device once put the device into `md`.  The device lists say so
(`detectors` and `required` are `Sequence[Readable]`, spelled
`registry.DEVICE_LIST` for the bound stock plans), `md` is
`dict[str, Any] | None`, and `strict_plan` refuses to bind a stock plan
with a bare argument.  `md` is also checked before anything moves and
before the claim (`registry.require_plain_metadata`): anything but text,
numbers, booleans, `None`, lists and string-keyed dicts refuses the run,
naming the entry.

## Package Layout

```
geecs_bluesky/
  __init__.py               # geecs_core.epics_env.apply_epics_address_config at import:
                            #   EPICS_CA/PVA_ADDR_LIST from config.ini before libca's context exists
  namespace.py              # GeecsNamespace: every DB device as a long-lived noun;
                            #   capture_streams (the file-plugin rule), add_pseudos, telemetry()
  db_runtime.py             # the DB device-types provider; the scalar policy lives
                            #   in geecs_core.db.scalar_policy, the served set in
                            #   geecs_core.db.served_set
  devices/detector.py       # GeecsDetector — the acquirer as a stock StandardDetector
  devices/shot_control.py   # ShotControl — the trigger box: Movable over the profile's
                            #   states, Pausable; CaPutSetter + the writes
                            #   (ShotControlWrites, QUIESCE_FROM)
  devices/native_trigger.py # a profile write to a native device: role → records
                            #   (NativeTarget); a number set by NativeSetpoint,
                            #   an enum or command by the confirmed put (NativeTriggerPut)
  devices/stamp_stream.py   # StampStream: a streamed triggered device without a plugin
  devices/background.py     # BackgroundSnapshot — the run's background telemetry,
                            #   warm_up / warm_up_on at environment open
  devices/scan_mode.py      # ScanModeControl — GEECS scan mode's client side as one Movable
                            #   (enter / announce a shot / exit) + Readable (announced_shot);
                            #   the state file, release_stale at environment open
  devices/native.py         # NativeAreaDetector and its kinds: NativeCamera (a camera) and
                            #   NativeArrayDetector (a scope) — a native EPICS areaDetector
                            #   (geecs-epics IOC) as a strict or fly detector; NATIVE_DEVICES.md
  devices/native_motor.py   # NativeMotor — a positioner's EPICS motor records (one stock
                            #   ophyd-async Motor per axis) as Movable children of one noun
  devices/native_setpoint.py # NativeSetpointDevice — a supply's plain records: each settable
                            #   a confirm-on-readback Movable child (NativeSetpoint)
  devices/witness.py        # Witness — a trigger domain's hardware edge count (the registry's
                            #   witness): record-only, its count in every strict row
  devices/hdf_plugin.py     # the file plugin's worker side: GeecsHdfIO (+Rewind),
                            #   PluginPathProvider (two paths per folder), file_plugin_hosts,
                            #   GeecsHdfDataLogic (the stock logic; the stream's geometry read
                            #   at the first describe, after the first frame)
  devices/ca/               # scalar devices + settable children: CaSnapshotReadable,
                            #   CaSettable (+ the user offset), CaMotor, CaConfirmSettable,
                            #   CaPseudoPositioner, ScalarsView (_view), gateway_put,
                            #   oneshot, liveness, _pv (the explicit ca:// source),
                            #   forward_expr (a pseudo's forward/inverse formulas,
                            #   affine_coefficients)
  plans/on_demand.py        # the strict count/sweep slot over the shot-table layout:
                            #   OnDemand, on_demand_per_shot / _per_step, start_keys
  plans/fly.py              # fly mode: SoftTickClock (the soft-tick witness), bind_fly
  plans/streams.py          # DeviceStreams: every per-shot device in its own
                            #   <name>_stream (strict/fly, collected per row)
  plans/strict.py           # shared shot helpers: fire_and_await_shot (the calibration's
                            #   shot), run_bracket, plugin_reasons, BinCounter,
                            #   name_failed_status, down_devices (the liveness verdict
                            #   the run's gate and apply_setup share)
  plans/shot_gate.py        # open_gate (connect + first frame before the claim),
                            #   hold_for_permission (before every fire's baseline; a
                            #   long hold pauses), fire_gated (the last check + the put)
  plans/sweep.py            # sweep_plan: the Sweep payload through scan_nd, relative/reset
  plans/optimize.py         # optimize_plan: native Xopt loop, one run, one bin per iteration
  plans/calibration.py      # measure_shot_offsets / check_shot_sync (once-run, never a step)
  plans/scan_mode.py        # scan mode in the bound plans: the bracket inside the trigger
                            #   bracket, run_device_names, the preflight, release_scan_mode
  plans/apply_setup.py      # apply_setup: a Setup over the namespace (its SettableFactory),
                            #   targets read and their devices judged live before the
                            #   first write, the confirmed digest
  plans/registry.py         # bind_plans: the registration table, strict_plan (the acquisition
                            #   binder), liveness_gate, TriggerProfiles, background_wrapper
  plans/claim_scan.py       # the day-scoped claim (the ONE folder creator), the
                            #   claim_scan preprocessor, GeecsScanPathProvider
  plans/ecs_dump.py         # the ECS live dump: ecs_dump_preprocessor (after every
                            #   claimed open_run), the format, warm_up
  run_engine.py             # make_run_engine: RE + claim + headers + callbacks (+ the spool)
  preprocessors.py          # connect_on_demand (installed outermost), scalar_headers
  callbacks/                # the run's GEECS outputs, per run: scan_info.py (ScanInfo ini),
                            #   sfile.py (the s-file), scan_log.py (scan.log: ScanLogFile, the
                            #   root-logger handler one run holds), stack_check.py,
                            #   outputs.py (subscribe_scan_outputs), _base.py (stream bookkeeping)
  qs_client/                # the RE Manager client every GEECS client uses: client.py
                            #   (QueueClient, readiness_verdict), presets.py (expand_preset),
                            #   submit_preflight.py (the pre-submit checks, SubmissionRecord),
                            #   ready.py (geecs-qserver-ensure-ready; not imported by
                            #   the package), progress.py (ProgressStream: the live-run
                            #   RunProgress every client renders, row streams = callbacks')
  config_resolver.py        # ConfigsRepoResolver: presets, trigger profiles, catalogs,
                            #   setups, optimizer configs, analysis diagnostics,
                            #   the operator policy and panel devices (the hazard sources),
                            #   environment_inputs (the open-time files, digested)
  environment_stamp.py      # what an environment open loaded (environment.json under
                            #   GEECS_TILED_WRITER_STATE, written by the startup profile),
                            #   changes against the disk, the unknown-profile wording
  tiled/integration.py      # subscribe_tiled_spool (the engine's whole Tiled path) +
                            #   the shared checks (tiled_server_reachable, SafeDocumentCallback)
  tiled/spool.py            # the per-run JSONL spool both sides share: layout, the RE
                            #   callback (+ the run's lock), read-back, the heartbeat model
  tiled/writer.py           # geecs-tiled-writer: the sweep that registers spooled runs
  tiled/parquet.py          # the stream table as ScanNNN/ScanDataScanNNN-<stream>.parquet,
                            #   registered like a camera stack (GeecsRunWriter / GeecsTiledWriter)
  data_paths.py             # local ↔ device-server data path mapping
  exceptions.py             # the scan-level exception tree, failure_cause_text
  trajectory.py             # sweep_to_cycler: the one numerical expansion of a Sweep
  optimization/             # native Xopt ask/tell (driver), live PVA frames, the
                            #   measurement compiler, simulations, generators/ (BAX),
                            #   inspection/ (dump loading, surrogate analysis), events.py
                            #   (the optimization stream's column codec, OptimizationRole;
                            #   import-light, the scanner imports it)
  # import-light modules the scanner imports (no bluesky, ophyd-async or aioca):
  plan_names.py             # GEECS_PLAN_NAMES and the roster's subsets, ACQUISITION_MODES
  native_scope.py           # a native detector's refused run shapes, worded once for the
                            #   worker's bind and the client's expansion
  log_markers.py            # log-line strings clients parse from the manager's text stream
  utils.py                  # safe_name, identifier_name, resolve_annotations
  shot_gate.py              # ShotGate — the reader of a shot gate (the frame itself is
                            #   geecs_core.shot_gate, shared with GEECS-Interlocks): the
                            #   heartbeat, one fresh verdict per fire by data_stamp, fail
                            #   closed (stdlib + GEECS-Core only: the scanner's chip runs one)
qserver/                    # the worker: launcher, startup profile, permissions, deploy/
```

## Devices

- **`GeecsDetector`** (`devices/detector.py`) — one GEECS acquirer as a
  `StandardDetector` composed of the ophyd-async 0.19 logics:
  `GeecsTriggerLogic` (external edges only; the calibrated drain offset is
  its config signal and `get_deadtime`), `GeecsAcquireLogic` (a shot is
  `acq_timestamp` advancing; `wait_for_idle` is the shot wait; the baseline
  is taken **synchronously in `trigger()`** so the plan's very next message,
  the fire, can never land in a blind window — pinned by a mock race test),
  `ScalarsDataLogic` (the DB-subscribed scalars + the stamp as columns) and
  `LvNativeFileDataLogic` (LabVIEW-native saving: `save=on` at prepare from
  a `PathProvider`, `save=off` at stage and unstage; a per-event reading of
  the directory — there is no write-complete readback; on a device with no
  plugin it is the one logic of a fly prepare, the streamed device's
  run-long saving).  It refuses a bare `bp.count([cam])` at prepare: a GEECS camera
  cannot self-trigger.  `connected_status` reads the gateway's `CONNECTED`
  PV — the liveness signal, never a column.  `stage()` stages the scalar
  signals so per-shot reads come from the monitor cache (an uncached read
  costs ~0.7 s per row); cached reads are coherent because the gateway
  posts data before the stamp and caproto and aioca deliver FIFO, so when
  the stamp advance arrives every cache holds that frame or newer.
- **`NativeCamera`** (`devices/native.py`, design in `NATIVE_DEVICES.md`)
  — a camera served by its own EPICS IOC (stock ADAravis + `NDFileHDF5`),
  with the GEECS camera contract: armed once per run (stopped and put in
  trigger mode *before* the HDF capture starts, restored at `unstage`), a
  shot is the writer's frame count, `Software` (pressed in `trigger()`) or
  hardware `Line0`/`Line1` triggering (the driver's `TriggerSource` a
  string signal, so connect never demands a line the camera lacks; the
  first prepare refuses one, before touching the camera), the IOC's layout
  and SWMR-off restored after the stock prepare, the row stamp the frame's
  EPICS timestamp through `scan_stack.epics_timestamp_to_unix`.  That stamp
  is taken when the finished frame reaches the driver, so the run's first
  prepare adds the camera's live exposure (`AcquireTime_RBV`, s) and
  trigger delay (`TriggerDelay_RBV`, µs) to its stored `drain_offset`:
  every reader subtracts it, timing the frame from its trigger as a
  LabVIEW camera's driver already does (unreadable: no correction, a
  WARNING).  **The run
  lock**: the first prepare's first act sets the IOC's `RUN:Lock` (waiting
  for its readback), and only a completed restore — or an unstage with
  nothing to restore — releases it; meanwhile the IOC refuses acquisition
  writes from anyone but the worker (`NATIVE_DEVICES.md` §3).  **Never
  rewound**: a strict run streams it, so a skipped frame is a gap in its
  stream and a pause replays nothing.  An unbounded prepare
  makes it a datum-only stream (its datums the frames written, from 0; a
  `Software` source pressed by `press()` at the fire), armed and guarded as
  a strict run; a bounded fly prepare (a counted batch) is refused.  Built by the namespace from the native device
  registry (below).  Everything but the driver, its trigger settings, its
  liveness record and the stamp's lag is the base's,
  **`NativeAreaDetector`**, which **`NativeArrayDetector`** shares
  (`NATIVE_DEVICES.md` §9): a scope behind geecs-epics' scope contract,
  its driver records under `SCOPE1:`, one capture of every channel per
  frame in the same stack, run lock and stream; no software trigger —
  `external` sets `TriggerMode Normal` + `TriggerSource External` (an edge
  at its trigger input, box-gated), `free_run` sets `TriggerMode Free run`
  (source untouched) and is refused in a strict run (strict runs are
  trigger-gated only: `refuse_free_running`, at bind and in
  `expand_preset`), admitted in a fly run; both put at the first prepare
  (after choices checked against the PV's) and restored at `unstage`.
  Its stamp is taken when the scope reports the capture ready, so the
  first prepare adds the post-trigger window (`NumSamples_RBV` less
  `floor(NumSamples × PreTrigger_RBV / 100)`, × `SampleInterval_RBV` ns)
  plus half the driver's 2 ms ready poll to `drain_offset`; liveness is
  its `Connected_RBV` (the PicoScope driver never disconnects its asyn
  port; the verdict of its last SDK call, so an idle scope's dropped link
  shows only at the first shot); the stream's frame shape is
  `(NumSamples_RBV, NumChannels_RBV)`, set before any capture.  The IOCs themselves (instances, decisions, hardware
  runbooks) live in the private repo `GEECS-BELLA/geecs-epics`, whose
  `CLAUDE.md` is the entry point.
- **`NativeMotor`** (`devices/native_motor.py`, `NATIVE_DEVICES.md` §7) —
  a positioner served by EPICS motor records (the registry's
  `epics_motor`): one noun per device, one stock ophyd-async `Motor` per
  axis as a Movable child (`U_ESP_JetXYZ.x`, the record
  `<experiment>:<device>:x`), found by `mv`, a sweep axis, `variable`,
  `get_settable` and a setup's `set` step exactly as a `CaMotor` child
  is.  The record is the verdict: the move is the stock put-callback on
  `.VAL`, done when `.DMOV` returns to 1; the soft limits `.HLM`/`.LLM`
  refuse an out-of-range target **before the put** (stock
  `MotorLimitsError`); the timeout comes from `.VELO`/`.ACCL`; no
  tolerance poll rides on top (the record retries to its own `.RDBD`).
  What GEECS adds is the **post-move readback check** — a limit switch
  or a following error stops the record with `.DMOV` = 1 short of the
  target and the put completes "successfully" (the #868 class), so the
  move fails naming the switch when the readback is off by more than
  `.RDBD` (`GeecsMotorStoppedShortError`) — the ERROR log of a failed
  set, and the GEECS names (`_geecs_device_name`, the s-file header
  `U_ESP_JetXYZ x` of the axis's readback column, keyed by the axis's own
  name as a stock motor's is).  Read as a device it is a per-row scalar
  device (every axis's readback) with the `.scalars` view; a telemetry
  candidate (an axis read costs no shot).  `stop()` writes `.STOP`.  No
  `connected_status`: the liveness gate does not judge it yet (the
  design's grown gate is a later slice).
- **`NativeSetpointDevice`** (`devices/native_setpoint.py`,
  `NATIVE_DEVICES.md` §8) — a supply served by plain records (the
  registry's `setpoint_device`, the CAEN Easy-Driver pattern): one noun per
  device, one `NativeSetpoint` per registry settable as a Movable child
  (`U_VS1H.current`, readback `<experiment>:<device>:current`, written at
  `current:SP` or the family's setpoint role for it —
  `SetpointDevice.setpoint_records`, the FAST-PS's `current_ramp:SP`), found like a
  `CaMotor` child (a setup step's `variable: Current` included: lookups
  are case-folded).  **Never done on a put ok**: StreamDevice completes the
  put when the supply accepts the command, so the set waits for the
  readback within the **IOC's set tolerance** and times out (after the
  registry's `timeout`, the client's patience) in
  `GeecsConfirmTimeoutError`'s words.  The tolerance is a record beside
  the readback (`current:TOL`, geecs-epics decision 21), found through the
  family (`SetpointDevice.tolerance_records`: the setpoint role's
  `tolerance_by`), read at every set before the put, uncached, and held off
  the device tree (an IOC not serving it leaves the supply connected and
  read); connected, not INVALID and finite above zero is a tolerance,
  anything else is none (`NATIVE_DEVICES.md` §8).  Refused **before the put**
  (`GeecsSetpointRefusedError`, `written=False`, pinned by tests asserting
  no put): no set tolerance (`GeecsNoSetToleranceError`, naming the
  record's PV and what was read), a value outside the `:SP` record's
  `DRVL`/`DRVH` (an `ao` clamps and writes), a status bit at 1, a readback
  INVALID; a bound scan reads the tolerance of every native settable it
  moves before the claim (`registry.set_tolerance_gate`: no tolerance
  claims nothing) and records the values in the start document
  (`set_tolerances`, `EVENT_SCHEMA.md`); failed at once after
  the put when `:SP` goes INVALID (the IOC's `HIHI`/`LOLO` refusal, a
  `#NAK`), and while waiting when a bit rises or the readback goes INVALID.
  The put goes through `GatewaySetpointPut` (#868).  Read as a device it is
  a per-row scalar device (each settable's readback and the listed
  readbacks) with the `.scalars` view and a telemetry candidate; the run's
  liveness gate judges it, as a detector, by its readbacks' `.SEVR`
  (INVALID or unreadable = down).  No `stop()`, no user offset yet.
  **Open loop** (`confirm: none`, a record nothing reads back — the gas
  jet's `U_HP_Daq.ao2`): the same pre-put refusals with no tolerance, the
  put, the record not INVALID after it, then the registry's `settle`
  seconds and done; its column is the record written (the value
  commanded); the tolerance gate skips it and the run names it in
  `unconfirmed_sets`; a relative sweep of one is refused at bind (its
  baseline would be the record, which reads 0 after an IOC restart while
  the output holds), and an `optimize` with no best leaves it at its last
  command instead of restoring that start.  The schema allows it only where the family reads
  the record back in no way (`FamilyFile.open_loop_role`), so a
  confirmable settable is never trusted.
- **`Witness`** (`devices/witness.py`) — the registry's `witness`: a
  hardware count of one trigger domain's edges (a counter input on the
  gated trigger output) and an epoch string that changes when the count
  restarts, both records named by the family file (`witness_counter`).
  **Record only**: never triggered, never waited on, never refusing,
  failing or ending a run — a recording device adds no way for a
  production scan to fail.  A plain Readable over the staged monitor
  cache: each row reads `witness_count`, `witness_stamp` (the count
  record's own CA timestamp, never the read time) and `witness_epoch`
  (`NaN` / `""` and a WARNING when it does not answer).  The audit
  compares each row with the previous one, row 1 with the baseline the
  stage reads from the cache (bounded; unreadable, the audit starts at
  row 2) — a step other than +1, an epoch change: one WARNING each — and
  logs one summary line before the run's close.  The namespace builds one per domain (the schema refuses
  two) and WARNs about a witness outside `main`, which strict runs do
  not read.
- **`ShotControl`** — `Movable` over the trigger profile's states (`OFF`,
  `STANDBY`, `SCAN`, `ARMED`, `SINGLESHOT` — OFF is the only quiet
  state, STANDBY is the machine's idle and passes edges), replaying each
  state's ordered writes through one cached setter per target: a GEECS
  device's `CaPutSetter` (every value as its wire string, 10 s budget —
  pinned by `tests/test_gateway_put.py`), or, for a device in
  `native_devices.yaml`, whose `variable` is a family role, a
  setter from `devices/native_trigger.py`: a number through
  `NativeSetpoint`'s own set (its pre-put refusals, its confirmation within
  the IOC's `tolerance_by` record; a role with none is refused at load), an
  enum or a command through `NativeTriggerPut` (the put, the written record
  not INVALID, then an enum's readback reading the label, a command —
  `single_shot` — by the family's `error` record reading 0); a profile may
  mix both.  The native roles resolve at load through
  `geecs_schemas.screens.device_roles` (the registry and the panel file
  joined: the omissions), and a write the device cannot take skips the
  profile loudly — the trigger-profile dry run refuses the same draft
  (`submit_preflight.native_profile_refusal`); `Pausable` keyed on the standing state
  (the pause: ARMED → nothing, SCAN/STANDBY → OFF; the resume drives the
  standing state the pause found again, ARMED included: the box may be
  changed while a run is paused).  Neither
  notification ever raises.  Not a flyer: the box has no counter.
  `pause_count` is how the strict slot learns a pause cut into it.
- **`StampStream`** (`devices/stamp_stream.py`) — a streamed triggered
  device without a plugin (a shot-table run's per-shot device), recorded
  for the run in its own
  `<name>_stream`: Flyable + EventCollectable over ONE device, subscribed
  to its `acq_timestamp` at `kickoff`, one event per advance (the stamp,
  the cached scalars, a native saver's save path); `complete` immediate,
  `read_configuration` the device's `drain_offset` (the join's
  correction); it never reads at a row and never fails the run.
- **`GeecsNamespace`** — every enabled device of the experiment, built from
  the DB roster (loud on failure) and connected on first use by
  `connect_on_demand`.  Triggerable (`looks_triggerable`) → `GeecsDetector`
  with `native_save` iff the DB lists `save` and `localsavingpath` (the
  detector then owns those two; they are never scan-settable children);
  otherwise `CaSnapshotReadable`.  Every served settable is a Movable child
  (`U_S1H.current`: `CaMotor` with a DB tolerance or a catalog `kind: motor`
  opt-in — the latter at the class default tolerance, WARNED for DB
  curation — else `CaSettable`), and a subscribed settable's readback is a
  column of its parent.  Namespace bindings keep GEECS spelling (`U_S1H`);
  ophyd names and event keys are `safe_name` (lowercase, one lossy encoding
  shared with the gateway's PV naming).  Collisions raise.
  `add_pseudos(catalog.variables)` (the startup profile, after the roster)
  binds every catalog `kind: pseudo` as a `CaPseudoPositioner` over those
  same children under its catalog name (`ALine_e_beam_angle_offset_x`) — a
  bad entry is ERROR-logged and skipped, never fatal to environment open.
  Each entry of the native device registry (`native_devices=`, below) is a
  noun at the derived prefix `native_device_prefix(experiment, device)` (`geecs_core.pv_naming`, the one home), by kind:
  an `aravis_camera` a `NativeCamera` with a POSIX `PluginPathProvider`
  through `data_paths.native_ioc_save_path`, an `epics_motor` a
  `NativeMotor` whose axes bind by `settable_attribute` (the rule a
  `Device:axis` reference expands by), a `setpoint_device` a
  `NativeSetpointDevice` whose settables and readbacks bind the same way, a
  `sensor` a `NativeSensor` (a `NativeSetpointDevice` with no settables:
  its readbacks bind the same way, row columns and nothing to set), a
  `witness` a `Witness` (`namespace.witnesses()`, by domain), an
  `array_detector` a `NativeArrayDetector` (the `scope_contract` template
  only: a `spectrometer_contract` entry refuses environment open until its
  driver and trigger states are built); a kind the schema knows and this
  worker does not build refuses environment open (`_native_noun`'s `else`),
  never skipped;
  **one owner per device**: a registry name whose `safe_name` is also a DB
  roster device's (enabled, built or not) refuses to open, naming both.
  `telemetry()` is the background-telemetry candidate set (a native
  positioner or setpoint device is one — its readbacks; never a native detector: no
  scalars, and a read would wait for a shot).
- The scalar devices and children keep their contracts: `CaMotor` (readback
  convergence within the DB tolerance, no `stop()` — GEECS has no universal
  abort), `CaConfirmSettable` (writes one variable, confirms on another),
  `CaSnapshotReadable` (async readbacks sampled per row), `ScalarsView`
  (`X.scalars`, the scalars-only view every namespace device carries).
  Every CA signal carries an explicit `ca://` source (`devices/ca/_pv.py`;
  never rely on transport chosen by import order).
- **Every settable carries a user offset** (`CaSettable.offset`, a soft
  signal; `set_current_position(p)` redefines the user frame, ophyd's
  spelling — EPICS `.OFF`, `user = dial + offset`).  The raw GEECS value is
  the dial; `set`/`read`/`locate` stay in it.  Only the pseudo positioners
  consume the offset.
- **`CaPseudoPositioner`** (`devices/ca/pseudo.py`) — a catalog
  `kind: pseudo` entry as an ophyd-async `Transform` under a
  `DerivedSignalFactory`: `forward` formulas out, the inverse back (derived
  by `forward_expr.affine_coefficients` for `a*x + b`, else the entry's
  `inverse`), the components' offsets as parameters, moves through the
  components' own `set()`.  Two kinds, one class, frameworks' words only
  (never "absolute pseudo"): a *plain pseudo positioner* (`mode:
  absolute` — dial frame, R56) and a pseudo positioner over components
  *zeroed at stage* (`mode: relative` — the steering bumps: readback 0 by
  construction, `unstage` restores the baselines on success and abort).
  The **disagreement check** (`forward(inverse(readbacks))` vs the
  readbacks, per-component tolerance) fails the scan when a component
  moved under it; a relative `forward` is pinned `f(0) = 0` at build.
  `build_pseudo(name, spec, resolve)` is the one constructor from a
  catalog entry.
- **Pseudo positioner rules** (do not reopen; pinned by
  `tests/test_pseudo_positioner.py`):
  - A bump is a *deviation from today's alignment*, not a position:
    `mode: relative` zeroes the components' user offsets at every stage,
    so a sweep over it starts at readback 0 and the end of the scan
    restores the baselines.  Never invert a bump through one magnet and
    scan relative to it: that snaps the other onto the formula's absolute
    relation at the first step.
  - **No reference component, no `reference:` field, no least squares.**
    Each transform defines its inverse over all its components (affine:
    the identity target where one exists, else the first non-constant;
    otherwise the catalog's `inverse`); the disagreement check carries the
    weight, and its allowance includes what the inverse propagates.
  - Disagreement *after this pseudo moved its components* fails the scan;
    before the first move a plain pseudo warns and snaps, a relative one
    fails (its deviations were just zeroed).  The restore runs at unstage
    on every exit path — end, abort, halt (the RunEngine sweeps leftover
    staged objects; on a halt without awaiting, so a failure there shows
    only in the journal).  A restore that *failed* makes the next
    `stage()` refuse; `mv <pseudo> 0`, unstaged, is the recovery, the
    only move that skips the check, and the only thing that clears the
    owed restore (a staged scan point at 0 does not).
  - Two meanings of "relative", kept apart: the *scan choice* (a relative
    trajectory, about the current readback — any movable, R56 included)
    and the *definition* (the catalog's `mode: relative`: the value is a
    deviation with no absolute meaning — the bumps).  R56 can be scanned
    relative but has no relative definition; a bump is the mirror.
  - The catalog carries the relations (targets, `forward` expressions,
    `inverse` for non-linear ones, a `description` with the geometry and
    assumptions behind a bump's coefficients); the maths is Python.
    Geometry-derived coefficients and magnet calibration are the
    physicists' job — never build them into the transforms.
  - Vocabulary is the frameworks': pseudo positioner, user offset (EPICS
    `.OFF`, ophyd `set_current_position`).

## The scan path

### Acquisition: two modes, one keyword

`acquisition` (default `strict`) selects the GEECS `per_step` /
`per_shot` hook that `plans/registry.py::strict_plan` binds into the
scan verb.  `count` keeps its stock parameters; `sweep` takes the
validated trajectory payload; `optimize` takes its optimizer config.

Strict is the one box-driven mode.  The gated batch (the box free-running
in SCAN while the plugin cameras counted a quota) is deleted; its code is
in git history.
`acquisition: gated` is refused by name, at the client's expansion and at
the worker's bind (`plan_names.acquisition_refusal`), never run as
something else.  Runs recorded in gated mode stay readable: their `shots`
rows, datum-only `primary` and `non_essential` streams are the readers'
business (`geecs_data_utils.shot_table`, `tiled_export`;
`EVENT_SCHEMA.md`), pinned byte for byte by
`tests/test_gated_run_readback.py` over two recorded runs.  When the last
LabVIEW device has migrated, the plugin's `Rewind` (left for the strict
streams' `zero_count` at a fresh session) and the PVA file plugin go too,
with the scan-mode refusal (`NOT_SCAN_MODE`, `native_scope.py`), the
scan-mode announce, and `measure_shot_offsets_plan` and
`check_shot_sync_plan` (`plans/calibration.py`): a stamped run carries its
own offsets.

**Strict** (`plans/on_demand.py`, the shot-table layout): each run
bracketed ARMED → STANDBY through the profile's `ShotControl`.  Every
per-shot device — a `GeecsDetector`, its `.scalars` view, a native
detector — records into its own `<device>_stream` (`plans/streams.DeviceStreams`:
staged, prepared unbounded and kicked off after `open_run`, collected per
fire, closed before `close_run`, every step after the open a contingency);
a stampless device (`CaSnapshotReadable`, a setpoint device) is a
**condition**, read in the row.  `primary` is the shot table, one event
per fire, refires included (`EVENT_SCHEMA.md`).  One slot per shot,
`shots_per_step` complete shots per position —

```
throttle; [hold for the shot gate's fresh safe]; mark = pause_count
read every per-shot counter + the witness count   # frame count / acq_timestamp monitor
[mv(scan_mode, ANNOUNCE)]; mv(box, SINGLESHOT); press Software natives
wait (bounded) for every required counter         # none required: for the witness
re-read the counters → complete / missing / extra_frames / witness_late / interrupted
                      → <device>-answered (a required stamped device's stamp, moved)
create / read / [pause landed inside? drop, read again] / save
collect every stream
```

`required=` names the per-shot devices whose record makes a shot
complete (default: all; `[]`: none; a condition named is refused at
bind).  For each required **stamped** device (no plugin, or a `.scalars`
view: its counter is the `acq_timestamp` monitor) the row records the
stamp the re-read found when it had moved from the baseline
(`<device>-answered`, else `NaN`): the plan waited for that record, so it
writes down which one answered, and on a row with no witness of its own
the join takes the stream record with exactly that stamp instead of
comparing clocks (a witnessed row keeps the witness's assignment;
`EVENT_SCHEMA.md`, "A row without a witness names the record that
answered it", limits and the `answer-after-miss` flag included).  Not for a framed
device (its counter is a frame count), a device that is not required, or
a fly run.  An incomplete shot keeps its row and fires again (a new row,
`attempt` + 1) up to `max_refires`; exhausted, the last row is flagged
and the scan continues, and two exhausted shots in a row pause the run.
A required device whose liveness reads down pauses the run with the
reason; a non-required one is never waited on, never refires anything,
and is logged once when down — from then on it is neither read nor
collected per fire (each try would wait out a CA timeout; its stream is
still collected at the run's close).  A gateway plugin camera (a `GeecsDetector`;
a native detector arms its own trigger mode) that counted more than one
frame since the previous fire is on the row (`extra_frames`); one such
fire is no fault (a missed shot's late frame can land before the
refire's), but two in a row pause the run naming the camera and its
count, with "put it in trigger mode" — a camera not in trigger mode
free-runs (`OnDemand._free_running`; an unreadable count is named once and
is no evidence; fly is exempt).  Only a **required** camera pauses: one
not required may free-run on purpose (a steady-state monitor recorded
beside the shots), so its excess stays on the row, the join keeps one
frame per row, and the streak is a WARNING logged once.  A fire neither the witness nor any device
saw is not fired: the row is kept and the run pauses with the reason
(the resume fires again) — a pause never ends a scan, and the fires
before a pause (not seen, or a required device down) cost the shot no
refire, so a pause never loses a shot.  The wait's return is never the verdict: the counters
are re-read after it, so a pause or suspension that cut into the slot
costs nothing, and a pause inside the row's bundle drops it and reads
again — never a saved short row.  Nothing rewinds; the slot is not
rewindable (a resume replays nothing).  A plugin-backed camera's
dual-write is switched on for the run by its unbounded prepare
(`GeecsDetector.fly_native_save`), `native_image_save` still deciding;
its directory rides in the stream descriptor's configuration
(`<det>-nonscalar_save_path`), the stream being datum-only.
`optimize` runs the same slot and layout (below).

**Fly** (`plans/fly.py`): the same slot and layout clocked by a
**soft-tick witness** (`SoftTickClock`: count, stamp, epoch = the run
uid, every `shot_period`, default 1 s; start `clock: "soft-tick"`).  The
box is **never driven** — no state, no fire, no liveness read.  A Software-source native is pressed at each
tick (`synchronous`); every other per-shot device free-runs
(`asynchronous`, sampled last-before by the join, stale past a period).
The plan's completeness and the join's assignment are one interval rule
(`EVENT_SCHEMA.md`, "A fly run"): a pressed frame in
[t<sub>k</sub> − m, t<sub>k+1</sub> − m), a free-runner's record in
(t<sub>k−1</sub>, t<sub>k</sub>] (a required free-runner slower than the
tick holds ticks); the window is re-opened, a full period before the
tick, at every step's first tick and after a pause.  No default profile
is resolved; a named scan-mode one is refused.  Held ticks, flags and the
two-in-a-row pause are the strict budget's; the pause reason says the box
is not driven in fly mode.

**The witness** (`registry.run_witness`): when the namespace has a
`main`-domain one, every strict run (`count`, `sweep`, `optimize`) appends
it to the row's readers beside the background telemetry — one place, not
per preset; not Triggerable, never triggered; the strict slot reads its
count before and after the fire for the witness rule (and waits on it when
nothing is required) — and `witness_wrapper` logs its summary before `close_run`.
Listed as a device in a preset it is refused at bind (it is recorded
already).  At the start it is probed (5 s): a down witness is a WARNING and
`read: false, reason: down`, never a refusal.  Both start WARNINGs (this
and the `note` below) are logged at bind, before `scan.log` exists, so
`witness_wrapper` repeats them right after `open_run`.  A strict run
always waits (on its required devices, else on the witness), so no strict
row reads the count before the edge.  Not read in a fly run or under a
box-less profile (nothing fired for it to count); the
start document's `witness` says which (`null` without one,
`EVENT_SCHEMA.md`).

In the slot any failed status of the fire itself (a refused SINGLESHOT
put) re-raises untouched — a refire must never issue an extra physical
shot.  Strict holds 1 Hz on a count
and every other edge on a moving scan: the fire put (~200 ms) plus the
move overruns the ~550 ms between stamp arrival and the next edge.  The
plan layer recovers it, not `take_reading`.  A sweep running under 1 Hz
is accepted: no mode holds the rep rate on a moving scan.

**Before the bracket's first move** every bound plan runs the liveness
gate (`plans/registry.py::liveness_gate`): one `CONNECTED` read for
the trigger profile's GEECS device(s) (`ShotControl.liveness_signals`; a
native box device is a liveness noun judged as a native setpoint device,
`ShotControl.native_liveness`: a record its writes confirm on INVALID, or
the IOC not answering), every
listed detector, through the one verdict
rule in `devices/ca/liveness.py` (`read_disconnected`, fail-open — only
the exact `Disconnected` string counts; a native detector is judged by its
IOC's own record instead — a camera's `AsynIO.CNCT`, a scope's
`Connected_RBV`: `devices/native.down_native_detectors`,
connected if needed and read within 5 s, where unreadable means down).  A dead **needed**
device — a required one, a device the run moves (judged even when the
preset does not list it; a pseudo positioner's components, `plans/strict.mover_roots`), or the box (`plans/strict.needed_device_names`,
the one rule) — refuses the run with `GeecsDeviceDownError` naming
every such one, before the box is driven and before `open_run` claims a
scan number — so nothing is claimed and no folder exists.  Any other
listed device down is **left out of the run**
(`registry.drop_down_devices`, `count` and `sweep`): no stream, no
columns, not waited on for scan mode, not read as background telemetry
either, WARNED (at bind, and again after `open_run` so `scan.log` says it) and named in the start document's `devices_dropped`; the
next run that finds it up records it again, the preset untouched.  Every
listed device down refuses (nothing left to record).  The client's
preflight asks only about a down device the run needs (it refuses); one
it does not need is a `passed` note in the submission record, never a
question (`QueueItem.needed`).  A device the run never waits on (a
condition, a sweep's mover) whose LabVIEW loop is frozen — connected, its
`systimestamp` older than 30 s or never set (`devices/ca/liveness.probe_stale`)
— is WARNED at the run's start and named in `devices_stale`
(`plans/strict.stale_devices`), never refused; the preflight records the
same as a `device_loops` note.  A device the worker's tree does not have at all (the DB did not list it at environment open) is left out client-side the same way unless it is required: `qs_client.expand_against_tree`, the one expansion the submit and the scanner's preview share (the preflight expands over the tree it holds every time, so its needed set leaves the conditions out as the worker does, and leaves out the box in a fly run), drops its row (`QueueItem.left_out`, named in the `worker_ready` outcome), since the manager refuses an item naming a device it lacks; a required or moved one is still refused as unknown.  `optimize` still refuses on any of its devices down.  The rule against reading quiescence in a
scan does not apply: this is the liveness PV, read once per run.  The
verdict (`plans/strict.py::down_devices`; a native setpoint device by its
readbacks' severity) is also `apply_setup`'s: over the namespace nouns
owning every step's signal before the first write, and over a `check`'s
device again at the check.

**A failure's name**: a `FailedStatus` is given its cause's `str` (plus
notes — `exceptions.failure_cause_text`, the one rendering) as it passes
the GEECS hooks (`plans/strict.py::name_failed_status`), inside the
stock `run_wrapper` that writes `str(exc)` into the stop document, so
`ScanEndInfo` and the portal read `CANothing: <pv>: …` rather than
`<AsyncStatus …>`; the settables log a failed set at ERROR with the
`:SP` PV before the status fails (`CaSettable._set_logged`).

**A native detector** (`NativeCamera`, `NativeArrayDetector`) is, for now, a per-shot device of a
strict `count`/`sweep` under a box-fired profile, or of a fly one —
required or not, beside gateway plugin cameras or not: its own datum-only
stream, a camera's Software source pressed at the fire (fly: at the tick).  A scan-mode profile
is refused at bind, naming the detector, before the box moves and the claim
(`registry.refuse_native_run`; `optimize` and the calibration plans
through `devices/native.refuse_native_detectors`), and so is a
`free_run` scope in a strict run (`refuse_free_running`); the cabling check and the
run lock hold at its prepare.  `expand_preset` refuses its `X.scalars`
(`native_devices=`) and, in the worker's own words (`native_scope`), the
shapes a preset alone shows — `optimize`, a `free_run` scope without
`acquisition='fly'` — so the preflight's
device rules never refuse a native detector for a reason that is not the
real one.

### The shot gate (a trigger profile's field)

A facility whose Master Control waits for a software interlock server
before every shot names it in the trigger profile: `shot_gate: {host,
port, hold_pause_s (60), holdoff_s (0)}` (GEECS-Schemas' `ShotGateSpec`).
A profile without one changes nothing: no gate, no start key, no column —
and a laser-off or bench profile at a gated facility leaves it out.  **The
server's protocol decides when a shot may fire** (its authors' call);
this package decides how the worker waits for it.
GEECS-Interlocks serves this protocol on its own gate port
(`GEECS_INTERLOCKS_GATE_PORT`), beside the text stream it sends Master
Control: a `shot_gate` points at that port, never at the stream's.
`shot_gate.ShotGate` is the client — one reader per address for the
process (`gate_for`), so the last-fire mark follows the physical server
across runs and profiles, and each profile's view keeps its own hold
settings; `ShotControl.shot_gate` the profile's; `plans/shot_gate.py` the
plan stubs.  The rules:

- **The protocol** (v1) is `geecs_core.shot_gate`, the one module the
  server (GEECS-Interlocks' `gate.py`) renders with and this reader parses
  with: a 4-byte big-endian length then UTF-8 JSON, a frame on connect and
  every ~0.1 s.  Safe only when `ok` and the interlocks (at least one) all
  say safe; another version or a malformed frame is not safe.  A change to
  the frame is a change there and bumps `v`.  No frame for `HEARTBEAT_S` (1 s), or one over
  `MAX_FRAME` (64 KiB): not safe, drop and reconnect.  At the run's start
  the gate must connect **and deliver a frame** within 5 s, or the run is
  refused (`GeecsShotGateError`) before the box is driven and before the
  claim.
- **One fresh verdict per fire**: after a fire, a safe frame permits the
  next only when every `data_stamp` it carries is later than the fire
  (+ `holdoff_s`), so it rests on data taken after the shot; a frame
  carrying none must be *received* that late.  The comparison is the
  stamping clock against the worker's — under GEECS-Interlocks the
  server's own (a stamp is when a reading *arrived* there), never a
  device's: `holdoff_s` covers that clock **ahead** of the worker's (and a
  reading delayed in transit past the fire); one **behind** it by more
  than the shot's latency makes no verdict count, so every shot holds
  until the pause (the clocks must agree, or the server sends null
  stamps).  Before the
  first fire any safe frame permits.
- **It governs the SINGLESHOT put, nothing else** (`registry.gate_for_run`):
  every strict `count` / `sweep` / `optimize` fire and every
  `measure_shot_offsets` shot under the profile; not a fly run (no box)
  and never a box-less profile (the schema refuses a gate on a profile
  without SINGLESHOT writes; `ShotControl.shot_gate` is `None` there too),
  not `mv`, not the box's free-running states.  A permission to fire, never
  a safety system: the hardware's interlocks stay the safety layer.
- **The last check is `fire_gated`'s**, with no await between it and the
  put: a permission that lapsed while the slot read its counters,
  announced the shot or the calibration armed its devices fires nothing,
  and the caller holds again (the slot reads its counters again, so the
  baseline always follows the last hold; a scan-mode shot number announced
  for it is not re-sent, the refire rule; the calibration's armed devices
  time out empty and spend no attempt).  The fire is marked when the put
  is sent, not when the box acknowledges it, and a failed put marks it
  again.  A lost connection ends permission before its teardown.
- **The hold sits before the slot's baseline** (after the throttle), so a
  hold never spends a device's shot timeout; the calibration holds before
  `fire_and_await_shot` arms its devices, and runs non-rewindable, so a
  resume replays no SINGLESHOT.  A hold pauses the run with the server's
  reason only after `hold_pause_s` without permission (a verdict that
  lapses as a wait returns is waited for again); the resume waits again —
  a pause never fires.  The wait passes a checkpoint every
  `HOLD_CHECKPOINT_S` (1 s), so the operator's Pause, and Stop (which
  pauses first), lands mid-hold rather than when the hold ends; that pause
  spends no hold time.  A shot whose permission keeps lapsing between the
  hold and the fire pauses once its lapses have lasted `hold_pause_s`
  (`pause_on_lapses`: timed from its first lapse, again after any pause).  Each row records `gate_hold_s`, the waiting alone
  (never a pause), the server's time to clear the shot.
- **Swap points**: `ShotGate(parse=)` (default `geecs_core.shot_gate.parse_frame`)
  and `read_frames` (the framing); the freshness rule is `ShotGate.permits`.
- **The reader lives for its run** (`plans.shot_gate.gated`, and the
  optimize plan's cleanup): opened before the claim, stopped when the run
  ends, a refused open included. A halt skips Bluesky's finalizers, so a
  run that holds for no gate stops every reader at its open
  (`open_gate(None)`, `shot_gate.stop_readers`). Left running (one reader
  per address for the process) it logged the server's verdicts into every
  later run's `scan.log`, a profile without a gate included. The last-fire
  mark stays on the link across the stop.
- **The not-safe reason is logged by its shape** (`shot_gate.ReasonLog`):
  a server's reason carries live readings that change on nearly every
  frame, so the reader logs each *shape* (the text with its free-standing
  numbers blanked: which checks fail) at most once per `REASON_LOG_S`
  (30 s). A shape not seen within it is logged at once; a reading
  hovering at its limit (two shapes alternating every frame) costs two
  lines per interval. Logging every new text put hundreds of lines in one
  held scan's `scan.log`; logging every change of shape still put one a
  second there on the PW box.
- The worker reads profiles at environment open, so an edited gate applies
  after the configurator's apply (the reopen), like every profile edit, or
  the web scanner's reopen before a submit (the environment stamp,
  `environment_stamp.py`).

### Sweep

`geecs_schemas.Sweep` carries the JSON trajectory; the client expansion
resolves catalog and `Device:Variable` names once and records references
for the preflight.  The worker resolves only expanded bindings against
its existing namespace.  `trajectory.sweep_to_cycler` is the one pure
numerical implementation, shared with the scanner's preview.

`plans/sweep.py` validates and expands before the acquisition bracket
moves the box.  It uses stock `scan_nd` through `stub_wrapper`, with
relative/reset preprocessors inside `run_wrapper` and `stage_wrapper`:
baseline capture happens after stage, reset before close and unstage.  A
reset failure fails the run.  Never put `reset_positions_wrapper` outside
`scan_nd`'s staging lifecycle.  The validated payload and ordered
metadata follow `EVENT_SCHEMA.md`.  `count` retains its distinct noscan
metadata.

**Random order** (`Sweep.order = "random"`): the plan fixes the seed once
(`trajectory.with_seed`, drawn when the payload has none) and records it in
the start document's `sweep`; `sweep_to_cycler` permutes the positions by
`visit_order`, the one shuffle, which the scanner's preview shares.  Each
step keeps the bin of its authored position: the plan wraps the GEECS
`per_step` and assigns it before the step (`BinCounter.assign`, through
`per_step.bins`), and refuses a hook without `bins` rather than write
time-order bins under a shuffled trajectory.  A **centre-out order**
(`order = "center_out"`, `center`; `trajectory.center_out_order`) is
permuted and binned the same way: nearest the centre first, then
alternating below and above along the first axis.  A shuffled grid claims no
raster shape.

### Optimize

The bound `optimize` plan (`plans/optimize.py`) runs strict acquisition in
one run, with one bin per iteration, on the shot-table layout: the same
`OnDemand` slot and `DeviceStreams` as `count` / `sweep`, `required=` the
same way (the objective's devices must be required, refused at bind
otherwise).  At each bin's end the objective's scalars come from an
**in-plan join** — the run's documents so far through the s-file's
`geecs_data_utils.shot_table.shot_table` (`_BinJoin`, the callback buffer
of `callbacks/_base.py`) — over the bin's complete rows.  A camera
objective keeps the live PVA frames matched by stamp.  A plugin camera's
stream is datum-only until stop, so every plugin camera a measurement
reads (its frames or one of its scalars) gets a **companion**
`StampStream` on its gateway `acq_timestamp` — the stamp and the cached
scalars per shot, in `<name>_stamps_stream`, not one of the run's
`per_shot_streams` — and the bin's end waits (bounded, `SETTLE_S`) for a
stamp per frame written, and for every device stream (`StampStream`) to
finish recording the stamps it holds (its stamp completes the slot while
its scalars are still being read); a stamp that never lands is
WARNING-logged once per camera and not waited for again.  A movable's readback is read in the
row; a bin with no finite readback records `measured` NaN with a WARNING
and is not told to the optimizer (never the proposal).  Native cameras
stay refused in optimize (`NOT_OPTIMIZE`).  `OptimizerConfig` lives in
GEECS-Schemas and embeds GEST's VOCS; Xopt and GEECS-Analysis load only
inside the worker's optional optimize path (the `optimize` extra).
Validation and frame subscriptions precede the scan claim.  Measurements
use actual readbacks and timestamp-matched live frames
(`optimization/live_frames.py`).  The `optimization` stream and the JSON
config provenance follow `EVENT_SCHEMA.md`.  Optimizer expansion takes
the same configs resolver in the preflight and `submit_preset`; saving a
preset validates its authored document without expansion.  Analysis
diagnostics resolve through Data Utils' shared config-root manager and
read-only YAML reader via `ConfigsRepoResolver.resolve_diagnostic`.  The
worker compiles each diagnostic once through `geecs_analysis.engine.compiled`;
scalar discovery comes from the compiled measure.  Unsupported active
processing fails before acquisition.  Live diagnostics remain
camera-only.  Per-shot results carry the matched Unix acquisition
timestamp; a per-bin mean carries no invented shot number or timestamp.
Evaluation does no config I/O and uses no analysis package; it applies the
reduction/min_shots rules and `measurement.scalar` names.  Relative
pseudos restore on unstage; the scanner's explicit Set to best uses the
recorded physical targets, not a relative coordinate after its zero
moved.  Optimizer listings retain validation errors through
`optimizer_config_listing()`; the names-only listing delegates to it.  A generator may **stop the run and recommend a point**
(`optimization/generators/peak_centre.py`, the one so far: a peak's
fitted centre to a target standard error, by sequential experimental
design over GEECS-Analysis' weighted `fit_curve`): the plan breaks out
of its loop when `XoptDriver.done` (Xopt's `Generator.is_done`; a
generator that never sets it is never done) and logs the generator's
`status` each iteration; `XoptDriver.best` is then the generator's
`recommended()` alone — `None` restores initial positions, never a fall
back to the best observed step.  `peak_centre`'s `confirm` (on by
default) ends the run on one step at the fitted centre once the target is
met, so the record measures the objective where the stage is left; its
recommendation stands from the target on, so a budget that cuts the
confirmation off still finishes at the centre.  A generator with `owns_cold_start`
places its own first points (no random cold start).

### Scan mode (a trigger profile's flag)

A trigger profile with `use_scan_mode: true` runs every scan under it in
**GEECS scan mode**, the way Master Control drives the devices (the
protocol, captured live, is GEECS-Core's `transport/scan_mode.py`): the
devices are told the scan, told every shot, and released at the close, so
they acquire once per announced shot, save shot-numbered files
(`ScanNNN_<device>_SSS.<ext>`) and apply their own DB start/end values.
Nothing on the LabVIEW side changes.  Strict only; `optimize` runs the
same loop; a fly run and the calibration plans refuse the profile.  The
worker's side is one Movable, `devices/scan_mode.ScanModeControl`, driven
at three points (`plans/scan_mode.py`):

```
mv(box, ARMED)
mv(scan_mode, EnterScanMode(run devices))   # ScanStart on the group; wait for every run
                                            #   device's ack (one retry: ScanEnd, then a
                                            #   fresh ScanStart) + every host's
                                            #   path-channel connection; one drain; a silent
                                            #   required device (or the box) refuses the
                                            #   run BEFORE the claim; any other is left
                                            #   out of scan mode with a WARNING
  stage / open_run …
    prepare; trigger(detectors)             # the stamp baseline
    mv(scan_mode, ANNOUNCE)                 # shot N+1: Path>> pushed on every connection
    mv(box, SINGLESHOT)                     # the fire (skipped by a box-less profile)
    wait; create / read / save              # the row carries announced_shot
  … close_run / unstage
mv(scan_mode, EXIT)                         # ScanEnd (multicast for form + the frame the
                                            #   devices act on), acks, server closed — a
                                            #   finalizer, so on abort and failure too
mv(box, STANDBY)
```

The rules: the entry sits **inside the trigger bracket, before the stage
and the claim** (a refused entry claims nothing, the liveness gate's
posture); the run devices the entry waits for are the detectors' owners (every
per-shot device) and the profile's box — not the movers, not the
background, and not a device whose DB `device.scanmode_lock` is `disabled`
(`GeecsDb.get_scan_mode_locks`, re-read per run; `plans/scan_mode.entered_device_names`):
it keeps its normal acquisition, so its acknowledgement is not waited for
(the PW cameras with the lock disabled sent none), it records as it
acquires and keeps `acq_timestamp`; a required one is WARNED, and the box
is always waited for.  The worker follows the DB and the device its launch
value, so a lock edit needs the device relaunched before the next run; the shot number is **run-wide and never re-sent** (a refire
takes the next number; the partial row keeps its own — `announced_shot`
is the join key for the files, never the s-file's row index); the pushed
path is the claimed folder translated by `data_paths.device_server_save_path`
(config.ini's device-side root; the DB's `RootPath` is a WARNING-level
cross-check), resolved per shot through the shared path provider; the exit
runs **before STANDBY** on every path but `RE.halt()`; the announced
address is the gateway's own (`detect_local_ip` against the device host,
or `[scan_mode] client_ip` when the devices know this host by a name) —
a device in scan mode takes commands only from it, so **the worker and the
CA gateway must share a host**, and the preflight refuses a mismatch
against `EPICS_CA_ADDR_LIST`.  The preflight also refuses a profile write
that disagrees with the device's own DB boundary row for the same
variable (the device applies its `startvalue` on `ScanStart`, *after* the
bracket's ARMED); the device reads its rows from the DB at every
`ScanStart`, so the preflight re-reads them per run
(`ScanModeControl.refresh_boundary_writes`, the last rows read kept,
logged at ERROR, when the DB does not answer).  A **box-less
profile** — the flag and no writes at all — builds a `ShotControl` whose every state is a logged no-op
(`ShotControl.boxless`); the strict loop then fires nothing and the
announce is the shot.  The **state file** (`GEECS_SCAN_MODE_STATE`,
default `~/.local/state/geecs-bluesky/scan_mode.json`) records the run
between entry and exit: a worker that died with it present left its
devices in scan mode, and they end the scan by themselves when their
connection dies, so environment open logs the fact and clears it
(`release_stale`); a halt in a live process leaves the control entered,
and the next entry ends that run first — `release_scan_mode` does it on
demand.  The preflight also refuses a device-side root that is no drive
or UNC path: `ScanStart` is multicast, so every saving device of the
experiment would create a POSIX folder on its own drive.  **A device in scan mode sends its values once per announced shot** — a
run detector, and equally a mover whose DB `scanmode_lock` is `enabled`:
`ScanStart` is multicast, so every enabled device with the lock on enters,
though the entry waits only for the run devices.  A device may
need its lock on for its own scan start/end rows (a delay generator moved
by the scan), so a mover in scan mode is not a DB mistake.  No shot fires
while a move waits, so a `CaMotor` on such a device can never confirm on
its readback: while a run is in scan mode — from the first acknowledged
`ScanStart` to the exit, every run device that acknowledged it and every
other device whose DB lock is explicitly `enabled` (a null or unreadable
lock relaxes nothing; `ScanModeControl` marks them in `devices/scan_pause.py` and clears them at every exit) — its motor
takes the device's `no error` executed reply as the verdict (the device ran
its check-values against the same DB tolerance before answering, as an
error reply's own text shows: SRS2's "not change acording to the command.
actual value= …"); an error reply still fails the move, and every motor
outside scan mode keeps the readback confirm.  The trade: a driver that
answered `no error` before finishing its move would pass unchecked there,
so the completion is logged at INFO naming the device; and a lost reply
fails the move (the put's ceiling) instead of completing on a readback that
cannot arrive between shots anyway.  `CaConfirmSettable` has no such carve-out
yet.  A
device whose `acq_timestamp` reads `0.0` at the run's start (its LabVIEW
driver never sets it: the DAQs, the LeCroy scope) takes its shots from
`systimestamp` in a scan-mode run, which a device in scan mode publishes
once per announced shot (`plans/scan_mode.choose_shot_stamps`, run by
`scan_mode_bracket` before the entry and undone in its finalizer, so a
refused entry leaves nothing switched, and an optional device the entry
left out goes back on `acq_timestamp` before the run opens; a run outside
scan mode resets first, against a halted run's choice; recorded under its
`-acq_timestamp` column, named in the start document's
`shot_stamp_systimestamp`).  Outside scan mode the loop stamp ticks on its
own and is never a shot.  Readers
join a device's shot-numbered files to rows by `announced_shot` — the
s-file's `Announced Shot` — through `geecs_data_utils.tiled_schema.announced_shots`
(it parts from the row index only when an announced shot ends in no row,
e.g. an earlier run's immediate-pause rewind): the shot mapper, the `.himg` stack
converter, `ScanData`'s expected paths and the portal's native tier.  The
stack check skips its stamp-named file match for streamed native savers
under scan mode (`callbacks/stack_check.py`).
Deferred from v1 (the issue): a scanner tag, a ScanInfo row, the path
template in metadata, re-sending a repeated shot number, restricting
`ScanStart` to the run's devices (it is multicast by design).

### The s-file of a run with stream data

The rows are `primary`'s events (a run recorded in gated mode: its
`shots` events, which the live callbacks no longer look for), and every **datum-only** stream's per-frame
columns — and every per-shot **event** stream's events (a device
without a plugin, one "frame" per stamp) — are joined onto them by
offset-corrected stamp (a required stamped device of a strict run, on a
row without a witness: by the row's `<device>-answered`, the exact stamp
of the record that answered the fire, no clock compared).  The join itself is `geecs_data_utils.shot_table`
(over `shot_join`; the clock through `shot_join.clock_stamps`, so a Unix
witness clock meets LabVIEW device stamps), shared with the offline
re-export so the two cannot drift, and fed
**one** drain-offsets map (from the streams' descriptor configuration)
that covers both sides of every comparison.  One s-file row per row:
a camera's per-frame scalars and its own stamp come from its stack under
the names a *strict* row uses, each row takes the nearest frame in its
own window, an orphan frame stays in the stack and in Tiled, a shot
without a frame reads `NaN`, and a column the row already carries wins.
Frames past what a stream's datums referenced are not s-file data.  Such
a run's s-file is written on a thread (a stack may only be read once the
plugin finalizes it, which happens at `unstage`, after the stop
document); a run with no datum-only stream is still written
synchronously.  An event stream counts as per-shot when the start document names it in
`per_shot_streams` (the shot-table layout).
`StackCheckCallback` checks a shot-table run's device stream by count and
through the shot table (an extra or a flagged record warns), any other
datum-only stream by count, and a streamed native saver's files against its
stream's **events** (not the rows; events without a file and file stamps
without an event counted apart, files after the last event — saved
between the stream's close and the unstage — apart again; WARNING, never
failure).  A device slower than the rep rate simply leaves `NaN` on the
rows it missed; an event no row's window reaches stays in the stream and
in Tiled.

## The GEECS scan: one claim, four callbacks, the background in every row

`make_run_engine(experiment, claim=True, path_provider=…)` installs, in
this order: the `claim_scan` preprocessor (**every run claims** a scan
number on `open_run` — `scan_number`, `scan_folder`, `experiment`,
`scan_tag` into the start document, the shared `GeecsScanPathProvider`
pointed at `ScanNNN/`; a failed claim refuses the run), `scalar_headers`
(the staged devices' `Device Variable` headers into
`geecs_scalar_headers`, and the DB aliases of those headers as
`geecs_column_aliases`, keyed by event key like the header map, so the s-file writes `Device Variable
Alias:<alias>` as Master Control does), and last `connect_on_demand` (outermost, so it
sees the messages the others inject).  Four callbacks
(`callbacks.subscribe_scan_outputs`) write **into** the claimed folder,
never creating it, each best-effort — a failure is logged, never raised
into the RunEngine: `ScanInfoCallback` (the legacy `[Scan Info]` keys
downstream parses, `ScanEndInfo` filled at the stop, a `[Scan Log]`
section — one key, a JSON list — naming the web scanner's scan-log list
when the submission carried one, and a `[Scan Type]` section (`Name =`
the type's stem) when `md["geecs"]["scan_type"]` names one; both writes replace the file atomically,
because the logbook and the portal parse it mid-run), `SFileCallback`
(`ScanDataScanNNN.txt` + `analysis/sNNN.txt` from the run's own per-shot
rows joined to its stacks, for any exit status with rows — no Tiled round
trip), `ScanLogCallback` (`scan.log`, start to stop), and
`StackCheckCallback` (frames on disk versus the documents, a warning in
`scan.log`).  `tiled=True` adds the spool callback (below).

**The ECS live dump** (`plans/ecs_dump.ecs_dump_preprocessor`, installed
outside the claim when `make_run_engine` is given `ecs_dump_targets` — the
startup profile passes `ecs_dump_targets(namespace.roster)`): Master
Control's per-scan file of every settable, `<day>/ECS Live dumps/Scan<N>.txt`
(N unpadded, the claimed number), which `geecs_data_utils`'
`ScanPaths.get_ecs_dump_file` and `ECSDump` read.  **Opt-in per
experiment**: `ExperimentDefaults.ecs_live_dump` (off by default) is read
at every claimed open (`ecs_live_dump_enabled`, the startup profile's
`ecs_dump_enabled`), so an edit reaches the next scan without a reopen;
unreadable defaults leave it off.  On, every claimed run writes one
(`count`, `sweep`, `optimize`).  It is one `wait_for` inserted right
after `open_run`: **one** concurrent aioca `FORMAT_CTRL` batch of every
roster device's served settable readbacks, **awaited on the RunEngine's
loop** — the plan waits, so the values precede its first move, but the loop
never blocks (never a read in a callback: `emit` runs callbacks
synchronously on the loop) — bounded by `DEFAULT_READ_TIMEOUT_S` (2 s) plus
a 1 s grace, the write by `WRITE_TIMEOUT_S` on a thread, and never pending,
since a pending `wait_for` fails the run.  A dead device's never-connected
channels hold the batch to its full budget, so 2–3 s at a run's open is the
expected cost when anything is down.  When it is on at environment open,
the channels are connected then on the same loop (`warm_up`, fire and
forget: aioca keeps channels per loop); turned on later, its first scan
searches thousands of channels within the same bound, so that one dump may
leave out many values (later scans find them connected).  The format is Master Control's byte for byte (CRLF,
LabVIEW escapes, no final line ending; devices in the DB's case-insensitive
collation, every roster device listed, `shot # = "0"`) — the rendering
reproduces 817 of 832 Master Control dumps from their own contents, the
rest being Master Control's own quirks (a nonzero `shot #`, a device count
that disagrees with its sections).  What cannot match: a numeric value is
the gateway's double written `%.6f` (a device's own digits are not served),
and variables follow the DB's row order.  **A missing value is left out**,
as Master Control leaves out a variable it holds none for: unread within
the budget, or INVALID (a down device's stale readback); a device with
nothing read keeps its section with its name alone.  **It replaces
Master Control's file**: where Master Control still runs it writes
`Scan<N>.txt` when scan N−1 ends — minutes to hours before scan N, so
stale — and that file is moved aside to `Scan<N>.master_control.txt`
(never deleted) before the dump is renamed in atomically.  Scanner side
only: it creates `ECS Live dumps/` (one level, never `parents`) in the day
the claim already made, never a scan folder; a scan folder not under a
day's `scans/` gets no dump.  A detector's
native files go to `ScanNNN/<GEECS device>/`; `X.scalars` in the detector
list records the same columns without files (`save_images: false`).

**Background telemetry**: every scalar the experiment logs (`get='yes'`)
whose device is not in the run is read into every row as well, softly —
`devices/background.BackgroundSnapshot`, one more detector the registry
appends to every bound scan verb (read per shot; `optimize` too).  Members = `namespace.telemetry()`
minus what the run records itself — no event key twice — decided in one
place: `background_wrapper` probes right before `open_run` with the run's
**own readers** (its detectors; a `.scalars` view
counts as its owner) and its **movers** (the sweep resolves its axes when
the plan is built — `plans/sweep.sweep_movers`, the plan's own lookup —
and optimize holds its movables), both known to the bound plan before the
run.  Every candidate rooted at an own reader is the run's and excluded,
whatever else is scanned on that device; a mover's device is read minus the
keys the mover describes (its readback, the motor's own column), from the
stage the RunEngine already did — bluesky's `stage_wrapper` stages
`root_ancestor`, and the snapshot never stages or unstages it — so the
scanned device's other logged variables stay in the rows; a mover that does
not describe within the budget leaves its device out of the background for
that run (WARNING; the row still carries the readback — a key read twice
fails the run, a missing column does not).  The probe is bounded
(`PROBE_TIMEOUT_S`, 1 s, concurrent across members): one that does not
answer — a PV the gateway does not serve, a failed connect or describe —
is left out of **that run only**, named in the log and in the start
document's `background_dropped`, and probed again at the next run (a
device back after a gateway restart returns without an environment
reopen).  The profile connects the candidates once at environment open
(`devices/background.warm_up`, bounded by `QS_CONNECT_TIMEOUT`, nothing
dropped for good), so a run's probe finds them connected.  Per shot the
read is a monitor-cache hit; an INVALID reading (the gateway's mark on a
dead device's stale readbacks) is `NaN`, a member that stops answering is
`NaN`, every declared key is in every row, and `read` never raises —
nothing here can fail or stall a scan.  Switch:
`ExperimentDefaults.background_telemetry` (read per run, on by default),
overridden by `Preset.background_telemetry` / the plans'
`background_telemetry` keyword; the start document says which
(`background_telemetry`).  The columns carry their `Device Variable`
headers, so the s-file gets them unchanged (~300 extra columns on a full
HTU experiment).  There is **no run-level baseline stream**: a strict
open/close `SupplementalData` baseline fails a scan after its claim when
one PV is unserved.  The archiver is for history and trends — never a
source of s-file columns, never read in the scan path.

## The worker (`qserver/`)

`launch_re_manager.sh` (Redis + the bluesky-0MQ-proxy document stream +
`start-re-manager --keep-re`), `startup/startup.py` (imports
`geecs_bluesky` first — load-bearing, it sets `EPICS_CA_ADDR_LIST` before
libca's context exists and `EPICS_PVA_ADDR_LIST` from the `[pva]` hosts
before the first plugin signal connects; builds `RE` through
`make_run_engine(tiled=True, claim=True)` — `tiled=True` is the document
**spool**, not a writer (see "Tiled: the spool and the writer service"
below); publishes documents to the proxy; exports the namespace and the
plans of `GEECS_PLAN_NAMES` — which the manager discovers as every
generator function in the namespace, so never import a stray generator
into the profile), `user_group_permissions.yaml`, and `deploy/` (the
manager, `geecs-qserver-ready` and `geecs-tiled-writer` units + runbook).
**A running service means ready**: the readiness unit runs
`geecs-qserver-ensure-ready` (`qs_client/ready.py`) after every manager
start — wait, open if closed, wait for idle, assert
`plans_allowed ⊇ GEECS_PLAN_NAMES` (and, when the list is empty or
incomplete with the environment up, restore it once from the worker's
on-disk copy via `permissions_reload`).  Read `qserver/README.md` first;
its Troubleshooting section is the empirical contract (permissions file,
`--keep-re`, manager-restart-after-install, failed-items-requeue-at-front,
CLI parses Python literals not JSON).

`qs_client/` is the client seam every GEECS client uses (`QueueClient`,
`ZmqQueueClient`/`StubQueueClient`, the `[qserver]` config reader,
`readiness_verdict` — the ONE definition of ready, `run_submit_preflight`
+ `build_submission_record`; tests drive it over
`qs_client.testing.FakeManagerAPI` and `client_over`).  A client submits a **plan item** by name
(`submit_plan("count", args=[["UC_Amp4_IR_input"], 10],
kwargs={"trigger_profile": "HTU-NoGas"})`) or a saved preset
(`submit_preset(preset)` → `presets.expand_preset`: device bindings,
`Device:Variable` / catalog names into `U_S1H.current`, a sweep's
trajectory payload, the provenance `md`).  `environment_close` /
`environment_open` each wait until the manager settles (an open that
falls back to closed is a failure naming the startup profile; one that
comes up ends with the manager's lists loaded from the worker's on-disk
copy, never the previous environment's devices) and carry no
idle check of their own: the caller decides when a reopen is safe (the
scanner's reopen route, idle and empty, under its lock); `queue_start`
starts what waits.  `run_trigger_profile_preflight` is the worker's checks
of an unsaved trigger profile, and `run_submit_preflight(...,
trigger_profile=)` checks a preset under one.  Its checks, in order:
`validate`, `worker_ready`, the scan-mode rule, `gateway_monitors` (a get
of the gateway heartbeat, then one held subscription: silent through a
second answering get and a grace is a hard refusal, a failed get is
skipped),
`gateway_liveness` (questions) and `device_loops` (notes); the gateway
checks run only when the submit lists a device or the box writes one
(the module docstring is the list).  The package import stays light
(PEP 562-lazy device re-exports; `bluesky-queueserver-api` behind the
`qs-client` extra).  One-shot blocking CA reads go through
`devices/ca/oneshot.py` (one persistent reader loop, never a per-call
`asyncio.run`).

## Tiled: the spool and the writer service

The engine never talks to Tiled.  Registering a run is a few hundred
external datasets on a full preset; done on the engine thread at the stop
document it would hold up unstage and the box's standby, so registration
runs in a separate service:

- **The engine spools** (`tiled.spool.SpoolCallback`, subscribed by
  `subscribe_tiled_spool` when `config.ini` names a catalog): every
  document of a run to `<state>/spool/<start time>-<uid>.jsonl`,
  flushed per document, `fsync`ed at the stop.  Nothing on the network.
  Wrapped in `SafeDocumentCallback`, so a spool failure disables spooling
  for that run and never fails it.
- **`geecs-tiled-writer` registers** (`tiled.writer.SpoolRegistrar`, its
  own systemd unit beside the qserver's): every sweep, complete files
  (last line a `stop`) replay oldest-first through the stock
  `TiledWriter` with one substitution (next bullet; registration is
  serial — the SQLite catalog commits one write at a time), then rename
  `.jsonl.done` (pruned after `--keep-days`).
- **The stream table is a Parquet file in the scan folder**
  (`tiled.parquet.GeecsRunWriter`): the stock writer asks Tiled for an
  *appendable* SQL table per stream, the shape of a run streaming into
  Tiled mid-run; GEECS registers after the stop, when the table is
  complete, so it writes `ScanNNN/ScanDataScanNNN-<stream>.parquet` — the
  s-file's sibling, written beside its target and renamed — and registers
  it from `readable_storage` as the camera stacks are
  (`application/x-parquet`, Tiled's default table shape).  The scan folder
  is the record, Tiled the index: `read_primary_scalars` cannot tell the
  backends apart (pinned against a real in-process Tiled).  The writer
  **never creates a scan folder**: a missing one fails the registration
  into the backoff.  The URI is the Tiled host's view — `config.ini`
  `[Paths] geecs_tiled_host_data_base_path` names the share as the Tiled
  host mounts it when that is not the writer's own mount (as the stacks'
  `plugin_save_path` does).  `--tables appendable` selects the stock path
  instead (an appendable SQL table per stream, in the server's SQL
  `writable_storage`).
  **Liveness is the engine's lock, not silence**: the engine holds
  `flock` on the run's file while the run is open (a paused run goes
  quiet for longer than any deadline), and only a file with no stop that
  nobody holds registers after `--orphan-after` with a synthesized `fail`
  stop.  Two failure kinds: a **corrupt file** (a malformed line, no
  start — an empty file is never a success) is set aside as
  `.jsonl.failed` at once; **everything else** (Tiled 5xx through a
  restart, a rotated key, full storage) backs off per run — the sweep
  interval doubling per attempt, capped at `--max-backoff` — for
  `--max-attempts` (15, ~75 min) before the file is set aside and its
  half-registered container removed.  Idempotent: an existing container
  for the uid (a writer that died between registering and renaming, an
  earlier failed attempt) is deleted and registered again from the spool.
  Unreachable server → nothing attempted, nothing counted as an attempt.
- **The spool is the writer's only source.**  Not the live 0MQ stream:
  best-effort by design, and a live + replay pair needs deduplication
  against `create_container(key=uid)` and partial-registration cleanup.
  A run appears in Tiled at its close plus the registration time, not at
  its open.
- **The heartbeat is a warning, never a gate** (`<state>/heartbeat.json`:
  liveness, `tiled_reachable`, `pending`/`in_progress`/`failed`, the
  sweep's `last_error`, and `registering` — written just before each
  registration, because a registration is long enough a silence that
  `is_stale` must not read it as death; `read_heartbeat` + the one
  `heartbeat_verdict` for every reader: the engine's open-time warning,
  the scanner's chip, `fleet_status.sh`).  With the spool a dead writer
  loses nothing, so no preflight and no plan refuses a run over it — the
  scanner shows it, `fleet_status.sh` reports it.  The service survives a
  worker death mid-registration, isolates the Tiled client and restarts
  alone: the worker is a document producer, every persister a consumer.
- **One directory, set explicitly in both units:** `GEECS_TILED_WRITER_STATE`
  (`tiled.spool.default_state_dir`).  The writer also honours systemd's
  `$STATE_DIRECTORY`; the engine deliberately does not (the spool must
  not silently move with a state directory the qserver unit may own).
  Not a site value: the same path on every host —
  `/var/lib/geecs-tiled-writer`, the `StateDirectory=` both
  `qserver/deploy/geecs-tiled-writer.service` and the qserver unit
  declare (the scanner's unit sets the variable too, for its chip).
  Deploy, the hand-over from a by-hand writer, and what the heartbeat's
  words mean: `qserver/deploy/DEPLOYMENT.md` § The Tiled writer.

The s-file, ScanInfo and `scan.log` never use Tiled.  The registration
cost is per run, not per shot (the same dataset count whatever the
length).

## What stays GEECS

The DB as the roster's source of truth (`db_runtime`), beside the native
device registry, disjoint by construction; day-scoped scan
numbering (`plans/claim_scan.py` — **the one place a `scans/ScanNNN/`
folder comes into existence**; analysis code never creates one, the
cross-package invariant in the root `CLAUDE.md`); the s-file format and its
`Device Variable` headers (every device's `_column_headers`); ScanInfo; PV
naming (owned by the gateways and `geecs_core`); the fire between trigger
and wait.  Transport, DB and PV naming live in GEECS-Core — this package
touches devices **only** through CA PVs — the gateway's, or a native IOC's
own (plus, under a
scan-mode profile, the scan-mode messages of `geecs_core.transport`:
`ScanStart`/`ScanEnd` on the group and the path channel — never a device
command) and never imports the gateway (circular).

### Images

- **Stacks.** A camera whose host serves the PVA gateway's file plugin
  writes one HDF5 stack per scan through
  `devices/hdf_plugin.GeecsHdfDataLogic` over `devices/hdf_plugin.GeecsHdfIO`
  — the stock `ADHDFDataLogic`, its stream described **lazily**: the plugin
  arms on the frame it holds and re-declares the geometry on the session's
  first fresh frame when the device's settings moved since, so the
  provider reads the main dataset's shape and dtype off the plugin's
  geometry PVs at the first describe and the first stream documents (after
  the first frame; a strict or fly device stream is declared at the first
  collect that finds a frame)
  and keeps them once a datum is out.  The run's stream documents
  reference the stack and Tiled reads it with its stock adapter.  The rule
  is the namespace's: a served capture stream + endpoint in
  `config.ini [pva] file_plugin_addr_list` (absent = no host; never the PVA
  fleet's `addr_list`).
- **Which variables.** Declared per devicetype in
  `geecs_core.db.device_streams` (an allowlist, in capture order: the
  FROG's `frogTrace`, a MagSpec camera's `Image` + `ImageInterp`, …) and
  read by `namespace.capture_streams`, restricted to what the gateway
  serves: the device's image variables and its served `1darray` variables
  (`served_array_variables`, typed minus the devicetype's exclusions); a
  declared name that is neither is a declaration error (WARNING, skipped).
  A MagSpec camera therefore arms four plugins; its lineouts land as
  `(N, rows, 2)` float64 stacks, axis in column 0, at native length: the
  row count is the energy span over the configured ΔE, fixed for the scan
  like an image's shape (the plugin settles it on the session's first
  fresh frame and drops and counts a frame of another length after that),
  so anything that changes it — a magnet current, a ΔE — changes between
  scans, never within one.  A devicetype with no declaration keeps the
  one-image guess (`primary_image_variable`: `image`, else the first image
  variable) — never guess a second stream, declare it, and never declare a
  variable the device does not push on every shot (it costs an arm
  timeout per `prepare`).
- **One folder per stream**: the primary stream writes
  `<device>/<device>.h5`, a second stream of the same device writes the
  sibling `<device>-<variable>/<device>-<variable>.h5` (stream key
  `<name>-<variable>`), the layout the LabVIEW-native files use for a
  device's second output, so `scan_stack.find_stack_file` resolves both;
  two plugins on one path would truncate each other's file
  (`devices/hdf_plugin.PluginPathProvider`).
- **Gated streams** (the declaration's `gate`: a scope channel gated by
  its `Enable.Ch<X>`) are armed only when the **DB** says that channel is
  wired — the gate variable's configured value (`defaultvalue`, instance
  row over devicetype default), read by `capture_streams` when the
  namespace builds the detector, so the disabled channels simply have no
  plugin.  The DB and not a readback on purpose: these enables are never
  set live, so the configured value *is* the channel's state, and a PV for
  a variable the device does not push sits at its initial enum value —
  which on `on,off` reads `on` for every channel, wired or not.  `set` has
  no bearing on capture.  So `plugin_backed` is a **static** fact; a scope
  with every channel disabled has no file plugin at all — a streamed
  native saver when it has saving controls (its own files are its record)
  and a plain triggered device otherwise — and changing which channels are captured means editing the DB row,
  picked up when the worker's namespace is built, not per run.
- **Native files beside the stack.** A plugin-backed camera keeps writing
  its native PNGs beside the stack (dual-write) unless switched off **per
  run**: the bound plans' `native_image_save` argument (the preset's
  field; unset = `ExperimentDefaults.native_image_save`, read at every
  run) switches that dual-write off for the plugin-backed cameras and
  nothing else (`native_image_save_wrapper` in the registry flips
  `LvNativeFileDataLogic.enabled` for the run and restores it; the
  controls stay owned, so a stale `save=on` is still cleared at stage).
  Elsewhere per-shot data stays on the LabVIEW-native file path
  (`LvNativeFileDataLogic`, named with the stamp) — the non-image
  proprietary devices keep it whatever the switch says.  Live frames are
  the NTNDArray PVs.
- **A missed shot** keeps its shot-table row (flagged, the device absent
  from its stream for that fire) and the plan fires again — nothing
  rewinds; the incomplete-shot and
  flagged-step warnings name each missed plugin's `WriteMessage`
  (`plans/strict.py::plugin_reasons` through the bounded
  `GeecsDetector.plugin_reasons()`, which `prepare`'s failure note and the
  count timeouts of `trigger` and `complete` use too), so a plugin
  refusing frames — a stack that would not open, a frame of another shape
  than the open stack's — does not read as a camera dropping them; the
  plugin clears its message on the next frame it accepts, so the reason
  is current.
- Natively saved files are named by the device server and read from disk
  by their stamp (`geecs_data_utils.native_files`); this package emits no
  Resource/Datum documents for them, so nothing here describes their
  formats.

## Configuration

`~/.config/geecs_python_api/config.ini`, section by section, with its reader:

- `[epics] ca_addr_list`, `[pva] addr_list` + `file_plugin_addr_list`:
  `geecs_core.configs_repo.read_config_entry`, exported into the EPICS
  environment at import (`geecs_core.epics_env`).  `file_plugin_addr_list` is also the
  namespace's plugin rule: the camera servers whose gateway serves the file
  plugin.
- `[Paths]`: `geecs_native_ioc_data_base_path` (optional) — the data root
  as a native camera's IOC sees it, for `data_paths.native_ioc_save_path`
  (unset = the worker's own path: the same-path mount).  Then the data root
  through `GeecsPathsConfig` (`ScanPaths`); the
  device-server, file-plugin (`geecs_pva_plugin_data_base_path`, UNC, as
  the camera servers' plugin service sees it) and Tiled-host roots through
  `read_config_entry` (`data_paths`); the configs-repo root through
  `geecs_core.configs_repo.scanner_configs_base`.  The worker's one write
  into the configs tree (`write_shot_offsets`) goes under the **write
  root**, `GEECS_CONFIGS_WRITE_ROOT` in site.env
  (`scanner_configs_write_base`; unset = the read root, a laptop's case):
  on the services box the configurator's inbox, which commits the file,
  because the live checkout the worker reads is never written (git
  refuses to fast-forward over an uncommitted file).  Its readers wait
  out a fast-forward rewriting a file (`configs_repo.settled_exists`)
  rather than read a missing registry as "none".
- `[tiled] uri / api_key`: `geecs_data_utils.tiled_catalog`.
- `[Experiment] expt`: `GeecsPathsConfig`.
- `[Database]`: `GeecsDb`.
- `[qserver]`: `qs_client`'s own reader, which falls back rather than raising
  on a malformed file (the client seam's manager addresses).
- `[scan_mode] client_ip`: optional — the address *string* announced in
  `ScanStart`/`ScanEnd` when the devices know the worker's host by a name
  rather than its bare IP; it must resolve to the local IP (the startup
  profile reads it for `ScanModeControl`).  The multicast group, port,
  boundary rows and device-side root come from the GEECS DB.

The configs repo's `<experiment>/native_devices.yaml` (GEECS-Schemas
`NativeDevices`: device name → `kind` + the kind's options — a camera's
`trigger_source`, a positioner's `axes` — no hosts, paths or prefixes)
names the devices served by native EPICS IOCs;
`ConfigsRepoResolver.resolve_native_devices` reads it (absent = none) and
the startup profile passes it to the namespace **not** best-effort — an
invalid registry fails the environment open (configured but broken is not
"none").

Facility values have one home (root `CLAUDE.md`); the worker's are in the
host's `site.env`, rendered into the units.

## Testing

Hermetic on ophyd-async mock backends (`tests/ca_mock_helpers.py`:
`set_mock_value` on `acq_timestamp` is a shot; a setter factory stands in
for the trigger box in `tests/test_strict_plans.py`).  Run one suite at a
time, unbuffered — `poetry run python -u -m pytest tests -v`.
`tests/test_phase0_hardware.py`, `tests/test_phase1_hardware.py` and
`tests/test_806_hardware.py` **fire real shots**: they are
`hardware`-marked and gated on `GEECS_HW=1`, because an explicit `-m` on
the command line overrides the `addopts` deselect.  The startup-profile
tests run with `QS_DOC_PUBLISH_ADDR=OFF` — a peerless zmq PUB socket
blocks the context's teardown for the next test's whole timeout.
`conftest.py` stops the RunEngine loop threads a test leaves behind.
`tests/test_epoch_contract.py` pins the epoch equality between Core's
wire format and Data Utils' file format here because this package already
depends on both; those foundational packages keep independent constants,
with no dependency edge between them.

## Do not

- Re-derive the scan from a request worker-side (a second description).
- Configure a device for a run from outside its lifecycle (rule 2).  The
  run-level `native_image_save` property is the named exception: a flag
  the lifecycle honours, not a PV write.
- Register a moving stock verb (`scan`, `list_scan`, `rel_scan`, …):
  `sweep` is the moving plan; the stock verbs are implementation details
  behind it.
- Read quiescence in a scan step — it costs the longest device timeout;
  it belongs in the once-run calibration or a preflight.
- Re-send a shot number under scan mode, or announce one outside the
  trigger bracket: the counter is run-wide and a refire takes the next
  number; the entry precedes the claim and the exit precedes STANDBY.
- Treat monitor silence as liveness — a device's timeout event carries an
  unchanged stamp, which the gateway's change suppression drops, so nothing
  is posted at all; `CONNECTED` is the signal.
- Put through `signal.set()` on a typed CA signal — go through
  `GatewaySetpointPut`.  ophyd-async 0.19.3's `SignalW.set` runs the put
  inside a stamina/tenacity retry context whose outcome travels through
  a `concurrent.futures.Future`, and the stdlib re-raises only
  `if self._exception:` — a failed `aioca.CANothing` is *falsy*, so a
  refused put comes back as success (#868).  Known exceptions still on
  `signal.set()`: the detector's `save` / `localsavingpath` puts
  (`LvNativeFileDataLogic`) and the HDF plugin's signals (`GeecsHdfIO`,
  the stock `ADHDFDataLogic` puts) — a refused one reads as success there;
  likewise a native detector's driver and writer puts, except its trigger
  setup, whose readbacks it checks before the capture starts, and its
  run-lock take, whose readback refuses the run (the release is unchecked:
  a lock left set is the safe failure); and `NativeMotor`'s `.VAL` put
  (the stock `Motor` move), whose post-move readback check is the backstop
  — a refused put reads as "stopped short" with no switch set.
- Import anything from `geecs_scanner` (the web scanner depends on this
  package; the edge is one-way, pinned by `.importlinter` and
  `tests/test_dependency_direction.py`), the portal, the logbook or the
  gateway's code.

**Experiment instances.** Every per-instance value the worker and the queue client read (`QS_REDIS_PREFIX`, `QS_EXISTING_PLANS_DEVICES`, `QS_CLIENT_*_ADDR`) defaults to the main experiment's behaviour when unset, so a non-templated unit never changes when an instance is added.
