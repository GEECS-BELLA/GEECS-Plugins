# GEECS Scanner

The GEECS Scanner is the operator front end for running scans on a GEECS
beamline, and it is a web page: open it in a browser, pick or compose a
scan, submit it, watch it run. Scans execute in the Bluesky queueserver
worker ([the scan engine](../acquisition/engine.md)); devices still on
LabVIEW are reached through the GEECS Channel-Access gateway, migrated ones
at their own EPICS IOCs; every scan is recorded both as a
classic GEECS scan folder and as a structured run in the Tiled catalog.

It replaced the PySide6 GEECS-Console in September 2026 (final state at
the tag `geecs-console-v0.32.1-final`). Like the console before it, the
scanner is a *client* of the queue, never an engine: everything it submits
can be submitted headlessly from a script with identical results.

## Where it runs

The scanner is a service on the services box (systemd unit `geecs-scanner`,
port **8300**), beside the [Data Portal](data_portal.md) (8200) and the
[logbook](logbook.md) (8400) — one bookmark each. Nothing is installed on an operator machine (it trusts
the site's certificate authority once: [Operator surfaces](index.md)): open
`http://<services-box>:8300/` in a browser on the lab network. The host and
the other services are on the [fleet map](../platform/fleet_map.md).

A hub that runs a **second experiment** gives it a scanner of its own on
another port: an instance in slot *N* adds 10×*N*, so the first instance's
scanner is **8310** and its logbook 8410 (the reference deployment's
pulsed-wire bench, `<unit>@PulsedWire`). The fleet map's
[Experiment instances](../platform/fleet_map.md#experiment-instances)
section names the live ones. If your devices are not in the main
experiment's roster, that scanner is yours: the one on 8300 cannot see
them.

For development, the package runs anywhere from a checkout of
GEECS-Plugins, with or without a real worker:

```bash
cd GeecsScanner
poetry install
poetry run geecs-scanner --experiment <Experiment>   # the real RE Manager, from config.ini [qserver]
poetry run geecs-scanner --demo                      # an in-memory manager that runs scans by itself
```

`--demo` contacts nothing, so the page can be explored offline.

## From a script or an agent

Every control on this page is a route on the scanner's JSON API, and the
API is the contract: the OpenAPI document is served at `/openapi.json`.
Taking data without the browser — a notebook, or an AI agent at an
experiment that has no GEECS-MCP server — uses the same routes, in the
order the page does:

1. `GET /api/devices`, `GET /api/scan-variables`,
   `GET /api/configs/presets` and `GET /api/configs/presets/{name}`: what
   the worker can see, the presets on disk, and one preset's document.
   `GET /api/device-list` describes every device's variables: the name a
   setup stores, units, limits, options, whether it can be written, and the
   name a scan gives it (`scan_as`); `?scannable=true` lists only what can be
   scanned.
2. `POST /api/preflight` with the preset document. The answer is the list
   of questions an operator must acknowledge; nothing is queued.
3. `POST /api/submit` with the preset, the acknowledged `check` names and
   the `operator`. Preflight runs again, then the scan is queued.
4. `GET /api/status` and `GET /api/progress` to follow it; `POST /api/stop`
   and `POST /api/pause` to halt. The status carries the verbs' own
   verdicts: `run_word` and `run_kit` (what the manager is doing, and its
   kit state); `start_queue_blocker`, the sentence `POST /api/queue/start`
   would refuse with right now; and `idle_blocker`, one shared sentence
   for the idle-only items (a move, a calibration, Set to best),
   each of which names itself in its own refusal. Either is `null` when
   the verb would go through. Start queue and the idle-only controls take
   their enablement from these two fields.
5. `POST /api/queue/start` with the `operator` runs what waits in a
   stopped queue (a failed or stopped scan stops it; a failed one returns
   to its front);
   `DELETE /api/queue/{uid}` removes one waiting item first.

`POST /api/move` moves one settable and completes the way a scan step's
move does: a motor's readback within tolerance, otherwise the device's own
set completion.

A preflight question is for a **person** to answer: an agent relays it and
waits, and never acknowledges one on its own. And data is never taken by
writing to devices directly (`GeecsDevice.set`, or a gateway `:SP` PV):
that path has no scan number, no saving and no shot control, and
nothing records that it happened.

## A tour of the page

![The scanner running a jet-pressure sweep: the Current panel with progress, shot counts and the scan.log tail](assets/scanner_01_running.png)

The rail on the left lists the page's sections; the **health chips** in
the header say whether the RE Manager answers (`manager`), whether the
worker's document stream is being heard (`doc stream`), and whether the
Tiled writer is keeping up (`tiled writer`). When the trigger profile
the form will submit under names a software interlock server (the
profile's `shot_gate`, edited in the configurator), a fourth chip shows
that server's latest verdict: `shot gate: safe`, `shot gate: not safe`
(hover for the server's reason), `shot gate: unreachable`, or
`shot gate: unknown` while it connects or when the profile itself cannot
be read. Pick a profile without a gate (laser off, say) and the chip goes
away. The chip only shows the server's verdict: the worker also holds
every shot until the server says safe about data taken after the previous
one, so a scan can wait for a moment while the chip reads safe. **Docs**
opens this page.

- **Current** — the running scan: state, the claimed scan number, progress
  against the planned shots (finished shots only: a shot is fired again when a
  required device misses it or a pause cuts it, and those refires show as
  "N refired" beside the count rather than in it, so the count never runs
  past the plan), and a live tail of the scan's own `scan.log`
  (the manager's console text sits behind a toggle). **Pause**, **Resume**
  and **Stop scan…** live here and act on the running item. **Start new
  scan**, at the other end of that row, is the New scan form's **Start**
  within reach: the same click, the same dialogs, enabled when it is. During a
  sweep a row above the shot counts says where the scan is: **step** is the
  position being visited out of the trajectory's positions, in the order
  they are visited (in a random or centre-out order, the position's **bin**, its place in
  the order you typed, shows under it whenever it differs from the step),
  and one tile per scan variable shows its
  readback in the latest shot. Two tiles say
  why a scan runs at the rate it does. **rate** is one over the time
  between the latest two fires of one step, any shot-gate hold included:
  the rep rate the scan achieved (never across a step move or a pause),
  with the worker's own share of that time under it (its reads, the row,
  the collects and any throttle) and, when the shot gate held the fire,
  the gate's share (`gate 0.50 s`). **last to
  deliver** names the required device the latest shot waited for last, with
  its delay after the fire. The delay counts from the fire command, which
  leads the trigger edge by up to one trigger period, so it always includes
  that wait: at a healthy rate a device can read nearly a full period. The
  line under the tiles lists the devices that delivered last most often.
  Read them against the trigger's rate. A rate equal to the trigger's means
  nothing is holding the scan. A rate below it with a gate share under it
  means the interlocks held the shot: check the shot gate chip, not the
  devices. A rate below it, with most of the time
  between fires in the device's delay, means that device is missing the
  next edge: untick it as required, or fix its trigger. A rate below it
  with most of the time in the worker's share means no device is to blame,
  and unticking one will not help. With a throttle set, the rate is the
  throttle's by design, and the worker's share includes its sleep.
  Under the progress bar, three boxes add sound, each remembered by this
  browser; the first two are off by default. **Beep per shot** beeps as shots land, the
  pitch climbing two octaves from the first shot to the last, so you can
  hear progress from across the room. **Chime when a scan ends** plays a
  rising arpeggio when the scan's documents say done and a falling pair
  when it aborts. Stop ends a run with done, so it chimes too. **Alarm on
  a refire or a pause**, on until you untick it, plays a short buzz each
  time a shot is fired again and a longer falling sound when the scan
  pauses itself, whatever the cause: shots that ran out of refires, the
  shot gate holding too long, a required device down, a fire nothing saw.
  Your own Pause or Stop is silent. The pause's reason shows under the
  progress bar. The sounds
  come from the page's progress updates, which arrive at most once a
  second: at more than one shot a second the beeps are a faster patter,
  not one exactly on each fire, and at most eight per second. They cost the
  worker and the devices nothing; only this browser makes them, and only
  while the page is open. After a reload, the first click or key on the
  page wakes the sound, because browsers play nothing until then.
- **New scan** — the form. **Load preset…** fills it from a saved scan
  document in the experiment's configs repository, or compose one. The
  top is common to every scan: shots per step, trigger profile,
  the interlock configuration (shows what the interlock server runs;
  picking another asks to confirm and switches the server at once, for
  every reader, allowed only while nothing runs or waits and with your
  name; it lasts until the interlock server restarts; shown only when the
  scanner is configured with one),
  whether LabVIEW saves its own files, shot period and a description.
  With a shot period typed, the footer estimates the scan's length in
  hours, minutes and seconds (planned shots × period; moves and refires
  not counted). Decimal fields (shot period, a sweep's start, stop, step,
  centre, list entries and log exponents, pattern sizes, Move's value —
  which shows the number it will move to, e.g. `= 3000000` for `3M`) take an SI
  prefix: `3m` is 0.003, `2.5k` is 2500, `500u` (or `500µ`) is 0.0005.
  The prefix is case-sensitive (`m` milli, `M` mega); units are not
  accepted (`3 ms` is refused). Whole-number fields (shots, points,
  iterations, seed) take plain numbers.
  The mode buttons fill the middle:
  **Count** (N shots at a fixed configuration), **Sweep** (one or more variables along a trajectory) or
  **Optimize** (an optimizer drives the variables). A linear range axis
  takes start, stop and either its points or its step: editing one
  updates the other (points = |stop − start| / step + 1, rounded). A step
  that does not divide the range snaps to the nearest one that does and
  the field shows it when you leave it; with start = stop the step reads 0
  and a typed step means one point. Changing start or stop keeps
  whichever of points and step you typed last.
  Under each axis's variable, **Now** shows its current value, read again
  every two seconds. Picking a variable (absolute, not relative) puts that
  value in the axis's start, or in a pattern's center on that axis, so the
  scan begins where the variable is; type over it to start elsewhere.
  Ticking Relative afterwards puts that start back to 0, since an offset
  that large would move the axis far away. A pseudo variable has no single
  reading and changes nothing.
  **Random order** visits a sweep's positions in a shuffled order, so a
  slow drift does not line up with the scan variable. Each position keeps
  the bin number it has in the authored order (Bin # still maps to the
  position), and the seed is recorded in the run's metadata: leave it
  blank to draw one per run, or type one to repeat an order. A grid with
  random order has no snake.
  **Centre-out** is a one-dimensional spiral: the scan starts at the
  position nearest the **Centre**, then takes the nearest position below
  it, the nearest above, the next below, and so on outward. The Centre is
  filled from the first axis's current value (0 for a relative axis) and
  can be typed over. It works for one axis or axes moving together (the
  first axis sets the order), not for a grid or a pattern; bins keep the
  authored order, as with random order.
  The devices table sits at the bottom
  (which devices to record, whether each saves images,
  and which are required: a required device is waited on every shot and
  a shot it misses is refired; the others record what they take). A
  device that is not required and is down when the scan starts is left
  out of that scan with a warning (no columns); a required one, or a
  device the scan moves, refuses the scan when down. A device the worker
  does not know at all (not enabled in the DB when its environment opened)
  is left out the same way, unless it is required.
  Leave the row in place: the next scan that finds the
  device up records it again. A gauge, a motor or a sweep's axis that is
  connected but whose LabVIEW loop has stopped updating (nothing new in
  30 s) is never waited on, so the scan warns about it in `scan.log` when
  it starts and records it anyway: check the device. Acquisition is
  **strict** (one fire per shot, one row per fire); **fly** (a software
  tick, the box never driven) is a preset's `acquisition: fly`, with no
  button yet. The gated mode was deleted on 2026-11-14: a preset that
  still asks for `acquisition: gated` is refused with the reason, never
  run as something else. Press
  **Start** — see [Running a scan](#running-a-scan) for what Start does.
  The current form can be saved back as a preset (**Save as preset…**):
  the configurator commits it to the configs repo under the operator's
  name (fill in the operator field first). The operator field is
  shared with the other GEECS surfaces in this browser, so on a shared
  machine check it before starting or saving.
- **Queue** — three sections, each one folding: **Ongoing** (the running
  item), **Waiting** (in execution order, each with **Remove**) and
  **History** (newest first, with the scan number and who started it);
  **Clear** empties what waits. **Add to Queue** beside Start appends the
  scan to the end (the same preflight, no title dialog); Start replaces a
  waiting item after you say so. A failed or stopped scan stops the
  queue, and a failed one returns to its front, so what waits behind it
  stays waiting:
  **Start queue…** runs the waiting items in order, after a dialog naming
  the first one (remove the failed scan from Waiting first if it should not
  run again). It is enabled only while the manager is ready, nothing runs
  and something waits. While the queue is stopped with items waiting, Add
  to Queue refuses until you start, remove or clear them.
- **Devices · move** — every setting a scan can use, the list the sweep's
  variable field offers too: every numeric settable variable of the experiment,
  from the GEECS database and from the devices served by their own EPICS
  IOCs (`native_devices.yaml`: a supply's current, a motor's axes, with the
  units and limits their records hold), behind a type-ahead: type any
  fragment of the device, the variable or its alias to narrow the list.
  Pick one and the page shows its live **readback** (the gateway's readback
  PV, or a native axis's own — a motor's `.RBV` — never the setpoint) with
  the reading's age; enter a value and **Move** queues a
  single move. Moves run only while the worker environment is open and
  not reopening and the queue is idle — the panel's chip says `idle`, or
  why a move is held (a plan running, items waiting, the environment
  closed or reopening).
  **Refresh devices…** makes a newly added device appear without a
  restart by hand: the scan worker reopens and reads the devices again,
  and every open scanner page updates its lists, keeping the form as it
  is. For a device or variable new in the GEECS database leave **Also
  restart the CA gateway** ticked: until the gateway restarts, the device
  is listed but cannot be read or scanned. That restart needs your name in
  the **operator** field. Everything that reads through
  the gateway loses its readings for some seconds. An EPICS device
  (`native_devices.yaml`) needs no gateway restart, and saving it in the
  configurator already reopens the worker. The button is disabled, saying
  why, while a scan runs, is paused or waits. It restarts only this
  experiment's gateway, and it cannot add an IOC host's address to the
  service's settings or install new code.
- **Setups ↗** — a link in the rail to the Control Room's setups page,
  where setups (named device states) are applied. The scanner applies none
  itself.
- **Calibration** — the stored per-device shot offsets, with **Check** and
  **Measure** verbs over the devices in the New scan table and the chosen
  trigger profile. Idle only.

## Running a scan

![New scan with the background_dark preset loaded: Count mode, one required camera, 50 shots](assets/scanner_02_new_scan_preset.png)

1. Pick a preset in **New scan**, or compose a scan and pick a trigger
   profile. Optionally pick a **scan type** (a preset may carry one):
   it is recorded in the scan's ScanInfo, and when the scan finishes
   (or is stopped with **Stop**; not when aborted or failed) the scanner
   asks the logbook to post the type's standard plots into a note on
   the scan's entry, signed by the scan's operator. The logbook card shows how the post goes. The
   choice appears only when the scanner is connected to its
   experiment's logbook; without one, a preset's type is still recorded,
   and the logbook card's **post** posts it.
2. Press **Start**. With **confirm title** ticked beside it (the default,
   remembered per browser) Start first asks for the scan title, prefilled
   from the description; then the page runs the pre-submit **preflight**.
   Refusals (an unknown name, a variable no device serves, a worker that
   is not ready) come back as text and nothing is queued. One refusal is
   about the CA gateway itself: the preflight reads the gateway's
   heartbeat, then subscribes to it, and a gateway that keeps answering
   reads while the subscription stays silent for a few seconds refuses
   the scan. A scan then would read stale
   values, or time out after claiming a scan number, so no acknowledgement
   passes it. The gateway restarts itself once its monitor delivery has
   stood still for 30 s (relaunched 10 s later): wait a minute and press
   Start again. Refused again after that, a client is still holding
   delivery up: either a slow reader, which the gateway does not restart
   for, or one that stalls it again after each restart (the journal's
   `delivery STALLED` block names it). Find that client, stop it, then
   restart the gateway service (`geecs-ca-gateway`, on its host), as
   `GeecsCAGateway/DEPLOYMENT.md` says under "Gets answer, no monitors".
   A gateway that does not answer at all is not refused here. Warnings come
   back as *questions* — stale cameras, a trigger that looks off — in a
   dialog; nothing is queued until every question is acknowledged and you
   press **Submit to queue**. The acknowledgements are stamped into the
   run's metadata. A clean preflight queues the item at once — Start is
   not a dry run (the dry run is the API's `POST /api/preflight`).

   The worker reads its trigger profiles, the scan-variable catalogue, the
   default trigger profile, the native-device registry, the panel
   devices (`panel_devices.yaml`) and the shot offsets only when its environment opens. When the scan's own profile or one of
   those shared files was saved after that, Start **reopens the worker
   environment first** (about half a minute; the `manager` chip reads
   reopening) and then queues, provided nothing runs or waits; the note
   under the buttons says what changed. A profile saved by a colleague
   that this scan does not use reopens nothing. While something runs or
   waits, the reopen cannot happen: a profile the worker has not loaded
   is refused with that explanation, and an edited one is a question
   (the scan would run the version the worker loaded). The configurator
   runs the reopen itself once the queue is empty.
3. The item lands in the queue and, when the worker is idle, runs; **Current**
   follows it shot by shot.
4. **Stop scan…** aborts at the next safe point and restores the trigger
   to its standby state. An aborted scan's folder is kept, never deleted.

The preset *is* the submission document (`geecs_schemas.Preset`: a device
group, a plan call, a trigger profile). The scanner expands it with the
same `expand_preset` every client uses and binds no device itself, so a
preset submitted from a notebook through `geecs_bluesky.qs_client` — or
through the page's own JSON API, `POST /api/submit` — behaves exactly as
one submitted from the form.

![The queue, and the Devices · move and Calibration panels below it; the rail's Setups link opens the Control Room](assets/scanner_03_queue_and_tools.png)

## Where the data lands

Every scan is recorded twice, deliberately: the classic GEECS scan folder
on the data share (`scans/ScanNNN/` with `ScanInfoScanNNN.ini`, the
`ScanDataScanNNN.txt` s-file exported after the scan, `scan.log`, and each
device's natively saved per-shot files), so every existing analysis tool
keeps working; and a run in the Tiled catalog with the start/stop metadata
and one event row per shot. Only the worker ever creates a scan folder.
Beside `scans/`, each scan can also leave Master Control's **ECS live dump**,
`ECS Live dumps/Scan<N>.txt`: every settable's value read once at the
scan's start, in Master Control's format. It is off unless the experiment
turns it on (`ecs_live_dump: true` in its `experiment_defaults.yaml`, read
at every scan). A variable that could not be read
(its device down) is left out of it. Where Master Control still runs, its
own `Scan<N>.txt` (written when the previous scan ended) is moved aside to
`Scan<N>.master_control.txt`, never deleted.

Read it back in the [Data Portal](data_portal.md) (day → scan → metadata, scalar plots,
images, from any browser) or from Python through the `ScanCatalog` layer
and the s-file readers in [Data Utils](../geecs_data_utils/overview.md).
The column contract is [`GeecsBluesky/EVENT_SCHEMA.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/EVENT_SCHEMA.md).

## When something is wrong

- **`manager` chip down** — the RE Manager does not answer. The
  queueserver stack lives on the services box; see the
  [fleet map](../platform/fleet_map.md) for the units and their probes.
- **"Disconnected from the scanner — reconnecting"** above the page, the
  `manager` chip red, and nothing updating while another browser shows
  the run moving — this browser lost its event stream (a laptop that
  slept, a Wi-Fi change). The page opens a new one by itself, waiting
  longer after each failed try (1 s, 2 s, 4 s … up to 30 s); **Reconnect
  now** skips the wait. Until it is back, the buttons show the state from
  the time the banner gives. A reload does the same.
- **Preflight says the worker is not ready**, or a submit is refused with
  *"not in the list of allowed plans"* — the worker's RunEngine
  environment is closed or its plan list is stale. That is a worker-side
  fix (the readiness unit reopens it); the page cannot do it.
- **A scan fails with *"unknown trigger profile"*** — the profile was
  saved after the worker's environment opened, and the scan was queued
  past the scanner (a script, an older page) or while the queue was busy.
  The message names what the worker loaded and when; submit the scan again
  once the queue is empty, and Start reopens the environment first.
- **A scan sits between shots and the `shot gate` chip reads not safe** —
  the worker is waiting for the gate's permission (the reason is in the
  chip's tooltip and the scan log). After `hold_pause_s` (default 60 s)
  the scan pauses with that reason; **Resume** waits for safe again and
  never fires without it. **Pause** and **Stop** take effect within a second or
  two during the wait, without firing. `shot gate: unreachable` refuses new scans
  before anything moves, and so does a server that connects but sends
  nothing. The `gate_hold_s` column records each shot's wait.
- **`doc stream` chip down while a scan runs** — the page still shows the
  queue's state, but no shot-by-shot progress. Scans are unaffected.
- **Move and Calibration are held** — the move chip reads
  `a plan is running` or `items wait in the queue`; they open again when
  the queue is idle.
- **The scan folder is missing data** — start at the scan's `scan.log`
  (the **Current** tail, or the file in the scan folder) and the repository's
  `/scan-issue` skill.
