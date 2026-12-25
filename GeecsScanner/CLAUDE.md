# GeecsScanner — Developer Context for Claude

The web scanner console: a FastAPI service on the worker host that submits,
watches and stops scans through `geecs_bluesky.qs_client`. One of the GEECS
applications on the web kit (GeecsWebTheme), a peer of the Data Portal and the
logbook, and the operator front end (it replaced the PySide6 GEECS-Console,
deleted 2026-09-14; #869).

**The Start gate's form-shape check is client-side only.** `S.formable`
in `static/scanner.js` disables the Start button for a "retired or
unsupported preset plan"; nothing on the server has an equivalent.
`POST /api/submit` does validate — `ScannerService.submit` runs the
`Preset` schema, then preflight, and raises `invalid_request` on any
refusal (an unregistered plan, a device outside the worker's tree) — but a
preset the page refuses to build a form for is still submittable by `curl`
if it validates and passes preflight. Treat the gate as an affordance,
never a validation boundary: a plan-shape rule that must hold belongs in
the service layer or the schema.

## Layout

```
geecs_scanner/
  service/        pure Python — the tested surface; no FastAPI anywhere in it
    scanner.py    ScannerService: the verbs over the injected client + resolver
    models.py     every answer as a Pydantic model; `state` fields are kit words
    summaries.py  a stock plan item → one line + planned shots (ported from the console)
    streams.py    StreamCache: qs_client ProgressStream + the console ring + optimization record
    demo.py       DemoQueueClient / DemoResolver / demo_preflight — a manager in memory
    errors.py     ScannerError(kind, message, **extra); kind → HTTP status in one table
    verdicts.py   whether start, an idle-only item or a reopen may run now, and the run word:
                  pure over one poll; the verbs raise them and StatusOut carries them
    setups.py     a setup flattened for the read-only diff (no route applies one)
    scanlog.py    read the run's scan.log from the folder the start document names
    preset_saver.py "Save as preset": a PUT to the configurator (stdlib HTTP), which commits it
    scan_types.py the form's scan types and the post of a typed run's plots at its end, both
                  through the logbook (stdlib HTTP, --logbook-url); a daemon thread posts
    interlocks.py the interlock server's configurations (stdlib HTTP): listed for the form,
                  switched on the operator's pick (--interlocks-url); DemoInterlocks is its double
    scan_log_list.py the shared scan-log list (state-dir JSON, optimistic save) + the picker's logged variables
    ca_thread.py  the one persistent CA loop for blocking code (the metadata read, the gateway restart)
    gateway.py    the CA gateway's restart over its own command PV, for a reopen alone: the only PV write here
    db_read.py    CachedDbRead: one GEECS DB read, kept until a reopen (the device list's, the scan-log picker's)
    native_axes.py the native IOCs' scan axes (native_devices.yaml): the name a scan gives each, the family role
                  a set of it writes and its readback PV
    native_readback.py the PV that reads a native device's variable back: a scan axis, a family role or an
                  axis's role (GEECS-Schemas' step_role, the match Canopy writes a setup by), from both
                  device files, read per request; a name the device has not is refused, never the gateway's PV
    device_list.py every device with its variables, native and LabVIEW (GET /api/device-list), over the GEECS DB's
                  rows, native_readback's DeviceFiles and one batched CA metadata read per request; what can be
                  scanned (scan_as) is its rule, and ?scannable=true that part alone; the served
                  scanner warms its channels on a thread at start and after a reopen (a request waits 1 s, about 400 new channels)
    readback.py   one aioca caget of the gateway's readback PV (geecs_core.pv_naming), or a native device's
                  own (verbatim, a motor's .RBV); a value marked INVALID for anything but a value alarm
                  (a disconnected device's 0) is no reading — the service's one async route
    trajectory.py isolated hardware-free preview over shared Bluesky expansion
    shot_gate.py  the "shot gate" chip: the form's trigger profile's gate, one read-only
                  ShotGate reader per address on a daemon thread (closed when no page
                  asks for five minutes); shown, never a gate here
    writer_status.py the Tiled writer's heartbeat verdict (geecs_bluesky.tiled.spool's rule) projected onto the API model (the "tiled writer" chip, /health); shown, never a gate
  web/
    app.py        create_app (the process) and create_scanner_router (the same as a router)
    pages.py      GET / — the page (make_templates from geecs_web_theme.web: `root` in every context)
    api.py        one route per verb, three lines each
    events.py     GET /api/events — SSE: status, progress, log (scan.log), console
  templates/console.html   the page; the kit's vocabulary, page-only classes from static/
  static/scanner.js        API + EventSource + capture/form → Preset
  static/event-stream.js   the one EventSource, kept alive: a new one with backoff when the
                           browser gives up or no frame comes for 15 s; each handler guarded;
                           the "disconnected — reconnecting" banner's state
  static/scan-log-list.js  the scan-log list panel (its own fetches; no SSE)
  static/scan-sounds.js    opt-in audible progress: a beep per shot, a chime at the end
  static/sweep-composer.js trajectory editing → Sweep payload
  static/si-number.js      the decimal fields' reader (SI prefixes) and the estimate's h/min/s text
  static/trajectory-view.js draws returned coordinates only
  static/scanner.css       page-only classes; never re-skins a kit class
  __main__.py     geecs-scanner: --experiment | --demo, --port 8300, --root-path, --portal-url,
                  --configurator-url, --interlocks-url, --logbook-url
deploy/           the unit template + DEPLOYMENT.md
```

## Rules

- **Client-side expansion, nothing re-derived.** A scan is a
  `geecs_schemas.Preset`; `expand_preset` turns it into the plan call; the
  scanner never binds a variable to a device itself and never computes
  detectors. `md["geecs"]` is provenance only. The scan number is claimed
  worker-side and read from the start document.
- **Plan-name generic.** `POST /api/submit` takes a preset whose plan call
  names any allowed plan. There is no mode enum in the API — an optimize
  plan, when it exists on the worker, is one more name and one more form
  section, not an API change.
- **The page never binds variable → device**: `expand_preset` resolves a
  catalog name to its target. **An entry the worker cannot
  take is listed unscannable with the reason** (`ScannerService.scan_variables`):
  the reference the submit would send (`scan_variable_reference`) is checked
  against the worker's own tree (`allowed_device_names()`, the list the
  preflight refuses by), never against a model of the worker's rules — a
  target renamed or left on its LabVIEW name when its device moved native.
  No tree (no manager, the environment
  closed): nothing is judged. The page offers only scannable entries.
- **Operator policy, not agent policy.** No shot cap, no "refuse if
  anything is queued" — those are GEECS-MCP's posture. Preflight questions
  must be acknowledged; that is the one gate. Ownership (who may stop whose
  scan) arrives with the operator registry (arc PR 5); until then `force`
  is recorded and changes nothing.
- **One client, one lock, blocking calls.** Every service method holds the
  lock around its client calls; the web layer runs them on the threadpool.
  `readback` is `async` on the app's loop (aioca is
  async): it takes no lock and reads no DB, because `/api/events` shares
  that loop — anything blocking there freezes every viewer's stream.
  The stream consumer threads are daemons that are never stopped (a zmq
  socket touched from another thread can abort the process). The numerical
  trajectory preview takes no client lock: it has its own process/concurrency
  budgets and never calls the manager.
- **Imports.** `geecs_bluesky.qs_client`, `geecs_bluesky.config_resolver`,
  `geecs_bluesky.plan_names`, `geecs_bluesky.trajectory` (hardware-free
  numerical expansion only), `geecs_schemas`, `geecs_web_theme`,
  `geecs_core.db` (the device list and the scan-log picker), `geecs_core.pv_naming` + `aioca`
  (the readback — the scanner reads gateway PVs directly, like the
  preflight does through the client seam; the device list's metadata on
  `service/ca_thread.py`'s own CA thread, since GeecsBluesky's
  one-shot reader lives under `devices`),
  `geecs_bluesky.environment_stamp` (what the worker's last open loaded), and
  `geecs_bluesky.tiled.spool` (the writer's heartbeat model and reader —
  the shared side of the spool, never `tiled_writer`, the service loop),
  and `geecs_bluesky.shot_gate` (the gate client: standard library and
  `geecs_core.shot_gate`, the frame).
  Never the
  portal, the logbook, GEECS-MCP, or the engine's
  `plans`/`devices`/`run_engine`/`namespace`. `tests/test_boundaries.py`
  pins this and the absence of facility literals in code.
- **Errors are the taxonomy.** Raise `ScannerError(kind, message, **extra)`;
  the web layer maps the kind. Never raise HTTPException in the service.
- **The demo is sample content**, chosen by a flag; nothing in it is a
  default for a deployment.

- **One device list for every picker.** `GET /api/device-list`
  (`service/device_list.py`) names each variable as a setup stores it, with
  its other spellings; a picker or a validator reads it and never re-derives
  a rule. Its rules live once: the spellings are GEECS-Schemas' `step_role`,
  the setpoint a set by a readback's name writes (`set_as`) `set_role`,
  what is writable `writable_roles` and the served set's `vartype` and
  `limits` (Canopy's module calls the same), the readback PV
  `native_readback.readback_pv` (the readback route's; null for a variable
  that is written only). A set of a native bit is 0 or 1; a check reads its
  record's state name where it has one (`reads`, null when not known). What a
  trigger profile may write (`trigger`) is the worker's own resolution,
  `qs_client.native_profile_writes`. What a scan or a move may name is
  `scan_as`: a numeric settable of the GEECS DB by its own name, a native
  scan axis (`native_axes`) by its registry name, on the one variable the set
  writes (`current_sp` is scanned as `current`), whatever a panel's `allow`
  says. The page's sweep and move pickers read `?scannable=true` alone
  (`static/scannables.js` orders it and resolves typed text), never the whole
  list: that is megabytes. That view follows the registry alone, the worker's
  rule: the panel file gives words there, and neither its `omit` nor a family
  that disagrees drops an axis; a panel-only device keeps its DB names. The list holds every single value a
  setup may write and every short one a check reads; arrays, images and
  read-only long text are not in it. While `complete` is false a source was
  never read, so a missing name is not yet wrong, nor what is listed final;
  a device whose files disagree is left out of the whole list, named in
  `left_out`, so nothing about it is proven wrong. `/api/devices` is
  another answer: the manager's bare names.
- **Idle-only items.** A move (`mv`) and the two
  calibration plans are queue items that run by themselves the moment they
  are added, so the service refuses them unless the manager is idle **and
  nothing waits** — the check and the add happen under the one lock.
- **Append only behind a started queue** (#1281). Add to Queue posts
  `append: true`: the client adds behind the waiting items while the
  queue is started, and while it is stopped (a failed item may sit at the
  front, and an add restarts the queue) it still refuses with
  `pending_items`, which the page shows rather than offering Replace.
  `DELETE /api/queue/{uid}` removes one waiting item; the running uid is
  `policy_refusal`, an unknown one `not_found`. The many-waiting-items
  limit was the client's posture, never the manager's.
- **Start queue runs what a stopped queue holds** (#1290). A failed or
  stopped item stops the manager's queue (a failed one returns to its
  front; a stopped one does not), stranding what waits behind it. `POST /api/queue/start` (`start_queue`) calls the client's
  `queue_start` under the one lock, refused (`policy_refusal`) unless the
  environment is ready, nothing runs or is paused, the manager's queue is
  not started and an item waits, and refused with `reopening` across a
  reopen as every queueing verb is; the operator is logged. The page's
  confirm names the first waiting item and says it may be the scan that
  just failed. The demo matches the manager: `DemoQueueClient.fail()` puts
  the item in history `failed`, back at the front, and stops the queue;
  `stop_scan()` stops the queue as the real client does (`queue_stop`, then
  `re_stop`); an add or a queue start starts it again.
- **The scanner applies no setup.** Operators apply one from the Control
  Room's setups page, through Canopy's device module (its grants, hazards
  and journal); the worker resolves only the devices it opens, so a setup
  writing a PLC coil or a filter wheel could not run as a queue item. With
  `--control-room-browser-url` (a site value) the rail's Setups link opens
  that page. What stays is read-only: `GET /api/setups/{name}/diff`, each
  write against its readback on `/api/readback`'s path (the configurator's
  diff), flattened with GEECS-Schemas' `flatten_setup` (never the worker's
  plans: `geecs_bluesky.plans` is off limits). An `apply_setup` item a
  queue client adds directly still shows in the queue and history.
- **The scanner never writes the configs tree.** "Save as preset" asks
  the configurator (`service/preset_saver.py`, `--configurator-url`, a
  site value) over HTTP with the standard library's client: it reads the
  preset's etag (none: a create), `PUT`s the whole document with the
  operator (required), and the configurator commits it to main as the
  operator's. No configurator configured, no save (the answer says so);
  the demo keeps saves in memory (`DemoPresets`). Nothing of the
  configurator is imported: a peer service.
- **The preset mini is the configurator's embedded editor.** With
  `--configurator-browser-url` (a site value: the configurator as the
  browser reaches it), "Edit preset…" opens the loaded preset in the
  configurator's drawer (`GeecsConfigurator.open`, its `embed.js` loaded
  from that URL beside this process's `/theme/form.js`) limited to the
  preset's settings (not its plan, which is this form's), with this page's
  operator; the configurator saves and commits it. The form here is not
  reloaded: a save says to load the preset again. `/api/readback` takes
  `word` (read as text) and answers `not_numeric` when the gateway gave a
  value that is not a number (never for no answer); the configurator's
  capture re-reads such a variable as a word, keyed on the flag, never on
  the detail's wording (free text for a person).
- **The environment reopen is the configurator's apply**
  (`reopen_environment`, `POST /api/environment/reopen`): the worker reads
  trigger profiles, the scan-variable catalogue, the native-device
  registry, the panel devices (`panel_devices.yaml`, for a trigger
  profile's native devices) and the shot offsets only at environment open. Under the one
  lock, refused unless the environment is open and idle, nothing runs
  **and nothing waits** (a closed environment is the readiness unit's to
  open, never this route's); while it runs `StatusOut.reopening` is true,
  every verb that queues (preflight, submit, move, action, calibration,
  Set to best) is refused with `reopening`, and so is one that began before
  the reopen and reaches the lock after it (`_reopen_guard` /
  `_check_generation`: never an item queued after its caller waited out a
  reopen, never a scan on a preflight of the old configs), and the
  queue is started after the open if items wait. A failed open leaves the
  environment closed: `manager_unreachable`, the readiness unit's recovery.
- **Refresh devices is the same reopen**, asked for by the page with
  `restart_gateway`. The worker, the CA gateway and this service each read
  the GEECS DB's roster once, so a new DB device needs all three; a native
  EPICS device needs the reopen alone, which its configurator save asks
  for. The gateway restarts between the close and the open (no environment,
  so no client's plan can start and meet the CA dropout), its return judged
  by its uptime (`gateway.is_new_process`), never by an answer alone; it needs
  the operator, and is refused when another reopen ran while it waited; one
  that does not return is reported (`gateway_restarted: false`) and the
  environment opens all the same. Every reopen drops the lists kept from
  the DB (`forget` on each source, before `reopening` clears; the old list
  stands while the DB does not answer), and every
  open page reads its lists again when `StatusOut.reopens` moved
  (`followReopens`), never the form. `reopen_blocker` gates the button.
- **A submit reopens a stale environment first.** The worker writes an
  environment stamp at each open (`geecs_bluesky.environment_stamp`:
  the profiles and default it loaded, a digest of every open-time input
  taken before the reads) beside the writer's heartbeat
  (`GEECS_TILED_WRITER_STATE`, the same host); `__main__` injects its path
  (`environment_stamp_path`), and without it nothing below happens.
  `submit` compares the scan's inputs (its own trigger profile and the
  shared files, never another profile's: `environment_stamp.changes`) with
  the disk before its preflight; when they differ and a reopen is allowed
  (`verdicts.reopen_refusal`: idle, nothing waits) it runs
  `reopen_environment` (the one lock, the generation bump) and then
  preflights and queues, the answer's `reopened` saying why. A reopen
  refused because something started meanwhile is no reopen. Otherwise the
  `worker_configs` check (`qs_client.check_worker_configs`) refuses a
  profile the stamp does not list, with the worker's own wording
  (`environment_stamp.unknown_profile_message`, which the worker's
  `TriggerProfiles.resolve` raises too), asks about an edited input, and
  is skipped without a readable stamp. `POST /api/preflight` reopens
  nothing: its check passes a change a submit would reopen for, saying so.
- **The dry run of an unsaved trigger profile** is
  `POST /api/preflight/trigger-profile` (`run_trigger_profile_preflight`,
  or the full preflight of a given preset under the draft): the worker's
  own checks, never re-implemented here; it queues nothing.
- **scan.log is read where the start document says.** `scan_folder` in the
  start document is the run's folder on this host; `service/scanlog.py`
  reads `<folder>/scan.log` from an offset and never creates anything; the
  SSE stream's `log` frame is its one route. The
  page's tail shows scan.log by default and the manager console behind a
  toggle — two narrations, never reconciled.
- **The scan-log list is stamped, never resolved.** One list per
  experiment of `Device:Variable` names, in the unit's `StateDirectory`
  (`service/scan_log_list.py`; in memory unless `__main__` injects the
  file store, so a test never touches a home directory). `submit` copies
  it into `md["geecs"]["scan_log_variables"]`; the worker writes it into
  the ini's `[Scan Log]` section and the logbook reads the values from the
  s-file — the scanner reads no value for a scan. A save names the
  version (a content hash) it was made from; a stale one is `conflict`
  (409) with the current list. The list has its own lock, never the
  client's, and an unreadable list stamps nothing rather than refusing a
  scan. The picker (`/api/logged-variables`) lists every experiment
  variable with its `get='yes'` flag, kept like the device list's rows; the
  page reads one readback per name when it loads or adds it, never polls.
  Not the configs repo: a list edited daily would keep that checkout
  dirty and, once committed, block `git pull` on the host.
- **The page derives no verdict.** Whether Start queue, a move, a
  calibration or Set to best may run, and the run word and its colour, are
  `service/verdicts.py`'s, computed once per status poll and raised by the
  verbs themselves (`StatusOut.start_queue_blocker`, `idle_blocker`,
  `run_word`, `run_kit`). The page relays them, and a field it does not
  find blocks its control (never a pass); a copy of the rule in
  `scanner.js` drifts (it did: a reopen ignored). A closed worker
  environment (no run-engine state, no plans) blocks the idle-only items.
  The Control Room's strip relays the same run word.
- **Portal links are URL only.** `--portal-url` (a site value) prefixes
  `/run/<uid>` and `/day/<iso>` links in the rail, and each carries this
  scanner's experiment as the portal's `experiment` query (`portalHref` in
  the script): the portal browses every experiment on the share and
  defaults to the main one, so an instance's links would otherwise land
  on the main experiment's day. Nothing from the portal is imported.
- **The Tiled writer's word is shown, never enforced.** `service/writer_status.py`
  reads `heartbeat.json` under `GEECS_TILED_WRITER_STATE` (the unit sets
  it; `/var/lib/geecs-tiled-writer`, the same on every host) and projects
  the writer's own verdict (`geecs_bluesky.tiled.spool.heartbeat_verdict`
  — the one rule; never restate its thresholds here) onto `TiledWriterOut`
  for the "tiled writer" chip and `/health`'s `tiled_writer`
  (`scripts/fleet_status.sh` reads it there). With the spool a dead writer
  loses nothing, so no preflight question, no Start gate and no refusal
  ever comes from it (owner's ruling 2026-09-25; pinned in
  `tests/test_writer_status.py`).

- **The shot gate is shown here, enforced by the worker.** A trigger
  profile may name a software interlock server (`shot_gate`).
  `GET /api/shot-gate?trigger_profile=` answers for the profile the form
  submits under (empty: the experiment default), resolved from the configs
  per request; the page polls it every 2 s and on every change of the
  profile. `ShotGateWatches` keeps one read-only reader per address, each on
  a daemon thread started the first time a profile names it,
  reconnecting by itself, and closed when no status read has asked about
  it for `WATCH_IDLE_S` (300 s; the page polls every 2 s, a background
  tab about once a minute), and reads `unknown` ("connecting") until a new
  reader's first frame. That is a second
  connection beside the worker's, so the server must accept more than one
  client (`ShotGateSpec` states it). The answer: `enabled: false` with the
  reason (no gate in the profile, no profile to tell: the chip hidden),
  `unknown` for a profile that cannot be read (it may name a gate; never
  hidden, never an error), else `ok` safe, `degraded` not safe with the
  server's reason, `failed` not connected or
  silent. It never calls `fired` (the per-fire freshness rule is the
  worker's), and no preflight question, Start gate or refusal comes from
  it: the worker refuses a run whose gate does not connect and holds every
  fire for its permission.
- **The interlocks choice switches the server's configuration, never the
  gating.** With `--interlocks-url` (a site value) the Every scan block
  shows the configuration the interlock server runs and its saved ones
  (`GET /api/interlocks`, read from its `GET /api/configs`; `failed` when
  it does not answer, never a 500). A server that names another experiment
  there is refused (`policy_refusal`: `failed` in the listing, no reload
  sent, nothing recorded at submit); one that names none is used. Picking another asks to confirm and
  then switches the server at once (`POST /api/interlocks`
  `{configuration, operator}` → `switch_interlocks`: the server's listing
  read before the lock, then the idle check and the server's
  `POST /api/reload {operator, config}` under the one lock): the operator is
  required, and the switch is refused (`policy_refusal`) unless the
  manager is idle and nothing waits (`verdicts.idle_refusal`) — it would
  change the interlocks of a scan that runs or waits; the running name
  switches nothing and is always allowed. A server refusal (409) is
  `policy_refusal` with its message, a server that does not answer
  `peer_unreachable` (502); either way the server keeps what it ran and
  the page shows it again. A submit never switches: it records what the
  server runs as `md["geecs"]["interlocks"] = {configuration}`, read
  before the lock (an HTTP round trip never holds Stop behind it; absent
  without a server or an answer — a record, never a gate), and refuses a
  body that still names a configuration (`interlocks`, an open page from
  before the change: 400, "reload the page"). The idle rule binds
  switches made through this scanner only: the interlock server takes a
  switch from any caller at any time (it knows nothing of scans), so the record is what ran at submit.
  The switch is not persistent: a restart of the interlock
  server returns it to its configured file. The page reads the listing at
  load, when the choice is opened, after its own switch, and every 10 s
  while the tab is visible and no switch is being confirmed or sent (focus
  on the choice does not hold it off: it keeps focus after a switch), so an
  open page follows a switch or a restart made elsewhere. Whether shots wait for the
  interlocks stays the trigger profile's `shot_gate` (the chip above).

- **A scan type is recorded at submit and posted at the end, by the
  logbook.** With `--logbook-url` (a site value) the Every scan block
  offers the logbook's scan types (`GET /api/scan-types`, read from the
  logbook's own route, a minute's cache, the last list kept when it does
  not answer); the choice is `Preset.scan_type`, so a preset carries a
  default and "Save as preset" keeps it, and `expand_preset` copies it to
  `md["geecs"]["scan_type"]` (the worker writes `[Scan Type]`). The
  stream cache hands each run's start and stop to
  `service/scan_types.py`; a run with a type and `exit_status` success
  (a Stop included) is queued for one `POST
  /api/day/{day}/scans/{n}/type-plots` to the logbook on a daemon thread
  (never the stream thread), by the run's operator, retried twice. The
  logbook must serve this scanner's experiment (its `/health`), else no
  types and no post: an instance's scanner reads the site's shared flags.
  The logbook decides the type (a kept note outranks the stamp), waits
  for the scan to settle and shows the post on the card. Every run the
  stream carries posts, whoever queued it (GEECS-MCP's too); a run whose
  start this process never saw posts nothing (the card's `post` covers it).
  Without a logbook the choice is hidden, but a preset that names a type
  still submits it (the preset is the record): the scan is stamped, the
  logbook shows the type, and its card's `post` posts it.

## Testing

`poetry install --with dev,contract` then `pytest`. The suite runs over
`DemoQueueClient` with `period=0`, stepping the fake manager by hand —
deterministic and fast. The optional `contract` group holds GEECS-Interlocks
and GeecsLogbook, whose own apps `tests/test_*_contract.py` mount in process.
`GET /api/events?once=1` is the one-round form of the stream for tests and
`curl`.

## The page

`console.html` is filled entirely by `scanner.js` from `/api/*` and kept
live over `/api/events`; Jinja renders only the experiment, identity and
version. Rules the logbook learned, pinned by `tests/test_page.py`:
`url_for(...).path` never the absolute URL; every literal `data-state`
(template or `setChip` in the script) is a kit word; every script passes
`node --check`; every class the page uses is styled by the kit, the theme
or `scanner.css`. The first three are `geecs_web_theme.testing`'s helpers
— the test file asserts over their findings and adds only what is the
scanner's own (the script's `K` table, `setChip` literals). Likewise the
forwarded-prefix middleware, the `/theme` mount and the templates factory
come from `geecs_web_theme.web` (the `web` extra): import them, never copy
them. The form builds a `Preset` and posts it — the page never
resolves a variable to a device.

## Sounds

`static/scan-sounds.js` turns the `progress` frames the page already
receives into Web Audio cues: a beep per new shot, its pitch a log sweep from
A4 to A6 over `planned_total`, and a chime when a run's documents turn `done` or
`aborted` from `running` or `paused` (a failed move pauses; Stop may end it
there), or when a frame is already another run's end (a short scan can start
and end between two polls) — done: arpeggio; aborted: falling pair. Two unhappy cues: a
short square-wave buzz when `refires` goes up, and a longer sawtooth fall when
`pauses` goes up, which only the worker's own pause line
(`AUTO_PAUSE_LOG_PREFIX`, any cause) or a failed move counts, never the
operator's Pause; a count, not the paused edge, so a pause right after a
resume (no running frame between) still sounds. The three toggles are per browser, in `localStorage`; the
two chimes are opt-in, the trouble cues on until unticked. Nothing reaches the server and no frame is added:
the stream sends progress at most once a second (`POLL_S`), so a frame's new
shots are spread over the next second, capped at eight. A new scan number's
first frame beeps nothing. `cues(was, p, want)` is the pure part the tests
drive; the stream listener in `scanner.js` calls `onProgress` before it
stores the frame.

## What is not here yet

The operator registry and ownership (arc PR 5: `operators.yaml`, the
`denied` banner for a foreign running item). The typed name itself is
remembered through theme-boot's `GeecsOperator`, one key every surface
shares. (The Caddy front door was dropped on 2026-09-13; a site's own
front door now names the surfaces, the scanner at `/<experiment>/scanner`:
`docs/platform/site_profile.md`, "A front door".) GEECS-Console itself was deleted (#869; tag `geecs-console-v0.32.1-final`).


## Optimize mode

The form selects an `OptimizerConfig` by ID; shared `prepare_optimizer_preset`
resolves defaults and required devices before both preflight and submission.
Saved presets retain the authored devices/kwargs; expansion happens only for
preflight/submission through the shared client seam.
Expanded required devices have `required=True` and `save_images=True` even
when an authored table row says otherwise. StreamCache reduces the worker's `optimization` stream; NaN
becomes null for JSON. Set to best takes a run UID, rejects stale/incomplete
runs, unsuccessful runs, offers older than 15 minutes, and offers invalidated
by a service-submitted move/action. It records the requesting operator and
submits recorded physical targets as one idle-only `mv`. The panel shows the
scan, completion time and exit status. Out-of-band gateway writes are not
observed by this cache; Set to best remains an explicit operator action. The scanner
never imports the analysis runtime.

Optimizer listings expose unavailable names and reasons as well as usable names;
listing errors are displayed even when Optimize is disabled. Recorded physical
best targets remain visible after an offer is invalidated. Set to best confirms
the targets before queueing; queue acceptance is never described as completion.

## Inline Sweep composer

New scan starts unconfigured and selects Count / Sweep / Optimize. Sweep
expands inline into Axis Sweeps / Patterns. The browser builds typed inputs
and only draws coordinates returned by `POST /api/trajectory`; it never
implements spacing or pattern geometry. The service uses the shared Bluesky
trajectory module: raw request bodies are limited to 256 KiB before parsing,
with at most 250,000 expanded coordinates and two concurrent previews. Axis
sweeps with at most eight axes and X2X expand on the threadpool; all spirals
and larger axis sets use a disposable process with 256 MiB RSS and eight
seconds. Exact output counts do not bound square-spiral or high-axis Cycler
construction time. The service package imports lazily so the child does not
load the queue client or execute its module twice. These
are interactive computation budgets, not shot limits. Responses sample at
most 2,000 positions / 10,000 coordinates and disclose sampling; submitted
payloads always retain the full original trajectory. Relative previews are
offsets; execution captures the staged baseline. Stale requests cannot replace
newer form state. Superseded fetches are aborted, disconnected requests cancel
their child, and busy previews retry twice before showing a manual retry.
Preview is optional: Start still runs normal preflight validation, and Save
validates the nested Sweep schema without requiring numerical expansion.
The controls every scan type needs (the **Every scan** block) remain shared outside the trajectory tabs. A malformed preset clears the old trajectory, loads its own
capture fields, and disables both Start and Save with an explanation. The
points table is materialized only while its disclosure is open.

A range axis's **Step** field is display-only arithmetic over start, stop and
points (points = round(|span| / |step|) + 1, the step snapped to (stop − start) /
(points − 1); the last typed of the two is kept when start or stop changes).
It is never submitted — the payload stays the schema's `RangeAxis {start, stop,
num}` — and the server preview stays the authority on positions.

**Now** under each axis's variable is its live value (`/api/readback` on
the exact text the payload carries: a catalog entry's `target`, or a typed
`Device:Variable` itself; no alias or case folding; a pseudo has no single
reading), read when the variable is picked and every 2 s for the visible
tab's axes while the composer shows (no poll without the page's readback,
so the test harness keeps no timer). A newly picked absolute variable seeds
a range axis's start, or a pattern's center on that axis (`seedKey`), with
that value: a display read and a default, never a binding. The seed lands
only if that field still holds what it held at the pick (a value typed
while the read was out wins), rewrites that one field, and is put back to
0 when Relative is ticked while the seed is untouched, since a reading kept
as an offset would move the axis that far.

**Random order** sends `order: "random"` and the seed when one is typed (a
blank seed is omitted and the worker draws one per run; a seed the number
field cannot parse is refused, never sent as blank). It clears and disables
snake, as the schema refuses both together. The preview returns each sampled
visit's authored bin (`TrajectoryOut.bins`, drawn under one seed with the
points), and the view labels a random order's x "Visit" with a Bin column:
the bin, not the visit, is the s-file's `Bin #`.

**Centre-out** sends `order: "center_out"` and `center`, exclusive with
Random order (both clear snake). The Centre field is filled from axis 1's
Now reading (0 while axis 1 is relative) when the box is ticked or axis 1
is picked, until the operator types one, which is never replaced. The box
is disabled for a pattern or a multi-axis grid, and a payload that reaches
that shape anyway is refused in `build()` with the reason. The order is the
server's (`trajectory.center_out_order`); the page never computes it.

`sweep-composer.js` owns editing and numeric list parsing; `trajectory-view.js`
only renders server results and can be reused independently of the form.
Lists accept numeric comma/tab/space/newline values, preserving repeats.
Decimal fields (the shot period, Move's value, a sweep's start/stop/step,
centre, list entries, log exponents and pattern sizes) are text inputs read by
`static/si-number.js`: a number with one case-sensitive SI prefix
(f p n u µ m k M G T; `3m` = 0.003), never a unit, so a browser number input
never blanks "3m". Whole-number fields stay number inputs and plain. There
is no axis-count ceiling or evaluator. Presets seed the form; no preset is
automatically selected. Optimize retains its existing required-device and
Set to best controls.

**Experiment instances.** A scanner serves one experiment; a second experiment gets its own `geecs-scanner@<Instance>` on its slot's port, reaching its own manager through `QS_CLIENT_*_ADDR`, never a picker in this one.
