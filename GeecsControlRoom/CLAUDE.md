# GeecsControlRoom — Developer Context for Claude

The facility's front page (the **home**) and the operator surfaces over
Canopy: the **presets**, the **device pages** (§ "The device
pages") and the **YAML screens renderer** — a control GUI is a screen file
in the configs repo drawn by one renderer, never code per screen. It is
also where operator pieces landed during development. FastAPI + Jinja on
the kit, plain JavaScript, no build step.

New control screens are Canopy Screen IR documents (`GeecsScreens/CLAUDE.md`,
the preferred route), drawn in Canopy's viewer. The YAML screens here (the
control center, the steering magnets) are expected to move there; until
each does, the screen rules below apply to them. The home opens both
formats (`home.launcher`: a YAML stem at `/screens/<name>`, a
`.screen.json` stem at the Canopy browser URL's
`/screens/operator.html?screen=<name>`; YAML wins on a shared stem).

## Layout

```
geecs_control_room/
  settings.py       Settings.from_env: GEECS_CONTROL_ROOM_* over the shared site keys
  app.py            create_app: the kit at /theme, /static, the pages, /healthz
  module_client.py  ModuleClient: GeecsCanopy's /geecs/v1 routes over HTTP (read key)
  http_pool.py      reclaiming_transport: every client's httpx transport (no orphaned pool slots)
  home.py           the home at /: this experiment's own half (`own_tab`: home.yaml's screens and links, the settings'
                    URLs; `device_lists`, /api/home/devices: every registry and DB device with the module's word
                    and its page kind) and /api/state, what the page draws
  home_site.py      Site: the home file's models (facility, experiments, rooms, dormant devices, services); `load_site`
  home_sources.py   Sources: cached reads of the scanners, other experiments' Control Rooms, health routes, the hosts' file
  home_view.py      pure: the answers and the home file -> what the page draws
  presets.py        the presets page at /presets: /api/home/presets, /api/home/baseline (the golden presets' diff) and the
                    pass-throughs /api/presets[/{id}/diff|golden|restore] to the module's preset routes
  screens.py        load(): a screen file bound by resolve_screen; GET /screens/{name},
                    its image files, and the module pass-throughs (/api/devices/{name}[/put],
                    /api/actions, …/{plan}/run, …/runs/{id}[/stop])
  setups.py         the setups page at /setups (templates/setups.html): the configurator links
                    (the chosen setup's, the experiment's setups); the list and runs are the pass-throughs above
  camera_panels.py  the camera panels page at /camera-panels (templates/camera_panels.html): the experiment's
                    panels from its configs checkout, its cameras (registry_cameras, each with whether a relay is mapped);
                    a panel's viewer at /camera-panels/{name} (templates/camera_panel_view.html): each tile's relay or why not
                    and /camera-panels/{name}/version, the viewer's check that its panel has not changed
                    /camera-wall, the retired four-camera wall's address, redirects (302) to /camera-panels
  device_pages.py   KINDS (kind word → family kind → template; `settables` the module's DB devices, family
                    kind None); `catalogue` the one registry join (every device with its kind word, None for
                    no page); `db_devices` the roster's DB devices; /device/{kind} the picker (the registry's
                    devices of the kind, the roster's for settables; /api/device/{kind} their roster states),
                    /device/{kind}/{name} the device resolved by one module read (denied / stale panes, never
                    blank) and the panel it draws (`page_panel`: the family's `panel`, else `auto_panel`,
                    trimmed to the served roles by `drawn_panel`; § "The settables page" below)
  images.py         shared CA reads for plots, traces and analysis samples
  static/hare.js    GeecsHare: Hare's WebSocket, reconnect + resubscribe
  static/home.js    the home's live half: draws /api/state; the tab is the address's hash (home.css: its own rules)
  static/presets.js the presets page's live half, polled slowly: the list, save dialog, diff drawer, restore confirm,
                    the run on the row, the golden mark, the baseline chip
  static/screen.js  the renderer's live half: the module's verdicts polled per device, each widget's page
                    (its device's GeecsDeviceSource, or its bare PV's; a deferred widget's kind fits) under
                    the ONE rail (device_rail.js) and device_writes.js (a group widget's controls and readings
                    too), the words, a flipper's lamps, the action runs
  static/setup_runs.js   one page's client of the module's setups: the library, a run sent once,
                    each run polled until it ends, a stop; screen.js's action buttons and setups.js draw from it
  static/setups.js  the setups page's live half: one list, Apply (always asked once), the run step by step
  static/camera_panels_rules.js  a panel's draft and document, what keeps it from saving, the picker's cap, the order, the tiles
  static/camera_panels.js  the camera panels page's live half: the list, the picker, Save and Delete through the configurator's embed.js flows, Open
  static/camera_panel_view_rules.js  a viewer tile's state and words, its remembered display and mark, the crosshairs' places, the readout and snapshot words
  static/camera_panel_view.js  the viewer's live half: a relay stream and GeecsFrameViewer canvas per tile, the bar for the selected camera, enlarge, the mark, snapshots, the panel's version check
  static/screen_rules.js, presets_rules.js   the pages' rules, pure (verdict word, misfit, value shown, bounds,
                    outcome state; a preset's row, the baseline chip, a restore's plan)
  static/device_source.js   one device as a page reads it (entry, frame watched on first ask, meta, word,
                    its write record as `target`): the device page's GeecsDevicePage and each device a screen binds
  static/device.js, device_rules.js   the device pages' live half (roles from the module per role and
                    axis, values from Hare) and its rules (picker options, a role row's word and units, the
                    rail's present-hiding, a control's written value, a pane's alarms)
  static/device_rail.js   the ONE rail and readings strip of every page drawn from a panel (the settables,
                    trace and camera pages; a screen's widgets): fill from Hare, enable on the module's word, write through
                    device_writes.js (axis on a per-axis write), the setpoint control (§ "The setpoint
                    control" below); starts itself on the settables page
  static/device.css the device pages' layout
  static/camera.js, camera_controls.js, camera_rules.js, camera.css   the camera page (device_camera.html):
                    the viewer (frame loop, zoom/pan, colour map, levels), crosshairs and analysis ROI
                    drawn and dragged, the rail and readings (the family's panel, device_rail.js over
                    camera.js's writes), its own camera ROI (one draft, a dialog first) and display, the
                    lineouts and histogram; the Raw toggle (full relay frames at up to 2 Hz, rotated / flipped by role
                    `transform` as TRANS1 would, levels per mode as fractions of the full scale);
                    device.js's GeecsDevicePage gives it the roles, values, words
  static/wavefront_maps.js, wavefront_maps_rules.js, wavefront_maps.css   a wavefront sensor's map views
                    (device_wavefront.html: the camera's template with the kind's view choice above the image, less the lineouts): the
                    wavefront and the lenslets' light as Plotly heatmaps from /arrays, asked only while a map shows,
                    the spot field's frames paused meanwhile; the rules pure (§ "The device pages", the map views)
  traces.py         a trace (/api/devices/{name}/trace?y=: the family's axis role (`axis_of`) and an array
                    it draws, `[channels, samples]` by its `channels_by`, float32 LE gzip framed, held on
                    its `fresh_by` counter with ETag/304; § "The trace" below), over CA through Images' cache
  static/trace.js, trace_rules.js, trace.css   the trace page (device_trace.html): the rail and readings
                    (device_rail.js) from the family's `panel`, the plot (Plotly through the theme's plot.js: one trace per
                    channel, decimated to the plot's width, linear/log, the viewer's window = Plotly's x
                    range, and average); the rules reuse camera_rules.js's
  maps.py           a live wavefront's map (/api/devices/{name}/map?of=<role>: one array, float32 LE gzip framed, its
                    grid and shot in headers, held while its frame's id and analysis time are the same, ETag/304;
                    § "The HASO page" below), over CA through Images' cache
  static/haso.js, haso_rules.js, haso.css   the HASO page (device_haso.html): a live wavefront and its sensor's
                    camera, two devices under one rail; the maps on the theme's frame viewer, the pupil's box, LIFT
  static/grenouille.js, grenouille_rules.js, grenouille.css   the GRENOUILLE page (device_grenouille.html): a pulse
                    retrieved live and its two cameras, three devices under one rail; § "The GRENOUILLE page" below
  samples.py        a live analysis's sample (/api/devices/{name}/sample: role `sample` (`Sample_RBV`) with its
                    stamp, named by role `sample_layout`, and role `stream` with the roster device it comes from
                    (`source_of`: the longest roster `prefix` beginning it), JSON, held SAMPLE_HOLD_S, shared;
                    § "The live analysis" below), over CA through Images' cache
  static/live_analysis.js, live_analysis_rules.js, live_analysis.css   the live-analysis page
                    (device_live_analysis.html): the readings strip (device_rail.js) from the family's `panel`, the
                    values (a tile and a Plotly trend per sample element the IOC names), the source link, the steps
  trends.py         a settables page's trend history (/api/devices/{name}/trends?seconds=&axis=: the family panel's
                    trend roles at the PVs the module names, each subscribed in Vole and read over the window with
                    the read key; `VoleClient`; § "The trends" below)
  static/loop_page.js, loop.css   the loop page's tabs, its grid sized to the window, one trend window for all
  static/loop_frame.js, loop_rules.js   the loop page's frame (device_loop.html): the camera's raw frame
                    (directly from the relay of the camera the loop's panel row names) with the loop's measured position and
                    target on it; the rules pure
  static/loop_measure.js   the loop page's Measurement tab: the live analysis the loop's panel row names,
                    read only (its readings and steps through GeecsDevicePage.other, its values from the
                    sample route), and the recipe's crop handed to the frame
  static/trend.js, trend_rules.js   the settables page's trends: one Plotly plot per trend of the family's panel,
                    the past from trends.py, each line extended from GeecsDevicePage's frames; the rules pure
  static/device_writes.js   a device page's write path (operator, hazard dialog, one list at a time,
                    sent once, `axis` on a per-axis write): every device page's
  static/poller.js  the pages' one poll loop: one request in flight per target, late answers
                    dropped, a timeout, back-off to 10 s, at most 8 requests at once
  templates/        base.html (every page's shell; `crumbs` the trail after the brand), screen.html (EVERY screen), device.html (every
                    device page: header with the operator, the hazard dialog, the folded role tables, and by default
                    the settables page; a kind with a data component fills `kind_component`: device_camera.html the
                    camera's (device_wavefront.html: the same, with a wavefront sensor's views in its `image_views` block), device_trace.html the trace's, device_loop.html the loop's page: the picture left, tabs right), _panel.html (the rail's macros: control, tweak, rail,
                    readings, trends, hazard_dialog; one copy), the pages
examples/sim_bench.yaml   the worked example: the geecs-epics simulator bench's four devices
docs/             the example rendered live (the PR's screenshots)
deploy/
  geecs-control-room.service   unit TEMPLATE (rendered by deploy/render_units.sh)
```

## Rules that hold here

- **A client of Canopy, never a part of it.** Canopy and GeecsCanopy are
  services: Hare's WebSocket for live values, the module's routes for
  verdicts and writes, Vole's buffer for a trend's past (read key, § "The
  trends"). Never import `geecs_canopy`, GeecsBluesky, the
  portal or the logbook (import contract `control-room-edges`). The camera device page, camera panel viewer and loop image pane read pixels directly from the camera host’s relay (#1592 rule 3; § "The raw frame"). A camera’s plot arrays, a trace and a live analysis sample are read over Channel Access by this
  server (`images.py`, `traces.py`, `samples.py`, aioca), **read only**, at the PVs the module's device route
  names (never derived here); CA addressing is the standard `EPICS_CA_*`
  environment from `site.env`, never `config.ini` or GEECS-Core. Off the
  box (a developer's local run, README § "Running it off the box") the
  values are the box's `/etc/geecs/site.env`, which the user supplies:
  never from geecs-epics (it holds how the list is built, not the list),
  never `deploy/site.env.example`, never committed. No write
  ever leaves this process but through the module's put route.
- **Read keys only (no operator key carries Canopy `write`).** The
  page carries the display's read key (on `<body>`, for Hare's socket);
  a write key never reaches this process. Every write is
  `POST /geecs/v1/devices/{name}/put` with the operator's name, sent once:
  the page shows the module's outcome word and code and never retries.
- **A screen binds, groups, confirms and calls; it never computes.** No
  expressions, scripts or conditions in a screen file, and no device logic
  in the renderer: verdicts are the module's (`freshness.py` there), alarms
  and connection are Hare's. A changing value is never evidence of
  freshness.
- **One template draws every screen.** `screen.html` + `screen.js`, from
  the screen document (GEECS-Schemas `Screen`, `resolve_screen`). A new
  screen is a file in `<experiment>/screens/`, never code. A widget's word
  is the module's verdict for a device role and Hare's connection and alarm
  for a bare PV, read only forever; "unknown" whenever either source is
  silent. PV names come from the module's device route, never derived
  here. A DB device (on the module's roster, in neither device file) binds
  `{device, role: <GEECS variable>}` and is **deferred**: the page judges it
  by the module's device route ("unknown role" when the module lists no
  such role, "wrong kind" when its type does not fit the kind, Hare's alarm
  rules where the module gives no verdict) and writes it through the same
  put route. A writing kind on a bare PV is drawn disabled.
- **A screen's controls are the rail's.** Every widget but an annotation,
  a picture and an action button is `_panel.html`'s `control`
  (`screens.spec_of`: the screen's label and units over the role's, else the
  record's EGU from Hare; its `precision` how a value is shown, `digits`,
  never the record's precision a setpoint's settle is judged by) filled and written by `device_rail.js` through `device_writes.js`,
  one per device (the outcome on the widget's own line, its `confirm` note
  asked first in the rail's hazard dialog): a `setpoint` is the setpoint
  control (§ below), a `toggle` or `flipper` the rail's two-state pair
  (its `values`, else 0 and 1; labelled by the enum's own words, a bit's Off
  / On; a reading that is neither presses neither), a `select` the rail's
  select (the PV's choices, narrowed to a family role's `choices`), a
  `button` a command, a `readout` the value with its word. A LabVIEW
  variable's convention is the screen's word, never a DB type edit: a
  boolean a VI keeps as a number is a `toggle` with `values: {on, off}`
  (it binds a numeric setpoint role; the module's bounds gate still
  applies), a choice the LabVIEW GUI showed as a number box a `select`
  (enum roles only). What a kind accepts is GEECS-Schemas' table, carried
  to the page as `data-fits`.
- **A `group` widget is the device page's group.** `{device, group}` draws
  that rail group (every group so headed, in order, where a panel repeats a
  heading; `settings`: the automatic layout, every group of it)
  with `_panel.html`'s `rail` and the panel's readings folded under it
  (under the device's first group widget only, per axis),
  from the module's device route read when the page is drawn
  (`device_pages.embedded`: one read per device, concurrently, waiting
  `EMBED_TIMEOUT_S`, never the poll's `READ_TIMEOUT_S`; handed to
  `screens.router` by the app, since `device_pages` builds on `screens`)
  through the device page's own classification (`unread`, `classify`,
  `drawn_of`: one copy for both) on the bound axis; `settings` is the
  automatic layout only where the page draws one (on a family panel it is a
  title like any). Its controls
  are any screen control's (the device's page and writes, the widget's
  outcome line); a channel group hides by its own device's
  `<ch>_present`. The module silent or refusing for that device, the widget
  says why as the device page would ("not drawn"; "reload" only where asking
  again may help) and the rest of the screen draws: never a 500, never a
  blank.
- **A button may name a setup** (`bind: {action: <setup>}`, checked
  against the experiment's `setups/`). The module applies it, every `set`
  through its gates; the page asks once (the setup's description and its
  hazard steps) when it writes a hazard role, sends
  the run once, and shows the module's run (`running 2/5`, `failed · step
  3 · out_of_bounds`) with Stop while it runs. A sequence is never
  scripted in a screen.
- **The setups page lists every setup; a screen button names one.**
  `/setups` (linked from the home) is one list of the module's
  setups (`/api/actions`, so a setup committed in the configurator appears
  with no file to edit), the chosen one's description, step count and
  hazard steps, Apply and the run step by step with Stop. Apply always asks
  once, hazard steps or not (a list puts the wrong choice one click away),
  and sends the list's `digest` of the setup it showed (its steps and its
  hazard steps), with `confirm` only when it showed hazard steps; the
  module recomputes the digest before any write and refuses a setup or a
  hazard changed since (409 `setup_changed`; the page re-reads the list),
  so a confirm never covers a step the operator was not shown. While the
  module cannot say (`hazardSteps` null: its devices unread) Apply waits,
  never reading null as none. A screen button sends the digest too. A screen button and the page share one run client
  (`setup_runs.js`): the run is the module's, applied through its gates,
  and neither page retries. The scanner's rail and the configurator's
  open setup link here (`/setups`, `#<name>`): no other page applies a
  setup. Its configurator links (the chosen
  setup, the experiment's setups where a new one starts) are absent when
  no editor is configured.
- **Camera panels are the configs repo's; this page picks, the configurator saves.**
  They replaced the JSON-configured camera wall (#1669): `/camera-wall`
  redirects here (302, its query dropped, so a rollback is not cached), and `Settings.from_env` logs a warning, never an error,
  while `GEECS_CONTROL_ROOM_CAMERA_WALL` is still set in a unit's
  environment (a box's leftover setting must not stop the Control Room).
  `/camera-panels` (linked from the home) lists the experiment's
  `camera_panels/*.yaml` (GEECS-Schemas `CameraPanel`; one that does not
  load is listed with why) and offers its cameras (`registry_cameras`, the
  same join as `catalogue`, each marked by whether `FRAME_RELAYS` maps it).
  It never writes: the browser loads `<config editor>/static/embed.js` and
  saves through its `saveFlow` / `deleteFlow` (the operator the git author,
  the etag a 409 on a moved base, the create for a new name; the
  configurator's gate refuses a panel naming no camera of the experiment).
  The page draws at once from the server's list and loads `embed.js`
  after it (a configurator that is down never freezes it); saving is
  offered only once the configurator answers `/api/kinds`. A saved panel
  opens from its API for its etag and `read_only`; without it the page
  shows the checkout's copy (a file outside the configs root is listed as
  a problem) and saves nothing. A save's or delete's answer that arrives
  after another panel was chosen updates the list only; a create that
  meets a name another console took loads that panel, no longer new; the
  gate's refusal (a 422's errors) shows in its own line. The deployment lists this page's origin in the configurator's
  `GEECS_CONFIGURATOR_CORS_ORIGINS`.
- **The panel viewer reads; it never writes.** `/camera-panels/{name}`
  (the page's Open, a window per panel, `popup`) draws the saved panel's
  tiles, `CAMERA_PANEL_COLUMNS` to a row, laid out for their images
  (`gridLayout`: one column width, each row as tall as its tallest image
  needs, the whole as large as the space allows with nothing cut; a 2 px
  frame margin, not the viewer's 16, except enlarged; heights round down
  and a tile's borders are allowed for, so nothing is cut; re-laid out on a
  frame's new shape, a resize, the rail and leaving enlarge); Fit window
  (F; only in a panel's own window, named `camera-panel-*`; once by itself
  as it opens, when every showable camera's size is known or after 3 s,
  never enlarged, never after the operator resized it; the window's own
  resizes in its first 3 s, the browser placing it, are not the operator's;
  no fit of its own in its first 0.5 s; every fit checked 0.7 s later and
  asked again, at most 3 times, when the browser dropped or undid it) sizes the window to `windowFor`'s
  target with `resizeTo` (a size, so a quick second press is the same),
  within the screen, and once more when that resize lands. A fit keeps the
  window's width and takes the height the grid needs at that width
  (`gridLayout` with the screen's height as the room), growing or
  shrinking: only images too tall for the screen narrow it, so the bar
  never rewraps under a fit (a narrower window wrapped the bar, which took
  height, which narrowed the next fit: the window squeezed press by
  press). Changes under 6 px are none (`SLACK`), so rounding never creeps. Each camera's `FRAME_RELAYS`
  overview (`GeecsFrameRelayClient`, `OVERVIEW_BIN` 2 as the camera
  page; only while the window is shown, released on `pagehide`) drawn
  by the theme's `GeecsFrameViewer.create`, oriented by the camera's
  `transform` role and crossed by every crosshair the device serves
  (`crosshairN_*` roles, `crosshairRole`; Hare, the PVs from the module's
  device entry, as the camera page reads them; Shape Rectangle a box). A tile's state
  is `camera_panel_view_rules.js`'s `tileState` (the camera page's held and
  clock-ahead thresholds; no relay mapped: unavailable; not a registry
  camera: failed, and its relay never asked); an orientation word
  `knownOrientation` does not know draws the frame as it comes and hides the
  crosshairs, as the camera page. Drawing is three steps, each redoing only
  what its trigger changes (a frame or orientation re-orients; a map, scale
  or level rebuilds the cached colour table and the pixels; a resize, a
  zoom, a crosshair value or the mark only redraws), and a Hare diff that
  changes nothing redraws nothing. The tiles are a radio group (arrows move
  the selection); the bar selects a tile, links its camera page and holds
  the selected camera's display: colour map, scale, black and white levels
  (auto: the frame's 0.1 % and 99.9 % points) and the crosshairs hidden,
  per camera per browser (`storedDisplay`; one stored before black and
  scale reads as linear, black 0), never written. The
  crosshairs trust the relay's sensor geometry as the camera page does (no
  width/height role check). Enlarged (Enter, a double-click, Esc back), a
  tile asks `full` (2 Hz) and the others nothing (a hidden tile is not
  drawn, so Snapshot all waits for the grid); a 403, 404 or 429 on the full
  frame falls back to the overview, said in the footer, never a failed
  tile; a tile that can't show is never enlarged (choosing one goes back to
  the grid), and the released tiles say "resuming", not "held", until their
  next overview. Its view is `zoomAt` on the wheel and a drag. The colour
  table is the map's 256 steps per map and scale, the levels `setFrame`'s
  low and high (auto levels moving with noise rebuild nothing); a frame's
  levels are `frameLevels` over one reused histogram. The readout is
  `sampleAt` in the drawn geometry. The mark (`referenceKey`, per camera
  per browser, with the orientation it was taken at; set and drawn only at
  a known orientation, that one) is a shift-click alone. The viewer never
  finds the beam or reports an offset from the mark: a centroid over a live
  frame is pulled to a hot pixel or reports noise as a beam, and beam
  finding is the analysis's (GEECS-Analysis). It is not a crosshair: nothing is written.
  Snapshot composes the tile canvases (crosshairs and mark as drawn) with a
  caption into a PNG download. The viewer carries its panel's `version`
  (`panel_version`: a digest of the saved panel as the checkout has it, the
  file alone: relay mappings and the registry are not in it) and checks
  `/camera-panels/{name}/version` (that one file read; the answer carries
  the panel, so a window knows its own Save to panel by `panelIsDrawn` and
  takes the new version without a word) every 15 s while shown: a change, a
  deletion (404) or a panel that no longer loads is said under the bar
  (`role=status`), Reload only for a change (never reloaded under the
  operator); a failed check leaves what is said. A tile whose panel saves a
  `display` (GEECS-Schemas `TileDisplay`, `panelDisplay`) opens with it;
  this browser's changes to what it draws go under
  `panelDisplayKey(panel, camera)`, apart from the camera's own, until
  Panel's forgets them (the crosshairs hidden stay the camera's key, so a
  crosshair never pins the panel's display). Save to panel loads the
  configurator's `embed.js` (8 s, as the panels page; no answer: no button,
  nothing else lost), opens the panel for its etag on each press, sets only
  the selected camera's `display` (`displayDocument`) and saves through
  `saveFlow` from the bar's Operator; the flow's own button state is
  followed through a stand-in button (it enables it on every answer, so no
  outcome leaves the button stuck), and a 409 is the flow's banner: pressing
  again saves onto the panel as it now is. The panels
  page's `draftOf` / `documentOf` carry a camera's `display` through
  untouched. All cameras (a tick, not remembered): ticking it gives every
  showable camera the selected one's map, scale and levels, and while
  ticked each such change is made to all (`sharedDisplay`: levels as the
  same share of each full scale, none for a camera without one yet, the
  crosshairs hidden never), each kept as that camera's own display, so a
  later change to one, unticked, is its own; Save to panel then saves
  every showable camera's display (Panel's, every saved one). Shares run
  once a frame (a slider's input events), a camera out of sight while one
  is enlarged recolours when shown, a camera with no full scale yet keeps
  the levels as shares (`pendingLevels`) for its first frame, and Auto off
  keeps each camera's own frame levels. The bar hides (▴ or H; ▾ atop the
  rail column brings it back; focus follows; remembered per browser,
  `BAR_KEY`), the grid laid out again and the window fitted again on that
  layout, a window the operator sized included (they asked for it; only
  the viewer's own fits leave such a window alone): hidden, fitted to the
  tiles; shown, a fit at that width grows it back. `requestRefit` queues a
  fit for the next layout after every change that reshapes the grid:
  leaving Enlarge, the rail or the bar opened or closed (the operator's
  own moves, so a window they sized fits too), and an image's new shape
  (only while the viewer sizes the window, `fitted && !touched`). A refit
  queued while enlarged is dropped.
  The rail (`controls-rail`, not the kit's `.rail`; collapsed until opened,
  C; remembered per browser) frames the selected camera's page in its
  controls-only mode, loaded only while open (closed, or on a tile with no
  controls, the frame is `about:blank`: a hidden frame still runs).
  `/device/camera/<name>?rail=1` is a compact page of its own (`rail-only`
  on <body>, never `popout`, so image-only, Fit window and 1:1 sizing never
  act; `camera_rail.css` sets out its layout) with no relay (no frame asked,
  no relay client), no lineouts (nothing polls the arrays route) and
  `<base target="_blank">` (its links never open the full page in the
  rail); its controls and writes are the page's own. The bar's Operator is
  the shared name its `device_writes.js` follows through the `storage`
  event (an unnamed write there says to name yourself on the panel's bar),
  and the bar follows a name set in another tab. This is
  the feature's one edit to a camera page file (`device_camera.html`'s
  `rail` switch); `camera.js` and `camera.css` are untouched (#1592). A
  name that is no saved panel is 404, one that does not load 422. The rail
  for the selected camera is #1669's slice 4; when the shared viewer
  (#1592) lands, the tiles' drawing moves onto it.
- **Dense, like the panel it replaces.** When no group spans columns,
  each column packs its groups top to bottom in row order (a LabVIEW
  panel's layout; grid row tracks would leave gaps under short groups);
  otherwise the grid aligns rows. A group's `columns` lays its widgets
  side by side, row by row.
- **Presets are the module's.** The presets page lists Squirrel's snapshots as the
  module's `/v1/presets` gives them, saves with the header's operator and a
  scope of families and screens (the module resolves both), shows a diff
  drawer (device · role · saved · live · tolerance · word, the module's
  words), restores a device subset as a run the module synthesizes (the
  confirm dialog first; the run shown on the row as on a screen button),
  and marks golden by name. Its baseline chip is the golden
  snapshots' differing rows, polled every 10 s, "not compared" (never
  "as baseline") while a row of theirs could not be compared; hidden
  without a golden. A golden snapshot is a saved default an operator
  applies deliberately; nothing applies it silently (an IOC's autosave
  restores last values at boot: the family role's `autosaved` flag).
- **The home is the facility's front page, and the same page everywhere.**
  What differs is data: the home file (`GEECS_CONTROL_ROOM_HOME_FILE`,
  `examples/home-site.yaml`) names the experiments, rooms, dormant devices and
  shared services; each experiment has its tab, showing only its own hardware.
  This Control Room's experiment (the entry whose id is `own_id`: its GEECS
  name in lower case) is read in process; another experiment's scanner and
  Control Room are read over HTTP. No file, or one that does not validate:
  this experiment alone, the reason on the page, never a failed start.
- **The home reads and links.** Its routes are GETs; a change is made on the
  page it opens. This service's own pages open in the same tab, every other
  surface in a new one.
- **The home sorts words; it judges nothing.** A device's word, colour and
  cause are the module's (a device needs attention when its state is not
  `live`, or a role's verdict is `error`: major or invalid severity, a tripped
  fault bit; a live DB device is not read in detail, its roles carry no
  verdict), a run's are the scanner's (`run_word`, `run_kit`).
- **"Clear" needs every device judged.** A device with no value yet, or whose
  alarms were not read, is `unsure`: said apart from what needs attention,
  and while there is one, or the list itself is incomplete (the module has
  not read the GEECS DB, the registry has a problem), nothing reads clear or
  all live. A source that does
  not answer, or answers in another shape, is said to be unread; a kept
  device answer stands in for at most 30 s.
- **A silent module leaves the device pages openable**: the registry's devices
  (`device_pages.catalogue`) stay listed with their links, the GEECS DB
  devices (the module's) are left out, and the page says so.
- **Dormant is declared, with a reason and a review date**, counts nowhere,
  and is flagged when the device is on after all or the date has passed.
- **Operator screens are curated** (`<experiment>/home.yaml`, GEECS-Schemas
  `HomeLayout`; its link URLs are settings, never the file's); **the devices
  are complete** (the registry and the roster, never `home.yaml`).
- **Reads are shared.** One read per source per period however many tabs
  poll: the device read asks the module about every device.
- **The Systems tab reads one file** (`server_ioc_status_file`; its fields:
  `README.md`), written by the facility's own check: this service holds no ssh
  key and runs nothing on a host. A status over 5 minutes old is shown as old
  and nothing in it reads well.
- **A page that can write names its experiment** beside the brand; a facility
  may run several Control Rooms. The home names the facility there.
- **No page is a leaf.** Every device page's topbar carries the trail after
  the brand (the brand is the home's link): the kind's picker, then the
  device (`device.html`'s `crumbs` block, inherited by every kind's
  template).
- **The raw frame is the driver's frame; the page transforms it.** The
  camera host relay reads the driver’s PVA output before `TRANS1` and
  background subtraction (`PROC1`). Crosshairs (`OVER1`) and the analysis
  ROI (`ROI1`) use coordinates after `TRANS1`, so the camera page applies
  the `transform` role from Hare to the overview and full frame before
  drawing the overlays. A transform outside
  `TRANS1:Type`'s eight is drawn untransformed with the overlays hidden and
  said. "Raw" means exactly that, and the page says so. Mono frames only.
  A Blackfly's embedded pixels (FlyCapture `FRAME_INFO`) are the camera's
  to turn off, never masked in the page. Full Raw requests up to 2 Hz from the host. The overview requests up to
  1 Hz. The camera panel viewer requests binned relay overviews. See
  § "The raw frame" below.
- **The GEECS device name is the one identity key.** A binding names a
  device and a family role (and an axis), never a PV a second time; a bare
  PV is for a DB-served device only.
- **No facility value in code.** The experiment, the configs root and
  Canopy's URLs are settings; the facility's name is the home file's. The read key is a secret
  (`/etc/geecs/control-room/secrets.env`), never a `site.env` key.
- **The kit's rules** (`GeecsWebTheme/CLAUDE.md`): tokens, never a literal
  colour (this package's templates and static files are in
  `GeecsWebTheme/tests/test_no_literal_colours.py`'s `_SURFACES`); status
  is a dot and a word. The one exception is the camera page's compact rail
  (#1589, § "The device pages"): no dot shown, the word kept for a screen
  reader and in the label's tooltip, the label struck through instead.

## The device pages

One front panel per **data shape**, for any device of that shape: the
camera page (an image), the trace page (an array over a calibrated axis),
the live-analysis page (a GeecsLiveAnalysis IOC's values, named by the IOC:
§ "The live analysis"), the settables page (everything else: a motor, a
supply, a sensor, every GEECS DB device) and the loop page (a feedback loop:
the settables body under its sensor's picture, § "The loop page"). The kind word in `/device/<kind>/<name>` maps to a family `kind`
and a template in `device_pages.KINDS`, the one table; the registry join
(`native_devices.yaml` + `panel_devices.yaml` by device name, a device's
family from its panel entry, else its native entry) is `catalogue`, the
pickers' and the home's one reader. Adding a device is a registry
row; a new family of an existing family kind is its family file; a new
family kind is a row in `KINDS` (a template only for a new data shape:
`motor`, `supply` and `sensor` are three rows on `device.html`; a
sensor's family, `ls455`, has no writable role, so its page is readings
and trends alone).

- **The picker** (`/device/<kind>`) lists the kind's registry devices (the
  roster's DB devices for `settables`) in a kit select, each with the
  module's state word, and takes a free-text name for a device the files do
  not list; the form works without script (a 303 to the page). A device the
  two files give different families is no kind's: it is left out and named
  in the picker's note (the module's join rule).
- **Resolution is one read of the module's device route**; the page never
  derives a PV and is never blank or a 500. Not on the roster (404), a
  refused read (401/403), a family of another kind (a link to the right
  kind) or no page for the family: the kit's `denied` pane, saying which;
  another 4xx: `error`; the module unreachable or a 5xx: `stale` with a 503,
  the page asking again until it answers. An unknown kind word is a 404
  pane naming the kinds.
- **Every page's rail and readings strip are a panel**: the family's
  `panel`, else `auto_panel` (§ "The settables page"), drawn with
  `_panel.html`'s macros and filled by `device_rail.js`. A kind's own
  roles stay off the rail whatever the family says (`OWN_ROLES`: the
  camera ROI, behind its dialog). The role tables sit folded under the
  panel on every page (operator roles first, `expert` in a nested
  disclosure).
- **Frame, trace and plot reads.** The camera host relay serves browser frames
  (§ "The raw frame"). The services box reads traces over CA and reuses each
  trace while its producing counter holds (§ "The trace"). Camera plot
  arrays are read at most every 0.5 s and shared across viewers.
- **A page never computes a verdict.** Units are the family's (a camera's
  exposure in s). A run-locked role is drawn enabled: the module refuses
  it (423) and its outcome says why. Not on any page, each the module's
  to give if wanted: a saturation verdict (the page shows the raw maximum
  and the pixel format), "crosshair to centroid" (crosshairs are set by
  value), a run-lock override, a decoded `.MSTA` or supply state word, a
  refusal at a setpoint's `HIHI`/`LOLO` (the module's bounds are the drive
  limits; the IOC's `IVOA` refuses until then). An IOC restart
  (`<IOC>:SysReset`) is not offered; if it is, it is a production-only
  control behind a confirm, never for a bench instance (geecs-epics'
  architecture page, "Operating an IOC").

**The camera page shows what the areaDetector chain serves.** The LabVIEW
camera GUI's features map almost one to one onto the chain: the ROI (the
driver's camera ROI, and the analysis ROI of the ROI plugin), exposure,
gain, trigger mode and delay, the rate (`ArrayRate_RBV`), the last update
(freshness by the STAT counter), the maximum against saturation (the raw
STAT0 maximum), two named crosshairs (the overlay plugin), centroid, sigma,
max, mean and total (the statistics plugin), the lineouts and the
histogram, the colour table and autoscale (client side), the save toggle
(the scanner's save set, not a page control) and device errors (alarms).
A feature with no role in `ad_camera_chain` (the trigger delay, today) is
added to the family, never to the page. Three gaps are
decisions, not pages, and are not built: a **spatial low-pass filter** and
**perspective correction** are no stock plugin (an offline analysis step,
or a custom plugin in the IOC chain); **FWHM and the 45° second moments**
are no statistics-plugin output (derivable from sigma x, y, xy and the
profiles, in the module or a derived channel). Background subtraction and
rotate/flip exist as plugins: whether a camera runs them is the IOC
chain's decision. Per-shot trends of a camera's statistics are Vole's (Canopy's live
buffer), never the camera page's (the settables page draws the trends a
family's panel names, § "The trends"). A LabVIEW scope panel only showed traces; the trace page is its
successor (§ "The trace").

**A wavefront sensor is the camera page under a kind of its own.** The kind
word `wavefront` (family kind `wavefront_sensor`, `wfs_contract`:
geecs-epics' wavefront-sensor contract) draws `device_wavefront.html`,
which is `device_camera.html` with the kind's own views in its one empty
block (`image_views`, the map views below): its
spot field is the camera page's image, so it is drawn from the frame relay
of a sensor named in `GEECS_CONTROL_ROOM_FRAME_RELAYS` (§ "The raw frame";
a sensor with no relay says "image unavailable", and its map views work all
the same); its `image_counter`, `width` and `height` are the relay's source
plugin's (`PVA:`, the spot field at `PVA:OUTPUT`), not a JPEG server's, and it
has no `image` role (the family names no JPEG); ARR with `FullScale` where an
instance serves a raw frame, under the suffixes and role names
`ad_camera_chain` uses (the first sensors serve none: their panel entries omit
`full_scale` and the four `raw_*` roles); its rail and readings are the sensor's own (the
region, the pupil, the curvature, the warnings). It is not a family of the
camera kind because that kind is the registry's: the archiver's liveness
record (`cam1:AsynIO.CNCT`) and the worker's camera are keyed by it, and
this IOC has neither `cam1` nor a run lock, so none of its roles is
`locked` (the module refuses every write to a locked role of a family with
no `lock` role). The page still draws the sections a wavefront sensor has
no roles for, as it does for any camera that lacks them: the Camera ROI
and Analysis ROI controls disabled, Raw with "rotate / flip unknown… overlays hidden" (no
`transform` role), and the Camera ROI's hint about a run holding the
camera, which does not apply (no run lock). One section it leaves out: the
lineouts and histogram are the camera chain's (STAT's profiles and
histogram), so `device_wavefront.html` draws the camera's `lineouts` block
only for a device that serves one of those arrays (none of this family
does), and `camera_controls.js` returns before its plots where the page
has no `#plots`: nothing on a wavefront sensor's page asks `/arrays` but a
map that shows. A view of its own is the
kind's template, never a branch in the camera's. It is a panel device only
(`panel_devices.yaml`).

**Its map views** (`device_wavefront.html`, `wavefront_maps.js`,
`wavefront_maps_rules.js`): on a device that serves `wavefront_map`, a
choice above the image between **Spot field** (the camera page's image,
the view every visit opens on), **Wavefront** and **Intensity** (offered
where the device serves `intensity_map`). A device that omits
`wavefront_map` gets the camera page less its lineouts section, byte for
byte, and a camera's page never loads any of it and renders as it did
(`test_wavefront_maps.py`).

- **The data is the family's two on-request arrays**, one value per
  lenslet, row-major, row 0 first, `lenslets_y` rows of `lenslets_x`:
  `wavefront_map` (µm; NaN where a lenslet has no value: no spot, outside
  the pupil, no fit) and `intensity_map` (counts; 0 where no spot was
  accepted); both empty on a frame with no analysis. They need no route of
  their own: `/api/devices/{name}/arrays` serves every on-request array
  (NaN as `null`), and the page asks it once a second **only while a map
  shows and the tab is visible**; nothing else on the page asks it. The
  request is given up after 5 s, longer than the route's own wait on the
  IOC (`images.py`'s `CA_TIMEOUT_S`, 3 s), so a silent IOC is the route's
  503 with its words, never "the Control Room did not answer in time". The
  grid and `lenslet_pitch` are the page's values from Hare, like every
  value.
- **Never a wrong picture, and each state in whose words it is.** What is
  not a map is the pane's state, the plot out of sight:
  - an **empty array**: `empty`, "No map: the sensor has no analysed
    frame" (the sensor's own answer for a frame it did not analyse, and
    the only case with that title);
  - an array that is missing or not `lenslets_x × lenslets_y` long (a
    region change read between the two sources), or counts the page has
    not read: `empty`, a plain "No map" over what the page saw ("1200
    values for 47 × 35 lenslets", "the lenslet counts are not read"),
    since the cause may be the page's and not the sensor's;
  - a **frame that fills the grid with a value in no cell**: `empty`, in
    the operator's words, "No wavefront on this frame" / "no fit: none of
    47 × 35 lenslets has a value", "No light on this frame" / "no spot in
    any of 47 × 35 lenslets" (`blank`, `blankWords`). It is what a healthy
    sensor serves whenever its laser is off, so it reads as normal, never
    as an error, and it is **never handed to Plotly** (below);
  - a refused or silent route: `error`, "No map" with the route's words.

  The answer held is dropped when the view or the tab goes, so a map from
  earlier is never shown as now.
- **One missed poll of the module does not take the map down.** While the
  module's device route is silent the page knows no value at all, the
  lenslet counts included (`device.js` empties the roles). The map is then
  reshaped by the grid the page last read (`gridNow`), for at most
  `GRID_HOLD_MS` (7 s: the device route is asked again 4 s after a
  failure) and only while the array still has exactly that many values;
  the header says "47 × 35 lenslets · as last read". Past the hold, or on
  an array of another size: "No map" / "the lenslet counts are not read".
- **The drawing** is a Plotly heatmap through the theme's template
  (`GeecsWebTheme/CLAUDE.md` § "Line plots are Plotly"; the cartesian
  bundle has `heatmap`): a cell per lenslet with a hairline between cells,
  equal aspect, row 0 at the top as the spot field is drawn, a colour bar
  titled with the role's label and units, the cell's place and value on
  hover. The axes are millimetres from the grid's centre where
  `lenslet_pitch` is read, else the lenslet's column and row; y grows down
  the rows (the page claims no sign convention of the sensor's). Blank
  cells (the wavefront's nulls, the light's zeros) show the plot's ground.
- **The axes carry their own ranges; Plotly's state decides nothing.**
  Each axis is given its range from the first cell's outer edge to the
  last's, y from the last row up to row 0, with `autorange: false`. Never
  `autorange: "reversed"`: an autorange keeps the direction the axis had
  last, and a heatmap with no number in `z` is invisible to it, so one
  blank frame (a failed fit, a dark frame, or a view switched while the
  fit failed) left every later map with row 0 at the bottom for the page's
  life. Hence the blank frame is a state and never a
  plot. For the same reason **one grid is one plot**: an update of the
  same grid, pitch and kind of axis is `Plotly.react`; another is
  `Plotly.newPlot`, because beside an axis held to its domain (the square
  cells) Plotly keeps the first fixed range it was given and returns to
  it. A grid one lenslet across is given that cell's centre and width
  (`x0`/`dx`): a lone coordinate is drawn a whole unit wide.
- **The plot keeps the host's size.** Plotly measures the host once, and
  its `responsive` listens to the window alone and skips a hidden plot, so
  a `ResizeObserver` on the host calls `Plotly.Plots.resize` whenever the
  host's size is no longer the plot's and the plot is in sight: a window
  resized, or the density changed, while the map was hidden or shown.
- **The colours are tokens**, read when drawn and again on `geecs:theme`:
  the wavefront diverges `--trace-6` / `--rule` / `--trace-4` about zero
  (teal and ochre in every palette: two hues no palette makes red, since a
  red cell reads as an alarm, and that stay apart for a colour-blind
  viewer), the light runs `--rule` to `--trace-5`. The neutral is
  `--rule`, never the surface, so a cell at zero is still a cell.
- **The range** is this viewer's own, written nowhere: rescaled on every
  update (the wavefront symmetric about zero out to its largest magnitude,
  the light from 0 to its largest value), or with **Hold scale** the range
  last drawn, per view, until unticked (unticked on every load); a blank
  frame draws nothing and leaves the held range as it was. The
  viewer's zoom is kept across updates and between the two maps of one
  grid.
- **Under a map the spot field asks for no frame.** `wavefront_maps.js`
  marks the camera's box `data-frames-paused` and says so with a
  `geecs:frames` event on the document. `camera.js`, which owns the page's
  relay lease, then gives the theme's relay client no form
  (`frame_relay_client.js` `deviceView`: no form is the lease released, as
  for a hidden tab) and asks again on the event: released under a map,
  taken again, in the form the page wants by then, when Spot field is
  chosen. The image panel is out of sight meanwhile. The mark and the event
  are the Control Room's own, between these two scripts; the theme's client
  knows neither.
- **The chip beside the map** is the module's word for `count`, the
  analysis's frame counter: the arrays carry no counter of their own (the
  roles have no `fresh_by`: nothing monitors them), so a map of a stopped
  analysis is said to be `stale` there, never judged by the page.
- **Rules with rows**: `wavefront_maps_rules.js` (the grid held, the
  reshape and its refusals with their titles, what a view leaves blank and
  the blank frame's words, the two ranges and Hold, the axes, the heatmap
  with its descending y range and the single-lenslet case) in
  `test_wavefront_maps_rules_js.py`, which also runs `wavefront_maps.js`
  itself over a fake page (asked only while shown, the states, a blank
  frame then a fitted one, Hold across it, the grid held and let go,
  another region a new plot, the request's deadline against the route's,
  the resize, the pause and its event); the page with and without the
  lineouts section, the route's JSON through the rules, `camera_controls.js`
  without `#plots`, and `camera.js` over the theme's `deviceView` releasing
  the lease under a map, in `test_wavefront_maps.py`.

## The HASO page

`/device/haso/<name>` (`device_haso.html`, family kind `live_wavefront`): an
Imagine Optic HASO, with LIFT or without. **One sensor, two IOCs, two
prefixes**: the page's device is the live wavefront
(`GeecsLiveAnalysis/WAVEFRONT_CONTRACT.md`), and the sensor's camera is the
device its panel row's `camera` names.

- **The camera is another device of the page, never a second identity.**
  `GeecsDevicePage.other` reads it on the page's socket; its Acquisition
  group and readings are its own family's panel, read when the page is drawn
  as a screen's group widget is (`embedded`: a camera the module does not
  give is a pane with words, and the rest draws); every element of it sits
  under `data-of="camera"`. One `device_rail.js` serves both devices by its
  `for(el)` (a screen's way), and each writes through its own
  `device_writes.js`: the run lock, the bounds and the outcome words are the
  module's, as on every page. A run-locked control is drawn enabled, the
  camera page's rule, and a notice says a scan holds the sensor.
- **A map is asked alone, and sent only when it changed.** `/map?of=<role>`
  (`maps.py`), once a second while that map shows and the tab is visible,
  `If-None-Match` the one held. Its tag is the frame's id, its settings'
  revision **and** the analysis's time: LIFT asked twice about one frame,
  under new settings, leaves the first as it was. The shot and the settings a
  map is labelled with are its response's (`X-Map-Shot`, `X-Map-Revision`),
  never Hare's, which may be a frame ahead; "with earlier settings" and
  LIFT's numbers are judged by them. A read between a map's post and its id's
  carries the id before, until the next one a second later. `/arrays` has none of the maps (`read: never`): ten of them as JSON
  a second is tens of megabytes.
- **Never a wrong picture.** After a change of view, of Live / LIFT or a
  hidden tab, a map held is shown only once the IOC has been asked again; a
  map with no value in any cell is the pane's words (the light, else the
  IOC's `LastError_RBV`), a refusal the route's. While the analysis is stopped the last map
  stays with the module's `stale` beside it and a notice above.
- **Drawn in millimetres by `frame-viewer.js`**, the scale `plot.js`'s, the
  range and Hold `wavefront_maps_rules.js`'s (signed about zero, the light
  from zero); the lines through the chosen point are Plotly's. The maps
  share one zoom, live and LIFT alike, since both cover the sensor.
- **The pupil's box** is the four edge records, drawn while the pupil is on.
  A drag of an edge, a corner or (unzoomed) the box is the viewer's until
  release, then one list of the edges it holds that moved (another viewer may
  have moved the others meanwhile: they are not written), in hundredths of a
  millimetre and never past `width` / `height`; a cancelled gesture writes
  nothing; a refusal puts the box back. It is **not drawn on the raw
  spots**: the maps' grid does not span the camera's whole frame, and no
  record says where it starts.
- **The raw spots** are the camera host relay's frames (the overview, or
  full resolution when ticked), leased only while they show, with the
  relay frame's number and age beside them: an old one is "held frame",
  whatever the camera counts.
- **LIFT**: its state, how long this one has run beside how long the last
  took, and its choice named by the shot of its map. The viewer whose
  Compute was accepted is shown it when it is done; nobody else's view moves.
  A new result ends a run (`liftStep`): kept recomputing, the Idle between
  two lasts a millisecond and is not seen. A device
  that omits the `lift_` roles has none of it, in markup or script.
- **The notices** (`haso_rules.notices`) put the verdicts and the IOCs' own
  records into words: they decide no state of their own, say the light only
  of an analysis that is live, and claim nothing while a verdict is
  `unknown`.
- **Shared, and no recipe's.** The wavefront's settings are the IOC's, so
  every viewer's; the page says so. Nothing here reads or writes a recipe.
- **Rules with rows**: `test_haso_rules_js.py` (and `haso.js` itself over a
  fake page: the box written once on release, the tag, the pane, the lease),
  `test_maps.py`, `test_haso_page.py` (over GeecsCanopy's own module).

## The GRENOUILLE page

`/device/grenouille/<name>` (`device_grenouille.html`, family kind `live_frog`):
one instrument of three devices, any number of them with no code. The page's
device is the pulse, a GeecsLiveAnalysis instance on the trace's camera whose
recipe measures `frog_quick`; its two cameras are the devices its
panel row's `camera` (the trace, "Temporal") and `beam_camera` (the beam,
"Spatial") name, drawn and written as the HASO's one camera is (above), each
with its own outcome line.

- **One array, one shot.** The pulse, the spectrum and both traces are one
  record (`Curves_RBV`, role `curves`, through `/arrays`), read by the IOC's own
  `CurvesLayout_RBV` and by nothing else: an array the layout does not explain to
  its last value is drawn nowhere. It is asked until the one
  held names the newest frame by its own first two elements, the shot id and the count
  of frames analysed (an id comes again after a restart, and `/arrays` holds the last). It is some 8700 values: `/arrays` is enough at 1 Hz.
- **A frame with no pulse has no plot**: the pane says the measure's own reason
  (`Note_RBV`, a record with no shot: the first words seen since that frame was
  read), kept with it until the next one's curves are here. The same record on a
  frame with a pulse is the measure's doubt, a notice above the numbers.
- **The Retrieval box** (closed until asked) is the pulse's own rail group: the
  numbers of `frog_quick` its instance lets change while it runs (`live_measure`;
  `GeecsLiveAnalysis/PV_CONTRACT.md`, "Settings"), written through the module's
  route as any setpoint. One retrieval runs, so an edit is every viewer's and the
  archive's, and a notice stands while the IOC's `Edited_RBV` does. It does not
  outlive the program: **Save** opens the configurator's embedded editor on the
  recipe `Recipe_RBV` names, with `MeasureEdits_RBV` filled in (`embed.js`'s
  `edits`), so the check, the diff, the author and the commit are the
  configurator's and this page writes no file. Absent with no
  `GEECS_CONTROL_ROOM_CONFIG_EDITOR_URL`; that URL's service must list this
  page's origin in its CORS origins. The program reads the saved recipe at its
  next start.
- **The last shots are the sample's values** this page has seen
  (`live_analysis_rules.js`' `record`), never Hare's, which may be a frame ahead.
- **One relay lease**: the camera that shows. Its frame is the overview, whole;
  zoom and crosshairs are the camera's own page, linked in the header.
- **How the picture is drawn is the browser's alone**: the colour map, the scale and
  the levels (found in every frame, the default, or held) are kept for each camera
  apart from what its own page keeps, and reach no device. The two small traces
  stay at 0 to 1 in the theme's colours, so they compare.
- **It leads with the rms width** and judges nothing itself (the measure's doubts are its own): the FROG error is a number
  beside the two traces, and a pulse with two peaks can come back wrong at a
  low one. The page says an SHG FROG cannot tell the direction of time.
- **Rules with rows**: `test_grenouille_rules_js.py` (and `grenouille.js` itself
  over a fake page), `test_grenouille_page.py` (over GeecsCanopy's own module).

## The raw frame

For a camera with a frame relay, both the camera page's Raw mode and the
loop page's camera display request full sensor frames directly from the
host. Configure `GEECS_CONTROL_ROOM_FRAME_RELAYS` with the path to a JSON
object mapping exact camera registry names to browser-facing frame URLs
(e.g. `{"Cam1":"https://relay.example/frame/Cam1"}`). Map cameras offering overview, full, or both forms. Loop image panes require full frames. A relay refusal stays visible on the
page. The camera page opens on a 1 Hz peak-binned relay overview. Its first
frame supplies the 99.9th-percentile white level until a level is saved for
that camera and mode. An unmapped camera displays “image unavailable”. If an overview is refused, the operator can select Raw. The relay client manages visibility, backoff and lease release.

## The settables page

Every kind without a data component (a motor, a supply, a GEECS DB device)
is complete in `device.html` with no template of its own: a rail and a
readings strip drawn from a **panel**, one pane per axis behind the kit's
segmented axis selector for a per-axis family. The panel is the family's
`panel` when it has one; otherwise `device_pages.auto_panel` builds one from
the module's device route: every role with a `writePv` in role order in one
`Settings` group (four or more bits/enums among them: those in a `Switches`
grid group after the rest, or the whole group a grid when there is no
rest), every other monitored role a reading, nothing hidden. `drawn_panel`
trims either to the roles the device serves (`omit`, `labels` and the
policy's hazards already applied by the module's route): a group with none
left is dropped, a tweak is drawn only with all four of its roles (else each
is drawn by its own type), a button pair only with its role. Drawing is by
role type (_panel.html's `control`, the one control macro), a `tweak` as the
setpoint with `−` / step / `+` (the record moves by its step: the page never
computes the target), a `grid` group as compact cells. The family's
`actions` stay the module's write permissions; the page draws by role and
hint, and a role the device's `allow` does not grant is drawn disabled with
the module's word. A role's `text` and `units` come from the module's device
route (a DB device's from the DB through the gateway source); a value with no
units of its own shows the record's EGU from Hare. A setpoint is the
setpoint control (§ below: a field tracking the device's setpoint, a draft
kept until a write of it is accepted, the two values under it, `differs`);
a tweak's − / + while its step is a draft sends the step and then the press
as one list, stopped at the first refusal, so the record never steps by a
step the field no longer shows (`device_rules.tweakList`); a select, a
checkbox or a button writes when chosen (`device_rules.commitKey`,
`writeValue`).
**A per-axis family may mark roles `shared`**: the device's own records,
served by the module once with `axis: null` and `shared: true` (at
`<prefix><suffix>`, GEECS-Schemas' `role_pv`), beside each axis's. The
page draws them once, above the axis selector (`shared_panel`: the family
panel's groups, readings and trends of shared roles, with no `data-axis`,
so the rail reads and writes them with none; their alarm line is the
shared roles' alone, `alarmed(view, axis, shared)`), and each axis's in its
pane as before (`page_panel`). The family keeps a rail group and a trend to
one or the other (GEECS-Schemas refuses a mix), so the one panel trimmed
two ways draws every group exactly once. The role tables list the
device's own first, under no axis.

A feedback loop's family (`loop_contract`, the names of geecs-epics' loop
contract, per axis since ioc-loop 0.2.0) is a `feedback_loop` with a
panel, drawn by the loop page (§ "The loop page"), whose body is this
page's: the loop's own records once (the mode, UseCurrent, Accept and the
average on the rail; the mode the engine took, the state and its reason
first in the readings: a close the engine refuses is an accepted write
whose mode reads back Off), and a pane per axis (the target, the tuning,
the travel limits; the value, the error, the step and the actuator).
A loop is a panel device only (`{family: loop_contract, prefix: ...,
axes: [x, y]}`, the axes as the engine names them; no `ioc:`): it is no
registry device and no scan axis, since its setpoint serves no set
tolerance. Its `mode` settles by the mode taken, so a preset
restore writes it after the setpoint and the limits. The two limits are
separate restore rows, written one at a time in either order: the
engine takes a limit even where it crosses the other (restoring a range
disjoint from the live one crosses on the way in one direction or the
other, whatever the fixed order) and refuses to close while they are
crossed, so the family needs no ordering of them.
A family's panel may name **trends** (§ "The trends" below): the
loop's value beside its setpoint and its last full average, its averaged error, and its actuator's
readback beside the last target. A live image beside a loop is the loop page's, never this
page's.

A device is classified by its roster `source` first: a gateway device's
family is its DB device type, never looked up as a family file, even when
it is spelled like one.

### The loop page

`/device/loop/<name>` (`device_loop.html`, kind `feedback_loop`): the
maintainer's rulings of 2026-12-09, that an operator sees the whole chain
of a stabilization on one page, that the page is this server's and not an
application of its own, and that it fits the window with nothing below
the fold: the picture on the left, what the operator is doing in tabs on
the right.

- **The layout is the page's own, the controls are the panel's.** Across
  the top: the mode (three buttons) and the loop's words (mode taken,
  state, reason, why). Left: the camera's frame where the loop's panel row
  names a `camera`, else every trend. Right, tabs: **Operate** (the error
  large, position / target / error of the last average with an axis a
  column, use current, accept, the family's first trend) and
  **Controller** (gain, deadband, largest step, the limits, the actuator,
  the samples averaged, the counters, the other trends). Each control is
  `_panel.html`'s `control` and each reading a `[data-ro]`, inside
  `#settables`, so `device_rail.js` fills, enables and writes them as on
  every device page: the page adds no write path. The rows name the loop
  contract's roles; a role a device lacks (a row's `omit`) is not drawn,
  control or reading, and the page draws the rest. Every reading carries
  the module's word beside it (shown when it is not `live`), and one line
  under the loop's words lists every role the module calls an error, an
  axis's included. Every role is still in the table under the page.
- `loop_page.js` is the tabs (the viewer's choice, kept per device in
  sessionStorage), the grid's height (what is left of the window, taken
  again whenever what is above it changes height), and the one window
  choice passed to every trend section (a section an axis: one read for
  that axis's plots; with a picture the Operate and Controller tabs each
  hold one, so an axis is read twice).
- **The frame is the camera's raw one**, requested from the camera host at up to 2 Hz and drawn **untransformed**: a loop on
  a live analysis measures raw pixels, so the frame and its marks share
  the driver's coordinates. Never the MJPEG, never a crosshair, an ROI or
  a statistic of the camera's chain: a stabilization reads the raw frame
  and its own analysis only.
- **The marks are the loop's own roles**, from Hare like every value:
  `value` (the measured position) and `setpoint_applied` (the target) on
  the loop's first two axes, which the row's `camera` makes the frame's x
  and y (GEECS-Schemas refuses a camera on a loop of fewer). A value is
  its pixel's centre. A mark off the frame is said, never drawn at its
  edge. The engine posts a value on every frame, used or not (a no-beam
  frame's is the background's centre of mass), so the loop's own `reason`
  decides: under `NoBeam`, `NoFrames` or `Invalid` no measured mark is
  drawn and the note says the word. A value whose unit is not pixels (a
  calibrated signal) draws no marks. An **Off** loop judges no frame (its
  reason stays `None`) and still posts its value: the cross is drawn,
  since an operator reads the position before closing, and the note and
  the hint say the value is not judged. The page computes nothing from the
  image and writes nothing from the frame.
- **The picture is not the frame a mark was measured on**: it is the
  camera's newest raw frame at most twice a second, the mark the loop's
  newest value. The chip counts from when this page last saw the frame
  change, never the frame's own age (a page opened on a stopped camera
  says "frame held"). A failing ask waits a second longer, as the camera
  page's does.
- **A `camera` that is no registry camera** (`catalogue`'s kind) is said
  on the page, which then asks for no frame.
- **The page is outside the data path** (geecs-epics decision 24):
  nothing it reads feeds the loop (the Measurement tab shows the
  analysis's sample, for display only), and every rule that keeps a
  closed loop safe is the loop's own. A page that is closed changes
  nothing a loop does.
- `loop_frame` (device_pages.py) reads the row; `loop_frame.js` polls,
  stretches the levels on every frame and draws, with the camera page's
  own pieces (the frame relay client, camera_rules.js's histogram, auto levels, grey
  map, `paint` and fit: one ask and one paint for both pages); `loop_rules.js` holds the rules
  (where a mark goes, the note, the chip), each with a row in
  `test_loop_rules_js.py`.
- **The Measurement tab** is drawn where the loop's panel row names an
  `analysis` (`device_pages.loop_analysis`; the device files guarantee a
  live analysis of the same file). It is the analysis's page in small,
  read only: the frame last analysed and its flags, the values by the
  IOC's own names (this server's `/api/devices/<analysis>/sample`, asked
  while the tab is shown, and until its first answer shown or not: the
  answer names the stream's source), the readings the analysis's family lists,
  the steps running, and a link to its page. A second device on a device
  page is `GeecsDevicePage.other(name)` (device.js): its own poll of the
  module's device route, its records on the page's one socket. The tab's
  readings carry `data-an`, never `data-ro` or `data-role`: device_rail.js
  fills and writes this page from the loop, and the two devices share role
  names (`steps`). No write goes to the analysis from this page.
- **The recipe's ROI on the frame** is what the steps running crop the
  raw frame to: the `roi` steps in sample indices, each inside the one
  before (`loop_rules.js` `roi`, `roiRect`; rows then columns, half-open).
  The page derives it, so it draws only what it is sure of: every step
  before a crop must be one `loop_rules.js` lists as keeping the frame's
  geometry (`KEEPS`: a step GEECS-Analysis adds is not on it until it is
  put there), and there is no box when the steps are unread or cut, when
  a crop's bounds are physical, or when the analysis's stream is known to
  come from a device other than the row's `camera` (the sample route's
  `source`), which the tab says. While the module does not answer for
  the analysis the last crop is held 20 s, then dropped.
- Not drawn yet: what the analysis did to the frame, and its settings
  (the steps write stays off every page until the analysis IOC has access
  security). A sensor that is
  no camera (a wavefront sensor, a scope) has no picture here yet: its
  loop page has the trends on the left.

### The trends

The maintainer's ruling of 2026-11-18, on the loop's page: "it's not
displaying any history of RoC or stage position; that's extremely useful
for operators". A family's `panel` may name `trends` (GEECS-Schemas
`PanelTrend`: a title and one to four monitored numeric roles), and the
settables page draws each as a time plot under the readings
(`_panel.html`'s `trends`, `trend.js`, `trend_rules.js`), one line per role
named by the role's label, the y axis the roles' unit when they share one
(the family's, else the record's EGU from Hare), x the wall clock.
`device_pages.drawn_trends` trims each to the roles the device serves, and
a trend with none left is not drawn. Only `device.html` draws them: the
camera and trace pages fill the pane themselves, and a screen's `group`
widget draws no trend.

- **The past is Vole's, the present is Hare's.** When the plots are first
  shown (an axis pane hidden at load reads when it is picked, never
  before), and on each window choice, the page asks this server once:
  `GET /api/devices/{name}/trends?seconds=[&axis=]` (`trends.py`), which
  resolves the device by the module's device route, takes the trend roles'
  PVs from it (never derived, never from the request: the route cannot be
  made to subscribe a PV the family's panel does not trend), and for each
  subscribes it in Vole (`POST /vole/v1/pvs/subscribe/{pv}`) and reads its
  window (`GET /vole/v1/pvs/{pv}?from=&to=&maxPoints=`, `MAX_POINTS` 4000)
  with this process's **read** key (`VoleClient`, beside `ModuleClient`;
  `VOLE_TIMEOUT_S` 3 s for each of the two phases, the roles
  concurrently; any 2xx is an answer, and the history is read whatever the
  subscribe said, its failure reported only where there is no history). It
  is this server's call, not the browser's, because Vole's times are
  integer nanoseconds (the route answers in milliseconds), the answer's
  `now` (stamped when the answer is built, after Vole's calls) is the one
  clock the page draws by (neither a viewer's own clock nor a slow Vole
  shifts the plot), and a cross-origin `fetch` would need Canopy to allow
  it where Hare's socket does not. Each line is then extended from the
  frames the page is already sent (`GeecsDevicePage.frame`, Hare's one
  socket: no second stream), stamped by the record's own `tsNs`.
- **Vole as observed** (2026-11-18, against Canopy at the fleet's pin; the
  code relies on each, and `trends.py`'s docstring keeps the list): a
  repeated subscribe answers 200; the value held on entering the window
  comes back as a first sample stamped exactly at `from`, so a buffered PV
  never answers empty and an empty answer means "not buffered until now";
  `maxPoints` thins to that many real samples spread over the window
  (never averages), so a busy PV's past is a thinned one; `severity` is a
  word (`NO_ALARM`, `INVALID`).
- **Vole silent is words, never an error.** The route answers 200 with a
  `state` per role: `history`, `starting` (subscribed and read, nothing
  yet: Vole has only now begun to buffer it) or `failed` (with `why`). The
  one line under the window choice (`historyNote`) says which: "Canopy's
  buffer has only now begun keeping …" apart from "no earlier history
  (why)", "reading the history" from a window click until its answer, and
  after a failed later read "could not be read again … the past drawn is
  the earlier read's" (a past once drawn is kept, `kept`, and is never
  said to be missing). A fault in `trend.js` never reaches the rail or the
  readings (a frame, a redraw, a click and the read each catch; Plotly is
  loaded only when the panel has trends). 404: the device serves no trend
  role; the module's own refusals and silence keep `device_pages.unread`'s
  statuses.
- **What a line is.** The values the page was sent (its past as Vole kept
  it, thinned there when busy), each held until the next (Plotly's `hv`: a
  monitored record posts on change, so a straight line between two posts
  would draw a ramp nobody measured) and, while the newest live point is a
  value, carried to now. A gap, never a zero and never bridged: a `null`
  or non-finite value, an INVALID record, a frame that does not say it is
  connected (`!frame.connected`, the page's reading of a frame), the
  socket down (a frame arriving after it with the record's old stamp is
  drawn when it arrived, so the gap keeps its width). The page never
  computes: no average, no rate, no fit, no error band, no alarm line; a
  derived quantity worth a trend is a record the IOC serves and a role the
  family names.
- **The window** (10 s, 30 s, 2 min, 10 min, 1 h: `device_pages.WINDOWS_S`,
  10 min on load) is the viewer's own, written nowhere; the x axis is that
  window ending now, fixed, redrawn each second (five times a second for a
  window of 30 s or less, to watch a fast loop work); y is the viewer's to
  zoom.
- **Bounded, and never silently short.** The live buffer alone is bounded
  (`trim`): a point older than the longest window goes (it is never drawn
  again; the newest such stays, the value held on entering), then past
  `CAP` (20000 per role) the oldest go. The history is never cut to make
  room. Where the cap took live points newer than the history's end
  (`hole`), a gap closes the history (its last value is never held across
  a stretch the page no longer holds) and the page reads the history again,
  at most every 30 s; a failed re-read says so in the note. Each line is
  thinned to four points per pixel column (first, lowest, highest, last):
  a second per-column pass beside `trace_rules.decimate`, kept apart
  because a held line needs each column's first and last, which min/max
  alone drops.
- **Deploy order.** A monitored role the engine does not serve reads
  unreachable, which makes the device's word `unknown` and hands the
  archiver a PV that never connects. So a family role new to a contract
  (the loop's `actuator`, `Actuator_RBV`) deploys after the engine release
  that serves it, or the instance's panel row carries `omit: [actuator]`
  until then.
- **Rules with rows**: `trend_rules.js` in `test_trend_rules_js.py` (which
  also runs `trend.js` itself over a fake page: the history, the live
  extension, a dropped socket, a window choice pending and a failed
  re-read, a hidden pane, the cap's gap and re-read, Vole silent, a
  throwing Plotly); the route and the template in `test_trends.py` over a
  stubbed Vole.

The camera page draws its family's panel with the same macros
(acquisition with acquire's Stop / Start, the analysis ROI; the readings
strip), filled and written by this rail through `camera.js`'s writes (one
list at a time for the page, shared with the image's drags). Three blocks
stay the camera's own: the camera ROI, one draft of four fields applied
behind its dialog because it changes what scans save (its fields carry
`data-roi-role`, never `data-role`, so the rail does not bind them); the
crosshairs (#1589), one group for each the device serves (every n with a
`crosshair<n>_x` role; camera.js reads the groups drawn), every `crosshair<n>_*` role left off
the rail through the `rail` macro's `skip` (shown, name, x, y and shape
are the rail's controls relabelled; the radii, half OVER1's `SizeX` /
`SizeY`, and one colour picker writing Red / Green / Blue as one list are
`camera_controls.js`'s, `data-radius-role` / `data-colour`); and the
display (this viewer's colour map, GEECSplotter's two LabVIEW tables
among them, copied from GEECS-Data-Utils' `io/colour_tables.py` and held
equal by a test; NI Vision's Binary palette, `NI_BINARY`, the IMAQ Vision
Concepts Manual's Table 2-1, a stepped map over the 8-bit display level;
and levels). Its rail is compact (`data-compact`): set
and now on one line, and out of sight (kept for a screen reader) until
they have disagreed for half a second (`device_rules.js`'s `disagree`, by
the setpoint's tolerance through the one comparison `mark` uses, a tolerance
not known judging nothing, and `heldApart`; the field's `apart`), no dot, each word visually hidden but read, and a
field's label (a reading's) struck through while any value it shows wears
a kit state other than `ok` (`device_rules.js`'s `deadField` on the
module's words, never a timeout of the page's), the words in its
tooltip; `differs` stays. Every rail group and the readings strip fold
(the kit's `details.fold`, open at load: the `rail` macro's `fold`, which
also writes `data-title`), one Collapse all / Expand all in the device's header (`device.html`'s
`header_tools` block) for them all, the image box the frame's shape (camera.js's `hug`: aspect ratio and width under camera.css's height cap; at 1:1, `native`, the image's own size plus the fit margin, `nativeBox`, the panel and page scrolling), and
Pop out opening the page with `?window=1` in a small window
(`base.html`'s `body_class` block: `popout`, the top bar, the picker and
the role tables out of sight, every fold but Acquisition closed; it writes
under the shared operator name, `device_writes.js` following the main
page's changes through the `storage` event; the zoom buttons never move
its window, only the operator and its Fit window do: shown there alone, it
uses one resize request to fit the image at its current zoom; after 1:1, or Fit window from a zoomed or panned view, the image stays centred at that zoom as the window changes (camera.js's `sizedAt`), until a pan, a wheel zoom, Fit or Hide controls. The rail width and
header height stay fixed. Full screen (F) expands the image alone. Hide
controls (H; `image-only` on <body>, never remembered) leaves the image
alone filling the window. The image's edge (a layer above the canvas) and
a kit chip of its words then carry its state (`camera_rules.js`'s
`imageEdge`, `{state, why}`: failed on the page's no-frame panel, the camera
failed or a role in alarm, as the header shows them; degraded with no frame,
a held frame or a clock ahead (`frameAgeWords`, whose `HELD_S` and
`CLOCK_AHEAD_S` the camera panel viewer shares), an unknown age, or a camera not ok;
judged with the frame rate). The mode is view-only: lineout clicks
are ignored, and the crosshairs and the analysis ROI are drawn but never
dragged (a refusal could not be shown). The way back (H, Esc, or Show controls on the image panel, outside
the image box so its clicks never reach the image) takes the focus back to
Hide controls. A wavefront page's typed `?window=1` keeps its view picker
(its Pop out button points at the camera route). The kit's
five group hues distinguish control groups across all themes. The group hues and the pop-out's one open group (Acquisition) key on the
family's group titles (`data-title`): a family that renames a group gets the
muted hue and a closed group, nothing worse. Every other panel page keeps the dot and word. The rail skips a group without `data-roles` (a page's own group
beside the panel's). The rail-and-pane grid (class `camera`) and the
readings strip are `device.css`'s; `camera.css` is the camera page's alone.
The screen renderer draws its controls with this rail too, and a `group`
widget draws one of these panels' groups whole (§ "Rules that hold here"). Every key and mouse action is in the user doc's camera table; each key is also in its button's `title` and `aria-keyshortcuts` (pinned by `test_device_pages.py`), the zoom's mouse actions in the zoom readout's `title`.

## The setpoint control

The maintainer's rulings of 2026-11-06, from his operators' request to set a
value and see it read back in the same interface (our LabVIEW GUIs do not
track a setpoint: never cite them as precedent). One control: `_panel.html`'s
`control` for a `setpoint` and `device_rail.js`'s `setpoint()`, its rules in
`device_rules.js` with rows in `test_device_rules_js.py` and, over
GeecsCanopy's own module, in `test_module_contract.py`.

- **The field tracks the device's setpoint** whenever it holds no draft
  and is not focused (a value landing under the caret, a DB device's
  measured value at 5 Hz, would be typed into and written). The setpoint is the
  role's **write record**, the module's `writePv`, read over Hare
  (`GeecsDevicePage.target`: watched on first ask, judged as a bare PV, since
  the module judges the role's own record): areaDetector's `X` beside the
  `X_RBV` the role reads, the motor's `.VAL`, a supply's `current:SP`
  (`device_rules.sources`). No family declares a setpoint record of its own:
  the route already names it, a role keeps the meaning the archiver, presets
  and Squirrel read, and a DB device needs no per-device data. One
  exception: a DB device's write record is the gateway's `:SP`, the last put
  the gateway forwarded (0 or empty until the first since the gateway
  started; it never reads the device), so its field tracks the device's
  value. Drop the exception if the gateway ever seeds `:SP` from the device.
- **Both values beside the field where they are distinct records**: `set`
  the setpoint record, `now` the measured one (the family's `readback`, else
  the role's own record), each with its word; `now` alone where the two are
  one record (a motor's speed).
- **The draft** (a number or text field once typed in, marked) writes on
  Enter, never as typed, so an arrow key or a spinner click on a motor's
  target never sends a move; Esc drops it. It survives a blur, a refusal, an
  unsent write (no operator, the hazard not confirmed, another write in
  flight) and a value that is no number, and clears only when a write of it
  is accepted (`device_rules.accepted`, the one test of the module's answer,
  which `device_writes.js` stops on; `device_rules.keepsDraft`): one rule for
  a field's Enter and a tweak's step. The field is disabled while its write
  runs, so a kept draft is focused again after, for Esc or a fix, unless
  focus went elsewhere meanwhile (the operator's name, asked for).
- **`differs`, after a write settles.** An accepted write of a setpoint (or
  its tweak's press) arms the field; the mark is judged `SETTLE_MS` (1 s)
  after the acceptance and, for a setpoint with `settled_by` (the motor's
  `dmov`), only while that done flag reads 1 (`device_rules.mark`); it stands
  while the measured value is outside the tolerance of the setpoint and
  clears, disarming, when they agree (`device_rules.disarms`: verified
  agreement, or nothing to judge). While the module is silent (a failed
  device poll: no route entry) the mark is hidden and the field stays armed
  (`device_rules.settleMark`), so the mark returns with the route; pinned by
  running `device_rail.js` itself over a fake page in
  `test_device_rules_js.py`. The tolerance, in order (`device_rules.tolerance`):
  the role's `tolerance` number (the page's own family's, `data-tol`; else
  the module's route's: a DB device's DB `tolerance`, its set-convergence
  criterion, which GeecsCanopy's gateway source puts on the role), else its
  `tolerance_by` role's value read over Hare (the motor's `rdbd`, the
  record's own retry deadband; a native supply's `current_tol`, its IOC's
  constant `current:TOL`, geecs-epics decision 21, read `once` so the module
  never judges it and an IOC not yet serving it leaves the device's word
  alone), else one unit in the last digit of the measured record's
  precision (Hare's meta), else exact (a whole number, or no precision). A
  family role is a number or a link, never both, so a native device has one
  candidate; only a page and an image installed from different families
  could offer two, and the number wins. A `tolerance_by` role is a
  tolerance only while connected, not INVALID and above zero: unread,
  unserved, INVALID (an IOC's `:TOL` serves a missing value as 0 INVALID),
  zero or negative is **no tolerance**, never exact and never the
  precision: the mark waits, judges nothing, and the field stays armed
  (pinned by running `device_rail.js` over a fake supply in
  `test_device_rules_js.py`). The page judges its own writes only: another client's
  write, or one made before the page loaded, arms nothing; a reload disarms.

## The trace

The trace page (`/device/trace/<name>`, family kind `array_detector`) binds
by data shape, never by model: one page for every array over a calibrated
axis (the PicoScope's `scope_contract`, `[channels, samples]` over its time
axis; the spectrometer's `spectrometer_contract`, two `[pixels]` spectra
over `Wavelength_RBV`, the raw `spectrum` (`ARR`) and the
background-subtracted `processed` (`PROC:ARR`), no `channels_by`). What differs per hardware is the family file's: the
rail's groups and the readings strip are its `panel`, drawn as the
settables page draws it (§ above; a role in the panel's `buttons`, a
two-state one such as an acquire, a pair of buttons writing 0 and 1 with
the one the role reads `aria-pressed`), the axis is
the role with `axis_of`, the y arrays the ones it names, in its order
(`traces.trace_roles`, the one reading of that rule, for the route and the
template; the template drops an array the device omits). With several, the
page's Show toggle picks one (`trace_rules.shownY`): the viewer's pick, else
the first whose panel `show_while` role reads 1 (the spectrometer's
`processed` while `background_enable` is on), else the first. A switch
starts the average afresh, asks with no `ETag`, drops an answer still in
flight for the last array, and hides the plot (`visibility`, so the
viewer's window survives) until the new array's first capture: the last
array is never left drawn under the new one's toggle and chip (pinned by
running `trace.js` itself over a fake page in `test_trace_rules_js.py`). A group whose roles
are all `ch_<x>_…` is hidden while `ch_<x>_present` reads 0 (and its
readings with it); unknown keeps it shown. Controls are filled, enabled and
written exactly as the camera's (`camera_rules.control`, the module's put
route, sent once, a `confirm: hazard` role behind the dialog).

`GET /api/devices/{name}/trace` (`traces.py`) and `trace_rules.js` are one
contract, pinned by `tests/test_traces.py` and `tests/test_trace_rules_js.py`
(the route's own bytes decoded under node):

- **200**: float32 little-endian, gzip framed (`zlib.compressobj(1, wbits=31)`,
  as the other binary responses): the axis (`samples` values), then the y array as the IOC
  lays it out, `channels × samples`, channels fastest (a disabled channel
  NaN); headers `X-Trace-Channels`, `X-Trace-Samples`, `X-Trace-Tag` = the
  quoted counter, `ETag` the same. **304** on a matching `If-None-Match`.
  **404** when the family names no axis or no `fresh_by` for its array,
  `?y=` (default: the axis' first array) names an array the axis does not
  draw (`the axis wavelength draws no array 'x': it draws spectrum,
  processed`), or the module names no such role; **503** with words: the counter or the
  array unreadable, `shape disagrees: <n> values for <c> channels`, the axis
  unreadable or `has <m> values for <s> samples`.
- **Reads**: one in flight per device and array, held `TRACE_HOLD_S` (0.5 s), shared.
  The counter first (equal to the held tag: the held trace, one scalar
  read); else the array asked `DBR_FLOAT` and the channel count in one
  batch, the counter again (a mismatch reads the batch once more, tagged by
  the second). The axis is read with the first trace and again only when
  its length is not the trace's, its first two values moved (a two-value
  probe per new capture: a new interval or pre-trigger moves them; a whole
  axis would be a third of a 2 × 100 k capture's bytes) or it is older than
  `AXIS_EVERY_S` (10 s); arrays over one axis share it. The counter is the y array's `fresh_by`, the
  producing plugin's own (`ARR:ArrayCounter_RBV` for the scope and the raw
  spectrum, `PROC:ARR:ArrayCounter_RBV` for the processed one): the
  driver's posts before `ARR` publishes, so a trace tagged by it could hold
  the previous capture under a fresh tag.
- **The page**: polls at 2 Hz while visible, `If-None-Match` the last
  `ETag`, 304 is nothing new; the chip is the counter role's word; the
  scale, the window and the average (the last N captures of one shape and
  one axis, a tag counted once, finite values only) are the viewer's,
  written nowhere. What the route serves is unchanged by how the page
  draws: the plot is **Plotly through the theme's template**
  (`GeecsWebTheme/CLAUDE.md` § "Line plots are Plotly"; the bundle and
  `plot.js` from `/theme`), one trace per channel in channel order (an off
  channel one null point named `<x> off`, so trace *i* keeps
  `--trace-(i+1)`), each decimated to two points per pixel column of the
  plot (`plotData` over `decimate`; on a log scale a column's positive
  extrema only), `Plotly.react` on each new capture with `uirevision` (the
  viewer's zoom and legend toggles survive captures; x's revision is the
  capture's shape, y's the scale). The window is Plotly's x range: a box
  zoom or pan (`windowFromRelayout`) re-decimates inside it; autoscale,
  reset or a double-click is the whole trace. Axis titles carry the
  family's units; SI prefixes on ticks and in the hover for base SI units
  only (the theme's `GeecsPlot.axisFormat`: s, V, A, Hz, m, W), every other unit plain (the
  first cut prefixed every unit and a wavelength axis read "knm"). The
  cartesian bundle has no `scattergl`; decimation is why SVG `scatter`
  holds a 2 × 100 k capture at 2 Hz.

The benches are `scripts/scope_soft_ioc.py` (caproto through `uvx`, loopback,
every role of the scope contract, a synthetic `[3, samples]` capture at
1 Hz, the counters in the IOC's order; channel C disabled, D absent) and
`scripts/spectrometer_soft_ioc.py` (every role of the spectrometer
contract, a 2048-pixel spectrum over a wavelength polynomial at 1 Hz, the
chain's background path: `PROC:SaveBackground` holds the spectrum as if
the light were blocked (its dark pattern and noise), `PROC:EnableBackground`
subtracts it into `PROC:ARR`, STAT1 over the result): loopback benches
for this page that need no IOC stack; geecs-epics' own simulators (its
`sim/`) cover the IOCs.

## The live analysis

The live-analysis page (`/device/live_analysis/<name>`, family kind
`live_analysis`, GEECS-Schemas' `live_analysis.json`) is a view of one
GeecsLiveAnalysis soft IOC (`GeecsLiveAnalysis/PV_CONTRACT.md`), read
only: the family has no writable role, so the page has no rail, and the
IOC's `Steps` put and `Revert` stay off it until the IOC has access
security.

- **The registry never describes an output.** The family names the
  records every instance serves; no recipe-specific record is a role and
  no panel entry carries an output's shape. The values are discovered
  from the IOC: `GET /api/devices/{name}/sample` (`samples.py`) reads
  `Sample_RBV` (role `sample`, `read: never`: never the module's, never in
  `/arrays`) with its record's stamp (the frame's: `TSE=-2`),
  `SampleLayout_RBV` and `Stream_RBV` in one batch at the PVs the module's
  device route names, held `SAMPLE_HOLD_S` (0.5 s) and shared; 404 when
  the module names one of the three roles not, 503 with words when the
  sample or its names cannot be read. JSON: `names`, `values` (NaN as
  `null`), `stamp`, `stream`, `source`. The layout is append-only, so a
  name and a value pair by index and either list may be the longer
  (`live_analysis_rules.readings`: an unnamed element is `element <i>`).
- **Elements 0 and 1 are the frame's** id and flags, in the values' header
  (the flags as the contract names its bits, `flagWords`: the IOC's words,
  never a verdict); every later element is a tile with its value and a
  Plotly trend of the frames the page has polled (`record`: one point per
  new id and stamp, a `null` a gap, a new layout starts afresh, `CAP`
  points; x the frame's stamp). The page polls at 2 Hz, so a faster
  analysis is sampled; the history is the archiver's. A processed image or
  trace from a live analysis, when the IOC publishes one, is a layout on
  this page kind, raw (the source camera's own stream) beside it.
- **The source** is the roster device whose `prefix` (the module's roster
  carries each device's) begins the stream PV, the longest, never the
  analysis itself (`samples.source_of`), linked to its page by its kind
  word; none, or an older module whose roster has no `prefix`: the stream
  alone, never an error. The roster is read at most every `ROUTE_TTL_S`.
- **The readings strip** is the family's `panel` (health, then the
  recipe, core and applied identity, `edited`'s `File` / `Edited`), drawn
  by `device_rail.js`; `steps` (`Steps_RBV`, monitored over Hare) is shown
  folded, one step a line (`stepsText`). The analysed counter's word is the
  values' chip. The module judges `received` and `analysed` as counters, so
  a stopped stream makes the device `stale`.
- **Its registry entry** is a `panel_devices.yaml` row alone (no scan
  binds it): `{family: live_analysis, prefix: <the IOC's own prefix>}`.
  `prefix` is the instance config's (the default `<experiment>:<device>:`
  from the row's name need not match it), and **no `ioc:`**: a
  GeecsLiveAnalysis IOC serves no devIocStats heartbeat, so a named IOC's
  heartbeat never connects, the module reads the device `unreachable` and
  the archiver gains a PV that never connects.
- **The sample before the first frame** (the IOC's `PINI` NaN sample) has
  no frame: its id is null, and its record time is 0, which CA delivers as
  the EPICS epoch; the route serves that stamp as `null` (`EPICS_EPOCH_S`)
  and `frameKey` keys no sample without an id, so it is never a point.
- **Rules with rows**: `live_analysis_rules.js` in
  `test_live_analysis_rules_js.py`; the route, `source_of` and the page in
  `test_live_analysis.py`; the page and route over GeecsCanopy's own module
  (the roster's `prefix`) in `test_module_contract.py`.

## Settings

| Key | Meaning |
|---|---|
| `GEECS_CONTROL_ROOM_FRAME_RELAYS` | JSON file mapping a camera to its relay's browser-facing frame URL (§ "The raw frame"); unset: camera and loop image panes show “image unavailable” |
| `GEECS_CONTROL_ROOM_EXPERIMENT` | the experiment (unset: `GEECS_EXPERIMENT`) |
| `GEECS_CONTROL_ROOM_CONFIGS_ROOT` | the configs repo root (unset: `GEECS_CONFIGS_ROOT`) |
| `GEECS_CONTROL_ROOM_CANOPY_URL` | Canopy as this process reaches it |
| `GEECS_CONTROL_ROOM_CANOPY_BROWSER_URL` | Canopy as the browser reaches it (the front door's `/canopy`), and the base of a Screen IR screen's link (`<url>/screens/operator.html`); unset: the above |
| `GEECS_CONTROL_ROOM_READ_KEY` | the display's Canopy read key (secret) |
| `GEECS_CONTROL_ROOM_BIND`, `_PORT` | where it listens (127.0.0.1, 8700) |
| `GEECS_CONTROL_ROOM_HOME_FILE` | the facility's home file (`README.md`, "The home file"), read at start; unset: the home shows this experiment alone |
| `GEECS_CONTROL_ROOM_SCANNER_URL` | the scanner as this process reaches it (the run on the home); unset: no run state |
| `GEECS_CONTROL_ROOM_SCANNER_BROWSER_URL` | the scanner link as the browser reaches it; unset: the above |
| `GEECS_CONTROL_ROOM_PORTAL_URL`, `_LOGBOOK_URL`, `_CONFIG_EDITOR_URL`, `_TRANSPORT_URL` | the home's links (browser URLs); unset: a disabled entry. The config editor's is the configurator's home: its entry opens on this experiment, and the operator screens' Edit the list and a screen's Edit screen open `home.yaml` and the screen's file there (`Settings.editor_url`: links only, never its API from this process; the camera panels page's browser loads its `embed.js` and saves through it, which runs on this origin and so is trusted as the setting is) |

## Testing

`poetry run pytest tests -q`: the module is stubbed with httpx's
`MockTransport`; `test_images.py` drives the camera plot arrays over a fake CA.
`test_frame_relay_client.py` exercises the browser relay client. The page scripts run under node (skipped without it; no
npm, no jsdom): `test_hare_js.py` with a fake socket, `test_poller_js.py`
with a fake fetch, and `test_screen_rules_js.py` / `test_presets_rules_js.py` /
 `test_device_rules_js.py` / `test_camera_rules_js.py` / `test_trend_rules_js.py` as tables, one row per rule (`tests/_node.py` is the harness);
`test_screen_rail_js.py` runs the real `device_rail.js` and `device_writes.js` over a fake screen (a widget's `confirm` note asks before any put, the pair's values and enum words, a select narrowed to a family role's choices, a bare PV's field disabled, an unsent choice going back) and the real `screen.js` over a fake page (a widget's `precision` shown as `digits`, never the record's precision the settle is judged by; the rail filling a readout's units from Hare, whose placeholder `test_screens.py` pins in the template). A rule a
page needs goes in a `*_rules.js` file with a row here; the page script
keeps the DOM work only.

`test_module_contract.py` is the cross-service contract: GeecsCanopy's own
module (`geecs_canopy.testing.make_env`: its routes over a fake Hare) mounted
at `/geecs` behind `ModuleClient`, driven through this app's routes. It pins
the fields the pages read (a role's `role`, `axis`, `pv`, `read`, `writable`,
`verdict`, and for the camera `label` and `locked`; the image and arrays read
at the PVs the module names; the put envelope's `outcome`, `code`, `journalId`, `detail`; a
journal row's fields) and the home's device list, `unread` and `words` (a camera, a
bench scope, a bench spectrometer). geecs-canopy is a
dev-only dependency; `geecs_control_room` never imports it.

`test_scanner_contract.py` is the home's run state: GeecsScanner's own app over its
demo manager (stepped by hand) behind the scanner client, driven through
`/api/state`. It pins what the home reads of `/api/status`
(`run_word`, `run_kit`; `connected`, `re_state` for the fallback) and `/api/progress` (`scan_number`, `shots_done`,
`planned_total`, `state`). geecs-scanner is in the optional `contract`
group (`poetry install --with dev,contract`): without it the test skips, and
CI and `scripts/check.sh` fail on that skip.
