# GEECS-DataPortal — Developer Context for Claude

The scan-browsing web service — read-only except explicit analysis runs
(0.16.0): a zero-install browser view over the Tiled catalog (and, from
phase 4, the data share's image files) for anyone on the lab network.
**The architecture rules below are the spec** — read them before
extending this package.

## Architecture rules

- **Read-only, except explicit analysis runs, sending a plot (or a scan
  type's plots) to the logbook, and the Plot tab's settings sets** (charter amendments: owner
  rulings 2026-09-01 and 2026-09-15; the settings sets are the author's,
  2026-10-28, for the maintainer to confirm — below, "Open, for the
  maintainer").
  The portal itself has no write verbs: no annotations.  Three
  exceptions, all explicit opt-ins; the third, the settings sets, writes
  JSON files into the settings folder only (below, "The Plot tab"): the
  unit's state directory, never the data share and never the checkout.  (A MOUNTED scan logbook was another,
  0.22–0.26: a router at `/log` behind a `log` extra.  Since
  GeecsLogbook 0.10.0 it is **its own service** on port 8400 and this
  package only reaches it over HTTP — `--logbook-url` is the base the
  run page's "log" link is built from and the plot send posts to
  (`tests/test_logbook_link.py`, `tests/test_logbook_send.py`); `/log`
  on the portal is nobody's route.  The analysis config editor, a
  `/configs` router behind `--config-editor` that wrote YAML into the
  share's checkout, was another, 0.21 until the configurator arc's slice
  6: the analysis documents are saved by the configurator now, and this
  portal only checks and previews them, below.)  The **preview** of an
  unsaved recipe (`POST /api/analysis/preview`, the run page's embedded
  editor) renders it on a shot through
  `geecs_portal.processing.render_document_as_run` — ScanAnalysis'
  `core_preview.preview_frame`, the analysis sink's own per-frame call
  (`single` with the document's `figure` block, frame inputs resolved
  under the scan), cropped tight like the sink's PNGs, so the pane shows
  the product file a run would write; no portal palette or window reaches
  it (pinned byte-for-byte against that seam). Its **summaries**
  (`POST /api/analysis/preview/summary`, `render_summary_as_run` →
  `core_preview.preview_summary`) draw each summary over the scan's first
  shots (`params.shots`, at most 8 — never a whole scan on the shared
  host), one panel per shot. A document the core declines at compilation
  is a 400 naming the reason, in every view (the legacy ImageAnalysis
  fallback was retired in #1039). A preview writes nothing.
  The Images page's processing preview (its big view, on a shot:
  `image.png?processing=`, the choices from the device route's
  `processing_options`) keeps
  `render_document_ephemeral` and the portal's own window, analysing
  through the same seam.
  The other is `POST /api/run/{uid}/analysis`, which
  runs ONE ScanAnalysis analyzer on ONE scan on the user's click —
  `geecs_portal/analysis_runs.py`, calling `ScanAnalyzer.run_analysis`
  directly on a single worker thread with an in-memory job record.
  Deliberately **not** a participant in the file-based task queue
  (`scan_analysis.task_queue`: no status records, claim locks,
  heartbeats or Google Doc uploads) — "just run it"; since the
  GEECS-MCP rebuild its `run_analysis` IS this route (the agent's runs
  queue behind an operator's on the same worker thread) — the server
  runs no analysis of its own.  A run writes wherever
  ScanAnalysis writes: figures/HDF5 under `analysis/ScanNNN/`, s-file
  columns (warn-and-overwrite), and, for the `.himg` jobs alone, the
  device's raw files in the scan folder.  Nothing on the scans path is
  ever *created* by this package (repo scan-folder invariant — see
  root `CLAUDE.md`; the analyzer's own `ScanPaths(read_mode=True)`
  holds it on the run side), and every lookup the portal makes leaves
  the tree untouched.  The share must be mounted read-write where runs
  are enabled (`DEPLOYMENT.md`).  The run verb is unauthenticated on
  the lab network, same standing as the MCP verb — accepted: outputs
  are regenerable and the share is internal.
  The third is `POST /api/run/{uid}/logbook` (0.28.0, owner ruling
  2026-09-15): the Plot tab's "send plot to this scan's log entry"
  button, `geecs_portal/logbook_send.py`.  It writes to **the logbook's
  own service**, over that service's public API — create the scan's
  entry (the body is GEECS-Schemas' `EntryCreate`, the model the
  logbook's route validates), upload the PNG, append the image
  paragraph — and to nothing
  else: not the scans tree, not the analysis tree, not portal state.
  The image comes from exactly one of two sources: `image`, the Plot
  tab's data URL, or `path` (GEECS-MCP arc, 2026-10), an analysis
  artifact named as the run listing names it — read off the analysis
  tree under the artifact route's containment rule, raster images only,
  so a client holding only a reference (the MCP server posting an
  agent's figures) moves no bytes; it posts to the RESOLVED folder's
  tag (day + number), not the start document's day, so across midnight
  a figure joins the scan it came from.  The reply carries the attachment
  `link` the body now shows.  A plot sent from the Plot tab is **frozen
  with its settings**: the page reads the set it shows
  (`/plot/api/settings/{name}`) and posts it whole as `settings` (with
  `settings_name`; a rendered `image` only, never a `path`), and the send
  stores it in the entry as a second attachment,
  `<image name>-settings.json` — `logbook_send.frozen_settings`: `kind:
  plot_settings`, the image's link, day, scan, the set's name, the source
  URL and the settings themselves — linked from the body's one `Plot
  settings as sent:` paragraph (`with_settings_link`: directly above the
  first image, never above what someone wrote and never between two
  images, so a heading stays the summary and the run stays a grid).  The
  entry carries the settings, never a reference: the set changes with its
  owner's next pick and the document does not.  It is the set **as saved
  when Send was pressed**: every pick saves into the set before the plot
  redraws, so the two agree, except where the set was changed from another
  tab or by another person after this page drew — the page does not detect
  that.  The reply's `settings_link` is null when no settings came or the
  logbook refused the document (415 from one older than this, or its own
  trouble storing it): the settings never veto the plot.  A set the page
  cannot read stops the send instead, since that is the portal's own
  trouble and an unfrozen plot is what this exists to prevent.  The portal keeps the document as sent and does not
  validate it as `PlotterSettings` (the route knows nothing of the
  plotter); its size is capped (`MAX_SETTINGS_BYTES`).  A plot sent with **fits** (the
  tables under the plot, the author 2026-12-02) carries them as `fits`
  (`FitToLogbook`: heading, model, the terms as shown, r², points; at most
  `MAX_FIT_LINES`), written as **text**: one item each in the body's
  `Fit results as sent:` list (`logbook_send.fit_item` / `with_fit_items`),
  named by the plot's caption, directly above the first image like the
  settings line, so the images stay one grid.  The sender's own
  **description** (the send drawer's box, `description`, at most
  `MAX_DESCRIPTION_CHARS`, which the box's `maxlength` reads) is text the
  same way: one item of the body's `Notes on the plots:` list (`note_item`
  / `with_note_items`), named by the caption, on one line, the sender's
  markdown kept; on a new entry it sits first above the images.  Nothing loads a
  frozen document back into a set yet: it is a `PlotterSettings` file
  under `settings`, so saved as `<name>.json` in the settings folder it
  opens as that set.  `create_app(logbook_client=…)` injects the
  httpx client the send uses (tests: an in-process logbook); production
  makes one per send.
  The portal still never imports GeecsLogbook; the edge is three URLs.
  It exists because clipboard *image* writes are a secure-context
  privilege and the deployment is plain HTTP, so "copy the plot" cannot
  work there and this can.  Two shapes follow from the logbook's own
  design and must not be "simplified": images are APPENDED to one entry
  rather than each making their own (consecutive image paragraphs are
  what its renderer turns into a figure grid — the layout LogMaker's
  `gdoc_slot` numbering used to fake), and the portal link goes on the
  line ABOVE the images, because a paragraph between two images splits
  that run.  Which entry is remembered **per browser**
  (`localStorage`), not asked of the logbook, so two people plotting the
  same scan from two machines get two entries and no grid — accepted,
  because the alternative (find this scan's entry through
  `GET /api/day/{day}/entries`) would append a plot into whatever note
  an operator happened to be writing.  Do not upgrade the doc to claim
  "one entry per scan" without changing that.
  Sending needs an **absolute** `--logbook-url`: the call is
  server-to-server, and a path-shaped base names the browser's front
  door, not a host this process can dial (it links but cannot send —
  `logbook_send` in the page context and the run JSON).
  `--logbook-browser-url` splits the two: when set, every link (the run
  page's, `logbook` in the run JSON, a send reply's `url`) uses it,
  and the send still dials `--logbook-url` (`PortalState.logbook_browser_base`;
  the fallback is GeecsControlRoom's `canopy_browser_url or canopy_url`).
  It must be absolute: a path would take the portal's own prefix, and
  `create_app` refuses one.
  The fourth is `POST /api/run/{uid}/type-plots` (the author, 2026-12-10):
  the Analysis tab's **Post to the logbook** panel posts a **scan type**'s
  standard plots. A type is GEECS-Schemas' `scan_type` kind
  (`<experiment>/scan_types/<stem>.yaml` under `--configs-root`, read per
  request by `type_plots.load_scan_types`): a label and recipe ids. One job
  on the analysis worker thread (key `type:<stem>`, so the one-run-per-scan
  gate covers it) runs each recipe whose summaries are not on disk (all of
  them with `redo`; never a destructive kind), collects the inline summary
  rasters (`describe_artifacts`' classification: ScanAnalysis' output-name
  contract; never per-bin figures) and posts them through
  `geecs_portal.type_plots.post_figures` into **one note per scan**: an
  ordinary kept note (`kind: note`) signed by the operator who asked, not
  an agent draft (the author, 2026-12-21: the plots are the scan's record,
  posted on a person's act). The note is found again from the logbook's
  `GET /api/day/{day}/entries` by its payload (`{"kind": "analysis",
  "analyzer": "scan_type_plots"}`, `type_plots.MARKER`) and scan, never
  from portal state — safe here, unlike for the Plot tab's send above,
  because only an entry this poster wrote and nobody has edited can match:
  the poster's own writes are made under the editor `type-plots`
  (`type_plots.EDITOR`), never the operator's name, so a note with
  `edited_by` none or `type-plots` is rewritten in place, and one a person
  edited (its author included) is never touched: the post makes a new note
  linking the newest edited one. The agent drafts earlier versions posted
  are left as they are. A request signed by an agent (a name starting
  `agent`, `geecs_schemas.scan_type.posts_as_agent`: GEECS-MCP's identity,
  on a scan it queued) still posts an `agent_draft`, as every agent entry is
  born a draft for a person to keep; only a post of the requester's own
  kind is rewritten (an unkept agent draft for an agent, anything else for
  a person), so neither fills the other's and a kept draft is a person's. The marker and the editor name are
  GEECS-Schemas' (`POSTED_PLOTS_ANALYZER`, `POSTED_PLOTS_EDITOR`), the one
  copy both services import. The editor name is not reserved: a person who
  edits under the name `type-plots` is taken for the poster. Every would-be
  tag in the post's text is written `&#35;` (`type_plots._untagged`), since
  a kept note's `#conclusion` or `#type-…` counts and the post's titles,
  captions and error messages are a machine's. The body is a
  heading (the type and the operator, no `#tag`: a type is a person's
  claim), a *Not posted* list, then the images as one run. A scan still
  recording is a 409; a type that yields no figure is `no_data` and writes
  nothing. Pinned by `tests/test_type_plots.py` (against the logbook's app
  in process) and `tests/test_page.py`'s panel case.
  A type's **plot sets** (`plot_sets`: a shared set's stem and `page`,
  `plot` or `images`) follow the recipes' figures in the same note, each
  **drawn by its own page** in a headless Chromium (`geecs_portal.render`,
  the `render` extra: Playwright, a browser per set, on the job's thread)
  at `/plot/?day=&scan=&set=shared/<stem>` (or `/plot/images`) on this
  portal's own address (`render_base`, `__main__`'s `page_url`), never
  redrawn in Python: the page's `window.GeecsRender.picture()`
  (`plot_tools.js`) waits for the page to draw and answers what Send would
  post — `plotPicture` on the XY plot or the 2-D map's first map, the
  strip's grid (`GeecsExport.grid`, retried while its levels are read) —
  with the set as Send freezes it, the page's URL and the fits as Send
  carries them. The poster stores each set's settings beside its picture
  (`frozen_settings`, the `Plot settings as sent:` line) and the fits in
  the `Fit results as sent:` list, as a hand send does. A render writes
  nothing: opening a set saves nothing, and the renderer aborts every
  request that is not a GET or HEAD (`render._get_only`). The set's own
  extra scans are drawn too (the set is the picture's definition). A page
  that shows its error or empty state (read at once after load: the hook is
  defined by then or never), a set that does not draw within
  `TIMEOUT_SECONDS` (one deadline over launch, load and export), no plot
  pages, no extra or no browser: each is a *Not posted* line, never the
  post's end. The renderer dials `render_base` (`__main__.render_url`: the
  bind address, never `--root-path`) and takes the root path off every
  request the page makes (`strip_prefix`), since uvicorn answers the bare
  path. Pinned by `tests/test_type_plots.py::TestPlotSets` (a
  fake renderer) and `tests/plotter/test_render.py` (a real Chromium over
  the plotter served by uvicorn; skips without Playwright or its browser).
  The **logbook's verbs** (its scan card's type picker, GeecsLogbook's
  `type_posts`, which knows a scan by day and number, never by uid):
  `GET /api/scan-types` (the experiment's types, scan-free, not gated on
  analysis runs), and `GET`/`POST /api/scan/{day}/{n}/type-plots`, which
  take the runs of that number listed under that day and the next (a run
  is listed by its start time, which for a scan claimed before midnight
  is the next day), keep those whose folder IS that day and number (a
  neighbour's run neither posts nor blocks; two that both resolve is a
  404) and hand the one to the uid routes above, so the two never
  differ. A type-plots request names its experiment, and the portal refuses
  another experiment's than its own (409, `experiment` in the body; one
  naming none is served). Pinned by `tests/test_type_plots.py::TestByScan`
  and `TestFromTheLogbook` (the logbook's app calling this one in process,
  and this one posting back into it).
- **Batch analysis is the worker's, never the portal's** (the author,
  2026-11-04). The day page's **Analyze this day…** drawer (only with
  `--analysis-worker-url`, for the portal's own experiment) runs an
  analysis group over the day's scans on the analysis worker
  (`scan-analysis-worker`, GeecsAnalysisWorker: its own service and unit,
  ScanAnalysis' job runner behind it): the portal forwards
  `/api/batch/{status,groups,plan,jobs,jobs/{id},jobs/{id}/cancel,watch,watch/stop}` to it
  over HTTP (`geecs_portal/batch.py`, `routes/batch.py`; it adds only its
  experiment to a request that names none), imports none of it, and runs
  no batch in its own process — a day's analysis outlives a portal restart
  and never sits in this memory-capped process. No worker configured → 404,
  one that does not answer → 503. The drawer's **Active analyzers** are
checkboxes over the group's members (all ticked → `analyzers: null`, the
whole group), used by Run and by **Watch for new scans** — the worker's
watch on this day, started and stopped here, shown with its last look and
its jobs (marked `· watch`). The portal never starts a worker:
  one that does not answer is the 503 above, and the worker's unit (or a
  second terminal on a laptop) is what runs it. Tests: `tests/test_batch.py` (a fake worker over an
  httpx transport) and `tests/test_worker_contract.py` (the worker's own
  app in process behind `WorkerLink`: the bodies the day page sends, the
  fields it reads; geecs-analysis-worker is in the optional `contract`
  group, `poetry install --with dev,contract`).
- **The ScanCatalog seam.**  `create_app(catalog)` takes any
  `geecs_data_utils.tiled_catalog.ScanCatalog`; this package never
  imports `tiled` directly and never talks to the catalog server except
  through that protocol.  The shared front-end helpers
  (`resolve_scan_folder`, `metadata_rows`, `daily_scan_folder`) come
  from GEECS-Data-Utils — never re-implement them here (import identity
  is pinned in `tests/test_shared_helpers.py` for `resolve_scan_folder`
  and `metadata_rows`; the pin moved here when the Qt console's scan
  browser was deleted, 2026-09-14).
- **Column semantics live in `geecs_data_utils.tiled_schema`.**  The
  plot pick list is `plottable_columns`, coercion is `numeric_series` —
  one module so no front end reinterprets a column.
  Never interpret event-schema column names or dtypes in this package.
- **On the GeecsWebTheme kit** (2026-10-28, the author's override of
  the "portal last" ruling — below, "Open, for the maintainer").  Every
  page is `body class="kit"`: the kit's top bar, shell and rail, panels,
  `.chip` status words (a run's `exit_status` through `app.run_state`, an
  analysis job's state through the page's `JOB_STATES`), the five pane
  states (`paneState(kind, text)` in the page script), its `.tabs` (the
  selected tab `aria-selected`, every other panel `[hidden]`), its toast
  (`GeecsKit.toast`), and the overlay ladder: the filter, bin, display,
  send-to-log and config-editor panels are rung-2 drawers, the
  destructive confirmation a rung-3 `<dialog>`.  What the kit does not
  settle lives in `static/portal.css`, never in an inline style block; a
  component another surface would want goes into the kit through
  `kit.html` instead.  The glue is `geecs_web_theme.web`
  (`ForwardedPrefixMiddleware`, `make_templates`, `mount_theme`,
  `root_of`), never a copy (`tests/test_page.py`).
- **No build chain.**  Server-rendered Jinja2 templates; page behaviour
  is plain inline JS.  No npm, no CDN assets
  (control-room machines may lack internet).  The one amendment (owner
  approval 2026-08-30): **vendored, version-pinned JS assets** — today
  exactly one, the Plotly cartesian bundle
  (`plotly-cartesian-<version>.min.js`, MIT), which since 2026-11-05 is
  GeecsWebTheme's (one copy for every surface, beside its `plot.js`
  template: `GeecsWebTheme/CLAUDE.md` § "Line plots are Plotly"), served
  from the portal's `/theme/` mount.  Upgrading it is the theme's change
  (the file + every template reference in one commit); never fetch it at
  build or run time.
  Server-side matplotlib PNGs (via the **object API** —
  `matplotlib.figure.Figure`, never pyplot: no global figure registry
  on FastAPI's threadpool) remain for `plot.png`-style endpoints;
  interactive analysis tabs render client-side from the `/api` JSON.
- **The three-layer analysis contract**: pure
  primitives live in GEECS-Data-Utils (`scan_frame`, `row_filters`,
  `binning`) → the portal's `/api` endpoints are **one-liners over
  those primitives** (parsing/JSON chores live in
  `geecs_portal/analysis.py`) → tabs render the JSON with the vendored
  Plotly.  Since 0.10.0 the figure itself is **authored server-side in
  Python** (`geecs_portal/figures.py`, plotly.py — the bake-off
  ruling): endpoints return a ready `figure` and the tab JS is
  `Plotly.react` over it — plot logic belongs in `figures.py` (pure,
  unit-tested), never back in template JS.  The raw `series`/`shot`/
  `bins`/`counts` keys stay alongside `figure` **on purpose**: the
  `/api` layer is the data contract (scripts, debugging, and future
  tabs read numbers, not figures) — the payload duplication is the
  accepted cost, not an oversight.  Every endpoint response
  carries a `code` field: the notebook snippet that reproduces it
  exactly, **figure included** — the snippet calls the same figure
  function on the reproduced numbers (the reproducibility doctrine — never
  put numerics in an endpoint that a notebook can't import).  All view state is URL-carried (`tab`/`y`/`x`/`view`/
  `filters`/`bincfg`/`display` — filters/bincfg are the
  Pydantic/dataclass models' JSON, `display` the plot-cosmetics JSON,
  whose `layout` key is a raw Plotly-layout passthrough deep-merged
  last **in the browser** — the untrusted URL-carried patch never
  executes server-side, and its prototype-pollution guard lives with
  it: cosmetic asks should land there, not as new per-knob code):
  a link IS the analysis, which is also the multi-user story
  (statelessness; shared caches are a feature).  Cache policy is
  by INPUT, not by URL: the per-shot `image.png` and `plot.png` read
  the event table alone and cache immutable once the run has a stop
  doc; everything over the union frame (`columns`, `binned`) is
  `no-cache` (`_UNION_HEADERS`), because the s-file half of the union
  GROWS after the run — ScanAnalysis appends its columns hours later
  (the 7-vs-30-columns incident, 2026-09-01).  Every `/api` fetch
  still carries `v=<portal version>` so an upgrade that changes a
  payload shape rolls over whatever a cache kept.
- **Prefix-agnostic URLs.**  The portal works at root and under any
  reverse-proxy mount (OSPREY panel tabs).  Templates never write a
  root-absolute portal URL directly: every href/action/src carries the
  `{{ root }}` context value (the per-request root path —
  `X-Forwarded-Prefix` via the theme's `ForwardedPrefixMiddleware`,
  else `--root-path`), page JS builds fetches from `const ROOT`, and
  redirect endpoints prefix with `root_of(request)`.  Pinned by
  `tests/test_app.py::TestReverseProxy`.
- **Hermetic tests.**  `tests/` drives the app through
  `fastapi.testclient.TestClient` over fake catalogs — no network, no
  data root, no config.ini.  Catalog failures must surface in the page
  (or as 404s), never as 500s or hangs.
- **Blocking catalog calls are fine here** (unlike a Qt GUI thread):
  FastAPI runs sync endpoints on a threadpool.  Keep endpoints sync
  unless something genuinely needs async.
- **Eager WITHIN a scan, lazy ACROSS scans** (owner amendment,
  2026-08-29, superseding the arc's original blanket "lazy loading is a
  hard rule"): one diagnostic's per-scan data is ~100s of MB — trivial
  against server RAM, while every NAS/Tiled round trip is the real
  cost.  `geecs_portal.cache` holds completed runs' details
  (`CachingScanCatalog`) and pixel data (`ShotDataCache`: whole stack
  frames arrays; native shots warmed in the background) so shot
  navigation serves from memory.  The lazy rule still binds across
  scans: never eager-load a day, and never cache a still-running run's
  pixels or an ordinal (listing-order) resolution.

## Package layout

```
geecs_portal/
  app.py         # create_app(catalog, default_experiment=…): builds the
                 #   PortalState, mounts static/theme, includes the routers
  state.py       # PortalState on app.state (catalog, caches, config, the
                 #   helpers that need them); get_state = the one Depends
  routes/        # one APIRouter per family: browse (health + browsing
                 #   JSON), pages (HTML), plot_api (columns + binned
                 #   JSON), images (the per-shot image and
                 #   plot.png), runs (analysis runs + artifacts), logbook
                 #   (plot send), analysis_configs (the analysis documents' schema,
                 #   validate and previews);
                 #   common = stateless request helpers
  analysis.py    # /api boundary chores: filters/bincfg/display parsing,
                 #   JSON shaping (NaN→null), "show the code" snippets
  processing.py  # core compilation/execution and previews (every draw is the core's)
  analysis_runs.py  # analysis runs: AnalysisRunner (one worker thread,
                 #   one job per scan, thread-scoped log capture), the
                 #   ScanAnalysis factory seam, artifact containment
  logbook_send.py   # the four-call conversation that puts a rendered
                 #   plot into a scan's logbook entry (HTTP only)
  figures.py     # server-side figure authoring (plotly.py) for the /api routes and the 2-D map:
                 #   palette, base layout, multi-axis ladder, display
  plotter/       # the Plot tab: GEECSplotter's page, mounted at /plot (its
                 #   app, routes, settings sets, figures, image strip)
  resources.py   # figure_png (a shot's pixels, traces and PNG are
                 #   geecs_data_utils.io.shot_images / .display_png)
  static/        # portal.css (what the kit does not settle); Plotly is
                 #   the theme's bundle, at /theme
  __main__.py    # CLI (geecs-data-portal): real TiledScanCatalog + uvicorn;
                 #   --configurator-browser-url  the configurator as the browser reaches it (the edit drawer)
                 #   --logbook-url  the logbook service's base URL (its own process,
                 #                  :8400); the run page's "log" link; empty = no link
                 #   --logbook-browser-url  the logbook as the browser reaches it,
                 #                  when that differs (links only; the send dials --logbook-url)
  templates/     # base.html / day.html / run.html (Jinja2; every colour a GeecsWebTheme token)
tests/
  test_app.py        # TestClient over FakeCatalog/StubCatalog (+ /api)
  test_resources.py  # tmp scan trees: gallery routes + union (the tier
                     #   ladder's own tests: Data-Utils' test_shot_images.py)
  test_analysis_runs.py  # the run ladder over an injected fake analyzer
  test_logbook_link.py   # the run page's link to the logbook service; /log is not served here
  test_logbook_send.py   # the send: the conversation (fake logbook over an
                         #   httpx transport) and the route's gate ladder
  test_logbook_contract.py  # the send against the logbook's own app (contract group)
  test_worker_contract.py   # the batch routes against the worker's own app (contract group)
  test_page.py       # on the kit: status words, the theme's glue
```

**The day page's scan filters** (the author, 2026-11-05): the list loads from
the catalog alone; only on the **Conditions & scan filters…** button (or a
link carrying `where=`) does the page ask `/api/day/{iso}/scans?where=`,
which reads every scan's s-file (`geecs_data_utils.scan_summary`, eight at a
time, kept in memory by the s-file's mtime — `day_scans.DayScans`) and
judges each against the rules (`ScanRule`: a condition's label is / is
not, or a column's mean between) as `pass` / `mixed` / `fail` /
`missing`; the page fills a Conditions column and hides fail and missing.
The rules ride in the address (`where`, the day arrows and the text
filter keep it). **Plot these scans** (with the Plot page mounted, the
portal's experiment) posts the rows the list shows now into the viewer's own
set — the browser's `geecs-portal:set` name, asked once when unknown — the
lowest-numbered as the main scan, the rest `scans`, merged past
`MAX_OVERLAY_SCANS` — and opens the Plot page. The Scanned column (`RunSummary.scan_variable` /
`scan_range`) is from the listing itself.

**Canonical day view (owner ruling 2026-09-13):** this package's `/day/`
is the Tiled catalog's list of runs — plus, since 0.39.0, every scan
folder no Tiled run claims (`geecs_data_utils.folder_catalog`'s
`MergedScanCatalog`, wired in `__main__` under `--tiled`, which skips an
unreachable Tiled for five minutes after it fails), so Master Control scans and
other experiments on the share (`?experiment=Thomson`) browse through the
same pages, their scalars from the s-file alone; the logbook's `/day/` is the scan
folders on the share. When they disagree, **the folders are canonical for
now** (parity with LabVIEW Master Control) — Tiled is expected to take
over later, and the ruling and its consequences live in
`GeecsLogbook/CLAUDE.md`'s deferred-items table. Do not rule the other
way here.

Routes: `/` (redirect to today) · `/day/{iso}` (run list; `?experiment=`)
· `/run/{uid}` (the scan page: rail + Overview/Plot/Images/Analysis
tabs — Plot and Images are links to the plotter's pages `/plot/` and
`/plot/images`, Analysis only when runs are possible, see below;
`?tab=` is the page's state, and `tab=images` redirects to the Images
page) · `/run/jump/{iso}` (day-step
redirect: `?prefer=<scan number>`, all other params carried to the
target day's matching run, else its highest-numbered one — the
newest, as the Plot page's Latest picks it; empty day → the day page) ·
`/api/run/{uid}/columns` (union pick list with provenance, a
`timestamp` flag on ts_ columns, + default X) ·
`/api/run/{uid}/binned?cols=&x=&filters=&bincfg=` (centers + asymmetric
error bands — served RAW, no datetime conversion: a timestamp bin
column keeps its epoch-second labels, and the `x` pick's per-bin mean
positions are raw seconds too when X is a timestamp column;
`x_centers` come reindexed onto the y result's bins so diverging
per-column dropna can never shift points; GEECS-MCP's
`get_scan_scalars` reads it)
· `/run/{uid}/plot.png?y=&x=` (server-rendered scalar PNG, kept for
embedding) · `/run/{uid}/image.png?device=&shot=` (one rendered device
shot) · `/health` (catalog probe + version — the fleet-map health check)
· **the browsing API** (0.20.0 — the pages' own data as JSON, the
agent/script surface; served `no-cache`): `/api/day/{iso}?experiment=&filter=`
(the run table, newest first, the page's filter haystack) ·
`/api/run/{uid}` (summary + the Overview table verbatim + start/stop
docs + `devices` + stepper `neighbours`/`day_runs` +
`processing_options` + `analysis_enabled` + `logbook`, the run's card in
the logbook service or null — only with `--logbook-url` and for a run of
the portal's experiment) · `/api/run/{uid}/device?device=`
(one device's tier/path via the same `device_kind` probe as the page) ·
`/api/run/jump/{iso}?prefer=` (the day steppers' target as data). `/api/scan/{iso}/{number}/report`
  is the scan's folder told by `geecs_data_utils.scan_report`, with no catalog:
  GeecsTroubleshoot reads it, and `/api/day/{iso}`, for a case about one scan.
  Beside it `/log` (the folder's `scan.log`) and `/shots` (its shot table in
  parts), which GEECS-MCP's read-only server reads.
The page and JSON routes share `PortalState.list_day` / `.neighbours` /
`routes.common._resolved_folder` — add a page-visible fact to BOTH surfaces through
those helpers, never to one template.  `/openapi.json` stays on (the
docs UI is off) so a client can discover the deployed routes; the OSPREY
deployment's `skills/geecs-data-portal` reference (htu-assistant repo)
mirrors every payload shape and must move with any change here.

Both image endpoints also take `?display=` (the shared display state's
image slice: `cmap` matplotlib-colormap name + `plo`/`phi` percentile
window — types 400 at parse, values degrade to grayscale/defaults;
edited via the Images plotbar's "display…" drawer — plus `mode`
(0.18.0): `"rendered"` serves the analyzer's own figure via
`geecs_portal.processing.render_diagnostic_ephemeral` (object-API
`Figure`, never pyplot — the one sanctioned matplotlib path on a
request thread; per-bin = the base renderer over the averaged image,
overlays dropped; the colormap defaults to `gray` like the pixel
view); only meaningful with `processing`, ignored without it. `mode`
is an enum: an unknown value is a **400**, the `bincfg`-enum
precedent and a deliberate exception to "values degrade" — a wrong
mode is a broken link, not a cosmetic) and
`?processing=<diagnostic id>` (the `processing` URL state): the named analysis diagnostic runs
**ephemerally** on the served pixels via
`geecs_portal.processing.process_images` — the write-free
router: the document compiles once per request batch and runs on
`geecs-analysis`; `UnsupportedRecipe` at compilation is a 400 naming the
reason (no second backend since #1039), and runtime or rendering errors
never retry either. The core accepts arrays only.  Per-shot renders the `processed_image`; per-bin
processes each member THEN averages (nonlinear-correct).  The feature
is **explicit-opt-in**: `--processing-configs <tree>` /
`create_app(processing_config_dir=…)` names the configs tree — the
portal deliberately never falls back to the global config resolution
(two competing resolution paths exist, so the portal names its tree
explicitly). The `analysis` extra installs ScanAnalysis, whose preview
runs the recipe (the analysis core itself is a hard dependency). A
missing config root or extra hides the selector and 404s the param.
Errors map honestly: unknown diagnostic 404,
denylisted/miswired 400, analyzer failure 400 — never a 500.
**Analysis runs** (0.16.0): `GET /api/analysis/catalog` (GEECS-MCP
arc, 2026-10) lists the tree **scan-free** — every loadable diagnostic
(`id`, `device`, `output_dir`, `destructive`, `kind` ∈
`recipe|job|scalar`) and every loadable group with its resolved
`members` in run order (ScanAnalysis's own `discover_groups` +
`load_analysis_group`, so a file that would fail a run — bad YAML, a
ref no diagnostic answers to — is dropped with a log line; the group walk
is uncached by choice: groups are few and the route is called when a
plan is made, not per page) — the planning surface
for an agent or a picker; the portal still runs one diagnostic per job,
so a group is a plan the caller expands.  `GET /api/run/{uid}/analysis`
lists every loadable diagnostic in the same `--processing-configs`
tree with `applicable` (its data device — `scan.device`, else the
name — has a folder in this scan; a scalar-columns job, which reads the
s-file alone, applies to every scan), its in-memory `job` record
(`queued`/`running`/`done`/`failed`/`no_data`, `degraded`, the
`outcome` counts, artifacts, error, the run's captured log lines) and `files` (what is on disk under
`analysis/ScanNNN/<output_name>/`, so a page loaded after a portal
restart still shows earlier outputs) and `artifacts` — what the tab
shows (the files on disk + the done job's non-file labels), each
`{path, servable, inline, kind, bin}` decided by
`analysis_runs.describe_artifacts` (the ONE inline-raster policy; the
summary/bin classification is ScanAnalysis's own contract,
`renderers.config.parse_output_filename`, imported lazily — the page
never guesses from a path; summaries render automatically, bins one at
a time behind a stepper, the bin cap applied after classification);
`POST
/api/run/{uid}/analysis?analyzer=<id>` starts a run (202 + record;
feature off / extra missing / unknown diagnostic / folder unresolvable
→ 404; a job already active for the scan → 409 with its record); the
listing carries `settled` (`geecs_data_utils.data.sfile.scan_is_settled`,
the analysis worker's own rule, not the "finished" chip's data-written
evidence), and while it is false the tab says the worker will not pick
the scan up yet — a manual run stays the operator's call and is never
refused on it;
the **Analysis tab** (0.17.0) renders that listing: badge per state, run /
re-run (disabled while any run is active for the scan), error + captured
log on failure, artifacts inline (raster) or as download links, the
inapplicable analyzers collapsed; it polls every 1.5 s while a run is
active and the tab button exists only when `analysis_enabled` (feature
configured + extra installed + folder resolvable) — a bookmarked
`tab=analysis` otherwise falls back to Plot.
**Destructive kinds and progress** (0.38.0): each listed analyzer
carries `destructive` (the document's `destructive` — true only for the
`.himg` compaction job, a `HimgJob` with `kind: himg_compact`; a recipe
is never destructive).  For such a kind the tab's row says *deletes files*
and its run button opens a real `<dialog>` (`showModal()`: focus trap,
`Esc`, inert background; focus on the input, never the delete button)
that asks the user to type **this scan's number** (`const SCAN_NUMBER`);
the POST carries it as `confirm=<number>` and the endpoint refuses a
destructive kind without exactly that value (**400**) — the gate is
server-side so no client, script or curl runs a delete unasked.  Past
that check the run's factory is called with `allow_destructive=True`
(`run_scan_analyzer(..., allow_destructive=)` → `create_scan_analyzer`,
which refuses a destructive kind without it — the same gate the task
queue and MCP never pass), so the confirmation and the opt-in are one
decision.  The listing carries `scan_number`, the value the check
compares against (from the resolved folder, like the run's tag), and
the dialog asks for that one.  The
job record also carries `progress` (`{done, total, phase}` — the last
thing the analyzer reported through `ScanAnalyzer.progress`, the
base-class hook `run_scan_analyzer` sets when the analyzer has it: a
recipe's `CoreScanAnalyzer` reports per run unit — `shot` or `bin`, 0 of
N before the first and one per outcome as it arrives, a failed unit
counted, then `writing products` while its scalars and products are
saved — and the `.himg` kinds per frame from their child process; a
scalar-columns job never reports), and the tab draws it while the run
lasts as the kit's `.meter` under the row's head (`shot 3 of 11`, the
bar, the percentage; `renderProgress` in `run.html`).  A poll that
changes nothing but progress patches the meters in place
(`patchProgress`) instead of rebuilding the list, which would re-fetch
every inline artifact on the tab once per poll; the settled row draws
no meter (`tests/test_page.py` runs both under node).
**The analysis documents' consumer check** (`routes/analysis_configs.py`,
the configurator arc's slice 6): the configurator owns the recipes, the `.himg`
and scalar-columns jobs and the groups, and their saves; this portal runs them, so it answers for
them, on the processing feature's gate (`--processing-configs` + the
`analysis` extra, else 404). `GET /api/analysis/schema/{kind}` is the form
(`analysis_recipe`: `geecs_analysis.recipe.recipe_schema`, steps and
measure bound to the registry; `himg_job` / `scalar_job` / `analysis_group`: the model's);
`POST /api/analysis/validate/{kind}` `{document, id?}` is the configurator's
dry run of a draft, never written: the model, a recipe's
`binding_errors` (GEECS-Analysis, each error at its field as a `loc` list),
for a recipe or job with an `id` (below `analyzers/`) a stem another file
of the tree holds (the loader, `discover_diagnostics`, refuses duplicates
across every facility folder, so a duplicate would break every run by
name), for a group the loader's own resolution (`resolve_group`: every
reference names a diagnostic that loads, none twice). `GET
/api/analysis/blank/{kind}?name=&input=&device=&fields=` is a new
document's starting draft, never written: a recipe is
`geecs_analysis.recipe.blank_recipe` (the input kind, `fields` a JSON
object of what it requires beyond its kind, no steps, the registry's
default measure for its frames, `output_name` the name), so it already
binds; a group is an empty group; a scalar-columns job is one formula column
over a placeholder input (`geecs_schemas.analysis.scalar.blank_scalar_job`,
which a run refuses by name until it is edited); a `.himg` job has none (its kind is the
operator's decision, and one kind deletes files: a new job is a copy).
`POST
/api/analysis/preview` / `/preview/summary` draw an unsaved recipe on this
scan (the preview is the recipe's own data folder, `diag.data_folder`, never a
device the caller names: it once drew one camera through another's recipe;
the routes exist wherever the processing feature does, unauthenticated
like the run verb, and a preview may start a measure's service, the FROG
DLL or WaveKit, and reads at most 8 shots). With `--configurator-browser-url` (`configurator` in the page
and the `/api/run/{uid}` payload; `kind` on each run listing row) the
Analysis tab's **edit** opens the document in the configurator's embedded
editor (`openInConfigurator` in `run.html`: the theme's `form.js`
from this portal and the configurator's `embed.js`, loaded on the first
edit; the page is on the kit, so `kit.js` is already there; the operator is the name every surface remembers in the browser (`theme-boot.js`'s `GeecsOperator`); the
preview the frame and each summary over shots 1–4; a save refreshes the
analyzer list and, when the Images tab shows that recipe, the shot image). Pinned in
`tests/test_analysis_configs.py` and the configurator's
`tests/test_contract_portal.py`.
`GET /run/{uid}/artifact?path=<relative>` serves one produced file —
the resolved path must stay inside the scan's own analysis folder
(`analysis_runs.contained_artifact`; symlinks resolved), else 404.
Build + run + `cleanup()` all happen on the worker thread, so config
and analyzer failures become `failed` records, never 500s; every run ends
with `release_memory()` (gc + glibc `malloc_trim`), because the allocator
otherwise keeps a run's peak resident in this long-lived, memory-capped
process (2.8 GB after one scope scan) — **after** its record flips to
finished (2026-11-05: the whole-process gc took seconds in a portal holding
image caches, so a 0.1 s scalar job read "running" for ~2 s; the one worker
thread still releases before any next job starts);
`run_analysis` returning `None` and `DataUnavailableWarning` map to
`no_data` (the worklist runner's own mapping).  **A run's outcome**: an
analyzer that counts its units (ScanAnalysis' `RunOutcome` on
`analyzer.outcome`; `run_scan_analyzer` hands its `report()` — the
counts and the analyzer's own verdict — to the job's `RunReport.outcome`,
raised or not) puts its counts on the record's `outcome`, and a run that
returned files takes the verdict's state, `degraded` flag and message
(`analysis_runs.judge_outcome` reads it, never re-derives it: the rule is
`RunOutcome.verdict` in ScanAnalysis, beside the counts).  A raise is
`failed` whatever the counts.
No new state word: the tab draws `done` + `degraded` as the kit's
`degraded` chip (*done · degraded*) with the counts under the row
(`renderOutcome`), and above the files *files may predate this run
(finished HH:MM)*, or *freshness unknown* with no record — the output
folder is listed whole, so a file can be an earlier run's.  The factory seam
(`create_app(analysis_factory=…)`) is how the tests drive the whole
ladder without ScanAnalysis; the default is `load_diagnostic` +
`create_scan_analyzer`, needing the `analysis` extra (ScanAnalysis).  The factory (and `__main__`,
earlier) pins `matplotlib.use("Agg")` before importing ScanAnalysis:
its base class uses pyplot, and the one worker thread is what
serialises pyplot *in this process* — never add a second pyplot user
on a request thread.  Known and accepted: the 2D wrapper's per-shot
stage forks a `ProcessPoolExecutor` from this thread-rich process
(asyncio loop, request threadpool, cache warmers) — the classic
fork-with-threads hazard, pre-existing in every embedding of
ScanAnalysis (the MCP included) and not fixable portal-side; the live
check runs an analyzer *while* images are being browsed.  The scan tag
handed to the analyzer is parsed from the resolved folder
(`ScanPaths(folder=…)`), never rebuilt from the start doc (the
folder's day is the claim-time day; the start doc's time is stamped
later).  Artifacts: raster images inline, every other type an
`attachment` with `nosniff` (the share is writable by many hands).
Shutdown: the lifespan refuses new runs and logs an in-flight one; it
cannot interrupt it (DEPLOYMENT.md, stop timeout).
Template links build their queries through the one sticky-query helper
(and the page JS mirrors the analysis state into the stepper links) so
navigating one control never resets another; the day page's "clear"
link is the one deliberate exception.

## The Plot tab: GEECSplotter's page (`geecs_portal/plotter/`)

GeecsPlotter folded into the portal (the author's ruling, 2026-10-28,
below, "Open, for the maintainer"): its package moved to
`geecs_portal/plotter/` nearly unchanged, with its tests
(`tests/plotter/`), and `__main__` mounts its app at **`/plot`**
(`create_app(plotter=…)`; `None`, as the tests pass, mounts nothing and
the scan page has no Plot tab). It opens a scan by day and number
in the portal's own experiment (`--experiment`): a run of another
experiment, or one without a day or a scan number, has no Plot tab
(the author's ruling, 2026-10-29) and its day-list link goes to
`/run/{uid}`. The scan page has no plot of its own: its old plot pane
was deleted once its tools were the page's (below). The page is the Plot tab: the day
list opens a scan there, the scan page's Plot tab links there, and the
page's own tab bar reaches the scan's other tabs through
`/run/jump/{day}?prefer={scan}&tab=…` (so a Tiled run and a folder scan
both resolve). It keeps its own routes under `/plot` (`/plot/`,
`/plot/save-as`, `/plot/api/…`); the portal's `/api/run/{uid}/…` routes
and payloads are untouched. GeecsPlotter itself was deleted at the end
of the arc (2026-10-29); its design rules are below ("The Plot pages'
design rules"). The rules that are the portal's own:

- **Each viewer saves into their own set.** The page asks the viewer's
  name once (a URL without `set=` shows only that question, and a
  shared link asks before its first change; the browser keeps the
  answer, and `plotter.js` sends it as `owner` with every save). Opening someone else's set
  writes nothing; the viewer's first change copies it, with the change,
  into their own set, **replacing what their own set held** (it is the
  viewer's working copy; Save as keeps a named one), and switches to it
  (`pages._store`, and
  `copy_from` on `/plot/api/settings/{name}` for the saves that do not
  reload). The owner's set changes only by Save as onto its name, which
  asks before replacing. A change that names no viewer is refused
  (422), never saved where it is: the page asks the name before a first
  change on a shared link. `/plot/api/settings/{name}` names its target
  in the URL, like Save as, and so takes no owner. The name is kept under
  its own browser key (`geecs-portal:set`, the day page's "Plot these
  scans" too) and asked once; it is never borrowed from the operator's
  name every surface shares, which would put a write under whoever typed
  last and trap the "Change" link. A link
  carries `set=`, which opens that set as
  it is now. A URL without `set=` (a scan opened from the day list, the
  page's back link and back again) reopens the set this browser last
  showed (`geecs-portal:open-set`, written on every page load; the
  viewer's own when none, forgotten with the name by "Change"), and
  the day page's **Plot these scans** copies from it, so leaving the
  page never swaps an opened set for the viewer's older working copy
  (ruling 3 of the brief: the portal's old URL-carried plot state is
  retired for this page).
- **Shared sets** (`plotter/shared_sets.py`, the author, 2026-11-23): Save
  as **shares** a set, never writes one here: a `PUT` to the configurator
  (`--configurator-url`, server to server, `ConfiguratorSets`, the scanner's
  preset-saver shape: list, read the etag, the whole document with the
  viewer as operator) commits `plot_settings/<stem>.yaml` to the configs
  repo's main (GEECS-Schemas' `plot_settings` kind, operator tier), and
  every portal reads the experiment's folder from `--configs-root` (the unit:
  `${GEECS_CONFIGS_ROOT}`). On the page and in a link a shared set is
  `shared/<stem>` (`settings.SHARED_PREFIX`; the stem is the Save-as name
  folded, spaces to `-`, `shared_stem`), so a name means one store, never
  both; `SetBook` routes every load, and this host's store refuses a shared
  name. Only Save as commits: a pick under a shared set copies it into the
  viewer's own set (the rule below), `/plot/api/settings/shared/…` refuses a
  live save (422), and replacing one asks first (`overwrite=true`; a 409 from
  the configurator is "changed while it was saved"). A set just saved is
  answered from memory until the configs root shows the same document or
  `PENDING_S` passes (the share fast-forwards on a thread after the commit).
  No configurator or no configs root: Save as is refused, naming the flag;
  the working copies still save. The portal never writes the configs tree.
  The drawer's set picker is a `.combo` whose search keeps the sets holding
  every word typed (`plotter.js`), the two groups (this host's, shared)
  kept. Contract-tested against the configurator's app in
  `GeecsConfigurator/tests/test_contract_portal.py`.
- **The settings folder** (each viewer's working copy) is chosen once at start
  (`plotter.settings.resolve_store`): `--settings-dir`, which the unit
  sets to its systemd `StateDirectory`
  (`%S/geecs-data-portal/settings`), else the user's own state folder
  (`settings.user_state_dir`: `~/.local/state/geecs-data-portal/settings`,
  `%LOCALAPPDATA%` on Windows) for a portal started by hand. Never the
  data share (`config.ini [Paths] geecs_data` is not read) and never the
  checkout: the plotter writes nothing to the share for settings
  (`tests/plotter/test_settings.py`).
- **The old Plot tab's tools** (the author's list, 2026-10-28) are the
  page's too, each a field of the set as the JSON text the scan page
  carried in its URL, checked with the same parsers (`analysis.parse_*`):
  the **shot filters** (`shot_filters`; the rail's chips and a drawer,
  live count from `/plot/api/filter-count`) narrow the shots before
  anything is drawn, the **binned view** (`xy_view`, `bin_config`: the
  scan page's `/binned` on this page's three-slot axes,
  `plotter.figures.binned_figure`; a fit there is made to the bin means
  drawn, below; a `bin_col` of `"@x"` follows X, below "Manual bins"), the
  **display settings** (`display`: server-side through the portal's own
  helpers, the raw `layout` patch merged in the browser only) and the
  toolbar's **copy** and **send to the scan's log entry**, which posts to
  the portal's `/api/run/{uid}/logbook` with the run's uid (only with an
  absolute `--logbook-url`). `plot_tools.js` holds them; `/plot/api/figure`
  takes `view`, `filters`, `bincfg` and `display`, and its `code` rebuilds
  either view. Where the browser gives the page no clipboard (plain
  `http://` off localhost), copy — the plot's and the strip's Copy grid —
  downloads the PNG and opens `clipboard_help.js`' rung-3 `<dialog>`,
  never a toast: it stays until read, names the page's address, the https
  address as the fix and the Chrome/Edge flag as the fallback (on a secure
  page, that the browser lacks picture copy).
- **One figure code.** `plotter/figures.py` keeps only what is the
  page's own (GEECSplotter's axis ladder, its layout without a legend,
  the fits) and imports the rest from `figures.py`: the palettes,
  `page_figure`, the display cosmetics (`apply_display`, `marker_size`,
  `trace_color`) and the binned trace (`add_binned_trace`).
- **The `/api/run/{uid}/binned` figure has no page.** The route stays
  because GEECS-MCP's `get_scan_scalars` reads its numbers; its figure
  and snippet (`figures.binned_figure`, `analysis.binned_code`) are the
  notebook view of that payload. `/columns`' `default_x` and
  `grid_axes` have no reader in the portal either. A scan-page `/api`
  route no page, script or package calls is deleted, not kept as
  contract.
- **Accepted debt, for a later PR of the arc:** the other
  duplicate the move brought in (`scans.display_name` overlaps
  `_pretty_names`; fold toward the plotter's, which a page uses). The
  default X is already one rule, `analysis.default_x`: the one module
  both the scan page's routes and the plotter import. That PR also hands the plotter the portal's catalog
  (`plotter/app.py` builds its own `FolderScanCatalog`, so the page is
  folder-only even under `--tiled`; the folder catalog caches finished
  scans itself), and with it folds the Add-scan drawer's day listing
  (`/plot/api/day`, `scans.day_scans`) onto the portal's `/api/day/{iso}`
  (`PortalState.list_day`). The filter and setting rows the plotter page takes from
  `portal.css` can become kit components (through `kit.html`) now that
  the scan page's rail filters are gone. A native camera's shots were
  background-warmed into the data cache when the scan page opened its
  Images pane (`data_cache.warm_native`, now without a production
  caller); the Images page's processed preview asks `image.png` one
  shot at a time, uncached until something warms it again.

## The Plot pages' design rules (from GeecsPlotter, 2026-10-29)

GEECSplotter, the LabVIEW tool, as two pages of the portal (`/plot/`,
`/plot/images`). Its decisions are settled — do not reopen them here.

- **Numerics are imported, never written here.** Column picks, coercion and
  the shot axis come from `geecs_data_utils.tiled_schema`; the frame from
  `geecs_data_utils.scan_frame` (the s-file alone — no Tiled run). Binning
  and filters are `geecs_data_utils.data.binning` / `.row_filters`. Fits
  (`geecs_analysis.algorithms.curve_fit.fit_curve`) and the image
  clean-ups (`geecs_analysis.image_prep.ImagePrep`; a background comes
  off with the `background_frame` step) are GEECS-Analysis's, which is
  why the portal depends on it outright, not through the `analysis`
  extra. New table math goes into GEECS-Data-Utils first, new fits and
  image numerics into GEECS-Analysis, each in its own PR.
- **Read-only on the share.** A scan not on the share is a 404 or the
  page's error state, never created
  (`tests/plotter/test_app.py::test_a_lookup_never_creates_a_scan_folder`).
- **The server authors the figure; the browser draws it.** Endpoints return
  `figure` (built with `THEMED_PALETTE`, serialized by `page_figure`, whose
  `$tok:--name` sentinels `plot_tools.js`' `themed` resolves against the
  theme) and `code`, the snippet that rebuilds the frame and the figure with
  the same functions (`tests/plotter/test_app.py::test_the_code_rebuilds_the_same_numbers`).
- **Every control lives in a named settings set, not the URL.** The URL
  is `?day=&scan=&set=`. The set keeps the last `day` and `scan` posted,
  so a URL with neither (a bare start, or switching sets) redirects to that
  scan; a URL's own day and scan win, a switch to a set with none keeps the
  open scan (`here_day` / `here_scan`), as does any switch with the sets
  list's **Keep this day and scan** ticked (`keep=true`, the tick
  remembered per browser), and otherwise it is the empty form.
  `extra="allow"` keeps fields a newer portal wrote, so an older one (a
  rollback, a set copied from another host) can load and save every set. The form POSTs its controls;
  the server merges them into the set's file (`settings.merged`: a field
  the page does not send keeps its saved value), saves it, and redirects
  back (303) to the page the form came from (`page`). A list filter saves
  as it is typed through `POST /plot/api/settings/{name}`. The model is
  GEECS-Schemas' `plot_settings` kind (`geecs_schemas.plot_settings`:
  `PlotterSettings`, `ScanRef`, `ImageCamera` and the bounds its fields
  use), so a new control is a new `PlotterSettings` field with a default
  and a `description` there, in its own GEECS-Schemas change, so older
  files still load; a change of meaning bumps `schema_version`. The page's
  form rules over it (`CHOICES`, `merged`, the camera fields, the store)
  stay in `plotter/settings.py`. With `x_auto` on, X is
  the open scan's variable ("autofill par1"); a hand pick saves it off,
  and then X `""` is the shot number.
- **Set names** are lower-cased letters, digits, spaces, `-`, `_` and
  `.`, starting with a letter or digit and never ending in a space or a
  dot. A refused Save-as name is `NameRefused`, shown on the box (the
  kit's `aria-invalid` + `.err`); a store problem is the rail's error
  state. **Replacing a saved set** is Save as onto its name: `plotter.js`
  asks in a rung-3 `<dialog>` (focus on "Keep it"), whose Replace posts
  `overwrite=true`; without it the server refuses a taken name.
- **Y2 and Y3** are GEECSplotter's extra Y lists. `y_count` (the rail's
  "Y plots 1 | 2 | 3") says how many show and draw; lists past it keep
  their picks. Each list owns a slot (colour, axis id), so Y3 is Y3 with
  Y2 off (`shots_figure(…, ["a", None, "c"])`). `plotter.figures._y_axes`:
  Y1 left with the grid; every other axis on the right with a coloured
  title, the second one free at the plot's edge with `autoshift` (plus
  `_OUTER_AXIS_GAP`), so it sits just past the first's labels and title at
  any width (its title moves with it on the bundled plotly.js 3.1.1). The
  rail's swatch is the same `--trace-N` token. On a scan without a Y2/Y3
  column it draws nothing, but the list keeps the pick ("not in this
  scan") so the next click does not erase it.
- **Fits** are GEECSplotter's Fit menu, one per Y list (`y_fit`,
  `y2_fit`, `y3_fit`, plus `*_fit_order` for a polynomial; `"none"` by
  default). `plotter.figures.FITS` is the menu (LabVIEW's names, only the
  models GEECS-Analysis has), `fit_columns` fits the drawn per-shot points,
  and `shots_figure(…, fits=)` draws each fit dashed on its slot's axis.
  Binned (the author, 2026-11-12), `fit_bins` fits the bin means drawn,
  unweighted, at their X (`binned_figure(…, fits=)`; in the overlay, each
  scan's own bins), and the fit's table says so.
  `/plot/api/figure` returns the numbers as `fits` (each term
  `value ± stderr`, `api.plus_minus`), and the snippet rebuilds them. A
  fit name is stored as a plain string, so a set naming a fit a newer copy
  added still loads ("not in this version"). A new model is a
  GEECS-Analysis PR first (its curve and `CurveFit.formula` live there),
  then a `FITS` entry.
- **Several scans** (the XY plot and the Images page; the author's design, 2026-10-29):
  the set's `extra_scans` (`[{day, scan}]`, from any day) beside the
  main `day`/`scan`, which the steppers, the day picker and the 2-D map
  act on alone (the Images page pools them, below); the link stays
  `?day=&scan=&set=`. The
  rail's Scans group is a chip per scan and **Add scan…**, the kit's
  `GeecsKit.picker` over `/plot/api/day` (the plotter's folder catalog).
  `/plot/api/figure?scans=YYYY-MM-DD:N,…` reads every scan into one frame
  (`geecs_data_utils.data.scan_merge.merge_scan_frames`: rows tagged
  `scan` and `day`, the union of columns, each shot its own number; an
  s-file's own `scan` column naming the same scan is the tag), so a shot
  filter can name `scan`. `scan_view` picks the view: **overlay** (the
  default) draws one Y list (`overlay_y`), a trace, a fit and bins per
  scan, coloured `--trace-1..8` by its place in the list, at most
  `MAX_OVERLAY_SCANS` (8); **merged** (LabVIEW's "merge s files") plots
  the pooled frame as one scan, Y1–Y3, one fit per Y, and where the bin
  column is `Bin #` (it restarts in every scan) bins by the merged scans'
  one bin number (the author, 2026-11-08: `plotter.multi.merged_bins` →
  `geecs_data_utils.data.scan_merge.with_merged_bins`: each scan's own
  bins kept together and placed at their median X, the same setting from
  two scans pooled within `merge_tolerance` — the rail's "Pool bins
  within" box, `mtol`, empty for half the smallest step of any one scan —
  into the in-memory column `Bin # (merged)`; `Bin #` itself is left as
  each scan wrote it; with X = shot # the bins follow scan and bin order). The pick lists
  are the union of the scans' columns, a column some lack marked "in 2
  of 3 scans". `plotter/multi.py` holds the frame and the groups the
  route and the snippet share; the `code` rebuilds either view.
- **The image strip** (the Images page): a tile is one shot's image or
  its bin's average (`geecs_data_utils.data.binning.bin_rows` over the
  WHOLE s-file, an empty `Bin #` a bin of its own; a filter would go in as
  its `mask`, never as a filtered frame, whose positions name other
  shots), laid out as a grid or one row (`image_layout`, `image_columns`;
  one row spreads that many tiles evenly over the scan, `plotter.js`). The
  ladder, the refusals, the trace check and the per-row average are
  `geecs_data_utils.io.shot_images` (`average_scan_rows`), the PNG
  `io.display_png`. A row that says the device missed its shot, or a
  missing file, gives no image and is left out of its bin's average,
  **never a neighbour's image**. The picker lists every device folder
  with ONE listing and probes only the picked one
  (`images.is_image_device`): probing ~70 folders costs tens of seconds
  cold over the share. Each tile is an `<img loading="lazy">` on
  `/plot/api/images/tile.png`; tiles across, the colour map and the levels
  redraw in place and save as typed; device, tiles and layout reload. The
  **z scale** (`image_zscale`) is LabVIEW's autoscale: each tile from its
  own darkest to brightest pixel, one scale shared by the tiles shown
  (`images.shared_levels` via `/plot/api/images/levels`, which reads them
  first and the page says so; `shown=` names a one-row strip's few spread
  over the scan, so hidden tiles are never read for it — the author,
  2026-11-03, replacing "every tile of the scan"; a hidden tile stepped to
  in the big view may clip; changing tiles across reads it again), or black and
  white typed in ("fixed"). There is **no percentile window**: a laser
  mode is a small spot and a percentile white saturates it (the author,
  2026-10-28). The **ROI** is kept per camera (`image_rois`, `[x0, y0,
  x1, y1]`, end excluded), drawn in a rung-2 drawer, applied to every tile
  and to the shared scale. Tiles are kept in memory
  (`images.kept_tile_array`, at most `_KEPT_BYTES`) so the shared scale and
  the draw read a file once; a tile with no image is kept as its reason
  for `_REFUSAL_SECONDS` only, so a passing failure is never made
  permanent. The big view's colour bar is `tile.png?bar=true` (matplotlib's
  object API, the same levels).
- **The rail is about a screen, with nothing scrolling inside it** (the
  author, 2026-11-03: "scrolling down the left hand pane gets you stuck
  scrolling in listboxes"). Every pick list (X, Y1–Y3, the map's
  scalar, the camera) is a one-line picker, the kit's `.combo`: the
  current pick on a button whose popover holds the filter box over the
  list, opened by a click or by typing. The groups (Scan, Strip or Map,
  Scans, Axes, Shot filters) fold away (`details.disc`); each Y row
  carries its Fit menu and alias toggle; the switches that change the
  plot (XY | 2-D map, per shot | binned, ⚙ bins, Y plots 1|2|3,
  Display…) are a toolbar over the plot; the settings set, Save as, the
  colour map and the z scale are in the Settings drawer (rung 2), whose
  controls name the page form (`form="pick"`). The viewer's name and a
  store problem stay in the rail, where they must be seen.
- **The theme and kit are imported** (`geecs_web_theme.web`); every
  colour is a token. `GeecsWebTheme/tests/test_no_literal_colours.py`
  walks the plotter's template, CSS and scripts.
- **`--browser`** (the portal's CLI) opens nothing by default (`none`).
  `default` opens the portal in the system browser once the server is up,
  a name (`chrome`) in that one; a Linux host with no display opens
  nothing either way.
- No experiment, host or path in code: `config.ini`, or `--experiment`.

## Open, for the maintainer (from the merge's briefs, 2026-10-29)

The arc's two briefs (the plotter's and the merge's, under Planning)
were deleted with GeecsPlotter; what
they left open is here, for Sam at the promotion PR to `master`.

- **The author's three overrides of Sam's rulings** (2026-10-28):
  portal/plotter integration now rather than later (and no separate
  package); the portal onto the kit now rather than last; view state in
  named settings sets rather than the URL (old links with `y=`, `x=`,
  `filters=` … open the scan but no longer reproduce the plot, including
  links stored in logbook entries; a new entry links the live set and
  carries the settings as sent, above).
- `PlotterSettings` moved to GEECS-Schemas as the `plot_settings` kind
  (operator tier, `<experiment>/plot_settings/<name>.yaml`; the author,
  2026-11-23), so a named set can be a configs-repo file saved through the
  configurator; for the maintainer to confirm. The portal still keeps every
  set in its settings folder until it reads and saves the repo's.
- **A fourth write: a scan type's plots into the logbook** (the author,
  2026-12-10; #1572): the charter's fourth exception above, for the
  maintainer to confirm. The portal writes kept notes signed by the
  operator who asked and rewrites their bodies in place while no person has
  touched them. Each post uploads its figures again, and the logbook has no
  attachment delete, so a rewritten note keeps its earlier uploads,
  unreferenced, until one exists.
- **A run's status word has three tables**: the scanner (`EXIT_WORDS`:
  abort → failed), the logbook (`KIT_STATE`: aborted → degraded) and the
  portal (`app.run_state`: abort → degraded, no stop document → unknown);
  one table in GEECS-Data-Utils needs a ruling on abort first.
- Working copies are one host's files with no revisions (each viewer's own,
  so nobody else writes them); shared sets have git's revisions, and a
  Save as onto one replaces it whole (the etag guards only the save's own
  read-then-write, as the scanner's preset save does).
- **For the author:** the LabVIEW settings file format — sets could be
  imported from it if it is readable.
- **Still to build** (the author's lists): clicking a plot point to open
  its shot, several cameras in one layout, GIF export; deferred: gauss
  prop, peak/valley, xcorr-aligned bin averages, a trace waterfall;
  several scans on the 2-D map (the XY plot and the Images page have
  them).

## Adding an analysis tab (the checklist)

The W2-must-be-dramatically-cheaper checkpoint is the point of this
list — a new tab should be exactly these steps:

1. **Primitive** — the numerics live in GEECS-Data-Utils (or
   GEECS-Analysis), pure and hermetically tested there.  If the tab
   needs new math, that PR comes first.
2. **Endpoint** — one `/api/run/{uid}/…` route in `routes/plot_api.py`: parse
   params via `analysis.py` (`BadParam` → 400 — and that means full
   type/arity validation of every field, not just enum membership:
   plain-dataclass configs validate nothing themselves, so a
   wrong-typed field that only explodes inside the primitive is a 500
   waiting for a hand-edited URL), call the primitive, shape with
   `jsonable_values`, attach a `code` snippet, serve with
   `_UNION_HEADERS` (never `_png_headers` — that is for responses
   over the event table alone; the s-file half of the union changes
   after the run).
3. **Figure** — if the tab plots, its figure builder goes in
   `figures.py` (pure functions, plotly.py, unit-tested in
   `tests/test_figures.py`) and the endpoint serves it as `figure`.
4. **Tab** — a `<section role="tabpanel" class="tabpane">` + a
   `role="tab"` button in `run.html`'s `.tabs`; `Plotly.react` over the served figure (vendored
   bundle); keep all view state in the URL (extend
   `readState`/`writeState`); expansion UI goes behind a drawer/⚙,
   never into the rail.
5. **Tests** — endpoint tests against the fakes (hand-computed numbers,
   the 400/404 ladder, NaN→null, `no-cache` headers even on completed
   runs).

## Deployment

Runs on the queueserver worker host (default
port **8200**; Tiled is :8000, GEECS-MCP :8100).  The systemd unit is
`deploy/geecs-data-portal.service`; the runbook is `DEPLOYMENT.md`; the
fleet map (`docs/platform/fleet_map.md`) carries the service row and
must move in the same PR as any deployment change.
`geecs-data-portal --experiment <name>` serves directly for development,
over the share's scan folders alone; `--tiled` adds the Tiled catalog
(the unit passes it). Off by default since 2026-10-28: an unreachable
Tiled cost every page that lists a day about a minute of connect
retries, on a laptop off the lab network.

## The resource viewer (arc phase 4)

(run, device, shot) → displayable image, per the Tier A/B/C ladder in
`geecs_data_utils.io.shot_images` (moved down from `resources.py` so the
plotter resolves a shot the same way; the event-row joins are its
`row_acq_timestamp` / `row_file_shot`, the PNG `io.display_png`).
Since 0.12.0 the ladder resolves to raw pixels first
(`load_shot_array` → `ShotArray`); `load_shot_image` is the
render-one-shot wrapper over it, and per-bin averaging consumes the
arrays directly — one resolution path, one cache ride:
capture HDF5 stacks first (`geecs_data_utils.io.scan_stack` — joined by
`read_stack_timestamps` + `native_files` millisecond keys against the
event row's `acq_timestamp`, ScanAnalysis parity; NEVER by frame
ordinal when a timestamp is available — pre-scan extra frames shift
ordinals, FORMAT.md caveat a), else native files via `native_files`
exact stat-probes (legacy `ScanNNN_device_shot` names tried first, numbered
by the row's announced shot on a scan-mode run, from the s-file when the
folder catalog loaded no event table — `routes.common._file_shot`;
`read_imaq_image` loads pixels; never re-derive the filename
convention), vendor-SDK formats (`.himg`/`.has`) as a path card, never
rendered.  The event column matches through
`tiled_schema.device_acq_timestamp_column`; a device that missed the
shot 404s — a missing shot must never render a neighbour's image.  A
derived folder's capture stack (`<device>-<suffix>`, no column or record
of its own) joins on the device it is named after
(`shot_images.stack_parent_device`; `routes.common._acq_timestamp` asks
the shot table's record for that device first); a derived folder of
per-shot files still falls back to order.  Display rendering is
percentile-windowed (1–99.7) 16-bit → 8-bit PNG.  **Lazy per-shot
loading is a hard rule** (the NAS pathology is file count) — never
eager-thumbnail a scan from native files.  Device names are validated
against the scan folder's actual subfolders (path-traversal guard), and
every lookup — hit or miss — must leave the tree untouched (pinned in
`tests/test_resources.py`).

### Not every stack is pixels (0.30.0)

The same file plugin captures a device's **array** variables — scope
traces and spectra — and a native EPICS scope's IOC writes its captures
the same way, so a scan folder holds four kinds of stack through one layout
(`GEECS-Data-Utils/CLAUDE.md` § "Four kinds of stack"; a scope stack's
channels, `TraceDevice.channels`, are its enabled letters). `shot_images.stack_content(probe)` (Data-Utils) names which a device has,
from the stack's own declaration (`stack_content_kind` in
`geecs_data_utils.io.scan_stack`: the plugin writes `wave_*` attributes
for an array variable and never for an image one, and **rank alone
cannot tell `(N, H, W)` pixels from `(N, n, 2)` rows**). Anything not a
readable array stack reads as `"image"`, so a damaged or unfamiliar
stack degrades to the path the portal has always taken.

For an array device the Images page's big view draws a trace tile as a
**figure, not a PNG**: `figures.trace_figure` →
`/plot/api/images/trace`. The two transports differ on purpose — a 2048²
frame as JSON is absurd, a few thousand trace samples want the hover
readout — and the split is keyed on the stack, never guessed in the
template. The figure takes the same theme-sentinel walk as every other.

Two rules for anyone extending this:

- **The portal never un-pads and never rebuilds an axis.** The gateway
  once padded lineouts (stacks recorded 2026-09-19..24) and stores a
  waveform's axis as
  `wave_x0`/`wave_dx`; `read_1d_data` owns both facts and hands back the
  trace at its true length. A second copy of that arithmetic here is how
  the two drift.
- **Nothing resamples a trace.** Each shot carries its own axis. The
  Images strip's bin tile (below) is the one average, and it is only
  sample by sample over shots that share one x axis
  (`geecs_data_utils.io.shot_traces.average_traces`), refused otherwise —
  except an analysis output's tables, whose axis follows each shot's own
  calibration (a magspec spectrum's momentum, the author 2026-11-23):
  shots of one length average index-wise, x too, as the analysis core
  averages that measure, and the big view says so (`TraceResponse.note`).

## The 2-D map (the Plot page's view; the Grid tab until 2026-10-29)

The Grid tab moved onto the Plot page as its **2-D map** view (the
author's ruling: one tab per job; the scan page no longer has a Grid
tab, and a `tab=grid` link opens its Overview). The switch reads *XY
plot | 2-D map*; the map shares the rail's shot filters
and saves into the viewer's set: `map_value`, `map_x`, `map_y` (each
`None` = the default — Y1, the scan's variables — so a set that follows
the viewer maps each scan's own axes), `map_filter`, and `map_config`
(the statistics as `GridConfig` JSON, its column fields ignored;
checked with `analysis.parse_gridcfg`). `plotter/maps.py` resolves the
columns and writes the snippet; `/plot/api/map` answers with
`figures.grid_document`;
`plotter/static/map.js` draws both maps square, steps the cells (the
selected cell is the browser tab's, in `sessionStorage`), checks the
number boxes before saving, and links a cell to the Images page under
the same set, its big view on that cell's bin (`?bin=`: the bin's tile,
or on a shots strip its first shot).
Numerical work stays in `scan_grid`.

**Measured positions only, for now** (the author's ruling,
2026-10-29): the Plot page reads scans through the folder catalog,
whose start document names one scan variable, so a folder scan's map
has X = that variable, Y the viewer's pick, and each bin at its
measured position (`kind == "points"`). A Bluesky 2-D scan's planned
grid (both axes picked, unacquired cells drawn) needs the scan's Tiled
record: it comes back when the plotter is handed the portal's catalog
(the debt below). The map offers no "Equal cells · indexed" spacing
until then: it needs a recorded grid, and a saved one would fail every
scan's map.

The map's geometry is resolved before filters. Both maps share coordinates and selection
but use independent color scales. Figure edges preserve nonuniform/log spacing;
equal-cell mode labels indices with physical values. Square refers to pixel area,
not equal physical units. No interpolation is applied to arbitrary trajectories.
The Images link uses the same acquisition-bin column and filters as the map, keeping
original bin indices for the image endpoint. Higher-dimensional slicing is deferred.

The Plot page's copy and send-to-log act on the clicked plot, a map
included: map captions name the scalar, statistic, axes and visit, and a
sent map keeps its plotting area square (`plot_tools.js`).

## The Images tab: the plotter's second page (`/plot/images`)

The author's ruling (2026-10-28): Images is the image strip with the big
single-shot view under it, reading the viewer's set. The Plot page's
"Image strip" view moved here, and the scan page's Images pane and its
filter rail went (a `tab=images` link redirects here). One set, two
pages: the page form's `page` field says which one a save reopens
(`pages._opened`), and its `tab` field carries the Plot page's view (XY
plot or 2-D map), so a save here never moves the Plot page; a set an
older copy saved on its strip (`tab="images"`) opens the XY plot.
The rail holds what every camera shares (per bin / per shot / one per
bin, layout, tiles across, and the max tile width — `image_tile_max`, CSS
px, none by default: a column never grows past it, so a scan of one tile or
one bin stays a sensible size, and the export follows it); each camera's row has its own toolbar
(camera, colour map, z scale and levels, X-ray-hit filter, centring,
colour bar, ROI).

**Stacked cameras** (the author, 2026-11-03): `+ Add camera` stacks up
to `MAX_CAMERAS` rows, one line each, over the same tiles, so a bin
reads down the page. The first camera is the set's flat `image_*`
fields (an older set opens unchanged); the others are
`PlotterSettings.image_more` (`ImageCamera`: the same choices without
the prefix), their form fields the first camera's names with `@` and
the place (`cmap@2`, `roi@3`, `settings.camera_field`), parsed in
`settings._more_cameras` by the first camera's rules; `addcam` /
`dropcam` add and remove. ROIs stay per device in `image_rois`. Each row
is one `.strip[data-cam]` (`id="strip"`, then `strip@2`, ...); a row on
one scale keeps its bar in an end column every stacked row reserves, so
the columns line up.

**Several scans** (the author, 2026-11-08): with the set's extra scans
the strip is every scan's shots, always pooled (the Plot page's overlay /
merged switch is the XY plot's): `images.ScanSet` (`multi.scan_set` /
`multi.scan_part`) holds each scan's folder and s-file and their merged
frame with the merged bin number above, placed by the strip's X and
pooled within `merge_tolerance`. The strip's X is the Plot page's (the
author, 2026-11-08: the scan variable while autofill is on, else the
column picked; shot number gives no caption value): the captions' values
and, pooled, where each scan's bins are placed — `bx=` on every URL. A row of the merged frame is
a shot of one scan (`ScanSet.locate` / `split`), and every loader takes
either one scan's folder or a ScanSet (`images.Source`), reading each shot
from its own scan's folder by its own s-file (Data-Utils'
`shot_images.average_scan_rows`, `shot_traces.average_trace_scan_rows`:
every shot equal weight, a scan without the device left out). Captions
name the scan (`11-03 S005 shot 12`; a bin `17.5 · 2 scans · 10 shots`);
every tile and levels URL carries `scans=` and `mtol=`, so each route
rebuilds the same rows (`routes.images.opened_scans`). A strip's identity
is one object, `routes.strip_query.StripQuery`, which every image route
parses and every URL is written from: a new strip option is one field
there, and its value where the page builds the strip
(`routes.pages._camera_row`). The devices,
conditions and background are the open scan's; a shot filter can name
`scan`; the scalars are over every scan's kept shots. A shot tile carries
its own scan's uid, day and row, so the big view's processing preview
opens that scan; a 2-D map link's `?bin=` names the open scan's bins and
is ignored while scans are pooled. The rail's Scans group is the Plot
page's (`scans_group` macro), with the tolerance box and no overlay limit.

**Trace rows** (the author, 2026-11-03): a device that records traces
(`images.trace_device` → `geecs_data_utils.io.shot_traces.trace_device`:
an array stack, per-shot NI-HWS scope files — the LeCroy's `.dat` — or
per-shot `.txt`/`.tsv` files of exactly two tab-separated columns, x then
y: the spectrometers' wavelength and counts, the author 2026-11-12; or a
Thorlabs FTS spectrometer's per-shot `.csv` export, 2026-11-19) is
a row like a camera's, alone or stacked, over the same tiles. A tile is a
small server PNG (`routes.images.trace_png`, matplotlib's object API, so
Copy/Save grid keep working); a bin's tile is its shots' mean **sample by
sample, only when they share one x axis** (`shot_traces.average_traces`:
same length, same x values; a bin whose axes differ has no tile and says
why — nothing is resampled). The row's z scale is its y range (each tile,
shared over every tile through the same `levels` route, or typed in).
**Its channels** (the author, 2026-11-24: `image_channels` /
`ImageCamera.channels`, `channel@N`, the form's `"0,2,3"` from the row's
checkboxes, one per channel the file names; a set saved with one
`channel` opens on it) are **overlaid** on each tile on one axis and one
y scale (the shared range spans every picked channel), coloured by
channel number (`C0`, `C1` … in the PNG, `--trace-N` in the big view) so a
channel keeps its colour on every tile, a small legend past one; a bin
overlays each channel's own mean (`images.channel_traces`). A shot whose
file lacks a picked channel draws the others; a tile with none of them
says why. Every tile, levels and trace URL repeats `channel=` per
channel; the last checkbox ticked stays ticked. Its **x window** (the
author, 2026-11-16: `image_xmin` / `image_xmax`, `xmin@N` / `xmax@N`,
each `None` for no limit on that side) crops every tile
(`images.windowed` → Data-Utils' `shot_traces.crop_trace`, nothing
resampled), the shared y range is taken inside it, and the big view opens
on it with the whole trace still there to zoom out; tile, levels and
trace URLs carry `xmin=` / `xmax=`, a reversed window is a 422 on a URL
and on the page a warning with the whole trace drawn. A camera's colour map,
clean-ups, background, colour bar and ROI do not apply and are not shown.
`tile.png` and `levels` answer for either kind (the device decides);
`/plot/api/images/trace` is a trace tile as a figure, which the big view
draws so it zooms.
**Analysis outputs** (the author, 2026-11-23): the per-shot products an
analysis run wrote under `{day}/analysis/ScanNNN/<folder>/`
(`ScanNNN_<stem>_SSS.png` images, `.txt` column tables) are rows too,
named `analysis:<folder>` (the folder's own series) or
`analysis:<folder>/<series>` (`geecs_data_utils.io.analysis_outputs`).
The picker lists the analysis folders after the device folders (one more
listing), marked `analysis · <folder>`; a picked folder of several series
offers each (`images.devices(folder, picked)`). An image output is a
camera row, a table a trace row whose channels are its y columns. A shot
is its series' file of that number, never a neighbour's (an output that is
one capture stack: the frame with its source camera's stamp); no processing
recipe is offered on one (`/api/run/{uid}/device`). A recipe may read one
(`input.folder: analysis:<folder>[/<series>]`, ScanAnalysis' rule): the
Analysis tab lists it applicable where that output folder exists, and its
previews resolve the shot through `_image_folder`, which checks such a name
against the scan's analysis folder by the same reader.
**Physical axes** (the author, 2026-11-24): an image output with axis
tables (`images.calibrated_device`: a magspec's `-interpSpec` momentum and
`-interpDiv` angle siblings, `geecs_data_utils.io.magspec`) offers
"pixels | GeV/c · mrad" on its row (`image_axes` / `ImageCamera.axes`,
`axes@N`). On its axes a tile is charge density, pC/mrad/(GeV/c)
(`images.calibrated_tile`: each shot's image on its own axes, its
background and hit filter applied in the PNG's counts, never centred —
centring would move charge off its momentum and angle, so the row hides
the box — then `magspec.charge_density`; a bin's shots averaged index-wise
with their axes, `magspec.average_shots`; a shot missing a table left out),
drawn by matplotlib with titled axes and, with a bar, a titled colour bar
(`routes.images._calibrated_png`), the big view the same at full size;
the shared scale is in that unit, and the row's one bar names it.
`tile.png`, `levels` and every URL carry `axes=true`; on any other device
it is ignored. A tile is kept under the image's and both tables' folder
times, so a table landing after its image is read again; whether a device
has its tables is remembered while those three times hold. The ROI stays in pixels (the axes crop with it).
`plotter/static/images.js` draws the **big view**: one bin or shot at
full size with **every camera row stacked in it** (the author, 2026-12-02:
the rows line up tile by tile, so one index serves all; a click on any
row's tile opens that bin or shot, ‹ › steps every row together; one
`<figure class="big-row">` slot per row with tiles, the first row's ids
plain, the others' `@N`, each named when there are several). Each row is
its tile's own picture (its ROI, levels and colour map), redrawn whenever
that tile's picture changes (a shared z scale read late, a new colour map)
through a `MutationObserver`; a trace row is its figure. With a recipe
picked for a camera row (each row its own choice, remembered per device),
a shot there is the portal's processing preview instead
(`image.png?processing=`, the whole frame on its own levels; the choices
are `/api/run/{uid}/device`'s `processing_options`). **Send to logbook**
on the big view (with `--logbook-url`) posts the rows as shown as one
picture, each under its row's name and all under the scan and the
bin or shot (`GeecsExport.stacked` in `strip_export.js`, the grid
export's white ground), through the same send drawer and route as the
grid's; it is refused while a row is still loading, and a row without a
picture is a "no image" band under its name. A bin has no processing (the author's choice:
it always matches its tile). The shot filters apply here too (the
author, 2026-11-03, reversing the strip-shows-every-shot rule): the
rail shows the same Shot filters group, and a strip keeps only the
passing shots (`images.shot_rows` → `keep`; a bin averages or picks
from its passing shots and drops out with none, a bin tile's index is
its place among the bins left). A bin tile's URL and the levels route
carry the set's filter JSON (`filters=`), so every route resolves a
tile's rows alike; a shot or picked tile names its row and needs none.

**Manual bins** (the author, 2026-12-14): the set's `bin_config` (the ⚙
bins drawer, on both pages) bins the strip too when its `bin_col` is not
`Bin #`: a column named, or `analysis.FOLLOW_X` (`"@x"`), which every route
resolves to the page's X (`analysis.follow_x`; X "", the shot number, → `Shotnumber`, so a no-scan splits into runs of shots) before
anything bins, so no primitive sees the token. `images.manual_binning`
keeps the fields that pick a bin's shots (`bin_rows`: the column, edges,
width, Data-Utils' `bin_count`, quantiles, `min_count`), and every bin
tile, levels and trace URL carries them as `bins=` (the route's
`Opened.bin_col` is then that config, over several scans' merged frame
too, in place of the merged number). The shot filters go into
`bin_rows` as its mask, so a width's or a count's range is the kept
shots', as on the binned plot. A manual bin's caption leads with its
centre (the scan variable's value after it, unless that is the column
binned by), and a shot tile's `bin` is its centre; a 2-D map's `?bin=`
names a `Bin #`, so the big view ignores it while manual bins are on
(`data-manual-bins`), as it does for pooled scans. The drawer offers no
width, count or quantiles with `Bin #`: the strip keeps one tile per
`Bin #`, so the plot must too.

**What a column means** (the author, 2026-12-14): `plotter/meanings.py`'s
`ColumnMeanings` joins two sources under `--configs-root`: the
experiment's `column_descriptions.yaml` (GEECS-Schemas'
`ColumnDescriptions`, keyed by a column's device name or its alias, looked
up in that order) and the analyzers tree (each recipe's columns named by
`AnalysisRecipe.scalar_column`, the one rule ScanAnalysis writes by, with
the measure's `scalar_docs`; a scalar job's columns their `description`,
formula or labels). The file wins over a recipe. Both are re-read when
their files change, checked at most every `RECHECK_S`; a bad file or
recipe describes nothing and never breaks a page. The pick lists carry
each meaning as an option's `title` (outdated and unused greyed), the
picked X and Y show it under the picker, and `/plot/columns?day=&scan=`
lists every column of the scan (without a scan, the file's entries). Read
only: the file is the configurator's.

**Scan conditions** (the author, 2026-11-05): above the strip, one line
per condition column of a scalar-columns job (`plotter.scans.conditions`
over `geecs_data_utils.scan_conditions`: the labels from the scan's own
analysis folder, the values from the s-file) — the scan's label, or
*mixed* with a "changed mid-scan" chip and the split, `unknown` counting
shots with no value; a "?" unfolds where they come from. Per tile or on
other pages: not yet.
The shot filters' editor (`plot_tools.js`) offers a condition column's
labels (`#filter-conditions`, `scans.condition_labels`: the open scan's)
as "is / is not <label>", stored as the label's number for both bounds —
the filter model is unchanged.
Under them, the **scan scalars** (the author, 2026-11-05): the s-file
columns the viewer picks in the rail's Scalars group (`image_scalars`,
none by default; `scaladd` / `scaldrop`, at most `MAX_SCALARS`), each
summarized over the shots the strip shows (the shot filters apply) with
one statistic for all (`image_scalar_stat`: mean ± std, median
[quartiles], mean ± std. error) — `plotter.scans.scan_scalars` over
Data-Utils' `binning.summarize_columns`, so no statistic is written here.
A column of **words** (`tiled_schema.text_columns`: the s-file's text
cells, such as a MANPAR boolean's `on`/`off`; the author, 2026-12-03) is
offered in the same picker, never as a plot axis, and reads like a
condition (`binning.summarize_words`, a `ScanCondition`): `on`, or
`mixed (on 30 · off 5 · unknown 2)`. Its kind is the whole scan's (with
several scans open, a column numbers in any one is a plot pick), so a
kept subset never turns a numeric column's stray text into its value.
The copied/saved grid prints the conditions on one line and the scalars
on the next (`data-conditions`, `data-scalars`); the export draws each
tile at its on-screen size by default, the `full res` switch (per
browser) at the pictures' own resolution. **Send to logbook** (with
`--logbook-url`, the author 2026-12-02) posts that same picture through the
Plot tab's send drawer and route (`PlotTools.openSendImage`, the settings
set frozen with it as a plot's is); a full-res grid over the send cap
(`MAX_PLOT_BYTES`) is refused with the reason.
`/plot/api/images/scalars?day=&scan=&cols=&stat=&filters=` answers the
same numbers with the snippet that rebuilds them.

**Background subtraction** (the author, 2026-11-03): the rail's
Background scan (`image_bg`, a `ScanRef`, any day) names a scan whose
average each camera takes off each of its shots, first (before the
X-ray-hit filter, the centring and the ROI). The background is that
camera's tile over every shot of the background scan
(`images.background_array`, through `kept_tile_array`, so it is read
once); `images.Background` keys the cache on the scan's folder. Tile
and levels URLs carry `bg=YYYY-MM-DD:N`; a camera row's bg / no bg
toggle (`image_bgsub`, `ImageCamera.bgsub`) leaves it off that camera.
The big view's processing preview (a recipe's) does not subtract it. A
trace row's tile opens in the big view as its figure
(`/plot/api/images/trace`), with no processing choice. Tiles carry their bin label
(`images.Tile.bin`), which is how a 2-D map cell opens on its bin. The
selection is the browser tab's (`sessionStorage`), never the set's. Like
the Plot page, it opens the portal's own experiment only (the author:
one experiment at a time).

## Processing migration (0.31.0)

`processing.py` owns the temporary backend choice and the portal display style,
not numerical algorithms. Discovery/reads delegate to Data Utils, schema
validation to GEECS-Schemas, execution/rendering to geecs-analysis. Explicit
scan runs still use ScanAnalysis's
factory. Bin images process each shot before averaging and omit shot overlays.
The image preview source ladder is unchanged; trace rendering accepts already
loaded Nx2 data but does not add native trace discovery to the preview yet.

Camera file backgrounds use `scan_analysis.core_inputs.prepare_recipe`, shared with
future scan execution: one load per prepared run, legacy constant fallback on
read failure, hard errors for loaded geometry mismatches. Unsaved previews use
their supplied document without saving it. No device-directory context is
invented for previews, so `{scan_dir}` remains literal there as before.
