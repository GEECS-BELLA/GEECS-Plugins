# Scan types post their plots to the logbook — recommendation

## Context

Operators want a scan's standard plots in its logbook entry without sending each
one by hand from the Plot tab. The idea: say what kind of scan it is (a **scan
type**), and the type decides which plots are posted to that scan's logbook entry.
The pieces already exist: the portal posts a PNG into a scan's entry over the
logbook's public HTTP API (`GEECS-DataPortal/geecs_portal/logbook_send.py`,
`send_plot`). It can take a `path` to an analysis artifact instead of image bytes
(GEECS-MCP posts this way), and it runs one recipe on one scan on request
(`analysis_runs.py`, the Analysis tab's `POST /api/run/{uid}/analysis`).
`AnalysisGroup.upload_to_scanlog` is the retired LogMaker version of the same idea.

Your four answers, and your follow-up:
- **Plots: all three kinds.** (1) The Analysis tab's summary plots: recipe
  summary PNGs the analysis already writes under `analysis/ScanNNN/`.
  (2) Plot-tab XY plots and (3) Images-tab grids (one camera or diagnostic per
  row). Both of these are drawn from a shared settings set
  (`plot_settings/<stem>.yaml`, one `PlotterSettings` model behind both pages; the
  set's `page` field says which page it draws). Recipe figures ship first; the two
  set-based kinds come in slice 2.
- **Where the type is chosen:** the web scanner stamps it at submission, and a
  logbook tag sets it after the fact or overrides it. The tag is the only route
  for Master Control (LabVIEW) scans.
- **Entry:** one `agent_draft` entry per scan, holding every plot. A person keeps
  or deletes it.
- **Trigger:** choosing the type. A type stamped at submission posts when the scan
  closes; a type tagged in the logbook posts at once, or when the scan finishes if
  it is still running.

## Recommendation

### 1. Where the type lives (and which one wins)
- **Scanner stamp:** the web scanner's form gets a scan-type select (a preset may
  carry a default). The value goes into `md["geecs"]["scan_type"]`, and
  GeecsBluesky's `callbacks/scan_info.py` writes it as a `[Scan Type]` section
  (`Name = <type>`), the same pattern as `[Scan Log]`.
  `geecs_data_utils.scan_info` reads it, so the logbook, the portal and the MCP
  all see it.
- **Logbook tag:** a "+ type" picker on the scan card writes an ordinary kept note,
  `Scan type: Energy scan #type-energy-scan`. The type is something a person
  claims, so it belongs in the commentary store; no new column, and it follows
  the same rule as `#conclusion` (`conclusion.py`).
- **Which one counts:** the newest kept `#type-*` note on the scan, else the
  ScanInfo stamp, else no type. The logbook shows it as a chip beside the
  conclusion. The logbook works the type out when it draws the page and stores
  nothing extra; a type is saved only as a note.

### 2. Defining "scan type → plots": a new GEECS-Schemas kind, `scan_type`
`geecs_schemas/scan_type.py`: `ScanType`, stored at
`<experiment>/scan_types/<name>.yaml`, operator tier. The configurator draws an
editor for it from the schema, with no code of its own.
```yaml
label: Energy scan
description: Gas-jet energy scan; magspec + charge.
recipes:                       # Analysis-tab summary plots (slice 1)
  - recipe: py-magspec
    summaries: [waterfall, scalar_fit]   # omit = every summary the recipe draws
  - recipe: ict-charge
plot_sets:                     # shared settings sets (slice 2)
  - charge-vs-param            # an XY plot set  -> the Plot page
  - magspec-and-ebeam-strip    # an Images set   -> the stacked-camera grid
```
A set is named by its stem in `plot_settings/`. The set's own `page` field says
whether it draws as an XY plot or an Images grid, so the scan type does not
repeat it. The posted scan replaces the set's saved day and scan; every other
control comes from the set (axes, filters, binning, fits, cameras, ROIs, scalars).
- The tag is derived from the file stem (`type-<stem>`) and is never stored, so
  the tag and the file cannot disagree. Stems must fit the tag rule: 27 characters
  or fewer, so that `type-` plus the stem stays within the 32-character limit.
- Registry entry, tier, `KIND_STORAGE` row and published JSON schema, all four
  together, enforced by `tests/test_storage.py`.
- **Not an extension of `AnalysisGroup`.** A group is the batch worker's list of
  analyses to run over a day. A type is a label operators pick and a list of
  figures to post. A type names recipes directly, so a recipe that is in a group
  and in a type is still one file. **Not a logbook template either:** templates
  are markdown seed text that the configurator does not edit, and they must never
  enforce anything.

### 3. Who renders and posts: the portal
New portal route `POST /api/scan/{day}/{n}/type-plots`, body
`{scan_type, author, redo?}`. It runs on the portal's existing single analysis
worker thread, one job per scan:
1. Read the `ScanType` from `--configs-root` (the shared plot sets are already
   read from there).
2. Wait for `geecs_data_utils.data.sfile.scan_is_settled`. The wait is bounded
   (for example 2 h), kept in memory and forgotten on restart; the logbook card's
   retry button covers that case.
3. For each recipe whose outputs are missing (or all of them with `redo`), run it
   through `analysis_runs` (the existing `ScanAnalyzer.run_analysis` path).
4. Collect the summary PNGs the type names from the run's artifact listing, and
   post them with `logbook_send` by `path`.

Why the portal: it already holds the send code, the path-containment rule, the
recipe runner and an HTTP client of the logbook. The logbook imports neither the
portal nor ScanAnalysis, and the worker carries no logbook client.
`GeecsAnalysisWorker`'s rule that analysis never runs without an operator behind
it still holds: every run starts from an operator's act, whether a type picked or
a scan submitted with a type.

**Drawing the set-based plots (slice 2).** Both pictures are made in the browser
today: the XY plot is Plotly drawn client-side, and the Images grid is put
together on a canvas by `strip_export.js` (`GeecsExport.stacked`) with its
conditions and scalars lines. **Recommended: a headless Chromium (Playwright)
that opens the portal's own page** (`/plot/?set=<set>&day=&scan=`, or
`/plot/images?…`) in a read-only render mode and calls the same export functions
the Send button uses. The PNG then matches a hand-sent one exactly, and no
drawing code is written twice. Opening a set writes nothing (only a change
copies it), and a render-mode flag makes sure of that. Its settings are frozen
into the entry the same way a hand-sent plot's are (`frozen_settings`).
- **Cost:** Playwright and a Chromium download on the services box, kept in a
  portal extra (`render`) so other hosts don't install it. One browser at a time
  on the job thread.
- **Rejected:** drawing the figures again server-side (kaleido for Plotly, PIL
  for the grid). That gives two copies of the grid layout and the caption lines,
  which would drift apart from the page's.

Who calls the route (server to server, HTTP only, no import edges):
- **The logbook**, right after the type note is saved. This needs a new
  `--portal-url` option, the mirror of the portal's `--logbook-url`. The browser
  cannot make the call itself, because the portal sets no CORS headers.
- **The web scanner**, on the stop document of a run stamped with a type. This
  needs `--portal-url`. A run that was aborted or failed posts nothing.
- **A person**, through a "post type plots" button: on the portal's Analysis tab
  in slice 1, and as the logbook card's retry.

### 4. The entry's shape and idempotency
- **One entry per scan**: `kind="agent_draft"`, a fixed author `type-plots`,
  `payload=AnalysisPayload(analyzer="scan_type:<name>", figures=[…paths])`. The
  payload is the machine-readable record of what was posted. The body is one
  heading line (`Energy scan — standard plots`) followed by the images in one run,
  so the logbook lays them out as a grid.
- **Finding the entry:** before posting, the portal asks the logbook for this
  scan's `type-plots` entries. This needs a small addition to the logbook:
  `GET /api/entries?day=&scan=&author=&kind=`, a scan filter on
  `NotesStore.query`, which already filters by author and kind.
  - **No entry:** create one.
  - **A draft exists:** rewrite it in place: new body, upload new figures, remove
    figures no longer linked. Versions are checked optimistically, and on a 409
    the portal reads again and retries once. A re-run or a type change therefore
    never creates a second draft.
  - **A person already kept it:** do not edit it. Create a new draft instead,
    whose first line links the kept entry (`entry/<id>`). Nothing a person
    accepted is rewritten by a machine.
- **The type changes:** the new type note wins, and the call redoes the draft
  with the new type's figures. The draft's `analyzer` field says which type it
  shows.
- **Nothing to post** (recipes produced nothing, or the scan had no data): no
  entry is created, and the route's reply says why. The logbook card shows it in
  the type chip's tooltip.

## Slices (each one PR into `users/ajgonsalves`)
1. **Schema + portal route (built).** The `ScanType` kind (label,
   description, recipe ids; the configurator's blank); the portal's
   `POST /api/run/{uid}/type-plots` job; the Analysis tab's "Post to the
   logbook" panel. As built it differs from the design above: the draft is
   found through the logbook's existing `GET /api/day/{day}/entries`
   (filtered by scan, author `type-plots` and kind in the portal), so no
   logbook change; a draft counts as untouched while `edited_by` is none or
   `type-plots`, and a person's edit makes the next post a new draft, as a
   keep does; a type posts every summary a recipe draws (no per-recipe
   `summaries:` pick yet) and no example type ships until real ones are named.
   Review: adversarial (writes and an HTTP contract). Owed from its review:
   each post uploads its figures again and the logbook has no attachment
   delete, so a rewritten draft keeps earlier uploads unreferenced; a
   logbook attachment delete (or reuse by name and size) closes it.
2. **XY plots and Images grids (built).** As built: a set does not store
   which page draws it (the page form's `page` is not saved), so a type's
   entry names it: `plot_sets: [{set: <stem>, page: plot|images}]`. No
   render-mode flag was needed: a GET of either page with `day`, `scan` and
   `set` already saves nothing, and the renderer aborts every non-GET
   request on top. The hook is `window.GeecsRender.picture()`; the
   renderer is `geecs_portal.render` (a browser per set). Deploy: both
   extras on every install (`--extras "analysis render"`) and
   `playwright install chromium` as the service account (DEPLOYMENT.md).
   The configurator is deployed with it: it judges fetched commits with its
   own GEECS-Schemas, and on the PW box (2026-12-10) an older one refused the
   first type with `plot_sets` and blocked saves until it was updated.
   As designed: `plot_sets:` on `ScanType`; the portal's
   `render` extra (Playwright); a render mode on `/plot/` and `/plot/images` that
   draws one scan from a set without saving and exposes the export functions;
   the job renders each set and posts it, with its settings frozen, into the same
   draft. Deploy note: install Chromium on the box. Review: adversarial.
3. **Logbook picker + chip.** *Built.* As built: the list comes from the
   portal (`GET /api/scan-types`), not the configs checkout, so the logbook
   offers exactly what the portal can post and reads no `scan_type` file
   itself; the portal takes a scan by day and number
   (`/api/scan/{day}/{n}/type-plots`, the folder checked against both).
   The logbook writes the `#type-*` note first, then asks; a scan still
   recording waits in the logbook's memory (asked again every 10 s, up to
   2 h), not the portal's, and a restart forgets it (the card's **post**
   asks again). The head row shows the type and the post's state, moved by
   the day stamp. As designed: the "+ type" picker on the scan card, the
   `#type-*` note, the chip that works out which type counts,
   `--portal-url`, and the server-side call with a retry button. Master
   Control scans are fully covered from here.
4. **Scanner stamp.** *Built.* As built: the scanner asks the **logbook**,
   not the portal (`POST /api/day/{day}/scans/{n}/type-plots`, the card's own
   verb, `--logbook-url`), so the card shows the post and the logbook's
   waiting and following do the rest; the form's list is the logbook's
   `GET /api/scan-types`, and a logbook whose `/health` names another
   experiment is refused. A stop with `exit_status` success posts (a Stop
   is a success in Bluesky); abort and fail post nothing. The stamp is the
   type until a kept note claims another. As designed: the scanner form's select and the optional `Preset` default
   → `md["geecs"]["scan_type"]`; GeecsBluesky's `[Scan Type]` section, with
   `EVENT_SCHEMA.md` updated if the start document's metadata contract is written
   down there; Data-Utils' reader; the logbook chip falls back to the stamp; the
   scanner calls the portal on the stop document. This touches scan submission, so
   it gets adversarial review and its PR body carries a hardware-verification
   section (owed until a lab scan).

## Files touched (representative)
- `GEECS-Schemas/geecs_schemas/scan_type.py`, `storage.py`, `__init__.py`, published schema
- `GEECS-DataPortal/geecs_portal/logbook_send.py` (rewrite a draft in place), `analysis_runs.py` (reuse), a new `type_plots.py`, the Analysis tab template/JS
- `GeecsLogbook/geecs_logbook/routes/entries.py` + `store.py` (scan filter), `conclusion.py` as the pattern for a new `scan_type.py`, scan-card template
- Slice 2: `GEECS-DataPortal/geecs_portal/plotter/` (render mode on both pages, `static/strip_export.js` / `plot_tools.js` export entry points), a new `render.py` driving Playwright, `pyproject.toml` `render` extra
- Slice 4: `GeecsScanner/geecs_scanner/service/`, `GeecsBluesky/geecs_bluesky/callbacks/scan_info.py`, `GEECS-Data-Utils/geecs_data_utils/scan_info.py`

## Verification
- Unit: schema round trip and storage agreement; the portal job against a
  hand-made scan folder and a fake logbook (create, rewrite the draft, kept → a new
  draft, nothing to post); the logbook filter; the contract test between the
  portal and the logbook.
- `./scripts/check.sh --all` before each PR.
- On the PW box after deploy: write one type in the configurator, post it on a
  finished scan from the Analysis tab, check the draft on the logbook day page,
  post again and confirm there is still one entry, keep it, post again and confirm
  a new draft appears.

## Still open (raise during slice 1)
- The first one or two real types and their recipes. Name them and slice 1 ships
  with them as examples.
