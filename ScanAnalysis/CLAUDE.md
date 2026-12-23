# ScanAnalysis — Developer Context for Claude

Post-scan analysis framework: the post-scan runner of GEECS-Analysis' one
recipe (`docs/analysis/core.md`; the other runners are the portal preview,
GeecsLiveAnalysis and GeecsBluesky's optimizer). Explicit portal and Python
runs execute recipes over completed scans. LiveWatch and Google Docs uploads
are retired; the analysis worker's watch (below) analyses a day's new scans
only once an operator starts one.

## Package Layout

```
scan_analysis/
  base.py                          # ScanAnalyzer abstract base class (the contract CoreScanAnalyzer and the .himg jobs honour)
  core_recipe.py                   # ScanRecipe: the one host-side view of a recipe (source, runner, planner, sink)
  core_inputs.py                   # core compilation + loaded file-background and table bindings + services
  core_services.py                 # the services a measure names (the FROG retriever, the WaveKit engine), built from config.ini + the scan's stack
  core_backgrounds.py              # scan backgrounds: exact strip-wise per-pixel statistics over a scan's frames, cached
  core_source.py                   # completed-scan native/stack input mapping and reads
  core_scan.py                     # write-free scan preparation, grouping and execution
  core_products.py                 # write-free average/bin and summary product planning (ProductCollector streams it)
  core_workers.py                  # the worker count a run gets: recipe request, host cap (config.ini), small-run floor
  core_sink.py                     # legacy-named HDF5/PNG product writes under analysis/ScanNNN (+ parse_output_filename, their inverse); draw_product / draw_summary; per-shot sidecar tables beside the raw file; sibling outputs (magspec -interp/-interpSpec) beside the device folder; ShotStore (a measure's per-scan HDF5 of every shot's frame + extras); analysis images (a measure's per-shot images under analysis/ScanNNN/<output><suffix>/: a PNG per shot, or one stack for a stack source, which names its source camera for analysis_outputs' reader; a PNG run removes the stack an earlier run left once its first PNG is written); analysis tables (a measure's per-shot text tables there, `Scan{NNN}_<folder>_<shot>.txt`, which it reads too)
  core_preview.py                  # the portal's previews of an unsaved recipe through the run's own calls (frame; a summary's layout over a few shots)
  core_analyzer.py                 # CoreScanAnalyzer: the one analysis route behind the ScanAnalyzer contract
  recipe_record.py                 # RunRecord: the history of what ran, one JSON per run (recipe, commits, outcome, shots and files written)
  route_compare.py                 # snapshot + compare two analysis trees (one equality rule); goldens on disk
  task_queue.py                    # Task claiming, heartbeat, YAML status system (run_task: one task)
  worker/                          # the analysis worker's job runner: jobs.py (Worker, a job = a group over a
                                   #   day's scans, run task by task through the queue; the watch), processes.py
                                   #   (a task in its own process, and what may run beside what). Its HTTP API
                                   #   and command are GeecsAnalysisWorker's: no web code here
  config/
    loader.py                      # load_diagnostic(stem | path): one document, the config.ini root as the default tree
    diagnostic_factory.py          # create_scan_analyzer(AnalysisRecipe | HimgJob)
    analysis_group_loader.py       # discover_analyzers/groups + load_analysis_group,
                                   #   ResolvedDiagnosticConfig (the models: geecs_schemas.analysis)
  services/                        # the vendor launchers core_services builds (moved from the retired ImageAnalysis):
                                   #   frog_dll_retrieval.py + _frog_dll_worker.py (FrogDllRetrieval, Kane's 32-bit FROG.dll),
                                   #   wavekit_doctor.py (geecs-wavekit-doctor); the WaveKit engine itself is geecs_data_utils.wavekit, shared with the live wavefront
  tools/
    spectral_interferometry.py     # one-file command: read a spectrum (data-utils' reader), run the core's
                                   #   spectral interferometry, print JSON / save the figure where told (never beside the data)
    frog_transfer.py               # one-file command: two FROG recipes' tables of one scan (the wanted FROG's
                                   #   -spectrum-corrected when written, the measured FROG's -spectrum) → the transfer
                                   #   table a frog_ptycho recipe's `transfer` input reads, written where told
  analyzers/
    common/
      scalar_columns.py                # the scalar-columns job (ScalarJob): formulas over s-file columns, merged back into the s-file
      himg_kinds.py                    # the .himg jobs (HimgJob documents), run out of process: HimgToStackAnalyzer (folder → capture stack),
                                       #   HimgCompactAnalyzer (verify, then DELETE the .himg — destructive), HimgRestoreAnalyzer (rebuild them)
```

The legacy route — `SingleDeviceScanAnalyzer` and the `Array1D` /
`Array2D` wrappers around an ImageAnalysis analyzer, their renderers,
`ScatterPlotterAnalysis` — was retired in #1039 (2026-10-16); its last
state is the tag `legacy-analysis-final`. Never adopt it in new code: the
core route serves every kind, and `tests/data/golden/` pins the trees the
wrappers wrote (see "Goldens" below).

## Config System (YAML → Pydantic → Factory → Instances)

`core_inputs.prepare_recipe` prepares a document for the numerical core. It is
shared with portal processing/unsaved previews. Compile capabilities before any reads, then load backgrounds once via
data-utils and bind immutable Frames. Failed file loads retain the constant
fallback; loaded shape errors propagate. `data_dir` means the device directory
when resolving `{scan_dir}`. Context-free previews leave that placeholder
literal. This adapter never mutates the caller's config. A scan background
(`scan.background_source` `scan_number` / `from_current_scan`, a recipe's
`from_scan` input) is computed by `core_backgrounds.resolve_scan_background`
before any shot is read: the mean of a dark scan's frames, or the median /
a percentile of this scan's, exact — a float64 running sum for the mean, and
for order statistics one pass into a native-dtype scratch copy (in memory
when small, on disk otherwise) reduced a strip of rows at a time, so memory
is frames × one strip. Pinned bit for bit against the legacy whole-stack
aggregation. It is cached in the analysis tree of the scan it comes from
(`analysis/ScanNNN/<device>/<device>_background_{avg|median|pNN}.npy` — a
dark scan's mean is the legacy wrapper's own file); a missing source scan
raises, never creates. A `from_scan` naming a `scan_type` instead of a number
is resolved first (`core_inputs`, `core_backgrounds.latest_scan_of_type`): the
latest scan of the day before the analyzed one whose ScanInfo `[Scan Type]`
names that type — the web scanner's stamp; a type claimed only by a logbook
note is not seen — then computed as that numbered scan; none found applies
the input's `fallback_level` as a constant with a warning, else raises. `compute_scan_backgrounds=False` (every preview)
only reads that cache and refuses otherwise (`ScanContextRequired`, an
`UnsupportedRecipe`): a per-request view never reads a whole scan or writes.
A measure that names a service (`frog`: the FROG.dll retrieval; `haso`:
the WaveKit engine — external programs per frame) gets it from
`core_services.services_for(measure, data_dir=...)`, built from
this host's `config.ini` when the run is prepared — a host without the DLL
fails there, before any shot is read. The WaveKit engine is also built from
the scan: it needs one `.himg` header of the sensor, taken from the device's
capture stack (`core_source.stack_required` — an unconverted scan is
refused as `StackMappingUnavailable`, i.e. `no_data`, naming the
`himg_to_stack` converter). The same rule sits in `core_source.prepare_source`
and `core_backgrounds`: `.himg` frames (`file_tail: .himg`) are read through
the stack only, never per shot. `prepare_recipe(services=False)` refuses
such a recipe with `ServicesNotRequested` (an `UnsupportedRecipe`):
`core_preview.prepare_document` defaults to that, so the portal's shot
browser keeps its old route (which refuses FROG) and never starts the DLL
per view; `preview_frame` / `preview_summary` — the portal's explicit
previews — and scan runs ask for services.

`core_source.prepare_source` maps a completed scan's scalar rows to native
files or capture-stack frames through data-utils. The returned `RecipeShotSource`
snapshots references and reader settings, retains `ShotRef` indices, and loads
native arrays without dtype conversion or caching. Diagnostic identity selects
timestamp columns; `scan.device` selects the folder/native filename stem.
Camera stack preference may fall back to native files; stack-only traces cannot.
The source never creates folders or writes files. Hosts must wait for scan
completion before discovering HDF5 stacks over SMB. Reader metadata is not
returned by this raw-array adapter; recipes supply configured labels/units.
The source is the run's loader (callable per shot) **and a context manager**:
`PreparedScan.run` enters it once, and a pooled run enters it once in every
worker, so one capture stack is opened once per run/worker and read through
`scan_stack.read_frame`, not once per shot (each open is several SMB round
trips). Outside the context a read opens and closes by itself, as before.
Handles never pickle (`__getstate__` drops them; the source travels closed)
and are closed on completion, error or an early `close()` of the run's
iterator — `open_stacks` shows what is held, and `tests/test_core_streaming.py`
pins one open per run. Trace stacks (`pva_stack`) still open per read inside
the shared 1-D reader; a one-handle path for them is a data-utils change.
A stitched line input (the legacy `line_stitcher`; a recipe's
`input.siblings`, the document's `sibling_folders`) maps every sibling
folder the way it maps its own — each sibling's device is its folder less
the input folder's suffix, so its own timestamp column joins its own files
(the legacy stitcher's filename swap finds nothing on native timestamp
names) — and `load` returns the input's trace joined with each sibling's
same-shot trace, sorted by x with the legacy sort. A shot or folder a
sibling lacks is stitched without it, with a warning. With `input.stitch_at`
(the document's `stitch_cuts`: one cut per sibling in the files' own x,
before `x_scale`; the segments in authored
order from low x to high) each segment keeps only its half-open window
(`core_source.stitch_window`; a sample at a cut is the higher segment's)
before the join, so an overlap is cut rather than interleaved; a missing
segment leaves a gap and the others' windows as they were. The stitched TSVs
the legacy analyzer wrote into the scan folder are dropped on this route
(owner ruling 2026-09-27); the processed trace is saved under `analysis/`.
A joined trace is unevenly spaced, so its `rms`/`fwhm` are measured over x
on this route (GEECS-Analysis 0.26.0, #1029: the rms Δx-weighted, so it
does not depend on how densely each camera samples) where the legacy
analyzer counted samples times one spacing; `route_compare.compare_snapshots(nonuniform_axis=True)`
is the one allowance for that (the harness's `--nonuniform-axis`), and
`tests/test_core_stitch.py` compares the two routes through it, everything
else exact.

An **earlier analysis's per-shot outputs** are an input too: `input.folder`
`analysis:<folder>` (the folder's own series) or `analysis:<folder>/<series>`
reads `analysis/ScanNNN/<folder>/` — the `Scan{NNN}_{stem}_{shot}.{ext}`
files a pipeline wrote there, `py-magspec-interpSpec`'s spectra or an image
series — through data-utils' reader of them (`io.analysis_outputs`, the one
the portal's Images page draws them with). `source_directory` resolves the
folder by path; `output_references` maps each row's shot to its series' file
of that number (the announced shot on a scan-mode run, `file_numbers`), only
when it exists — a shot the earlier run did not write is missing, never a
neighbour's file; an output that is one capture stack (an analysis image of
a stack camera) maps by its source camera's stamps, never by position
(`tests/test_analysis_stack_reader.py`) — and an output the scan has none of raises
`OutputUnavailable`, which the analyzer reports as `no_data`. The recipe's
`device` stays a plain name, since it names what the run writes; the schema
refuses an `analysis:` device, an output folder equal to the input's, a
`file_tail` (the series picks the files), `format: device_hdf5` (the
output's own files decide), a sibling that is not an `analysis:` output too
(or is the recipe's own), and a `from_scan` background, which is a
device's raw frames (pinned in GEECS-Schemas' `tests/test_analysis_recipe.py`;
the reading in `tests/test_core_analysis_input.py`). Its `{scan_dir}`
is that output folder. Its `siblings` map through `output_references` as the
input does; one that gives no shot is stitched without, with a warning, as a
missing device folder is, but the run is then degraded and its record names it
(its producer may not have run yet; `tests/test_core_stitch.py`). The producer is another run — another pipeline's `py-*` folders, or a
recipe whose measure declares analysis images (`aperture_beam`'s
`<output>-recon/`, below) — and nothing orders the two unless a group's
`priority` does: run before the producer, the task is `no_data`;
mid-way, it analyses the shots present and logs how many have no file. A
task queue or watch records either and does not come back, so such a recipe
is rerun (redo) once its producer has finished.

`core_scan.prepare_scan` snapshots config, rows, source, recipe and scalar naming
for one explicit run. A measure that reads a recorded column per shot
(`pipeline.shot_scalar_columns`: the magspec field) gets its finite cells on
each shot's `ShotMeta.scalars` (`shot_metadata`; the column is found with or
without its alias suffix, `sfile_column`, and keyed by the recipe's name; a
NaN or absent cell is left out, so the measure's fallback applies), passed to `run_units` as
`shot_metadata`. Table inputs (`recipe.tables`) are read in
`core_inputs.prepare_recipe`, a relative path against
`config_roots.scan_analysis_config`; an unreadable table fails the run.
`PreparedRecipe.tables` keeps every one of them by key (the measure's are
also bound in `inputs`; a summary's are not, since `bind_inputs` keeps the
measure's alone), and the analyzer hands them to `save_products(...,
tables=)` and the preview to `draw_summary`, which passes a kind the
tables it registered (`frog_compressor`'s spectrum) as keywords — one it
needs and was not given is a `RenderError`, a skipped figure. `PreparedScan.run()` streams core `UnitResult` outcomes;
`scalar_records()` projects bare scalars to `{output_name}_{key}{metric_suffix}`
without mutating the result or caller's rows. Per-bin updates include all bin
members even when some inputs fail. Groups follow scalar-row order; empty bins
are omitted and missing bin values form no group. Duplicate/nonpositive shot
numbers and fractional bin ids are explicit preparation errors. No sinks or
legacy factory route change are included in this adapter. `run(workers=N)`
hands the count to the core's ordered pool (`geecs_analysis.engine.stream`);
the outcomes arrive in group order whatever the count.

`core_products.plan_products` chooses saved average/bin measurements and ordered
summary panels without rendering or writing. Preserve the old figure gate
(more than two successful execution units), separately from scalar persistence.
Noscan means are unweighted over successful units; scanned per-shot summaries
use NaN-aware post-analysis bin averages, while raw-bin mode reuses its outcomes.
Scan positions average all scalar rows in each bin, including missing inputs.
Line sort requests bypass scanned-bin rendering; finite/bounds/sigma filtering
changes waterfall rows only, not the all-unit average. A camera noscan average whose
measure names a figure layout (`Measurement.layout`) and binds nothing
(no service, frame input, table or channel) is measured once more on the
averaged frame for its overlays only, so its figure shows what a shot's
does; its scalars stay the means of the shots' (`prepare_average`, the one preparation shared by product planning and `core_preview.preview_summary`, so a preview draws the saved figure). Omitted products carry
notes; the sink owns logging and file naming.

`ProductCollector` is that planning **as the run streams** (#1003), and
`plan_products` is built on it — one definition. It is built before the run
from what is known then (noscan or scanned, raw-bin or per-shot, a line
sort request, the shot→bin membership from the rows): a noscan (or a sorted
line waterfall) keeps one `RunningAverage` over every unit plus, for a line
recipe, every unit's trace for the waterfall rows **as the waterfall draws
it** (`geecs_analysis.summaries.waterfall.display_trace`: block means above
4096 samples, so a scope recording is never kept per row; rows of unequal
recorded length with any one reduced skip the waterfall with a note); a scanned per-shot run
keeps one `RunningAverage` per bin, folded in row order — the order the old
`group_shots`/`average_results` pair reduced in, so the numbers are
identical; a raw-bin run keeps each bin's measurement. A line recipe with a
kind that consumes `shots` (the `band`) also keeps every shot's display
trace with its bin (`ProductPlan.shots`, the bin's position, or `None` on
a noscan; a sorted waterfall's unbinned scan still groups them by bin; a
bin whose recordings differ in length with any one reduced is left out
with a note) — a raw-bin run has no shots and keeps none. A camera recipe
with such a kind (`focal_scan`) keeps every shot's measurement as the
measure returned it, up to `KEEP_SHOTS_BYTES` (256 MiB) of frames, past
which it keeps none and says so — a measure that crops its frame
(`focal_spot`) keeps that small. Otherwise a camera frame is
folded and dropped, so a camera scan holds one running frame per product
however long it is (memory target: bins × one frame or trace + the
waterfall's display rows + the in-flight window; `test_core_streaming.py`
tracks the frames a 300-shot run keeps alive,
`test_a_long_line_noscan_holds_display_rows_not_recordings` the rows).
Still unbounded in bins: a scanned run holds one full-resolution average
per bin (saved data, never reduced) until `save_products`; `plan` releases
each bin's accumulator as it makes that bin's average, so it plans once. `plan(rows, ...)` runs after the scalar merge because a waterfall
sort column may be one of this run's own outputs. The figure gate
(`MIN_SUCCESSFUL_UNITS`) is a counter. Anything that must see every
outcome again does not belong in the analyzer — it belongs in the
collector as running state.

`core_sink.save_products` is the only core-route writer of scan products. It
resolves the sibling `analysis/ScanNNN/<output_name>/Array{1,2}DScanAnalyzer/`
directory from an existing raw scan folder, refuses path components and
symlinks that escape it, and never creates `scans/ScanNNN/`. File names keep
the legacy shapes (`{device}_{id}_processed.h5`, `_processed_visual.png`,
`_averaged_image_grid.png`, `_summary_waterfall.png`, `_summary_band.png`) so `parse_output_filename`
and MCP's display-file contract are unchanged. A summary kind that computes
scan-level numbers (`scalar_fit`, `frog_compressor`, `focal_scan`) also gets `<stem>.json` beside its PNG
(nonfinite as `null`; never a display file; classified `summary` by the
`_summary_` marker). HDF5 retains the legacy dataset
name, storage dtype and gzip level. `scan.save: false` writes nothing. A
rendering failure omits only its figure and is returned as a note (and in
`SavedProducts.failed`, which the plan's expected omissions never join); data
and write errors propagate. Scalar persistence is independent of this sink.

`core_analyzer.CoreScanAnalyzer` is the core route behind the contract the task
queue, the portal and MCP call. It inherits scan-tag handling, s-file reading
and scalar persistence from `ScanAnalyzer` and runs `prepare_scan` → `run`
(streamed into a `ProductCollector`, scalar records queued per outcome) →
sidecar + s-file merge → `collector.plan` → `save_products`. The worker
count is `core_workers.effective_workers(spec.workers, len(groups),
cap=self.worker_cap)`: serial when the recipe asks for one or the run has
fewer than `MIN_UNITS_FOR_POOL` (50) units, else the recipe's `scan.workers`
capped by the host — `CoreScanAnalyzer.worker_cap` when a host process set
it, else `config.ini [analysis] worker_cap` (a facility value: never in a
recipe), else one core fewer than the machine has — and logged as
`<device>: <n> units, <k> workers`. The run reports its progress through
`ScanAnalyzer.report_progress` — `(0, N, phase)` before the first unit,
then `(k, N, phase)` as each outcome arrives, a failed unit counted, the
phase `shot` or `bin` (`UNIT_PHASES`), then `(N, N, "writing products")`
(`WRITING_PHASE`) once every unit is in — to whichever host set the sink
(the portal's run record; the task queue sets none), so the core stays
free of I/O. The worker count is a throughput knob only:
`test_pooled_run_writes_the_identical_tree` holds the pooled tree to the
serial one at 0 ulp. Every run also counts what it did into a fresh
`base.RunOutcome` on `analyzer.outcome` (set at the start of the core run;
`run_analysis` resets it to `None` first, so an early return leaves none):
units attempted, succeeded and failed, shots that failed to load, sibling
analysis outputs that gave no shot, NaN values, product writes that did not land (`SavedProducts.failed`, a per-shot
table, sibling output, shot store or run record), scalar writes that did not land (the
sidecar, a refused s-file merge) and fold errors. The rule a host applies
lives beside the counts: `RunOutcome.verdict()` says `no_data` (no unit
attempted), `failed` (none succeeded) or `done`, degraded when any of
`DEGRADING_COUNTS` (failed units, load failures, absent sibling outputs, products or scalars not
written) is nonzero — NaN values are shown, never judged, and the
small-scan figure gate, waterfall sort exclusions and a summary's notes
are never counted; `report()` is the counts plus that verdict as plain
JSON for a host that does not import this package. A raise is a host's
`failed` whatever the counts. `run_analysis`'s return is unchanged; the
portal's Analysis tab reads the report, the task queue does not. Hosts that run analyses (the portal's thread pool, the
task queue, MCP's detached worker) are threaded processes; the pool is
`spawn`, so their entry points must keep their `__main__` guards.
A missing or empty device folder, or stack-only input without a stack, raises
`DataUnavailableWarning`. Scalars are persisted before products, so a product
write failure never loses them, and the waterfall sort column resolves against
the refreshed rows as the legacy wrapper did. Summary figures are labelled
with the cleaned ScanInfo parameter, not the s-file column. Construction
compiles the document (no reads): one that does not bind to the registry
raises `RecipeError`, one asking for what the core does not do
`UnsupportedRecipe`, before any scan is touched — there is no other route.

**Goldens.** `route_compare.snapshot_analysis_tree` / `compare_snapshots`
are the one definition of "the same outputs" (HDF5 payloads and tables
exact, PNGs by presence, scan-folder products byte for byte); a snapshot
is stored with `write_golden` (a `manifest.json` + one `arrays.npz` of the
payloads and numeric table columns) and read back with `read_golden`. The
differential tests (`tests/test_core_{analyzer,backgrounds,downramp_phase,
frog_spectral_phase,hi_res_mag_cam,ict,magspec,stitch}.py`) run the core on
synthetic scans and compare file lists, HDF5 payloads, s-file columns,
sidecars, decoded sibling spectra and images and the display-file list against
`tests/data/golden/<case>/` to `route_compare.GOLDEN_RTOL` (1e-6, relative
to each array's or column's scale — cross-platform float drift between the
macOS where they were generated and Linux CI; a ×1.0001 change still
fails, `tests/test_route_compare.py` pins it) — the trees the legacy wrappers wrote, captured
from the core in the golden-first commit of #1039 while the two were
compared and matched (every stated allowance of that comparison is recorded
in the test's docstring). Regenerate deliberately, never casually:
`GEECS_UPDATE_GOLDENS=1 pytest ScanAnalysis/tests/test_core_*.py` rewrites
every golden from the current core, so a numeric change to the core must be
argued in the PR that re-strikes them. The pooled-vs-serial pins use the
same comparison at 0 ulp.

Scan analysis is driven by YAML config files stored in the
**GEECS-Plugins-configs** repository (not this repo). The documents are
**GEECS-Schemas'** (`geecs_schemas.analysis`): one YAML per diagnostic
under `analyzers/<namespace>/<id>.yaml`, read by `load_analysis_document`
(beside the `.himg` jobs' `HimgJob`, below) as the `AnalysisRecipe`
(format 3, the analysis core's native shape: `input:`, ordered `steps:`,
`measure:`, the per-frame `figure:`, the `summaries:` kinds; the whole
corpus since 2026-10-16). Diagnostics are assembled into
`AnalysisGroup` files under `groups/<namespace>/<group>.yaml`, which
explicit runners and the task queue consume directly. A file of the
retired v2 format (`analyzer:` + `image:`) is refused at load (#1039).
`core_recipe.ScanRecipe` is the one host-side view of a recipe; the
source, runner, planner and sink read it.

### Public loader / factory API

```python
from scan_analysis.config import (
    load_analysis_group, create_scan_analyzer,
    discover_analyzers, discover_groups,
)

group = load_analysis_group("baseline", config_dir=...)
analyzers = [
    create_scan_analyzer(r.diagnostic, id=r.id, priority=r.priority)
    for r in group.analyzers
]
for a in analyzers:
    a.run_analysis(scan_tag)
```

`create_scan_analyzer(document, *, id=, priority=, allow_destructive=)` has
one analysis route: every analysis document becomes a `CoreScanAnalyzer`
on `geecs_analysis`, compiled at construction. Runtime attributes assigned
after construction (`background_source`, `file_tail`) are inert on it: its
behaviour comes from its own copy of the document, so override the
document (`load_diagnostic(..., overrides=)`). `load_diagnostic` (in
`config/loader.py`) is the one single-document loader — data-utils'
`read_diagnostic` over the tree + the schemas' `load_analysis_document` +
the client `config.ini` default root, which neither of those packages may
read — used by the group loader, the portal's Analysis tab, MCP's worker
and notebooks alike.

The other route: a `.himg` job — the second document of the
analyzers tree, `geecs_schemas.analysis.HimgJob` (top-level `kind:`
`himg_to_stack` / `himg_compact` / `himg_restore`, `device`,
`output_name`, `scan.priority`; not an analysis, so not a recipe) — is one step over the device folder with no
ImageAnalyzer, no per-frame results and no products under `analysis/`.
`create_scan_analyzer` maps it through `himg_kinds.HIMG_JOB_CLASSES`
(kind → ScanAnalysis class) before anything reaches the core, and every
core entry point (`compile_document`, so `CoreScanAnalyzer` and the
previews) refuses it as `UnsupportedRecipe` (`tests/test_himg_kinds.py`
pins the coverage). The three live in
`analyzers/common/himg_kinds.py` and run their work **out of process**
through `geecs_data_utils.io.himg_worker.run_himg_job` (a child
interpreter streams frames done/total back; the analyzer relays them
through `ScanAnalyzer.report_progress`, the base-class hook a host such
as the portal's run record sets — a 44 GB scan streamed through the
portal's own process sat at its memory limit for half an hour with
nothing on the page): `HimgToStackAnalyzer` (`himg_to_stack`) converts a
HASO device's `.himg` files into its capture stack (the same function as
`geecs-himg convert`), verified after writing; the `.himg` files stay, a
second run verifies the existing stack. `HimgCompactAnalyzer`
(`himg_compact`, the one job with `destructive` true) verifies every
frame against the stack and the file on disk, then deletes the `.himg`
files and leaves `himg_manifest.json`; every guard (a `.himg` younger
than a minute, no `ScanData` table or s-file, a file the stack lacks, a
mismatch, another writer's `.part`) is data-utils' and comes back as a
failed run with nothing deleted. `HimgRestoreAnalyzer` (`himg_restore`)
rebuilds the files byte-identically. For all three a missing or empty
device folder is `no_data` and the run returns one label — files and GB
before and after — because everything they touch lives in the raw scan
folder. The compaction kinds are the one deliberate exception to
"analysis only adds files" (root CLAUDE.md), and the gate is the
factory's, not one host's: `create_scan_analyzer(...,
allow_destructive=False)` raises `DestructiveKindRefused` for a
`destructive` document unless the caller says it confirmed the run —
the portal passes `True` only past its typed-scan-number check, the
task queue's group loader (`load_analyzers_from_config`) skips such a
job with a logged reason, and MCP's single-analyzer path is refused.

The third document, a **scalar-columns job** (`geecs_schemas.analysis.ScalarJob`,
`kind: scalar_columns`), becomes a `ScalarColumnsAnalyzer`: it reads the
s-file the base class loads, evaluates each column's formula over every
shot with numpy (in order, so a later column may read an earlier one;
non-numeric cells and non-finite results are NaN), and writes the columns
like a recipe's scalars — sidecar, then the locked s-file merge, a refused
merge a failed run. A name that is one of the scanner's own columns
(`ScanDataScanNNN.txt`'s header) is refused before anything is written,
and an input column the s-file lacks makes the run `no_data`, naming the
closest columns it has. The column functions (`SCALAR_REDUCTIONS`: `mean median std min max`) reduce
one input over all of the scan's shots, missing ones skipped (`_over_shots`;
NaN when none has a value), so `x - mean(x)` centres a column. A shot missing any of a column's inputs is NaN
("unknown"), for a comparison too. Comparisons and `and`/`or`/`not` run
element-wise (the tree is rewritten onto numpy's logical functions, a
chain `a <= x <= b` into its pairs). A **condition** column (`cases`)
stores the number of the first rule that holds (`otherwise` the next
number) and its labels go to `analysis/ScanNNN/ScanNNN_<id>_labels.json`
beside the sidecar (`geecs_data_utils.scan_conditions`, the one format),
which the portal's Images page reads. Default `scan.priority` 1000, so in a group it runs
after the recipes whose columns it reads. It is edited in the configurator as
the `scalar_job` kind (the generic schema form; a new one starts from
`geecs_schemas.analysis.scalar.blank_scalar_job`); no preview.

`discover_analyzers` delegates to `geecs_data_utils.analysis_configs`; group
lookup remains here because group aliases have different rules.

`task_queue.load_analyzers_from_config(group_name, config_dir=...)` is a
thin wrapper around the same two calls.

### The documents (`geecs_schemas.analysis`)

```
AnalysisRecipe                    # One YAML per diagnostic (schema_version 3)
  device: str                     # Device name; stems the products
  output_name: Optional[str]      # Output stem override (defaults to device)
  scalar_suffix: Optional[str]    # Scalar-key-only suffix (no dir/file effect)
  input: CameraInput | LineInput  # kind: camera | line; folder (data-subfolder
                                  #   override), file_tail, format
                                  #   ("device_hdf5" opts in to the capture
                                  #   frame stack; a camera falls back to
                                  #   per-shot files, a "pva_stack" line does
                                  #   not and records no_data), a camera's
                                  #   sensor_offset (frames placed at the
                                  #   stack's recorded crop offset, bound
                                  #   by core_inputs.sensor_placed to the
                                  #   frames the source selected), a line's
                                  #   loading / scales / units / siblings
  inputs: {name: FrameInput}      # frames/tables the host loads and binds:
                                  #   path | from_scan | table
  steps: [StepRef]                # ordered registry references
  measure: MeasureRef             # the registry's measure kind + parameters
  scan: RecipeRuntime             # priority (100 default; lower runs first),
                                  #   average_frames_first, save, workers
  figure: FigureStyle             # the per-frame draw
  summaries: [Summary]            # image_grid | waterfall | average | band | scalar_fit | frog_compressor | focal_scan

AnalysisGroup                     # One YAML per group under groups/
  analyzers: List[AnalyzerRef]    # bare stems or {ref, enabled, priority}

ResolvedDiagnosticConfig          # What the loader hands the factory (this package)
  id: str                         # Diagnostic filename stem (task-queue ID)
  enabled: bool                   # Refs with enabled: false are excluded
  priority: int                   # Group override, else the diagnostic's own
  diagnostic: AnalysisRecipe | HimgJob   # whichever the file declares
```

`scan_analysis.config` exports only its own things — `load_diagnostic`,
the group loader, `ResolvedDiagnosticConfig` and `create_scan_analyzer`;
the models are imported from `geecs_schemas.analysis`.

**Output-naming contract (#412)** — measures emit **bare** scalar keys
(`x_fwhm`, not `UC_TopView_x_fwhm`); the scan run (`PreparedScan.scalar_records`)
applies the document's `output_name` prefix (defaults to the device) and
`scalar_suffix` / `metric_suffix` when storing per-shot results.
`output_name` also names the per-analyzer output directory under
`analysis/Scan<NNN>/`; override it to run two variants over the same
camera with distinct output trees and s-file columns
(`output_name: UC_TopView_left` / `UC_TopView_right`). The suffix affects
scalar keys only, never directory or file names.

### Editing the documents (the configurator, the portal's check)

This package has no editor and no store: the analysis documents are
edited in the **configurator** (`GeecsConfigurator`), which saves them to
the configs repo (the operator as git author, its tier, its dry run), and
the data portal answers for them as their consumer
(`GEECS-DataPortal/geecs_portal/routes/analysis_configs.py`): the form is
`geecs_analysis.recipe.recipe_schema` (steps and measure bound to the
registry), the dry run validates the model, `geecs_analysis.recipe.binding_errors`
(each error at its field), a stem unique across the analyzers tree, and a
group's references. ScanAnalysis' old config editor (its web router, its
store and the `editor` extra) was deleted when the analysis kinds
moved there (the configurator arc's slice 6).

What stays here is the preview the portal's run page draws an unsaved
recipe with, and it is **the run's own draw**: `core_preview.preview_frame`
is the sink's per-frame call with the document's `figure` block (frame
inputs resolved from the document's device folder under the scan), cropped
tight like the product PNG, so the picture is the product file the run
would write; `preview_summary` lays out each summary kind over a few of the
host's shots through `core_sink.draw_summary`, one panel (row) per shot at
its shot number under the run's noscan label
(`core_products.NOSCAN_POSITION_LABEL`), or the shots' average. That is the
kind's *layout* on real frames (a run's grid panels are per-bin averages,
and a camera run on a noscan writes no grid). Both draws are the sink's
functions (`draw_product` / `draw_summary`), pinned byte-for-byte against
`save_products`' files (`tests/test_core_preview.py`); a host never
re-derives the pairing.

Adding a field to a schema model is all an editor change needs: the form
is generated. Adding a step, measure or summary kind in GEECS-Analysis
(its spec's `description=` on every field — the form shows it as help)
shows up in the step list automatically.

## Analyzer Class Hierarchy

```
ScanAnalyzer  (base.py)
  ├── CoreScanAnalyzer  (core_analyzer.py) — every analysis document, on geecs_analysis
  ├── HimgToStackAnalyzer / HimgCompactAnalyzer / HimgRestoreAnalyzer  (common/himg_kinds.py)
  └── ScalarColumnsAnalyzer  (common/scalar_columns.py)
```

### `ScanAnalyzer.run_analysis(scan_tag) -> Optional[list[Path | str]]`

The main entry point. Returns a list of **display files** (paths to summary
figures) that the task queue records, or
`None` when there was nothing to analyze.

## The analysis worker's job runner (`worker/`)

`scan_analysis.worker.Worker` is the pure-Python runner behind the
analysis worker; its HTTP API and the `scan-analysis-worker` command are
the GeecsAnalysisWorker package's (`geecs_analysis_worker`; binds
127.0.0.1, port 8900 by default), and this package carries no web code
(the `scan-analysis-no-web` import contract). The served worker is a
long-running service that batch-runs analysis groups. A **job** is one
group over one day's scans (or a list of them), `redo` or not: when it
starts it is expanded into the task queue's worklist (`build_worklist`,
redo = `rerun_completed` + `rerun_failed`) and run task by task
through `task_queue.run_task` — the body of `run_worklist`'s loop, so the
claims, heartbeats and status records are the queue's own and a finished
task (done, no_data, failed) is skipped by the next job unless it asks to
redo (`rerun_completed` covers `no_data` too — often a typo in the job,
which a redo after the fix must reach). A cancel stops before the next
task. **Several tasks at once** (`Worker(tasks_at_once=)`, default 1: one
after another on the job thread, in this process): above 1 every task of
the job runs in a spawned process of its own (`worker/processes.py`), never
a reused one, so pyplot stays on one thread, a finished task's memory goes
back whole, and a killed process is that one task's failure. `next_task`
is the start rule: the group's priority is a barrier across scans, as it is
at 1 (no task starts while one of a lower number waits or runs in any scan),
so a recipe that reads another scan's output goes in a later priority than
its writer, and equal priorities have no order across scans; a scan's tasks
never overlap and keep their worklist order; one task at a time per service a measure names; and the running
tasks' claims (`scan.workers` under `host_worker_cap()`, else 1) sum to no
more than that cap, with nothing overtaking a task that waits for cores.
The claim becomes the task's `worker_cap`. The budget is this worker's: a
portal run on the same host is not counted. The process gets the pickled
analyzer the job loaded, so an analyzer must pickle. When a process ends
without a result, `task_queue.settle_task` writes the record it left: `failed`
with the reason, or `queued` after a stop (a SIGTERM that reached the task
with the worker's own included); a final row the task wrote itself stands.
A scan is analysed only once it is settled
(`geecs_data_utils.data.sfile.scan_is_settled`, read off the scanner's own
files in the scan folder plus the s-file's existence alone, never its time
or contents, so an analysis merge never reopens a scan, a table without its
s-file waits, and a closed run with no rows still settles): a task run over a half-written table would be recorded done and
never looked at again; the rest are still recording and left out
(`open_scans`). Jobs run in order on one
thread; the job list is in memory and the status records are the durable
result. A job may name a subset of the group's analyzers (`analyzers`, by
task id) and a `from_scan`. A **watch** (`Worker.watch(WatchSpec)`, the
retired LiveWatch on this queue; one at a time, in memory; started by a
caller only, so a `Worker` is built and started with none, and a restart
forgets one) looks at its day
every `WATCH_POLL_SECONDS` (5) and, when no job of its own is pending and a
plan of its group's ticked analyzers over the closed scans from its start
scan has tasks, submits that job (`origin: "watch"`) — so each scan is
analysed once it closes and nothing is redone; a day with no `scans/`
folder yet is waited for (the watch's `note`). The routes over it are listed in `GeecsAnalysisWorker/CLAUDE.md`.
The Data Portal's day page is one client (over HTTP alone); a trigger from
the engine's run-stop document is a later step and would submit jobs like
any client. **The data root reaches the analyzer**: `run_task(...,
base_directory=)` sets `ScanAnalyzer.base_directory`, which
`_handle_scan_tag` resolves the scan under — before 2026-11-05 a worker over
another root wrote its status there but read and wrote the configured
share (`test_the_task_queue_runs_it_under_its_own_data_root`). Tests:
`tests/test_worker.py` (fake analyzers through the real queue) and
`tests/test_worker_parallel.py` (the same in real processes); the
routes' tests are `GeecsAnalysisWorker/tests/test_api.py`.

## Task Queue System (`task_queue.py`)

Retained for explicit MCP runs and status compatibility. Atomic claims prevent
concurrent runners from owning the same task; this is not a new automatic
post-scan service. That service remains a separate design decision.

### How It Works

1. A **status YAML** is created per scan per analyzer:
   `<scan_folder>/analysis_status/<analyzer_id>.yaml`
2. States: `queued → claimed → done / failed`
3. When a runner picks up a task it writes a **heartbeat** (timestamp) every 30s
4. A claimed task is considered **stale** after 180s without a heartbeat update
5. Other runners can re-claim stale tasks — safe parallelism without a central
   coordinator
6. **Claims are atomic since 1.16.0** (`try_acquire_claim`/`release_claim`,
   an `O_CREAT|O_EXCL` lock file at `analysis_status/<id>.claim` —
   invisible to status readers, which glob `*.yaml`): two runners whose
   worklists both saw `queued` can no longer double-run one task
   (previously a pure check-then-claim race; surfaced when GEECS-MCP's
   `run_scan_analysis` — since retired — began spawning workers at call
   time, #690).
   Liveness stays in the status heartbeat (`claim_is_active`, public);
   a dead holder's lock is broken automatically

### `TaskStatus` fields

**`TaskStatus.to_dict()` in `task_queue.py` is the authoritative shape**
(this list was stale once and a downstream consumer shipped a dead
parser from it — GEECS-MCP #675 review; read the writer when consuming):

- `analyzer_id: str`, `priority: int`
- `state: str` — queued / claimed / done / failed / no_data
- `error: Optional[str]` — why a failed task failed
- `claimed_by: Optional[str]` — runner identifier
- `claimed_at`, `last_heartbeat`: Optional[str] — **ISO-8601 strings**
  (UTC; `_parse_ts` assumes UTC when naive)
- `display_files: Optional[List[str]]` — absolute paths under the day's
  `analysis/` tree, populated when the analyzer completes.  Consumed by
  GEECS-MCP's `get_scan_figure`.

Any package other than this one consumes these files through
`geecs_data_utils.analysis_status.read_analysis_statuses` (the one
tolerant, schema-light, read-only reader — #682), never a local parser;
the exception is code that must drive the queue with the typed
`TaskStatus` (`claim_is_active`), which uses `read_statuses` here
(no in-repo consumer since GEECS-MCP moved onto the portal's routes).
`tests/test_analysis_status_contract.py` pins the writer against that
reader: a new `to_dict()` key fails there until `STATUS_FIELDS` /
`AnalysisStatus` in GEECS-Data-Utils learn it — extend both in the same
PR as the writer change.

## Scalar persistence

Scalar persistence in `base.py` delegates to `geecs_data_utils.scalar_files`:
one lock/merge implementation coordinates legacy and new runners. ScanAnalysis
still owns sidecar destination names, sibling analysis-directory creation and
refreshing `auxiliary_data`. `CoreScanAnalyzer` passes the run's declared
columns (`PreparedScan.declared_columns`: the measure's `emitted_scalars()`,
named as `scalar_records` names them) as the merge's `targets`, and the sidecar
and the s-file get the same rows:

| Unit outcome | Stored value |
|---|---|
| Succeeded, finite value | replaced |
| Succeeded, NaN | replaced with NaN |
| Failed after loading | its declared columns NaN on every member row (`cleared_records`) |
| Shot outside this run | kept |
| Shot failed to load | kept (per-bin: a member still gets its bin's values) |

A declared column is written only when the run produced it or the s-file
already has it (decided by the merge, against the file read under its lock),
so a failed run creates no all-NaN column; the sidecar holds exactly the
columns the merge wrote, so a run that wrote none replaces an earlier
run's sidecar with its bare rows; the exact columns
are updated, never everything under the output prefix, so another recipe's
columns under the same output name survive. The scalar-columns job passes
its declared column names as the targets too: it computes every shot, so a
value now NaN (a condition now unknown) replaces the old cell. A caller
passing no targets keeps the old-cell-wins merge.

## The run records

Every recipe run and scalar-columns job that changes anything writes its own
`analysis/ScanNNN/ScanNNN_<id>_recipe_<run id>.json` beside the scalar
sidecar (`recipe_record.py`, whose docstring is the format). It is a history
of what ran: results stay overwritable, records are only ever added. No run
touches another's file and there is no "latest" pointer: one analyzer's names
sort by start time.

- **Contents**: the recipe as validated and its steps and measure as compiled
  (registry defaults included), the GEECS-Plugins commit (read at import, so
  a pull under a running service does not lend its commit to loaded code),
  the configs tree's commit, the outcome, the shots written and blanked, the
  columns, whether the s-file merge landed, and the output files. An engine
  that reads a file no repository holds names it through
  `files_read(measure)`: WaveKit's sensor `.dat`, recorded by name and sha256,
  never copied because it is also the licence.
- **What made a value**: the newest record (by `started`), of any analyzer, with `sfile`
  `written`, that column, and that shot written or blanked. Never file times:
  every analyzer rewrites the s-file.
- **Lifecycle**: on disk as `in_progress` before the run's first change, then
  replaced whole (temporary file, rename) by its own later versions: before
  and after the scalars, and at the end. A run that changes nothing leaves
  none; one whose every unit failed after loading blanks cells, so it does.
  A save that fails leaves the last version that landed; if that was the
  final one, a recipe run is degraded.
- **Outputs**: the sinks name each file to the record as its write begins
  (their `wrote` argument), so an error partway hides none; in
  a failed or degraded run a listed file may be partial or unchanged.
- **Not covered**: records from overlapping runs that write the same columns
  or files are ordered by start, not by who wrote last. A run killed among
  its units may have written per-shot files its record does not list. A
  scalar job's removal of its old labels file is not listed. The cached scan background is an input, not an output.
  A HASO sensor's `.lift`
  file is not recorded, only its `.dat`. Uncommitted edits in either checkout do not show, inputs outside the
  configs tree are known by path, and a run's environment (numpy, WaveKit,
  Wine) is not recorded. Nothing reads the records back yet.

## Product output names are a consumed contract

The sink's product names (`core_sink.save_products`: `{device}_{bin}_processed*`,
`_average_processed*`, `_averaged_image_grid`, `_summary_{kind}` + its
JSON, the noscan `.gif` — the legacy renderers' shapes, kept) are parsed
back by `core_sink.parse_output_filename` in the same module — the data
portal's Analysis tab classifies outputs through it (summary vs per-bin).
Change a name and its parser together;
`tests/test_renderer_output_names.py` pins the pairing.

## Retired watching and uploads

LiveWatchGUI, LiveTaskRunner and Google Docs uploads were removed in 1.26.0.
The group loader and explicit task queue remain.
A group's `upload_to_scanlog` field validates but has no effect; a save keeps
the authored value.
ScanAnalysis has no LogMaker, watchdog or Qt dependency.

## Key Design Decisions

- **`priority`** — Lower number runs first. Default 100; use low numbers
  for fast diagnostics.
- **`enabled: false`** on a group ref — Disable an analyzer without
  removing it from the group config.
- **`measure.kind` / `steps`** — A recipe names the core's registered
  measure and steps; a new kind is one spec + function in GEECS-Analysis
  (its `CLAUDE.md`), never a class path in a YAML.
- **Everything in the document** — The per-device processing (ROI,
  background, pipeline) lives inside the diagnostic YAML itself; there is
  no separate camera-config lookup.

## Filesystem invariants

**ScanAnalysis never creates `scans/ScanNNN/`.** It is a consumer of scan
folders that the scanner already wrote. This rule is load-bearing — see
[Cross-package invariants](../CLAUDE.md#cross-package-invariants) in the root
for the full background and the production incident that motivated it.

In practice:

- All `ScanPaths(...)` calls in this package use the default `read_mode=True`
  (which raises on a missing folder). Never pass `read_mode=False` from
  analysis code.
- `task_queue.init_status_for_scan` and `task_queue.update_status` verify
  `scan_folder.is_dir()` and bail with an `ERROR` log if it's missing — they
  do **not** auto-create. The queue keeps running other work; if the scan
  folder later reappears, discovery can pick it up on a later processing pass
  or after relaunch.
- `analysis_status/` is the only directory ever auto-created by this package,
  and only via `mkdir(exist_ok=True)` — no `parents=True`.
- Analyzers write their outputs to `<date>/analysis/Scan<NNN>/...`, the
  *sibling* of `scans/Scan<NNN>/`. Never write back into the scans tree.
  One deliberate exception (owner ruling 2026-09-26): a measure's per-shot
  sidecar table — the FROG `*_retrieved_lineouts.tsv` — is written beside
  the shot's raw file (`core_sink.write_shot_table`), where the legacy
  analyzer wrote it and follow-on analyzers read it through a recipe
  input's `folder`. It creates no directory. Moving derived artifacts
  under `analysis/` is a separate, undecided design question; reading them
  from there is not (an `analysis:<folder>` input, above). The second exception (the HASO arc brief the
  owner approved 2026-09-28): the `himg_to_stack` job writes
  the device's capture stack `<device>/<device>.h5` beside the `.himg`
  sources — the one place every stack reader looks, by the file-plugin
  contract — through `geecs_data_utils.io.himg_stack` (temp file, verify,
  rename; no directory; the sources untouched). The HASO measure's own
  per-shot products take the other road: a measure registered with
  `shot_store="wavefront"` gets one HDF5 per scan and recipe **under the
  analysis tree** (`core_sink.ShotStore`, `<device>_wavefront.h5` in the
  analyzer directory: `shots`, `frame` (N, …) float32, `extras/<key>`;
  written as `.part`, renamed at the end of a clean run, discarded on a
  store error without losing the run's scalars; honours `save`; single-shot
  units only). Nothing is written beside the `.himg` files.  The
  compaction kinds (`himg_compact` / `himg_restore`, 1.45.0) are the one
  place analysis-side code DELETES or REWRITES files — the `.himg` sources
  of a converted device folder, verify-first, guarded in data-utils, behind
  the portal's typed confirmation — and they still create no directory and
  touch nothing outside that one device folder (pinned in
  `GEECS-Data-Utils/tests/test_himg_compact.py` and `tests/test_himg_kinds.py`).
  The third exception (#1039 rulings): a measure's **sibling outputs**
  (`@measure(sibling_outputs=...)`; magspec's `-interp` 16-bit PNG, the
  frame × 1000, and `-interpSpec` TSV) are written per shot of a per-shot run
  into `scans/ScanNNN/<output_name><suffix>/<raw stem>.png|.tsv` by
  `core_sink.write_sibling_outputs`, byte for byte the legacy analyzer's
  per-shot files (a capture-stack frame gets the shot-number stem — the
  announced shot in scan mode, `core_source.file_numbers`, as data-utils maps
  it back; the FROG sidecar too — where legacy overwrote one file named by
  the stack), whatever `save` says: the scan folder must exist and the suffix
  folder is the one directory created (`mkdir(exist_ok=True)`). A failed
  write is logged and the run keeps its scalars. A per-bin run writes
  none, even for a bin of one loaded shot (the legacy per-bin path had no
  file to name them by). The raw
  stem keeps old and new data readable by one stitcher; on a
  timestamp-named scan the join rests on data-utils' stem-agnostic
  listing fallback (`core_source._sibling_references`).

Do not treat a missing entire scan folder as `no_data`. `no_data` means the
scan exists but a specific device/analyzer has no usable data. If the scan
folder itself is absent, `analysis_status/` is unavailable because it lives
inside that folder; logging and skipping is the safe behavior.

When writing a new analyzer, **do not** use `Path.mkdir(parents=True, ...)` on
any path that could traverse through a `scans/` folder. The invariant is
pinned by tests in `tests/test_task_queue.py::TestScanFolderCreationInvariant`.

## Adding a New Scan Analyzer

1. (Optional) Add or reuse a step, measure or summary kind in
   `GEECS-Analysis` (its `CLAUDE.md`); the recipe form's step list shows the
   registry automatically.
2. Create the recipe YAML in the configs repo under
   `analyzers/<namespace>/<id>.yaml` — or from the configurator (the portal's
   Analysis tab opens it there and previews it on a real shot; the shape below is illustrative, the
   portal's recipe schema is the authority on step names and fields):

   ```yaml
   schema_version: 3
   device: MyDevice                    # the folder under scans/ScanNNN/
   input: {kind: camera}
   steps:                              # ordered, from the core's registry
     - {step: background_constant, level: 5.0}
     - {step: roi, bounds: {y: [350, 650], x: [0, 650]}}
   measure: {kind: beam}
   summaries: [{kind: average}]
   scan:
     priority: 50
     # workers: 4                      # a process pool; the host caps it
   ```

3. Add the diagnostic to one or more groups under
   `groups/<namespace>/<group>.yaml` — bare filename stem, or a dict
   with per-group overrides:

   ```yaml
   analyzers:
     - MyDevice
     - {ref: OtherDevice, priority: 5}
   ```

4. No Python changes needed in ScanAnalysis itself: `load_diagnostic`
   reads it, `create_scan_analyzer` compiles it against the core's
   registry and runs it as a `CoreScanAnalyzer`.
