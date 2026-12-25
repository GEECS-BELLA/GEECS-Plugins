# GEECS-Data-Utils — Developer Context for Claude

Foundational data layer: finds and reads scan data. Scan path navigation,
scalar loading, binning/aggregation, the `ScanCatalog` seam (Tiled and scan
folders), the shot table, the image/trace stack readers, `Frame`/`Axis` (the
samples the analysis core consumes) and the `.himg` converter (`geecs-himg`).
Used by GEECS-Analysis, ScanAnalysis, GeecsLiveAnalysis, GeecsBluesky (and
GeecsScanner through it), the Data Portal, GeecsLogbook and
GeecsPvaGateway.

## Package Layout

```
geecs_data_utils/
  __init__.py                  # Public API: ScanTag, ScanPaths, ScanData, GeecsPathsConfig
  scan_paths.py                # ScanPaths: folder navigation (pure analysis_folder())
  scan_info.py                 # the scan-folder facts, path-free: ScanNNN name
                               #   (lenient parse, padded write), analysis_folder_for,
                               #   read_scan_info_file + ScanInfoRecord (finite
                               #   floats), read_scan_info_sections (every section,
                               #   one parse, interpolation off) + scan_log_variables
                               #   (the [Scan Log] list old scans carry), scan_type_name
                               #   (the scanner's [Scan Type] stamp), is_noscan,
                               #   classify_end_info, scan_start_time (the
                               #   start-time ladder) + LABVIEW_EPOCH_OFFSET — the one
                               #   home the portal, logbook and
                               #   ScanAnalysis share (#1061 3.6/3.7/3.8)
  scan_log_loader.py           # scan.log -> LogEntry records (both formats, and the
                               #   file checks appended after a run)
  scan_report.py               # what happened in a scan (geecs-scan-report): how it
                               #   ended, time between fires by cause, the last device
                               #   to deliver, missed shots, the log grouped. Says what
                               #   was recorded, never why (the /scan-issue skill's)
  scan_data.py                 # ScanData: ScanPaths + scalar DataFrame loading + binning
  data/scan_merge.py           # merge_scan_frames: several scans' frames as one
                               #   (GEECSplotter's "merge s files"): rows tagged
                               #   `scan` / `day`, the union of columns (NaN where
                               #   a scan lacks one), each shot keeping its own
                               #   number — so `Bin #` means nothing across scans
                               #   on its own; merged_bin_numbers /
                               #   with_merged_bins give the merged table one
                               #   bin number (each scan's bins at their median
                               #   X, the same setting pooled within a tolerance,
                               #   default half the smallest step) as the
                               #   in-memory `Bin # (merged)`
  analysis_status.py           # read-only tolerant reader for scans/ScanNNN/
                               #   analysis_status/*.yaml (ScanAnalysis task_queue's
                               #   TaskStatus.to_dict() shape; contract pinned in
                               #   ScanAnalysis's suite, #682)
  shot_files.py                # completed-scan shot rows → native Path / stack ShotRef
  scalar_files.py              # shared s-file lock/merge and generated-scalar writes
  scan_summary.py              # one scan's s-file at a glance (shots,
                               #   columns, conditions, asked-for means) and
                               #   ScanRule / scan_verdict — the portal day
                               #   page's scan filters, one definition
  scan_conditions.py           # a scalar job's condition labels: the
                               #   analysis/ScanNNN/ScanNNN_<job>_labels.json
                               #   file (write: atomic, never mkdir; read:
                               #   tolerant) and scan_conditions(frame, labels)
                               #   → ScanCondition (one label / mixed / unknown)
  type_defs.py                 # ScanTag, ScanMode, ECSDump Pydantic models
  geecs_paths_config.py        # GeecsPathsConfig: base path + experiment resolution
  config_base.py               # ConfigDirManager: generic config directory management
  config_roots.py              # Singleton `scan_analysis_config` manager for the unified analysis config dir
  utils.py                     # month_to_int, SysPath, ConfigurationError
  io/                          # generic path->ndarray readers (images, 1D,
                               #   IMAQ decode) + arrays.py: the three array
                               #   wire shapes devices push over TCP (nested
                               #   [x,y] pairs, CSV, LabVIEW flattened
                               #   waveform → volts), sniffed by payload;
                               #   pinned on tests/data/wire/ captures
                               #   + scan_stack.py: reader for
                               #   per-device image stacks in the areaDetector
                               #   NDFileHDF5 layout (/entry/data/data +
                               #   /entry/instrument/NDAttributes/<device>-hdf-
                               #   <variable>-frame_acq_timestamp, resolved by
                               #   timestamps_dataset — the bare acq_timestamp of
                               #   older stacks reads too; a stock areaDetector
                               #   stack's EPICS timestamp pair (native EPICS
                               #   cameras) through frame_stamps /
                               #   epics_timestamp_to_unix, the one conversion
                               #   both join sides use; plus the device's
                               #   subscribed scalars as <device>-hdf-<variable>-
                               #   <scalar> since GeecsPvaGateway 0.9, read by
                               #   read_stack_attributes / parse_attribute_name;
                               #   frame_index_for_acq_timestamp joins a
                               #   shot to a frame WITHOUT reading it;
                               #   written by GeecsPvaGateway's file plugin,
                               #   #806/#829)
                               #   incl. ShotRef — a Path carrying a
                               #   frame index for per-shot pipelines,
                               #   and stack_content_kind: image /
                               #   lineout / waveform / scope, from the
                               #   writer's own declaration (the plugin's
                               #   wave_*, a scope's time-axis attributes)
                               #   plus the frame rank (see "Four kinds
                               #   of stack")
                               #   + scope_stack.py: a native EPICS scope's
                               #   stack per capture: time axis from
                               #   SampleInterval / PreTriggerSamples, the
                               #   enabled channels by letter
                               #   (read_scope_capture, scope_trace,
                               #   scope_channel_names; scope_capture the
                               #   one builder from a frame and its
                               #   attributes, a live stream's too)
                               #   + himg.py: the SDK-free codec for the HASO
                               #   .himg container (header bytes + uint16
                               #   frame; rebuilds byte-identically)
                               #   + himg_stack.py: the stack writer in io/ —
                               #   a HASO device folder's .himg files → its
                               #   capture stack (frames gzip+shuffle, stamps
                               #   from native names or the scan's rows, a
                               #   provenance group with each file's header
                               #   and SHA-256; verified after writing;
                               #   never creates a directory, never deletes)
                               #   + himg_compact.py: THE one deleter —
                               #   compact (verify every frame against the
                               #   stack AND the file, then delete the .himg,
                               #   leave himg_manifest.json) and restore
                               #   (rebuild them byte-identical); the guards
                               #   live here (scan may still be writing,
                               #   stack short of the folder, any mismatch)
                               #   + himg_worker.py: run any of those jobs in
                               #   a child interpreter, streaming progress,
                               #   logs, the report and errors back as events
                               #   + shot_images.py: (scan folder, device,
                               #   shot) → pixels, one shot at a time — the
                               #   tier ladder (device_kind: stack / native /
                               #   vendor / unrenderable), the row joins
                               #   (row_acq_timestamp refuses a shot the
                               #   device missed: never a neighbour's image;
                               #   a derived folder's stack, <device>-<suffix>
                               #   with no column of its own, joins on its
                               #   device's column — stack_parent_device over
                               #   tiled_schema.derived_folder_parent; derived
                               #   per-shot files keep the order fallback;
                               #   row_file_shot), load_shot_array /
                               #   load_shot_image, load_row_array (a
                               #   row of the WHOLE table → its file) and
                               #   average_rows (rows → one average; a
                               #   bin's rows from data.binning.bin_rows,
                               #   a filter as its mask; prepare= cleans
                               #   each shot first, e.g. ImagePrep.apply);
                               #   a "stack" may hold
                               #   traces: stack_content says which, and
                               #   load_shot_trace reads one as x-vs-y;
                               #   moved from the portal so every viewer
                               #   resolves a shot alike
                               #   + shot_traces.py: a trace device row by
                               #   row — trace_device (array stack, or
                               #   per-shot NI-HWS scope files: the LeCroy
                               #   .dat, read as tek_scope_hdf5, channels
                               #   named from the file; or per-shot .txt /
                               #   .tsv x/y columns — a spectrometer's
                               #   wavelength and counts, read as tsv;
                               #   or a Thorlabs FTS .csv export, read
                               #   as thorlabs_fts; one channel),
                               #   load_row_trace (a
                               #   missed row is refused, never a
                               #   neighbour's), average_traces (sample by
                               #   sample on ONE shared x axis, else None —
                               #   never resampled; an analysis output's
                               #   tables, per_shot_axes, average shots of
                               #   one length index-wise, x too, as the
                               #   core averages magspec); native_shot_file
                               #   in shot_images is the file lookup both share
                               #   + analysis_outputs.py: a scan's per-shot
                               #   analysis products, {day}/analysis/ScanNNN/
                               #   <folder>/ScanNNN_<stem>_SSS.<ext>, as a
                               #   source named analysis:<folder>[/<series>]
                               #   (one series per stem, or one capture stack
                               #   <folder>/<folder>.h5, joined on the stamps
                               #   of the camera its source_device attribute
                               #   names, never by order; checked against both
                               #   listings, a link that leaves the scan's
                               #   analysis folder refused, read-only); the image and trace
                               #   ladders take the name, a text table of 2+
                               #   columns is x then a channel per y column
                               #   + magspec.py: a magspec output's shot as
                               #   a Frame with real axes — the PNG (charge
                               #   per pixel; its "<n> <unit>/count" Comment,
                               #   else 1 aC/count) joined with its sibling
                               #   folders <folder>-interpSpec (momentum,
                               #   one row per column) and <folder>-interpDiv
                               #   (angle, one row per row), read per shot
                               #   ; charge_density (per pixel → per unit
                               #   of each axis, pC/mrad/(GeV/c)) and
                               #   average_shots (index-wise, axes averaged)
                               #   (the momentum axis moves with the field);
                               #   a length mismatch is refused, never
                               #   resampled; read_lineout_table reads the
                               #   <label>_<unit> tables
                               #   + display_png.py: frame → 8-bit PNG
                               #   through a percentile window, optional
                               #   matplotlib colour map (lazy import; no
                               #   matplotlib = greyscale)
                               #   + colour_tables.py: GEECSplotter's
                               #   LabVIEW tables (enhance_low,
                               #   white_blue_yellow, from "image color
                               #   table presets.vi"), registered with
                               #   matplotlib by safe_cmap so every
                               #   by-name lookup finds them
  process_group.py             # a vendor worker under Wine, whose timeout reaches its whole tree
  wavekit/                     # Imagine Optic's WaveKit out of process: engine.py (a process per shot, a scan's),
                               #   resident.py (kept between frames, the live wavefront's), _worker.py (the one worker
                               #   both run, Python 3.8 syntax). Here because neither host may import the other
  himg_cli.py                  # geecs-himg convert | verify | compact | restore: the .himg backlog command
  plotting_utils.py            # Simple matplotlib helpers for binned data
```

## Core Abstractions

### Coordinate-aware samples (`frames`)

`Frame`, `Axis` and `ShotMeta` in `geecs_data_utils.frames` are the in-memory
sample vocabulary for the new analysis core. They do no I/O. A trace is 1D
with one coordinate axis; an image is 2D with axes in numpy `(y, x)` order.
Construction copies data to read-only float64 arrays so reuse of a live
source buffer cannot change in-flight analysis. Coordinate vectors are finite,
owned and read-only; invalid signal values remain visible to measures.
`crop` slices coordinates and data together, preserving calibrated/global
positions. `from_trace` / `as_trace` adapt the existing Nx2 reader convention
without resampling. No current consumer is switched by introducing these types.
Both pickle, and arrive **read-only again** (`__setstate__` re-freezes the
arrays; numpy pickles values, not flags) — the analysis core's process-pool
workers return measurements built on them. `ShotMeta.scalars` carries the
scan's recorded values a recipe asked for by column (finite floats,
read-only, pickled with the shot): the per-shot inputs a measure reads
(the magspec dipole field), which the scan host fills from the s-file
rows, leaving out a NaN cell so the measure's fallback applies.
`geecs_data_utils.tables.Table` is the read-only string table the
core's table inputs are bound as (`columns`, `rows`, `floats`), read by
`io.tables.read_table` (tab-delimited, a header row, blank lines skipped).

### `ScanTag`

Pydantic model identifying a scan. Immutable and hashable.

```python
ScanTag(year=2024, month=1, day=15, number=42, experiment="Undulator")
```

### `ScanPaths`

Wraps and validates a scan folder path; provides access to metadata and
sub-paths.

```python
paths = ScanPaths(tag=ScanTag(...), base_directory="/data")
paths.get_folder()              # Path to Scan042/
paths.analysis_folder()         # Path to {day}/analysis/Scan042 (never created)
paths.load_scan_info()          # Dict parsed from scan_info.ini
paths.get_folders_and_files()   # Lists device folders and files
ScanPaths.get_latest_scan_tag(experiment, year, month, day, base_directory)
```

Class-level `paths_config: GeecsPathsConfig` — shared across all instances.
Call `ScanPaths.reload_paths_config()` if experiment changes at runtime.

### `ScanData`

Composes `ScanPaths` with scalar data loading and binning.

```python
# Factory methods (preferred)
sd = ScanData.from_date(year=2024, month=1, day=15, number=42,
                        experiment="Undulator",
                        load_scalars=True, source="sfile")

sd = ScanData.latest(experiment="Undulator", load_scalars=True)

# Access
sd.paths.get_folder()           # Path to scan folder
sd.data_frame                   # Optional scalar DataFrame
sd.list_columns()               # Flat list of column names
sd.find_cols("centroid", mode="contains")   # Search column names
```

`source="sfile"` reads the text scalar summary; `source="tdms"` reads the binary
TDMS file. Prefer `sfile` for speed unless you need waveform data.

### `GeecsPathsConfig`

Resolves the GEECS data root and experiment name. Reading order:
1. Explicit `set_base_path` argument
2. `GEECS_DATA_LOCAL_BASE_PATH` under `[Paths]` in `~/.config/geecs_python_api/config.ini`
3. Raises `ConfigurationError` — no implicit server defaults; base path must be explicit

Also provides optional paths for config repos and FROG DLL.

`[Paths] data_root_experiment = <name>` names the one experiment whose
`Y{YYYY}` folders sit directly in the base path (a site whose data tree
predates the convention); one key, so only one experiment can own the root.
`ScanPaths.get_daily_scan_folder` builds without the experiment segment for
it, and `ScanPaths.experiment_from_folder` reads the data root back as that
experiment, so the tag keeps the name and the path round-trips. The
comparison is lexical: the same root under another spelling (UNC against a
drive letter) is tagged with the root folder's name. Every other
experiment, and a config without the key, follows the convention unchanged.
The "share is mounted" sentinel is `scan_paths.experiment_dir_present`: the
root experiment's folder is the data root, which a bare mount point
satisfies by existing, so it must also be non-empty (the logbook's mirror
and calendar use it). Pinned by `tests/test_data_root_experiment.py`.

## GEECS Folder Convention

```
{base_path}/{experiment}/Y{YYYY}/{MM-Month}/{YY_MMDD}/scans/Scan{NNN}/
  └── Scan{NNN}.tdms
  └── ScanData_scan.txt      (s-file: scalar summary)
  └── scan_info.ini          (scan parameters)
  └── analysis/              (created by ScanAnalysis)
{base_path}/{experiment}/Y{YYYY}/{MM-Month}/{YY_MMDD}/
  └── ECS Live dumps/        (every settable at a scan's start, Scan{N}.txt —
                               written by GeecsBluesky's opt-in
                               ecs_dump_preprocessor, or
                               LabVIEW Master Control where it still runs)
```

`ScanPaths` validates this convention and raises if the path doesn't conform.

Two facts about a scan, in `data/sfile.py`, never to be swapped:

- **Data written** — `run_closed_evidence`: `ScanDataScanNNN.txt` or the
  analysis s-file exists. The portal and the logbook show the scan
  finished on it.
- **Settled for analysis** — `scan_is_settled`: the scanner's own files in
  the scan folder (`ScanInfoScanNNN.ini`, `ScanDataScanNNN.txt`) have sat
  unchanged for `SETTLE_SECONDS` (10 s) and the run closed — the table and
  the analysis s-file both exist (the analyzers read the s-file), or, for a
  run with no rows, `ScanEndInfo` is filled and nothing changed for
  `ROWLESS_SETTLE_SECONDS` (60 s, past the native scanner's threaded table
  write). Of the s-file it reads existence only, never its mtime or
  contents, and nothing in the analysis tree, because analysis writes there
  (and never deletes the s-file). That is sound for native scans, because
  the native writer (`tiled_export.write_scalar_files`) writes the table in
  place but publishes the s-file by rename from a hidden temp file, so its
  existence means it is complete. An s-file from another writer is not
  published that way: LabVIEW Master Control's, or
  `ScanData.copy_fresh_sfile_to_analysis`, which unlinks it then copies. The analysis worker plans on it; the
  portal's Analysis tab shows it as a note and never blocks a manual run.

## Scalar output files

`scalar_files` owns generated-scalar normalization and persistence shared by
legacy and replacement analysis runners. `merge_sfile` holds the existing
`.txt.lock` exclusive sidecar across read/merge/write, preserves unrelated
columns/cells, and refreshes the caller through its returned DataFrame. With
declared `targets` (the columns an analysis run owns), the update replaces those
exact columns on exactly its rows, a missing value included, and creates no
target column that neither the update nor the file has; without them, missing
update values retain existing s-file cells (`combine_first` compatibility).
`write_scalar_sidecar` writes the generated values themselves, including NaNs.
Both keep the last duplicate shot update and sort by shot identity. Neither
creates parent directories; destination naming and directory policy belong to
the source host. Case-insensitive key normalization keeps the first matching
column, including when other case variants or duplicate labels coexist.

## Binning System

The pure core lives in `geecs_data_utils/data/binning.py`
(analysis-tabs W1c): `bin_frame(frame, cfg) -> BinnedFrame` — frame in,
centers + asymmetric error bands out, counts as a separate series, no
instance state. Every web-endpoint number is reproducible in a notebook
by the same one call.

```python
from geecs_data_utils.data.binning import BinningConfig, bin_frame

config = BinningConfig(
    bin_col="Bin #",
    value_cols=["signal_x", "signal_y"],   # None → all numeric minus Shotnumber
    agg="median",           # "mean" or "median"
    err="iqr",              # "std", "stderr", "mad", "iqr", "percentile"
    percentiles=(0.25, 0.75),
)
result = bin_frame(frame, config)
result.frame    # MultiIndex columns: (col, {"center","err_low","err_high"})
result.counts   # per-bin sample counts (a Series, not a pseudo column)

binned = sd.bin(config)      # ScanData one-call API — legacy shape,
                             # counts re-attached as ("count", "center")
binned = sd.binned_scalars   # stateful compat property (same shape)
```

`summarize_columns(frame, columns, agg=, err=)` → `{column: ColumnSummary}`
is the same reduction with every row one bin, each column on its own (a
row missing one column still counts for the others) — the Data Portal's
scan scalars. A column of words (an `on` / `off` flag written as text:
`tiled_schema.word_cells`, listed by `tiled_schema.text_columns`, disjoint
from `plottable_columns`) has no statistic; `summarize_words(frame,
columns)` counts its words instead, as the condition strip's own
`scan_conditions.ScanCondition` (most common first, `unknown` the rows
with none), so a word scalar and a condition read alike. Decide a
column's kind on the whole scan before tallying a subset of its rows.

`BinningConfig` also carries the numeric-binning options (`bin_edges` /
`bin_width` / `bin_count` (that many equal-width bins over the values'
range) / `quantile_bins`, `label`, `right`, `origin`; over `MAX_BINS` bins
is a `ValueError`); a non-numeric bin column always bins by identity.
Consumed today only by
`plotting_utils.plot_binned`-style callers that are handed the frame —
ScanAnalysis does its **own** binning and does not use this. Deliberate
deltas vs the pre-0.23.0 implementation (see CHANGELOG): `Shotnumber`
is excluded from the default value columns, the bin key is excluded
from the dropna row policy (NA-bin-labelled rows aggregate into their
own row), and all-NaN columns never cause drops.

## Config Directory Management

`analysis_configs` owns read-only discovery of unique diagnostic stems under
`analyzers/`, YAML mapping reads, and recursive overrides. `read_diagnostic`
requires an explicit config root for stems (or accepts an explicit `Path`) and
returns the source path and a fresh raw document. It neither validates analysis
schemas nor imports numerical analyzers; consumers own typed validation and
default-root selection. No folders are created. ScanAnalysis's typed loader
(`scan_analysis.config.loader.load_diagnostic`) delegates here; other
consumers should share this boundary.

`ConfigDirManager` (config_base.py) manages a directory that can hold multiple
YAML config files. ScanAnalysis resolves through the unified analysis config tree.

```python
from geecs_data_utils.config_roots import scan_analysis_config

# A pre-built singleton. Path resolved from:
# 1. SCAN_ANALYSIS_CONFIG_DIR
# 2. config.ini Paths.scan_analysis_configs_path
# 3. Raises ValueError when no base directory is available

cfg_path = scan_analysis_config.find_config(
    "UC_GaiaMode",
    patterns=["{name}.yaml", "{name}.yml"],
    missing_base_message="Set SCAN_ANALYSIS_CONFIG_DIR",
)
```

## Key Type Definitions

- **`ScanMode`** (Enum) — `STANDARD`, `NOSCAN`, `OPTIMIZATION`
- **`ECSDump`** / **`DeviceDump`** — Pydantic models for ECS live dump files

## Useful Utilities

```python
from geecs_data_utils.utils import month_to_int
month_to_int("January")  # → 1
month_to_int(3)           # → 3

from geecs_data_utils.utils import read_geecs_tdms
data = read_geecs_tdms(path)  # → dict[device][variable] → np.ndarray

from geecs_data_utils.plotting_utils import plot_binned, plot_binned_multi
```

## How Other Packages Use This

- **GEECS-Analysis / GeecsLiveAnalysis** — `frames` (`Frame`, `Axis`,
  `ShotMeta`), the samples every step and measure consumes
- **ScanAnalysis** — `ScanData` for binning scalar data in summary plots;
  `ScanPaths` as the base for scan folder resolution; the stack and trace
  readers
- **Data Portal** — the `ScanCatalog` layer, the shot table and the readers
- **GeecsLogbook** — scan-folder reads (`ScanPaths`, `scan_info`, s-file
  headers); **GeecsPvaGateway** —
  the IMAQ decode and the stack readers
- **GeecsBluesky / GeecsScanner** — `ScanPaths` for scan folder
  resolution and post-scan file organization (`ScanMode` remains here as
  the `ScanInfoScanNNN.ini` vocabulary)
- **Every package's tests** — `geecs_data_utils.testing` (`make_scan_folder`,
  `write_sfile`, `write_closed`, `forge_imaq_blob`): test fixtures only,
  never imported by production code, since it creates scan folders

## `analysis_status/` reader (`analysis_status`)

The one *schema-light* read-side view of the per-task YAMLs
ScanAnalysis's task queue writes at
`scans/Scan<NNN>/analysis_status/<task_id>.yaml` — for consumers outside
ScanAnalysis (GEECS-MCP's `get_scan_analysis` today; #682).  Code that
needs the typed `TaskStatus` to drive the queue (`claim_is_active`) keeps
using `task_queue.read_statuses`.  (GEECS-MCP, the reader this module
was written for, reads analysis state through the portal since its
HTTP-client rebuild; the module keeps its contract for the next
consumer.)  `read_analysis_statuses(scan_folder)` returns
`{task_id: AnalysisStatus}` in filename order.  Schema-light on purpose:
`TaskStatus.to_dict()` in `ScanAnalysis/scan_analysis/task_queue.py`
stays the authoritative shape; `STATUS_FIELDS` here names its keys and
every field is coerced tolerantly (odd types → `None`/`()`, a torn or
non-mapping file → one `unreadable` entry, unknown keys ignored,
`.claim`/`.tmp` siblings skipped, `*.yaml` only — what the queue's own
readers glob — timestamps tz-aware with naive → UTC).
A missing scan folder or status dir reads as empty; nothing is ever
created.  The writer/reader contract is pinned in ScanAnalysis's suite
(`tests/test_analysis_status_contract.py`, the package that can import
both sides) — when the writer grows a field, extend `STATUS_FIELDS` +
`AnalysisStatus` in the same PR.

## Tiled catalog layer (`tiled_catalog` / `tiled_schema` / `tiled_drift`)

The Tiled analogue of `ScanPaths`/`ScanData`: day → scan → data over the
Bluesky runs a GEECS scan records to the lab Tiled server.  Pure and
Qt-free by design — consumed by the Data Portal's scan browser today and
intended for ScanAnalysis Tiled readers later (ScanAnalysis depends on
this package and must never depend on GeecsBluesky or a GUI package).

- **`tiled_catalog`** — the `ScanCatalog` protocol (`probe` / `list_runs`
  / `load_run`), `RunSummary`/`RunDetail`/`CatalogStatus` dataclasses,
  `summary_from_metadata`, the offline `StubCatalog`, and
  `TiledScanCatalog`.  `tiled` is imported lazily inside methods behind
  the existing `tiled` extra (the `tiled_export` pattern).  Day listing is
  one metadata-only search on the `start.time` epoch range (+
  `start.experiment` when set), newest first; the event table is the
  primary stream's **scalar table only** (`read_primary_scalars`: the
  composite node's table part through `primary.base`, never
  `run["primary"].read()`, which downloads every camera stack and
  per-frame attribute array and outer-joins their dimensions — #834; see
  `GeecsBluesky/TILED_SETUP.md`).  Connection details are
  constructor args; `from_config()` reads `[tiled]` from
  `~/.config/geecs_python_api/config.ini` with `configparser` — **never
  import `geecs_bluesky` here** (it depends on us).  Catalog methods may
  block on the network: interactive callers must dispatch them off the
  GUI thread.  Since the portal arc phase 2 the module also owns the
  shared front-end helpers `resolve_scan_folder` (RunDetail → existing
  scan folder, strictly read-only — the scan-folder invariant's
  tree-untouched pin lives in this package's suite) and `metadata_rows`
  (pure RunDetail → display rows), consumed by the data portal (and by
  the Qt console's scan browser until its deletion, 2026-09-14); their daily-path fallback is
  `scan_paths.daily_scan_folder`, the offline-first (None, never raise,
  never create) module-level companion to
  `ScanPaths.get_daily_scan_folder`.
- **`folder_catalog`** — the same `ScanCatalog` protocol over the scan
  **folders** on the share, for every scan Tiled never saw (LabVIEW
  Master Control, experiments not on the Bluesky path, pre-Bluesky days).
  `FolderScanCatalog` lists a day's `scans/ScanNNN` from the `ScanInfo`
  inis and synthesizes the start-doc keys `tiled_schema` reads (`motors`
  = the s-file column that records the scan parameter, alias and all;
  `num_points`/`shots_per_step`; `scan_folder`; `time` = the first
  shot's LabVIEW `DateTime Timestamp`, else `scan.log`'s first record,
  else the ini mtime, every rung clamped to the folder's day, then local
  noon; `time_approximate` flags the ini-mtime and noon rungs). The rungs
  are `scan_info.scan_start_time`, which the logbook calls too, so a scan
  shows one start time on both surfaces; noon is the catalog's alone. A
  loaded run has **`data=None`** on purpose: its scalars are the s-file, which `scan_frame` already reads for a run-less scan — one
  s-file reader. The outcome is `scan_info.classify_end_info` — the
  logbook's classifier too — projected onto the stop document's
  `exit_status` words (`success`/`fail`/`abort`/`unknown`, `incomplete` →
  no stop document); an empty `ScanEndInfo` (always, under Master
  Control) falls back to the `run_closed_evidence` files —
  `ScanDataScanNNN.txt` or the analysis s-file, opened through
  `data/sfile.py`'s path helpers. Uids are
  `folder:{experiment}:{YYYY-MM-DD}:{number}`. The start doc also carries
  the ScanInfo range (`scan_start` / `scan_end` / `scan_step`), which
  `RunSummary.scan_range` shows beside `scan_variable` (each stepped
  column's alias, else its name) in the portal's day list. A **finished** scan's
  documents are cached per catalog (bounded LRU by folder), so a
  finished day costs one `os.scandir`, no file opens and at most two
  stats per ended scan (its s-file candidates): an ended scan's stop document carries its shot count
  (`num_events.primary` = the s-file's rows, `0` with no s-file), cached
  apart on the s-file's own `(mtime, size)` because neither writer
  publishes the s-file atomically and it can land after the end; unfinished
  scans are re-read each call. The cache is keyed on the finished
  verdict rather than the ini's mtime because Master Control ends a scan
  by writing its s-files, not by rewriting the ini (the logbook's
  ini-keyed cache is right for its own summary, which reads only the
  ini). `MergedScanCatalog(primary, folders)` asks the primary first and
  passes its scan numbers as `skip`, so claimed folders are never read
  (a Bluesky day costs one directory listing); each side degrades to the
  other (primary down → folders, `OSError` on the share → primary), and
  only both failing re-raises the primary's error. A primary that cannot
  be reached at all (`tiled_catalog.CatalogUnreachable`, which
  `TiledScanCatalog` raises when its first connection fails or a later
  query meets an httpx network error — a server that went down after
  the client was cached — or any `ConnectionError`/`TimeoutError`) is skipped for `retry_after` seconds
  (300; `clock` injectable): listings come from the folders alone and a
  primary uid's `load_run` raises the remembered error at once, so an
  unreachable Tiled costs one connect timeout per window, not one per
  call. A reachable primary failing one query (a malformed run) is never
  skipped. The logbook's
  `scan_reader` walks the same folders for a different product (its
  `ScanSummary`) over the same `scan_info` facts; folding the two walks
  together is its own change.
  An unreachable data root (an unmounted share, none configured) is an
  `OSError` from `list_runs`, never an empty day; `load_run` keeps its
  `KeyError`. A root that did not exist when the process started
  (`ScanPaths.paths_config` resolved to `None` at import) is looked for
  again by `scan_paths.current_paths_config()` — at most every
  `CONFIG_RETRY_S` (30 s), one thread at a time — so a service started
  during a share outage recovers when the share comes back. The folder
  catalog's readers go through it (`daily_scan_folder`, `list_runs`,
  `load_run`, `probe`, and the portal Plot page's `find_scan`); a reader
  of `ScanPaths.paths_config` directly does not recover — still
  `ScanPaths.__init__`, GeecsBluesky's `data_paths` and ScanAnalysis's config loader. A new reader of the root
  uses `current_paths_config()`.
  Read-only; the tree-untouched pin is in `tests/test_folder_catalog.py`.
- **`tiled_schema`** — event-schema column semantics, ONE module,
  version-tagged (`TARGET_SCHEMA_VERSION = 1`);
  `GeecsBluesky/EVENT_SCHEMA.md` is the contract.  Anything that
  interprets a column name (companion suffixes, `telemetry_` prefix,
  pinned/reference-timestamp selection, scan-variable readback detection,
  `geecs_scalar_headers` prettification, NOSCAN/1D/GRID/OPT
  classification) belongs here, not in consumers.  When the schema
  evolves, touch this file.
- **`shot_join`** — the one home of the rule that joins a run's per-frame
  stream columns onto its shot rows (`FrameColumns`,
  `join_frames_to_shots`, `row_windows`, `shot_clock_column`,
  `frame_columns_from_attributes`, `SHOTS_STREAM`) — and a streamed
  device's **event** stream onto them the same way
  (`frame_columns_from_events`, `device_stream`: one event per stamp
  a triggered device without a plugin published, NaN on the rows it
  missed).  Pure arithmetic over
  arrays — no I/O, no Bluesky, no pandas — because two callers must agree
  exactly: the worker's live s-file callback, reading the stacks off the
  share, and `tiled_export`'s offline re-export, reading the same columns
  back out of Tiled.  **One** `drain_offsets` map covers both sides of every
  comparison (a shot's cross-device stamps differ by a per-device
  constant) — correcting only one side shifts
  the s-file by a row, which is wrong data rather than missing data, so the
  two sides must never come from two places.  Each row's match window is
  **its own**: half the shot period, narrowed to half the distance to its
  closest neighbour, so one anomalous pair of row stamps tightens only those
  two rows.  Ownership is then resolved **globally** — nearest pair first,
  one frame per row and one row per frame — rather than leaving that
  invariant to window arithmetic, which two rows published a fraction of a
  millisecond apart defeated.  A frame no row claims is
  an **orphan**: it stays in the stack and in Tiled and is left out of the
  s-file — one s-file row per row of the run, always.
- **`shot_table`** — the shared reader helper of both run layouts
  (`GeecsBluesky/EVENT_SCHEMA.md`): `shot_table(start, rows,
  devices)` assigns each per-shot device's records (`DeviceRecords`) to
  the rows and flags them; `frame_for(table, device, shot)` gives
  `(stream, index)` or `None`. Both layouts: an old run (no `layout` key)
  reproduces today's s-file join (strict `primary` stacks positional,
  everything else through `shot_join`); a `shot-table/1` run is timed on
  `witness_stamp` (or `fire_stamp` intervals when unwitnessed), counters
  and the witness attribute only audit.  A device the rows carry a
  `<device>-answered` column for (a strict run's required stamped device:
  the stamp the plan read after its wait) is filed by that name on every
  row with no witness of its own (unwitnessed, witness late, count not
  advanced; per row, not per run): the row takes the record whose stamp
  equals its value, raw on both sides (the drain offset corrects records
  only for a clock comparison), `NaN` a miss, and a finite answer on the
  row after one that missed the device is flagged
  `answer-after-miss:<device>` (where a late record could start a shift).
  A witnessed row keeps the witness, which files a late record on its
  true row.  A run without the column, a device that is not required and
  a framed device keep the fire interval on those rows.
  Plain inputs, no I/O; the
  adapters are the readers' (`tiled_export.read_device_records` for a
  Tiled run, GeecsBluesky's callback buffer for the live one, both through
  `device_records`: `stream_meta`, the counter, `WitnessCount`). The
  Tiled reader takes a stream's bare `NDArrayUniqueId` / `WitnessCount`
  parts, an attribute stream's or an event stream's (a native camera's)
  alike; the live readers get them from the stack file.  Which parts a
  native's HDF writer publishes is the worker's (the stock data logic
  declares only the NDAttributes of an inline XML); a plugin stack has no
  per-frame counter at all. And
  `per_shot_event_streams(start)` is the one event-stream gate
  (`per_shot_streams`, or a recorded gated or earlier strict run's
  `non_essential`; gated was deleted on 2026-11-14, its runs stay readable).
  `shot_join.to_labview_epoch` is the one Unix → LabVIEW conversion of a
  row clock, and `shot_join.clock_stamps(rows, column)` the stamps every
  `shot_clock_column` caller times against.
- **`tiled_export`** — the legacy scalar files of a Bluesky run, live
  (`write_scalar_files` from the documents, what the worker calls) or
  offline (`write_scalar_files_from_tiled`).  The rows are `primary`'s
  events when it has them and the per-shot `shots` events otherwise (a
  gated run recorded before the mode's 2026-11-14 deletion), and `join_frame_columns` appends, through `shot_table`,
  every datum-only stream's per-frame columns (and every per-shot event
  stream's, `per_shot_event_streams`) before `geecs_scalar_headers` renames and orders them
  — one projection for both shapes of run.  `read_frame_columns` reads a
  stream's 1-D attribute arrays **by name** and never the frame stack
  itself (the #834/#836 lesson).
- **`tiled_drift`** — pure "moved during scan" telemetry drift analysis
  (plain float sequences in, dataclasses out; zero Qt, zero pandas):
  |last − first| > 3σ of in-scan spread, σ ≈ 0 guarded by a relative
  epsilon, NaN/string samples tolerated (telemetry is dtype-tolerant per
  the event schema).

Tests are hermetic (`tests/test_tiled_*.py`) — fake client objects that
quack like Tiled search results; no network, no real catalog.

Data Utils has no intra-repo dependencies. `scan_info.LABVIEW_EPOCH_OFFSET`
(re-used by `io.scan_stack`) is a file-format constant, deliberately independent of Core's wire-format
constant. GeecsBluesky (which already depends on both) pins their equality;
sharing this integer does not justify an access-library dependency here.

## Four kinds of stack (0.36.0; scope added with geecs-epics' scope arc)

Since GeecsPvaGateway 0.13 the file plugin writes array variables as well
as images, and a native EPICS scope's IOC writes its captures with
NDFileHDF5 as a native camera does, so a scan folder holds four kinds of
stack through one layout:

| content | frames | the axis lives in |
|---|---|---|
| image | `(N, H, W)` | pixel indices |
| lineout (MagSpec spectra) | `(N, n, 2)` | column 0 of the data |
| waveform (gateway scope traces) | `(N, n)` | the per-frame `wave_x0` / `wave_dx` |
| scope (a native scope's captures) | `(N, samples, channels)` volts, A = column 0 | the per-capture `SampleInterval` (s) and `PreTriggerSamples`: `t_i = (i - PreTriggerSamples) * SampleInterval` |

`scan_stack.stack_content_kind` tells them apart, and it does **not** guess
from the rank or the device name — `(N, H, W)` pixels, `(N, n, 2)` rows and
a two-channel scope's `(N, samples, 2)` are all rank 3. The writer declares
it: the gateway's plugin writes the `wave_*` attributes for an array
variable and never for an image one; a scope's layout writes both
`SampleInterval` and `PreTriggerSamples` (on the frames dataset, the first
capture's, and per capture under `NDAttributes`), which no camera has.
Read an array or scope stack's shot with
`read_1d_data(ShotRef(stack, index), Data1DConfig(data_type="pva_stack"))`,
which returns the same `Data1DResult` a native scope file does — so a 1D
analyzer reads a Bluesky scan without learning a new concept. For a scope,
`trace_index` is the channel column (A = 0).

**The scope stack's rules** (`io.scope_stack`; the writer's half is
`geecs-epics/docs/scope-contract.md`):

- **Per capture, never per run.** The axis comes from the capture's own
  NDAttributes (the dataset attributes only as fallback), Float64 (the
  simulator) and Int32 (the PicoScope driver) alike. A `SampleInterval`
  that is not positive, or a `PreTriggerSamples` that is not a whole
  number ≥ 0, is refused, never defaulted.
- **Disabled channels are never offered.** A channel is on when the
  capture's `Enabled<CH>` says so; without that attribute, when its column
  holds a value. A disabled column is `NaN` and is dropped; a column
  declared on that holds no value is refused when asked for (frame and
  declaration disagree), without refusing that capture's other channels.
  `scope_channel_names` lists the letters any capture has on (without
  `Enabled<CH>`, the first capture's columns that hold values — the one
  per-run judgement, since the run lock holds the set), and `shot_traces`
  offers those as the device's channels: a gallery's channel index maps to
  a letter, then to a column. **A letter, never an index, crosses scans**:
  a pooled bin reads the letter the first scan's index names in every
  scan, and a scan without it enabled adds nothing (the enabled sets can
  differ, so one index can be B in one scan and C in the next).
- **Read the right way round.** NDFileHDF5 writes the driver's
  `[channels, samples]` NDArray slowest-first; a frame whose `Enabled<CH>`
  letters do not end at its last column is refused as not
  `(samples, channels)`.
- **Volts as stored**: no trimming (a capture has a fixed length, so there
  is no padding) and no resampling.
- **One builder, stack and stream.** `scope_capture(frame, attributes)`
  builds every capture: the stack reader passes the stored frame and the
  capture's attributes, a live analysis (GeecsLiveAnalysis) the
  stream's NTNDArray and its attributes, so a trace taken live and read
  back from the scan's stack are the same array. A rule about the axis or
  the channels changes there, once.
- **Joined like a camera**: the EPICS stamp pair is the frame stamp
  (`frame_stamps`), the scope's bare NDAttributes are writer bookkeeping
  and never row columns (`shot_join._native_stamps`), and
  `shot_images.load_shot_trace` joins a row by stamp, refusing a missed
  row. Fixtures: `testing.write_scope_stack` writes the layout;
  `tests/data/scope_stacks/` holds the writers' own stacks (each checked
  by one conformance test; its README says how a lab capture is scrubbed
  of the IOC host's name first).

**Never hand a consumer a padded frame.** The gateway serves arrays at
native length (GeecsPvaGateway 0.14.0), but the MagSpec lineout stacks it
recorded 2026-09-19..24 are NaN-padded to a fixed row count so a run had
one shape; padding makes two shots
of different true lengths *same-shaped*, which silently defeats the
shape guard a per-shot averager relies on (`average_data` in ScanAnalysis'
`single_device_scan_analyzer`) and averages column 1 index-wise over axes
that do not line up. The reader trims to the true length — a waveform's
declared `wave_samples` first, the pad boundary only as fallback — and
refuses a frame whose padding and declaration disagree. New readers of
these stacks go through `read_1d_data`; do not add a second un-padding
rule anywhere else.

## HDF5 over SMB — the reader's half of the contract

The per-device frame stacks are written from Windows onto an SMB share and
read back from Linux.  Three rules hold on this side, and the writer's half
(never SWMR, flush per frame, `locking=False`) is in
`GeecsPvaGateway/CLAUDE.md`:

1. **Never read a stack while it is being written.**  Analysis reads after
   the writer closed the file — `scan_stack.stack_finalized` is the flag:
   `finalized` on the root (the gateway's plugin, the `.himg` converter) or
   on `/entry` (a native EPICS camera's NDFileHDF5 layout, written on
   close; areaDetector segfaults on a root layout attribute).  Never infer
   it from the file opening: a stock writer that flushes mid-capture leaves
   an openable partial file.  The stop document precedes the flag.  Live
   use is the PVA stream, never the file.  This is a contract, not
   best-effort.
2. **Readers open lock-free**, through `scan_stack.open_stack`
   (`locking=False`): the HDF5 lock across SMB is the known failure mode.
   A service that reads these files (Tiled) also needs
   `HDF5_USE_FILE_LOCKING=FALSE` in its unit environment —
   `GeecsBluesky/TILED_SETUP.md`.
3. **One frame per chunk** is the written layout, because the two access
   patterns are per-shot random access (`read_shot`) and whole-stack
   reads; whole-frame chunks serve both.
4. **A run keeps one handle.** Each open is several protocol round trips
   over SMB (~2 ms of a 5 ms per-frame read), so a consumer reading every
   frame of one stack opens it once and reads through `read_frame(f, i)`
   — the read behind `read_shot`, same bounds check — rather than
   `read_shot` per frame. ScanAnalysis's `RecipeShotSource` does this per run
   and per pool worker.

## Key Dependency

- `nptdms` — TDMS binary file reading
- `pyarrow` — Parquet I/O
- `pydantic >= 2.0` — all data models
- `tiled[client]` — optional `tiled` extra (`tiled_export`, `tiled_catalog`)

## Two-axis geometry (`scan_grid`, 0.34.0)

`grid_scan(frame, start, GridConfig, RowFilters)` is a pure calculation over the
unfiltered union frame. Native grid metadata and product Sweep specifications
supply planned coordinates, indexed by one-based acquisition bin (including snake
traversal). Relative coordinates are anchored to the first available bin readback.
Other trajectories use measured per-bin coordinates without inventing empty cells.
Repeated XY positions remain separate visits. More than two motors is rejected.

Filters affect statistics/membership only. The existing binning core computes
independent center/error choices; quantile interval width is calculated from the
quantiles themselves, not clipped offsets from a center outside the interval.
Finite selected-scalar counts control error visibility. Bin identity uses one
provider (native when available, otherwise s-file), matching Images; namespaces
are never reconciled. Results include geometry, sample counts and member shots.
`tiled_schema.shot_axis_for_frame` is the shared shot-identity resolver used by
Grid and re-exported by the portal figures module for Plot/Images and notebooks.
It preserves the union frame's suffixed s-file fallback after name collisions.

### Completed-scan input references

`shot_files.map_shot_files(directory, rows, device=..., file_tail=...)` owns
the mapping formerly inside SingleDeviceScanAnalyzer. It reads directories,
stats native files and reads stack timestamps, never frame arrays or outputs.
Only use HDF5 discovery after the scan closes. A partial timestamp join never
falls back to shot-number filenames; only a zero join can. Native direct
stat probes bypass stale SMB listings. `prefer_stack=True` tries capture
frames first, while `stacks_only=True` refuses native fallback with
`StackMappingUnavailable`. The ScanAnalysis adapter translates that into its
`DataUnavailableWarning`; queue/status policy remains outside data-utils.
Shot-number filenames join by the rows' announced shot when they carry one
(`tiled_schema.announced_shots`: `announced_shot` / the s-file's
`Announced Shot`, a scan-mode run), never by `Shotnumber` then, and a row the
device missed (stamp absent, `valid` false) maps no file.

## HASO `.himg` capture stacks (0.46.0)

The HASO wavefront sensor saves natively (one `.himg` per shot, ~24.6 MB
of 8-bit values in 16-bit words) and, from LabVIEW, no file plugin writes a stack for it (an EPICS IOC's does, with one
header for the file: `stack_header` reads either, and the jobs below refuse it).
`io.himg_stack.convert_himg_folder(device_dir, rows=)` writes the same
`<device>/<device>.h5` the PVA file plugin would have — `/entry/data/data`
`(N, H, W)` uint16 one frame per chunk, gzip + shuffle (~5.8x), the stamp
attribute `<device>-hdf-himg-frame_acq_timestamp` in Unix s — so
`find_stack_file`, the shot mapper's `prefer_stack`, the portal's gallery
and the core's source read it with no HASO-specific code. Stamps come from
the native filename, or for legacy `ScanNNN_<device>_NNN.himg` names from
the scan's `acq_timestamp` column (`rows`; the s-file / ScanData table).
What makes it lossless is `/entry/instrument/himg/`: each file's `header`
bytes (everything before the pixels — `io.himg` rebuilds header + frame
into the original bytes), `source_name`, `source_size`, `source_sha256`.
`verify_himg_stack` rebuilds every frame and checks that hash, and
`convert_himg_folder` runs it before renaming the `.part` file into place,
so a stack under the reader's name is one whose every frame rebuilds its
source. Converting adds that one file and nothing else: no directory is
ever created, the `.himg` files are never touched. `geecs-himg convert |
verify` is the shell form for the backlog; ScanAnalysis's `himg_to_stack`
kind is the per-scan click in the Data Portal.

**Compaction and restore (0.48.0, `io.himg_compact`)** — the one place
this package deletes. `compact_himg_folder(device_dir)` runs the stack's
own audit (`verify_himg_stack(against_files=True)`: every frame rebuilt
and checked against the recorded SHA-256 *and* against the `.himg` still
on disk) and only then deletes the `.himg` files, leaving
`himg_manifest.json` (what went, when, the stack that holds it) beside
the stack; the stack itself — its per-shot header rows, the `haso`
measure's sensor header — is never rewritten. The guards live in the
function so a click and a shell command refuse the same things:
`HimgFolderActive` while any `.himg` is younger than `MIN_SOURCE_AGE_S`
(a minute) or there is no closed-run evidence
(`data.sfile.run_closed_evidence(scan_folder)`: the `ScanDataScanNNN.txt`
the stop document writes — `scan_data_txt_path_for`, the one
construction of that path — else the analysis s-file;
`require_closed=False` is the shell's escape hatch for a dead scan),
`HimgStackIncomplete` for a `.himg` the stack has no frame for,
`NoHimgStack` without a `.himg` stack, a `.part` file as another
writer's, and on any disagreement nothing is deleted —
`HimgVerificationFailed` when a frame does not rebuild its hash (the
stack is damaged), `HimgSourceChanged` when a file on disk differs from
its intact frame (the file changed after conversion): opposite
remedies, so two errors and two `HimgVerifyReport` lists (`mismatches`
vs `changed`). `restore_himg_folder` rebuilds each file (`.part` +
rename, hash-checked first), keeps a file already there when it matches
and stops when it does not, and removes the manifest; mtimes are not
restored, bytes are. Both touch only the one device folder. The
converter's side of the contract: `write_himg_stack(overwrite=True)`
refuses with `HimgSourcesDeleted` when the existing stack holds frames
whose files are gone — a compacted folder's stack is the only copy, and
the way to reconvert is restore first. `geecs-himg compact | restore`
are the shell forms; ScanAnalysis's `himg_compact` (destructive — the
portal asks for the scan number, and `create_scan_analyzer` refuses the
kind without `allow_destructive`) and `himg_restore` kinds are the
clicks. Every long loop takes a `progress(done, total,
phase)` callback, and `io.himg_worker.run_himg_job` runs any of the four
jobs in a child interpreter, relaying progress, log records, the report
dataclass and the package's own error classes back over a JSON-lines
event stream — how the portal runs them out of its own process. Source
files are read through `read_source_bytes` (`posix_fadvise DONTNEED`
after the read) so a 44 GB scan does not sit in the service cgroup's page
cache.
