# GEECS Data Utils

The foundational data layer: it finds and reads GEECS scan data — scan folder layout, scalar tables into pandas, the scan catalog, the shot table and the image/trace stacks — for every analysis runner and web surface. It depends on nothing else in the repo. The design rules are in [`CLAUDE.md`](CLAUDE.md).

Common entry points are re-exported from `geecs_data_utils` (see `__all__` in `geecs_data_utils/__init__.py`).

## Core scan handling (`scan_paths`, `scan_data`)

- **`ScanPaths`** (`geecs_data_utils.scan_paths`) — Locate a scan directory from a filesystem path or from a **`ScanTag`** (experiment + date + scan number) plus optional base directory; read scan metadata (info files, naming conventions). Owns path navigation; does **not** hold loaded tabular data.
- **`ScanData`** (`geecs_data_utils.scan_data`) — Extends **`ScanPaths`** with **data loading**: TDMS (`nptdms`), scalar/`sfile` ingestion into **`data_frame`**, column helpers (`find_cols`, **`resolve_col`** delegating to **`geecs_data_utils.data.columns`**), binning/aggregation helpers, and related scan-table utilities.

Typical pattern: construct **`ScanData`** (or **`ScanPaths`**) for one scan, then read scalars or TDMS as needed. Multi-scan tables are often built with **`DatasetBuilder`** (see below).

## Paths & configuration (`geecs_paths_config`, `config_base`, `config_roots`, `utils`)

- **`GeecsPathsConfig`** — Experiment-aware defaults for where GEECS data and plugin config roots live (INI-backed / deployment-specific behavior; see module docstring).
- **`ConfigDirManager`** (`config_base`) — Reusable “config directory + cached lookups” helper (env var bootstrap, optional fallback resolver).
- **`scan_analysis_config`** (`config_roots`) — Pre-wired **`ConfigDirManager`** for the unified analysis config tree (`SCAN_ANALYSIS_CONFIG_DIR` or `scan_analysis_configs_path` in the shared user config).
- **`SysPath`**, **`ConfigurationError`**, **`month_to_int`** (`utils`) — Shared typing for path-like values, configuration failures, and month parsing used by scan path logic.

## Scan identifiers & modes (`type_defs`)

- **`ScanTag`** — Structured experiment/date/scan-number identifier (pydantic model).
- **`ScanMode`** — Scan-mode enumeration as recorded in `ScanInfoScanNNN.ini`.

## Scan catalog and shot table (`tiled_catalog`, `folder_catalog`, `shot_table`)

- **`ScanCatalog`** — one protocol over a day's runs: **`TiledScanCatalog`** (runs the Bluesky worker recorded), **`FolderScanCatalog`** (scan folders on the share, every era) and **`MergedScanCatalog`** (Tiled first, folders behind it). The Data Portal browses through it.
- **`shot_table`** — which record of each per-shot device belongs to which shot, for both run layouts (`GeecsBluesky/EVENT_SCHEMA.md`). No I/O.

## Samples and stacks (`frames`, `io`)

- **`Frame`** / **`Axis`** (`frames`) — coordinate-aware samples, the input of every GEECS-Analysis step and measure.
- **`io`** — per-shot image and trace readers, the camera and scope stack readers (`scan_stack`, `scope_stack`) and the HASO `.himg` capture stacks. The **`geecs-himg`** command converts, verifies, compacts and restores `.himg` folders by hand (CLAUDE.md § "HASO `.himg` capture stacks").

## Plotting helpers (`plotting_utils`)

- **`plot_binned`**, **`plot_binned_multi`** — Minimal matplotlib helpers for **binned** scalar frames (MultiIndex columns with `center` / optional asymmetric errors). Companion to binned outputs produced in **`scan_data`**.

---

## Shared data utilities (`geecs_data_utils.data`)

Column matching (`resolve_col`, `find_cols`, …), row filters / outlier helpers, and generic scan/DataFrame assembly live here. Import from `geecs_data_utils.data` or use the submodule paths below.

## Scan table assembly (`geecs_data_utils.data.dataset`)

Helpers sit alongside `data.cleaning` and `data.columns` (see above).

- **`DatasetBuilder.from_date_scan_numbers`** — one call: load many scan numbers for a date, concatenate scalar frames, optionally apply row filters / outlier config / `dropna`. Sets **`DatasetFrame.load_report`** with which numbers loaded vs skipped.
- **`DatasetBuilder.load_scans_from_date_report`** — same loading loop with explicit **`LoadScansReport`** (`scans`, `numbers_loaded`, `skipped` reasons). Use when you need visibility without building a table yet.
- **`DatasetBuilder.load_scans_from_date`** — returns only the list of loaded **`ScanData`** instances (default `on_missing="skip"`).

When concatenating scans whose scalar column sets differ, pandas may introduce **NaN columns** on some rows; see the module docstring in `geecs_data_utils/data/dataset.py` for details.

## Tabular analysis (`geecs_data_utils.analysis`)

- **`CorrelationReport`** (`analysis.correlation`) — rank numeric columns vs a target (Pearson / Spearman / Kendall), optional row filters via `data.cleaning.apply_row_filters`, substring exclusions, and `top_n` truncation.
