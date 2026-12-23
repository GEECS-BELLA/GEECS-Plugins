# Changelog

All notable changes to `geecs-live-analysis` are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this
project adheres to semantic versioning.


## [0.7.0] - 2026-12-23

### Added

- Every fixed record carries a description (`DESC`): its record's one line, the same on every instance, for a page's tooltip and the channel finder; a recipe's scalars and the `Measure:` records have none (#1708).

### Changed

- `frog_quick`'s spectral and temporal phase curves, and the GDD and TOD it reports, change sign: they are now the physical pulse's (glass is positive GDD, a grating pair negative, positive TOD puts the satellites after the main peak); before, they were its conjugate's. Its widths, peak power per joule and scalar names are unchanged (#1709).
- `slit_edges`: an edge position past either end of the axis is extrapolated along the last spacing; before, it was clamped to the end (#1701).
- The image's GEECS-Analysis, GEECS-Schemas and GEECS-Data-Utils are this tag's otherwise: new measures and summaries (focal spot, aperture beam, `frog_ptycho`, the compressor and focal-scan summaries), a scan-type binding and summary tables in the engine, numeric binning capped at 5000 bins, and the schemas' changes since 0.6.0 (#1701, #1703, #1709, and #1688, #1689, #1700, #1711, #1712, #1713, #1716). The `beam` and `ict` measures compute what they did.

### Deploy

- An instance moves by its compose file's image line (the version and the publishing run's digest) and a restart of that container; nothing in its file changes. An instance that stays serves what it served, without the descriptions.
- A GRENOUILLE's instance serves its phase curves and GDD/TOD with the opposite sign from the restart on: a comparison with earlier shots flips them back first. The `beam` instances (the loops' sensors) and the ICT's serve the same numbers.
- The wavefront's image is rebuilt by the same tag with no change of its own.

## [0.6.0] - 2026-12-21

### Added

- `live_measure` in an instance's file: the measure's numbers that may be changed while it runs, each served as `Measure:<name>` (the change) and `Measure:<name>_RBV` (what runs), with `MeasureEdits_RBV` naming those that differ from the recipe. A change takes effect on the next frame, is reverted by `Revert` or by the watchdog like a step edit, and never reaches the recipe; saving it is the configurator's (#1686).
- The image's GEECS-Analysis has `frog_quick`'s `target_error` and `max_time` (0: no limit) (#1686).

### Changed

- A `frog_quick` recipe with a `dellam` of 0 is refused when it is read, so its instance stops at start; before, every frame failed and it ran on (#1686).
- Every instance serves `MeasureEdits_RBV`, empty without `live_measure`; a watchdog revert's `SettingsError_RBV` and log line say "the file's recipe" and "the edit" where they said "the file's steps" and "the steps" (#1686).

### Deploy

- A GRENOUILLE's instance lists `live_measure: [iterations, starts, target_error, max_time, delt, dellam, lam0]` for the page's Retrieval box, and the `live_frog` family is in the operator policy's grant. Another instance need not move: without `live_measure` it serves what it served, plus the empty `MeasureEdits_RBV`. The wavefront's image is rebuilt by the same tag with no change of its own.

## [0.5.0] - 2026-12-16

### Added

- `Curves_RBV` and `CurvesLayout_RBV`, on a recipe whose measure declares curves: one frame's curves in one array, which names its own frame by its id and the count of frames analysed (#1679).
- `Note_RBV`, on every instance: what the measure says of the last frame, as why there is no result or why not to trust one (#1679).
- The image's GEECS-Analysis has `frog_quick`, a FROG retrieval of a GRENOUILLE's trace in numpy, for the Control Room's GRENOUILLE page (#1679).

### Changed

- The image's GEECS-Analysis and GEECS-Schemas are this tag's: the `haso_camera`, `live_wavefront` and `live_frog` families, and a native device's scan-axis aliases (#1668).

### Deploy

- An existing live analysis instance need not move: nothing it runs was fixed here. The wavefront's image is rebuilt by the same tag with no change of its own.
- A GRENOUILLE's instance sets `saturation` and puts `pulse_width_rms`, `main_peak_fwhm` and `spectral_fwhm` in `sample.elements`, for the page's warning and its last shots. Its `live_frog` row in `panel_devices.yaml` comes last, after every reader of that file has the family.

## [0.4.0] - 2026-12-16

### Added

- `geecs-live-wavefront <instance.yaml>`: a HASO's wavefront on every frame its camera streams, and with LIFT on request, served as maps and numbers (`WAVEFRONT_CONTRACT.md`). WaveKit is kept running between frames; the pupil, what is removed, a background and a reference are settings kept over a restart (#1666).
- A second image, `geecs-live-wavefront`, published by the same tag: the program and Wine, no vendor file. WaveKit is read from the path the instance names (#1666).

### Changed

- The image's GEECS-Analysis and GEECS-Schemas are this tag's: a recipe may opt in to sensor coordinates (`sensor_offset`, #1624).

### Deploy

- An existing live analysis instance need not move: nothing it runs was fixed here. One that does moves by its compose file's image line (the version and the publishing run's digest) and a restart of that container.
- A wavefront instance names the WaveKit directory, its sensor's configuration and a file with its sensor's header; the README's Deploy section has the rest.

## [0.3.0] - 2026-12-10

### Added

- The image's GEECS-Analysis carries the `object_filter` step and the `beam` measure's `expect` block, which adds the scalars `object_count`, `object_edge` and `beam_ok`: a recipe can keep only spot-sized objects and say whether the processed frame holds the expected beam (#1580). No code of this package changed; the image freezes GEECS-Analysis at the tag.
- `PV_CONTRACT.md`: a wrong beam carries no flag bit. `beam_ok` is a sample element where the instance lists it, 1 or 0 on every frame the analysis ran on and NaN with `NoResult`; a loop that must hold on a wrong beam checks that element and holds unless it is 1 (#1580).

### Deploy

- An instance moves to this version by its compose file's image line (the version and the publishing run's digest) and a restart of that container. A recipe that uses `object_filter` or `expect` is refused at start by an older image.

## [0.2.1] - 2026-12-08

### Fixed

- GeecsLiveAnalysis: a scalar whose name a record cannot hold is served with `_` for each such character (the ict measure's `ICT Signal Peak_us` as `ICT_Signal_Peak_us_RBV`); before, the B-cave ICT instance failed at start on the space. Two scalars that would share a record are refused at start.

## [0.2.0] - 2026-12-07

### Added

- GeecsLiveAnalysis: the recipe's steps changed while the analysis runs (live_steps) (#1526)
- GeecsLiveAnalysis: a line recipe on a scope's captures, its trace built by the scan reader's one builder (#1527)


## [0.1.0] - 2026-12-05

### Added

- The package: `geecs-live-analysis <instance.yaml>` runs a GEECS-Analysis
  recipe on each frame of a device's raw PVA stream and serves the
  recipe's scalars, a per-frame loop sample with flags, the recipe's
  identity, analysis time and dropped frames from a pythonSoftIOC
  (`PV_CONTRACT.md`). Recipes that need anything but the frame are
  refused. `deploy/Dockerfile` builds the image.
