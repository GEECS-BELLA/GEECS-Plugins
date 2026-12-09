# Changelog

All notable changes to `geecs-live-analysis` are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this
project adheres to semantic versioning.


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
