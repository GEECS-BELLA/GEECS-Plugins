# Changelog

All notable changes to `geecs-live-analysis` are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this
project adheres to semantic versioning.


## [0.1.0] - 2026-12-05

### Added

- The package: `geecs-live-analysis <instance.yaml>` runs a GEECS-Analysis
  recipe on each frame of a device's raw PVA stream and serves the
  recipe's scalars, a per-frame loop sample with flags, the recipe's
  identity, analysis time and dropped frames from a pythonSoftIOC
  (`PV_CONTRACT.md`). Recipes that need anything but the frame are
  refused. `deploy/Dockerfile` builds the image.
