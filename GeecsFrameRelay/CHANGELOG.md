# Changelog

All notable changes to this package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package
follows semantic versioning; it is bumped when it is deployed or tagged.

## [0.3.0] - 2026-12-15

`ghcr.io/geecs-bella/geecs-frame-relay:0.3.0`, from the tag
`geecs-frame-relay-v0.3.0`.

### Added

- A writer may be a source nothing saves (`saved: false`, a wavefront
  sensor's spot field): served like a camera, no scan reservation in rule
  7's sum or the burst, never a hold; `/status` names `saved` per writer
  (#1639). The frame contract stays 0.2.

## [0.2.0] - 2026-12-13

The first published image: `ghcr.io/geecs-bella/geecs-frame-relay:0.2.0`,
from the tag `geecs-frame-relay-v0.2.0` (`.github/workflows/frame-relay-image.yml`).

### Added

- Frame contract 0.2: one delivery per stream, bounded transfers (#1604).
- The scan reservation by writer: the guard's hold on writers beyond it,
  named outside readers, no compression credit (#1605).
- HTTPS (`tls_cert`, `tls_key`), exact origins and CORS preflights (#1617).
- The image's smoke test (`deploy/smoke.sh`) and its publishing workflow.

### Changed

- Rule 5's 5 Hz ceiling for any viewer stream (#1601).
- Superseded render work leaves the encoder queue (#1614).

## [0.1.0] - 2026-12-12

### Added

- The frame contract 0.1 (`FRAME_CONTRACT.md`), the relay, its settings
  file, the rule-7 check and a test viewer page (#1592's MVP).
