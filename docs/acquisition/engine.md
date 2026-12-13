# The scan engine (GeecsBluesky)

GeecsBluesky is the scan engine: a native [Bluesky](https://blueskyproject.io/)
application that runs every scan. The operator never talks to it
directly: the [GEECS Scanner](../web_services/scanner.md) expands a preset
into a plan call and submits it to the engine's queueserver worker. This
page is the map; the design of record is
[`GeecsBluesky/CLAUDE.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/CLAUDE.md).

## The worker

The worker is a stock Bluesky queueserver RE Manager (`geecs-qserver`)
whose startup profile builds the experiment's device namespace and
registers a small set of plans. Clients reach it through
`geecs_bluesky.qs_client`: the scanner, scripts and notebooks use the same
seam. A readiness check after every manager start asserts the worker
environment is open and the plan list is complete. Deployment:
[`qserver/deploy/DEPLOYMENT.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/qserver/deploy/DEPLOYMENT.md).

The namespace (`GeecsNamespace`) holds every enabled device of the
experiment as an ophyd-async device: LabVIEW devices over the CA
gateway's PVs (cameras as `GeecsDetector`, a stock `StandardDetector`),
and [native EPICS devices](native_devices.md) over their own IOCs. The
trigger box is `ShotControl`, a Movable over the trigger profile's states.

## The plans

| Plan | What it does | Opens a run |
|---|---|---|
| `count` | Stock `bp.count`: shots at fixed settings | yes |
| `sweep` | A trajectory over one or more axes (stock `scan_nd` inside) | yes |
| `optimize` | Native Xopt ask/tell, one bin per iteration | yes |
| `mv`, `apply_setup` | Move a device; apply a named setup | no |
| `measure_shot_offsets`, `check_shot_sync` | The shot-offset calibration and its preflight | no |
| `release_scan_mode` | End GEECS scan mode left on by a halted run | no |

A preset can name only the three scan plans. The one spelling of the
roster is `plan_names.GEECS_PLAN_NAMES`. Every scan plan takes the trigger
profile, shots per step, the acquisition mode and the required devices.

## Acquisition: strict or fly

- **Strict** (the default) is the box-driven mode. The run is bracketed
  ARMED → STANDBY; each shot is one fire of the trigger box, and the plan
  waits until every per-shot device has recorded it before the next. A
  shot a required device misses fires again, up to a set number of
  refires. Each device records into its
  own stream; the `primary` stream is the shot table, one row per fire.
- **Fly** never drives the box. A software tick (`shot_period`, default
  1 s) clocks the run; free-running devices are joined to the ticks by
  timestamp.

The old `gated` mode was deleted; a request for it is refused by name,
and runs recorded in it stay readable.

## Trigger-profile features

- **[GEECS scan mode](scan_mode.md)** (`use_scan_mode: true`): the
  devices are told the scan and every shot, the way Master Control drives
  them, and save shot-numbered files. Strict runs only.
- **The shot gate** (`shot_gate:`): at a facility whose Master Control
  waits for a software interlock server, each fire waits for a fresh
  "safe" verdict from that server. GEECS-Interlocks serves it on its
  gate port ([Interlocks](../web_services/interlocks.md)); the protocol is
  `geecs_core.shot_gate`. A profile without one changes nothing.

## What a run leaves behind

Every run claims a scan number on open: the engine is the only code that
creates `scans/ScanNNN/`. Into that folder it writes the scan info file,
the s-file (`ScanDataScanNNN.txt` and `analysis/sNNN.txt`), `scan.log` and
the devices' data. The documents are spooled to disk and registered in
Tiled by a separate writer service (`geecs-tiled-writer`), so Tiled never
holds up a scan.

The GEECS keys a run's documents carry (start-document provenance, the
shot table's columns, per-device streams, flags) are the run record's
contract:
[`GeecsBluesky/EVENT_SCHEMA.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/EVENT_SCHEMA.md).
Readers use `geecs_data_utils.shot_table` and the
[Data Portal](../web_services/data_portal.md).

## Optimization

`optimize` runs strict acquisition with an Xopt generator in the loop.
Its objective can be a recipe: the worker compiles it once with the
[analysis core](../analysis/core.md) and measures timestamp-matched live
frames. Xopt and GEECS-Analysis install worker-side only, through
GeecsBluesky's `optimize` extra.

## Where to next

- [Native EPICS devices](native_devices.md): how a migrated device takes
  part in a scan.
- [GEECS Scanner](../web_services/scanner.md): presets, the preflight and
  the health chips.
- [GEECS-Core](../geecs_core/overview.md) and the
  [CA gateway](../geecs_gateway/client_overview.md): the access layer
  under the LabVIEW devices.
