# Running a scan

This page explains, in plain language, what happens to a scan's description
and its data when it runs. The config kinds themselves are mapped in
[Scanner Configs, Explained](schemas_overview.md), and the page you run
scans from is the [GEECS Scanner](../web_services/scanner.md); this page is
about the *run*: what you submit, what fills the gaps, and where the data
lands.

## One preset describes the whole scan

You submit a **preset**: the devices that record, and the plan call — `count`,
`sweep` or `optimize`, with its arguments. The scanner expands it into
`plan(detectors, *args, **kwargs)` against the worker's devices and queues
it; the plan's arguments are the scan's one description, recorded in the
run's start document.

Whatever the preset leaves silent is filled from a fixed stack of sources,
and every value filled this way is **recorded in the run's metadata**, so
the record shows what the scan actually used:

1. **The GEECS experiment database** (MySQL) — the per-device, per-variable
   facts: which variables are logged for scans (`get='yes'`), their types,
   units and limits. Not a config file you edit here.
2. **`experiment_defaults.yaml`** — the experiment's standing choices: the
   default trigger profile, background telemetry, native image saving.
   Applied only where the preset is silent.
3. **The preset** — the most specific layer; anything stated there wins.

Putting the machine into a state before a scan (close the shutters, zero
the magnets) is a **setup**, applied as a queue item of its own, never from
inside a scan.

## Strict and fly

A scan plan's `acquisition` argument chooses how shots are taken. **Strict**
(the default) fires one shot at a time through the trigger profile and
waits for every required device's record of it before the next. **Fly**
never drives the trigger: a software timer ticks (once a second by default),
and each row takes what every device recorded in that tick, joined by time.
The [scan engine](../acquisition/engine.md) page has the detail.

## The database set-side is the device's

The GEECS database can write device values at scan boundaries (the
`set='yes'` rows with their `startvalue` / `endvalue`). **The engine never
applies those writes.** A device applies them itself on the ScanStart and
ScanEnd commands of GEECS scan mode: under a trigger profile with
`use_scan_mode` they take effect exactly as under Master Control, and
without one they do not ([GEECS scan mode](../acquisition/scan_mode.md)).
`ExperimentDefaults.apply_db_scan_defaults` is reserved and changes neither.

The database **get-side** is live: it decides what background telemetry
records.

## What gets recorded

- **The preset's devices** record every subscribed scalar into every row,
  and save their images when asked. A required device is waited on every
  shot; one that is not still records every shot it takes, in its own
  stream.
- **Background telemetry** reads every other `get='yes'` scalar of the
  experiment into every row, softly: from the monitor cache, never waited
  on. Right before the run opens, every candidate is probed once within
  about a second; a device that does not answer is left out of *that* run
  and named in the start document (`background_dropped`), and the next run
  probes it again. A reading marked INVALID reads `NaN`. A device on its own
  EPICS IOC has no `get` column: its measurements that the archiver keeps are
  read the same way, one by one: one that does not answer leaves the device's others in the run.

Does any analysis need a device **shot-by-shot**? Then it belongs in the
preset, required: synchronicity means waiting, and background telemetry
never waits.

## Where the data lands

- **The s-file** (`ScanDataScanNNN.txt`, copied to `analysis/sNNN.txt`)
  carries the preset's scalars and the background columns. Every triggered
  device's **`acq_timestamp`** is a column too — the raw device timestamp
  that ties each saved frame back to its row.
- **Tiled** holds the run: the start and stop documents and the per-shot
  streams, under the same `<device>-<variable>` keys. The worker writes the
  s-file from the run's own rows at the stop document, with no Tiled round
  trip.
- **Images and traces** are each device's own files in the scan folder, or
  a per-scan HDF5 stack where a file plugin or a native IOC writes one.

Join saved files to scan rows by a device's `acq_timestamp`, never by the
derived `shot_id` (which counts trigger opportunities, not rows). The full
per-column contract is
[`GeecsBluesky/EVENT_SCHEMA.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/EVENT_SCHEMA.md).
