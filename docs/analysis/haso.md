# HASO wavefront (WaveKit)

How a HASO wavefront sensor's shots become phase maps on the analysis
core — the `haso` measure — and how to stand the install up, prove it,
and add a sensor. Everything below runs on the Linux analysis host; the
Windows box is out of the analysis path (WaveView stays for live viewing).

## The path

A sensor an EPICS IOC serves writes the capture stack itself, header included: its
scans enter at `U_HasoLift.h5` below, with nothing to convert or compact.

```
LabVIEW device  ──.himg per shot──▶  scans/ScanNNN/U_HasoLift/
                                          │
                              HasoLift_stack (kind himg_to_stack, a click)
                                          ▼
                                   U_HasoLift/U_HasoLift.h5      the capture stack: frames + headers
                                          │         ╲
                                          │          HasoLift_compact (kind himg_compact, a click + the scan number):
                                          │          every frame verified against the stack, then the .himg deleted,
                                          │          himg_manifest.json left behind — HasoLift_restore rebuilds them
                              HasoLift (the haso measure, a click)
                                          ▼
       s-file columns  U_HasoLift_phase_rms, U_HasoLift_phase_pv        per shot
       analysis/ScanNNN/U_HasoLift/Array2DScanAnalyzer/
           U_HasoLift_wavefront.h5     every shot: frame (processed phase), extras/{raw_phase,
                                       intensity, slopes_x, slopes_y, pupil}, shots
           U_HasoLift_average_processed.h5 + *_visual.png, the summaries — the usual products
```

1. **Convert first.** A run reads the device's capture stack and nothing
   else: an unconverted scan is refused with a message naming
   `HasoLift_stack`. The converter is `geecs-himg convert`, or the
   `HasoLift_stack` analyzer in the Portal.
2. **Backgrounds** are the core's own: a `from_scan` frame input over a
   dark scan of the same day (its stack — convert that scan too) or a
   file, subtracted by a `background_frame` step *before* the measure on
   the raw pixels. Numpy's subtraction equals the SDK's image subtraction
   bit for bit (verified 2026-09-28), so no `.has` background exists any
   more.
3. **The measure** rounds and clips the processed frame to the sensor's
   16-bit pixels, rebuilds a temporary `.himg` from them and *any* header
   of that sensor (the stack's first; the per-shot header differs only
   in its timestamp), and hands it to WaveKit in a fresh process per
   shot: image → engine (LIFT at `wavelength_nm`, `start_subpupil`) →
   slopes → intensity and raw zonal phase → (a `reference`'s slopes
   subtracted) → rectangular pupil `mask` → `filters` → processed zonal
   phase, processed slopes, pupil.
4. **Products** are the core's standard ones plus the per-scan
   *wavefront store*: one HDF5 per scan and recipe under the analysis
   tree, one row per shot, float32 (the SDK's precision), rows one chunk
   each so a follow-on recipe reads one shot at a time. The store is
   written as `.part` (created exclusively) and renamed at the end of a
   clean run; a store failure costs the store, never the run's scalars.
   A `.part` left behind by a run that died mid-way blocks the store on
   every rerun of that recipe on that scan — the run still writes its
   scalars and figures, and the portal's log carries an error naming
   the file: remove it once nothing is analyzing the scan. Nothing is
   written beside the raw data: no `.has`, no TSV sidecars.

### The recipe

```yaml
schema_version: 3
device: U_HasoLift
input: {kind: camera, file_tail: .himg, format: device_hdf5}
measure:
  kind: haso
  sensor_config: WFS_HASO4_LIFT_680_8244_gain_enabled.dat   # a file NAME under wavekit_configs_path
  mask: {top: 175, bottom: 350, left: 10, right: 670}         # numpy slice bounds on the slopes grid; centre the pupil on the feature
  filters: {tilt_x: true, tilt_y: true, curvature: true, astigmatism_0: true, astigmatism_45: true, others: false}
  wavelength_nm: 800.0
  start_subpupil: [87, 64]
  zonal_prefs: [100, 500, 1.0e-6]     # weak iterations, max iterations, residual limit
scan: {priority: 10, save: true}
summaries: [{kind: image_grid}, {kind: average}]   # the display figures
```

`lift` (default true) chooses the grid: 680 × 504 with it on a LIFT 680, 170 × 126
without, where the same mask has bounds a quarter as large. `mask` unset keeps the sensor's own pupil. The filter defaults are the
legacy analyzer's (tilt, curvature and both astigmatisms removed, the
rest kept). `save: false` keeps the two scalars and writes no store.

Scalars: `phase_rms` (the processed phase's standard deviation over the
finite values inside the pupil) and `phase_pv` (its peak-to-valley), in
the SDK's phase unit (µm).

### A reference (the plasma imprint)

A **reference** is a wavefront the measure subtracts: the plasma's
imprint on the probe is phase(probe + plasma) − phase(probe alone). It
is not the dark background above — that stays, on the pixels; the
reference acts on the *slopes*. Name a frame input and point the
measure at it:

```yaml
inputs:
  probe: {from_scan: {scan: 14, statistic: mean}}   # a probe-only scan of the same day, converted
measure:
  kind: haso
  # ...as above...
  reference: probe
```

The reference frame goes through the recipe's steps exactly as each
shot does (a dark background is subtracted from both), then the host
computes its raw slopes **once per process** in a fresh engine, keeps
them as a `.has` in a private temporary directory, and every shot's
worker subtracts them (the SDK's `apply_substractor`) *before* the mask
and the filters — the legacy order. The processed phase, slopes, pupil
and the two scalars then describe the difference; `raw_phase` and
`intensity` stay the shot's own, so the unsubtracted wavefront is still
in the store. The subtraction is linear: SDK subtraction and the
difference of two processed phases agree to 2e-3 µm.

What to take as the reference (measured 26_0929, Scan014 probe-only vs
Scan015 plasma, mask rows 175:350, nothing filtered):

- **The same day.** Probe-only shots reconstruct 0.004 µm RMS from their
  own mean (the method's floor); the probe drifts 0.028 µm RMS from one
  day to the next — half an imprint (0.067 µm RMS, 0.34 µm PV).
- **What to leave out of it decides what the map shows.** A reference
  with the jet off leaves the neutral gas (+) *and* the plasma channel
  (−) in the map; a reference with the **jet firing and the drive laser
  blocked** leaves the plasma alone.
- **Filters remove signal.** Curvature and astigmatism removal eats a
  plasma lens and makes the map depend on the mask window; the HTU
  recipe removes nothing, and anything removed can be removed afterwards
  (the reconstruction is linear).

## The install

One home for the SDK: `software/WaveKit/` on the data share (its
`README.md` has the provenance and the sensor registry). The repository
holds no vendor file; `third_party_sdks/` is gone.

```
WaveKit/
  wavekit_43/                   the SDK: wavekit_py/, dlls/x64/, Examples/, Documentation/
  configs/                      per-sensor .dat (the licence + calibration) and .lift
  python-3.8.10-embed-amd64/    64-bit Windows Python 3.8 with the SDK's numpy 1.19.1 unzipped in
  reference/<set>/              golden shots: .himg + Windows sidecars + reference.json
```

Client `config.ini` of the analysis host's service account:

```ini
[Paths]
wavekit_sdk_path = /mnt/<share>/software/WaveKit/wavekit_43
wavekit_python_path = /mnt/<share>/software/WaveKit/python-3.8.10-embed-amd64/python.exe
wavekit_configs_path = /mnt/<share>/software/WaveKit/configs
wavekit_launcher = env WINEDEBUG=-all wine            # add WINEPREFIX=<dir> for a prefix of its own
```

### The Wine recipe (Linux)

- **Wine 6.0.3** (Ubuntu 22.04's `wine64` + `wine32`), the release the
  port was verified on, bit-identical to Windows. Its C runtime lacks
  `fetestexcept`, which is why the SDK's own Python 3.8 + numpy 1.19.1
  pair is used — numpy 1.2x crashes at import.
- **Wine 9.0** (Ubuntu 24.04) runs the same pair. On the services box
  (2026-11-02) it matched the Windows references to float32 rounding:
  raw phase within 1.5e-5 (|phase| up to ~80), processed phase within
  5.7e-7, intensity exact, the pupil identical. The doctor still warns
  on any release but 6.0.3; the parity check decides.
- A **64-bit prefix** (`WINEARCH=win64`; a prefix created as `win32`
  cannot run a 64-bit `python.exe`). The launcher names it with
  `WINEPREFIX=`, or leaves Wine's default `~/.wine` — which on Ubuntu is
  win64 and runs the FROG worker's 32-bit Python too, so the two vendor
  programs share it on the HTU host.
- The engine extracts each sensor's slopes DLL from its `.dat` into the
  prefix's common application-data folder, `Imagine Optic/Core engine/`
  under `drive_c/ProgramData/` (a Windows 7+ prefix) or
  `drive_c/users/Public/Application Data/` (an XP-style one, the HTU
  host's `~/.wine`); the directory must exist or the engine fails with
  "cannot open file for writing". The doctor creates both.
- No dongle: the sensor's `.dat` is the licence for image → slopes →
  phase.

`geecs-wavekit-doctor` (ScanAnalysis, in the Portal's env) does all of
this and reports:

```
$ geecs-wavekit-doctor
[ OK ] config.ini names the SDK, the Windows Python and the sensor configurations
[ OK ] wine 6.0.3 (the verified release)
[ OK ] Wine prefix /home/<account>/.wine
[ OK ] created the engine directory /home/<account>/.wine/drive_c/ProgramData/Imagine Optic/Core engine
[ OK ] created the engine directory /home/<account>/.wine/drive_c/users/Public/Application Data/Imagine Optic/Core engine
[ OK ] vendor sample: HASO serial 4229, slopes grid (…), 3.1 s
[ OK ] 26_0310_Scan012: 2 shots, raw phase / processed phase / intensity float32-exact against the Windows results
OK: 0 failure(s), 0 warning(s)
```

On a release that differs at rounding (Wine 9.0), the set line says
"within tolerance of the Windows results" and each product that is not
exact gets its own line, for example
`[ OK ] 26_0310_Scan012/Scan012_U_HasoLift_001 raw: 5044 values differ, max |diff| 1.53e-05 (within tolerance 0.0001)`.

`--no-create` only reports; `--skip-sample` / `--skip-reference` skip the
self-tests; `--reference DIR` points at another set of golden folders.

### Self-tests

1. **Licence-free**: the SDK's HASO3 sample (`Examples/DATAS`) through
   our worker — every install can run it, lab files or not (~3 s).
2. **Parity**: each `reference/<set>/` with a `reference.json` (the
   settings that produced its sidecars: `sensor_config`, `mask`,
   `filters`, `wavelength_nm`, `start_subpupil`, `zonal_prefs`) is
   recomputed shot by shot and its raw phase, processed phase and
   intensity compared with the Windows TSVs **in float32**. A product
   passes exactly equal, or with an identical NaN pupil and its largest
   difference within the doctor's `REFERENCE_TOLERANCE` (raw phase 1e-4,
   processed phase 1e-5, intensity exact). Every product that is not
   exact reports its largest difference, so a regression shows its size.
   (A float64 text comparison shows fake
   ~4e-6 differences — the text round-trip, not the SDK.) The `.has`
   files are not compared: a few printf half-way roundings differ
   between Windows and Wine while the binary values are identical.

### The engine-state rule

`compute_slopes` carries the spot tracker's state from call to call
within one engine: a shot that follows a *differently processed* image
(a raw frame after a background-subtracted one) reconstructs
differently. The worker therefore makes a **fresh engine per shot**;
the ~6 s of engine start and LIFT calibration are the price of
reproducibility, and a pooled run (`scan.workers`) pays it in parallel.
MKL takes every core by default, so the host gives each concurrent shot
its share (`MKL_NUM_THREADS`) — a 4-core box runs one shot in ~20 s.
Each shot's worker runs in a process group of its own: a shot that
times out (300 s) is killed with every process under it, so the Windows
interpreter Wine starts behind its launcher never outlives the shot.
Memory, not cores, bounds `scan.workers` for this sensor: a 3000 × 4096
frame per worker put 24 workers past the Data Portal's 48 GB limit on
the services box, and 12 peaked near 30 GB.

## Adding a sensor

1. Copy its `.dat` (and `.lift` for a LIFT model) into
   `WaveKit/configs/` and add a row to the share README's registry: the
   HASO's serial, its camera's serial, its files.
2. For a sensor an EPICS IOC serves, put its header in the IOC's HDF5 layout
   (`geecs-epics/docs/devices/haso.md`, "Which sensor took a frame"), from a
   `.himg` **that camera** recorded.
3. Write a recipe naming the `.dat` in `sensor_config`; the engine
   refuses an image whose embedded serial is not the file's, so a wrong
   pairing fails loudly (the worker reports both serials).
4. Convert one scan (a LabVIEW one), run the recipe, and — if a Windows result exists —
   add a `reference/<set>/` with `reference.json` so the doctor keeps the
   pairing honest.

## Which sensor took a frame

The group has several HASOs, and a frame analysed with another sensor's
calibration gives a plausible, wrong wavefront. So the frame decides, never the
device's name or the recipe:

| Stack | Its sensor is known from |
|---|---|
| converted from `.himg` files | the files' own headers, kept in the stack |
| written by the sensor's IOC | the one header its IOC writes into every file: `header_base64` in `/entry/instrument/himg` |

Either header carries the HASO's serial, encrypted, and the SDK refuses a recipe
whose `sensor_config` is for another one. That leaves one link made by hand: the
header in an IOC's layout must come from a `.himg` its own camera took. A stack
with no header is refused.

A `from_scan` input (a reference, a dark background) reaches WaveKit as pixels
under the analysed scan's header, so its own scan's header is checked first,
once a run. **A `file` input names no sensor and is not checked**: use
`from_scan`.

An IOC's stack needs no `HasoLift_stack` run: it is already the capture stack.

## Compaction: deleting the `.himg` files once the stack holds them

A converted scan holds every frame twice — the stack, and the `.himg`
files at five times its size (2026 to date: 1.65 TB of them). Compaction
is the explicit, verify-first step that removes the second copy; it is
never automatic (that becomes a post-scan service later), and it is the
one analysis-side action that deletes data.

- **In the Portal:** `HasoLift_compact` (kind `himg_compact`) on the
  Analysis tab. Its row says *deletes files*; the run button opens a
  dialog that asks you to type **this scan's number** — the server
  refuses the run without it. While it runs the badge shows frames
  done/total (`verifying 320/1806`, then `deleting`); the finished row
  reports files and GB before and after (`22 files / 0.57 GB -> 1 file /
  0.08 GB (0.49 GB freed)`).
- **From a shell** (the backlog): `geecs-himg compact <device folder or
  scans/ScanNNN>`; `--assume-closed` for a scan known to be dead that
  never wrote its `ScanData` table.
- **Undo:** `HasoLift_restore` (kind `himg_restore`) or `geecs-himg
  restore` rebuilds every `.himg` from the stack, byte for byte (each
  checked against the SHA-256 recorded at conversion before it is
  written). File modification times are not restored; the bytes are.

What it checks before deleting anything, in order — a failure anywhere
leaves the folder as it was:

1. no `<device>.h5.part` (another conversion owns the folder);
2. the stack exists and is a `.himg` stack (provenance group present);
3. every `.himg` on disk has a frame in the stack (a file that landed
   after the conversion means: restore the folder first if it was
   compacted, then *reconvert with `--overwrite`*, then compact);
4. no `.himg` younger than a minute, and the scanner closed the run
   (`ScanDataScanNNN.txt`, else the analysis s-file) — otherwise the
   scan may still be writing;
5. every frame rebuilds to its recorded SHA-256 **and** matches the
   file still on disk, byte for byte. The two ways this can fail are
   reported apart: a frame that does not rebuild its hash means the
   *stack* is damaged (reconvert from the files); a file that differs
   from an intact frame means the *file* changed after conversion
   (decide which copy is right — never reconvert over the stack).

Then it writes `himg_manifest.json` beside the stack (what was deleted,
when, by which version, the stack that holds it) and deletes the files.
The stack is never rewritten, so its per-shot header rows — the sensor
header the `haso` measure hands to WaveKit — stay exactly as converted.
The `.has` sidecars of legacy scans are not touched. An interrupted
deletion is finished by running again (the manifest is written first
and keeps the first run's stamp).

Two more rules follow from "the stack is the only copy":

- **Reconverting a compacted folder is refused.** `convert --overwrite`
  (and the `HasoLift_stack` click) stops when the existing stack holds
  frames whose `.himg` files are gone, because it would rebuild the stack
  from the files on disk and drop them. Restore first.
- **Compaction runs only where someone confirmed it.** The
  `himg_compact` kind is `destructive`: the Portal builds it only after
  the typed scan number, `geecs-himg compact` is a shell command you
  typed, and every other host — the post-scan task queue (a group naming
  `HasoLift_compact` skips it with a logged reason), MCP, a script
  calling the factory without `allow_destructive=True` — is refused.

## Where things are

| What | Where |
|---|---|
| The measure (`HasoSpec`, packaging, scalars) | `GEECS-Analysis/geecs_analysis/measures/haso.py` |
| The engine service and the worker | `GEECS-Data-Utils/geecs_data_utils/wavekit/engine.py`, `resident.py`, `_worker.py` (Python 3.8 syntax) |
| The doctor | `ScanAnalysis/scan_analysis/services/wavekit_doctor.py` (`geecs-wavekit-doctor`) |
| The host side: service factory, stack-only source, the wavefront store | `ScanAnalysis/scan_analysis/core_services.py`, `core_source.py`, `core_sink.ShotStore` |
| The `.himg` codec and the stack converter | `GEECS-Data-Utils/geecs_data_utils/io/himg.py`, `io/himg_stack.py` |
| Compaction and restore, the out-of-process runner, the shell command | `io/himg_compact.py`, `io/himg_worker.py`, `himg_cli.py` (`geecs-himg`); the kinds in `ScanAnalysis/scan_analysis/analyzers/common/himg_kinds.py` |
| Config keys | `[Paths] wavekit_*` — [Getting started](../tutorials/getting_started.md) |
