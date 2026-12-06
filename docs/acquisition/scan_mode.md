# GEECS scan mode

A scan run under a trigger profile with `use_scan_mode: true` drives the
GEECS devices the way Master Control does. The worker tells them the scan
is starting, announces every shot, and releases them when the run closes.
In between, each device waits for an announced shot, acquires once, saves a
file named by that shot's number and applies its own database start and end
values. Nothing changes on the LabVIEW side.

Use it when the devices should behave as they do under Master Control:
paused between shots, one file per shot, start/end values applied. Without
the flag the devices free-run and the worker joins their data to rows by
timestamp, as for every other Bluesky scan.

## Turning it on

The flag lives on the trigger profile, so a scan picks it up by naming the
profile. A facility whose `experiment_defaults.trigger_profile` names a
flagged profile runs every scan in scan mode unless the scan names another
profile.

```yaml
name: htu_scan_mode
use_scan_mode: true
states:
  STANDBY:
    - {device: U_DG645_ShotControl, variable: Trigger.Source, value: External rising edges}
  ARMED:
    - {device: U_DG645_ShotControl, variable: Trigger.Source, value: Single shot external rising edges}
  SINGLESHOT:
    - {device: U_DG645_ShotControl, variable: Trigger.ExecuteSingleShot, value: "on"}
```

A profile with the flag and **no writes at all** is the box-less case: no
shot-control device is written, and the announced shot is the only trigger.
It suits free-running devices that should take one shot each when told.
Without the flag an empty profile is refused.

Scan mode is strict acquisition only. `count`, `sweep` and `optimize` run
under it; a fly run and the shot-offset calibration plans refuse a
scan-mode profile.

## What happens during a run

1. **Entry.** After the box is armed and before a scan number is claimed,
   the worker multicasts `ScanStart` on the experiment's group. Every
   enabled device acknowledges and opens a connection back to the worker.
   The worker waits for every device the run records from and the
   profile's shot-control device. If any stays silent (a `ScanStart` can
   be lost on the network), it ends the scan for the devices that did
   enter and sends one fresh `ScanStart`. If a required device (or the
   profile's shot-control device) is still silent, it refuses the run,
   naming it; a refused entry claims no scan number. Any other device
   still silent is warned about and left out of scan mode for the run (no
   shot-numbered files, its DB start values unapplied); the run goes on.
   The worker never sends a second `ScanStart` into an open scan: a
   device would hold it and re-enter scan mode after the run's
   `ScanEnd`. If any connection is still open when that first `ScanEnd`
   times out, the worker refuses the run instead of retrying.
2. **Each shot.** After the detectors are prepared, the worker pushes the
   shot's save path (`…\ScanNNN\<device>\ScanNNN_<device>_SSS.<ext>`) to
   every connected device, then fires the box as usual.
3. **Exit.** When the run closes, normally or on abort or failure, the
   worker sends `ScanEnd` before the box goes to STANDBY. The devices apply
   their end values, acknowledge and close their connections.

## Shot numbers and files

The shot number is run-wide and starts at 1. Every fire takes the next
number, refires included, and a number is never sent twice. Every
announced fire is a row of the shot table: a shot a required device misses
keeps its row and number, and the refire takes the next one. Runs recorded
before the shot table could part the two: an immediate pause rewound the
shot in progress and the replay was announced under the next number, so
the row index is never the join key.

Each row records the number it was announced as:

| Where | Column |
|---|---|
| Tiled `primary` stream | `announced_shot` |
| s-file (`ScanDataScanNNN.txt`) | `Announced Shot` |

`Shotnumber` stays the row index. Readers join a device's shot-numbered
files to rows **by the announced shot** whenever the run carries the
column: ScanAnalysis's shot mapper, the `.himg` stack converter,
`ScanData`'s expected-path columns and the Data Portal's image viewer. The
shot mapper and the image viewer also give a row the device missed no
file, even when one carries its number. `ScanData` still lists the
expected path for such a row, and the `.himg` converter refuses a folder
holding a file for it. Code
that reads such files itself takes the numbers from
`geecs_data_utils.tiled_schema.announced_shots(rows)`, which accepts both
spellings.

!!! example "A missed shot, from the pulsed-wire test stand"
    A `count` of 3: the picoscope missed shot 1 and the refire took 2. The
    run has four rows, announced 1 to 4; row 1 is partial (no picoscope
    stamp), and the device folder holds
    `Scan999_pulsewire-picoscope_002.tdms` through `_004`. Rows 2 to 4 get
    their files; row 1 gets none.

The post-run stack check does not match a non-required device's files to
its stream under scan mode, because the files are named by shot number and
not by timestamp.

## Movers

`ScanStart` is multicast, so a mover whose DB `scanmode_lock` is `enabled`
enters scan mode too, even though the worker does not wait for its
acknowledgement. Some devices need this: a delay generator applies its own
scan start and end values only in scan mode. A device in scan mode sends its
values once per announced shot, and no shot fires while a move waits, so
its readback cannot confirm a move made between shots (see below). A mover
whose lock is `disabled` keeps its normal acquisition and is moved exactly
as outside scan mode. A device reads its lock only at launch, so a running
one keeps the old value.

A run device (a camera, a DAQ) with its lock `disabled` keeps its normal
acquisition, so the worker does not wait for its `ScanStart`
acknowledgement (on PW such cameras sent none). It reads the lock from the
DB at every run, names those devices in the log (a WARNING when one is
Required), and records them as they acquire, free-running, one row per
fire. They save no shot-numbered files. The trigger box is always waited
for. The worker follows the DB, but the device follows the value it read
at launch: after editing a lock, relaunch the device before the next run.

### Moving a device that is in scan mode

A device in scan mode — a run detector that acknowledged `ScanStart`, or any
other device whose lock is `enabled`, such as a delay generator a sweep
moves — sends its values only once per shot. A move on it (a camera's own
exposure, a delay) therefore cannot wait for the readback to reach the new
value. For such a move the device's own reply settles it: the device has
already checked the value against its DB tolerance before answering
`no error`, and an error reply still fails the scan. `scan.log` says so on
each step (`confirmed by the device's reply (paused in scan mode …)`).
Every move on a device outside scan mode — its lock `disabled`, or null in
the DB — still waits for its readback.

## Preflight refusals

The worker refuses a scan-mode run before it starts when:

- the worker and the CA gateway are on different hosts. Once in scan mode a
  device accepts commands only from the address announced in `ScanStart`,
  which is the gateway's.
- a profile write and the device's own DB start/end row set the same
  variable to different values. The device reads its rows at every
  `ScanStart`, so the worker re-reads them for each run; if the DB does
  not answer, it checks against the last rows it read.
- the experiment has no scan-mode endpoint (multicast group and port) in
  the database.
- the device-side save root (`[Paths] geecs_device_server_data_base_path`
  in `config.ini`) is not a drive or UNC path. `ScanStart` reaches every
  saving device of the experiment, so a POSIX path would create folders on
  each device's own drive.

## When a run never ended

A run ends scan mode in its finalizer, which every path runs except
`RE.halt()`. After a halt the devices stay in scan mode, paused. Queue the
`release_scan_mode` plan to end it; the next scan-mode run also ends it
first. If the worker process died, the devices end the scan themselves
when their connection drops, and the worker clears its record at the next
environment open.

## Known oddities

Seen on the Undulator, accepted for now:

- **Unlisted devices save too.** The path goes to every connected device,
  and a device the scan does not list writes a file per shot whenever its
  DB start row switches saving on, as under Master Control. A listed
  triggered device with save controls (a camera, say) has its saving
  owned by the worker: staging, which comes after `ScanStart`, switches
  it off, and it comes back on only when the device's native saving is
  enabled for the run. Any other listed device keeps its DB row's
  saving. A listed camera with
  native saving on therefore writes both its native file and the
  worker's stack.
- **A box-less run can leave a stale path.** A device triggered by the box
  never fires during a box-less run, so it keeps the run's last path. Its
  next trigger, the first shot of the next fired run, writes into the
  box-less run's folder under its last shot number, and nothing into the
  new run.
- **A device releases itself after about two minutes without a shot.**
  This is by design: a hung scan cannot hold a device. After 100–120 s
  with no announced shot, the device applies its end values and stops
  saving, but keeps its connection and still acknowledges `ScanEnd`. A
  pause, halt or move longer than that therefore ends scan mode for the
  rest of the run. Measured on the Undulator, 2026-10-15: 100 s kept,
  120 s released, with the keepalive at 40 ms or 10 s.
- **A retried entry applies the start values twice.** The devices that
  heard the first `ScanStart` get their end values and then their start
  values again before the run begins (a DG645 switches trigger source
  twice). Unlisted devices whose host lost both `ScanStart`s are named in
  the worker's log.
- **A silent device usually never heard `ScanStart`.** In a packet-capture
  soak (Undulator idle, 2026-10-14, captured on two device hosts) every
  `ScanStart` that reached a captured host was acknowledged by all of its
  devices, and every captured miss was a `ScanStart` that never arrived at
  the host — whole hosts at once, never one device while its host-mates
  answered; misses spanned more hosts than the two captured. Loss followed
  silence on the group: 0 of 52 entries after gaps of 5–60 s missed and
  3 of 8 after 300 s; 3 of 12 cycles at 300 s gaps; 0 of 16 at 300 s gaps
  with an `Empty` sent to the group every 60 s between cycles (123 of 124
  group datagrams reached both hosts). `Empty` and the multicast `ScanEnd`
  were lost the same way, at both hosts and at different times, with zero
  receive errors and zero capture drops on the hosts: the loss is in the
  network, downstream of the sender, and its cause is open. The worker
  recovers as described above — `ScanEnd` to the devices that entered,
  then one fresh `ScanStart`, never a second `ScanStart` into an open
  scan. The idle `Empty` keepalive is measured, not built: the worker
  sends `Empty` only in the `Empty, Empty, ScanStart` entry sequence.
- **A software single shot sets the pace.** With the box on `Single shot`
  (laser off) the next shot follows once the required devices have
  answered, after the plan's own work and any `shot_period`. A slower
  device the run does not wait for (unlisted, or a preset device with
  `required: false`) misses some shots. With the laser on, `Single shot external rising edges`
  synchronizes each shot to a laser edge; the same limits still set the
  rate, so a moving scan can take every other edge.

## Where to look in the code

- The protocol (multicast, the path channel, acknowledgements):
  GEECS-Core `transport/scan_mode.py`.
- The worker side: GeecsBluesky `devices/scan_mode.py` (`ScanModeControl`)
  and `plans/scan_mode.py` (the bracket, preflight and
  `release_scan_mode`); its `CLAUDE.md` section "Scan mode".
- The column contract: GeecsBluesky `EVENT_SCHEMA.md`.
