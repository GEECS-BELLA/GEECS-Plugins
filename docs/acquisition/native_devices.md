# Native EPICS devices

BELLA is moving devices off LabVIEW onto native EPICS IOCs, one host at a
time. A device is served either by the GEECS DB (a LabVIEW device app,
exposed as PVs by the [CA gateway](../geecs_gateway/client_overview.md)
and, for images and arrays, the [PVA gateways](../geecs_gateway/image_pvs.md))
or by its own IOC, **never both**. A migrated camera, scope, motor or
supply serves its own PVs and skips the gateways.

The IOC instances, the hosts they run on, the device catalogue, the
simulators and the facility runbooks live in the private repository
**geecs-epics**. This repository holds everything those IOCs plug into.

## What GEECS-Plugins provides

| Concern | Where |
|---|---|
| Which devices are native, their kind and options | GEECS-Schemas `geecs_schemas.epics`: the `NativeDevices` registry, one `native_devices.yaml` per experiment in the configs repo |
| What a device's records mean (roles: readback, setpoint, status, archive) and how a page draws it | GEECS-Schemas family files (`geecs_schemas/epics/families/*.json`) and `panel_devices.yaml` (`PanelDevices`) |
| The PV prefix | GEECS-Core `pv_naming.native_device_prefix`: `<experiment>:<device>:`, derived, never stored |
| Driving them in scans | GeecsBluesky's native device classes (below) |
| Watching and setting them | Canopy's directory adapter (GeecsCanopy `directory`), the Control Room's [device pages](../web_services/control_room.md#the-camera-page) and [operator screens](../web_services/screens.md) |
| Their history | GeecsArchiver's registry pass: archived from the registry and the family files' archive roles, no DB needed |
| Live analysis beside the IOC | GeecsLiveAnalysis: a recipe on the device's PVA stream, results served as PVs |
| A camera's frames to viewers on the lab network | GeecsFrameRelay: one relay per camera host, reading a camera's raw stream only while watched, within its stream and rate caps ([FRAME_CONTRACT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsFrameRelay/FRAME_CONTRACT.md); deploy and TLS: [README.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsFrameRelay/README.md#deploy)) |

## The registry

`native_devices.yaml` names each native device of an experiment and its
kind; the record names under the prefix are the kind's own. The kinds:

| Kind | What it is | In a scan |
|---|---|---|
| `aravis_camera` | An areaDetector camera (ADAravis, HDF5 through its own plugin) | `NativeCamera`, a per-shot detector |
| `array_detector` | A scope or spectrometer behind its contract's areaDetector chain | `NativeArrayDetector`, a per-shot detector |
| `epics_motor` | One or more EPICS motor records | `NativeMotor`, one Movable per axis |
| `setpoint_device` | A supply's plain records: settables confirmed on their readbacks | `NativeSetpointDevice`, waits for the readback within the IOC's set tolerance |
| `sensor` | A read-only device's readbacks | recorded in every row |
| `witness` | A hardware count of one trigger domain's edges | recorded in every strict row, never fails a run |

What operators call a device lives on its row in the experiment's
`panel_devices.yaml`, beside its labels: a `description` (a sentence,
at most 160 characters) and `aliases`, short names for its scan axes by
axis (`{m3: "Jet_Z (mm)"}`), the native counterpart of the GEECS DB's
per-instance variable alias, which the switch off LabVIEW leaves behind
with the disabled DB row. The scanner's axis picker lists an aliased
axis first, beside its `Device:axis` name; a request or a setup stores
the name, so an alias is display only. Spaces, units and punctuation are
fine; an alias is at most 40 characters, none a control or invisible
character (a tab, a newline, a non-breaking or zero-width space), names
one axis across the file, and names an axis the device has (the
registry entry's, else the panel row's `axes`), which the configs gate
checks whenever either file changes. Every reader takes these names
through one lookup, `PanelDevices.names(device)`. The registry's own
`aliases` key, where they lived first, is accepted and validated, never
displayed, until the configs have moved; then it goes.

A name in the registry must not also be an enabled device in the GEECS
DB: the scan worker refuses to open otherwise. The registry is validated
by the configs gate and in geecs-epics' own CI. The full field reference
is the [`epics` module's docstrings](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-Schemas/geecs_schemas/epics/__init__.py).

## In a scan

Native devices join the same namespace as the LabVIEW devices, so a
preset names them the same way. Some run kinds are not yet open to them
(native cameras stay out of `optimize`, for example); the worker refuses
those at bind time, before anything moves. How each kind arms, triggers,
confirms a move and fails is
[`GeecsBluesky/NATIVE_DEVICES.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/NATIVE_DEVICES.md)
and the "Devices" section of
[`GeecsBluesky/CLAUDE.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/CLAUDE.md).
See [The scan engine](engine.md) for the rest of the run.

## What a migration touches on this side

When a device moves to its IOC, the GEECS side changes too: the registry
entry (and its `panel_devices.yaml` entry and family file, if new), the
device disabled in the GEECS DB, the archiver re-onboarded, and every
config that named the old variables (presets, setups, scan variables,
analysis recipes, operator screens). The order of work and the
facility's checklist are in geecs-epics.

## Where to next

- [Control Room](../web_services/control_room.md): the camera, trace,
  settables and live-analysis pages.
- [Schema reference](../geecs_schemas/schema_reference.md): the scanner
  config kinds.
- [`GeecsLiveAnalysis/PV_CONTRACT.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsLiveAnalysis/PV_CONTRACT.md):
  what a live analysis serves.
- [`GeecsArchiver/README.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsArchiver/README.md):
  the archive set and the registry pass.
