# GeecsPvaGateway

Distributed pvAccess gateway serving GEECS camera images — and, since 0.12.0, the devices' `1darray` variables (lineouts, scope traces) — as NTNDArray PVs —
the PVA peer of GeecsCAGateway. One instance runs on each Windows camera
server and serves that host's cameras; the central CA gateway never touches a
pixel (see `GeecsCAGateway/DESIGN.md`, "images stay off CA").

It serves LabVIEW cameras only and is transitional with them: a camera
migrated to a native EPICS IOC (the private repo geecs-epics) serves its own
images and stacks, and a camera server converted to a Linux IOC host leaves
`[pva] addr_list` and runs no instance (`GeecsBluesky/NATIVE_DEVICES.md`).

```
LabVIEW GEECS camera device --loopback TCP push--> geecs-pva-gateway --PVA/NTNDArray--> the scan worker (stacks, live frames) / any PVA client
```

```bash
geecs-pva-gateway --experiment Undulator          # serve this host's cameras
geecs-pva-gateway --experiment Undulator --list   # show what would be served
```

- Served set is **DB-scoped**: enabled devices whose GEECS endpoint IP is this
  machine and that expose a stream variable: image-typed, or `1darray`-typed
  and not excluded by `geecs_core.db.device_streams`. No per-host config file.
- The served set **follows the DB while the process runs** (#943): it is
  re-read every 60 s (`--roster-interval`; `0` = startup only) and the
  instance reconciled — a device enabled or disabled in the DB gains or
  loses its PVs within a minute, no restart. A device mid-capture through
  the file plugin is left alone until its session closes; a DB that stops
  answering never shrinks the set (the last good roster stands). The
  `:devices` instance PV says what is served; `geecs-pva-gateway fleet`
  shows it against the DB roster.
- PV names follow the shared contract (`geecs_core.pv_naming`):
  `undulator:uc_amp2_ir_input:image`.
- Subscriptions are **gated per variable**: each stream variable's GEECS TCP
  subscription starts with its first PVA client and stops with its last —
  unwatched variables (and whole unwatched cameras) cost the LabVIEW device
  nothing.
- Frames are **latest-wins**: a slow consumer drops stale frames, never
  backlogs. The archival record is the **file plugin's** (below) or the
  GEECS native file path, not this stream.
- Each stream variable also gets an **areaDetector-shaped HDF5 file plugin**
  (`undulator:uc_amp2_ir_input:image:hdf1:` + the `NDFileHDF5` PV names):
  a lossless second consumer of the same frame that writes one
  `<device>.h5` stack per scan into the run folder, driven by the worker's
  stock ophyd-async `ADHDFDataLogic` (#806). Served only where `h5py` is
  installed (a fleet pin the launcher installs from the share on restart). `geecs-pva-gateway diff <scan
  folder>` compares a scan's stacks against its native PNGs.

See `CLAUDE.md` for architecture, `DEPLOYMENT.md` for the Windows camera
server runbook (install, firewall, NSSM service), and the docs site's
[image PVs](../docs/geecs_gateway/image_pvs.md) page.
