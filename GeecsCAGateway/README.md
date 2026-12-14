# GeecsCAGateway

An EPICS **Channel Access soft-IOC gateway** that serves GEECS devices still
on LabVIEW as PVs (readback + `:SP` setpoint), so stock EPICS clients — the
scan worker's ophyd-async devices, the Archiver Appliance, Canopy, `caget`
and Phoebus — reach them without a bespoke bridge per consumer.

```
GEECS device  --TCP stream-->  readback PV   (caget / camonitor)
GEECS device  <--UDP set-----  setpoint PV   (caput)
```

It is a **façade** over GEECS, not a native EPICS control system: the
LabVIEW device stays authoritative, the gateway mirrors its variables and
forwards puts. It is built on **GEECS-Core** (wire protocol, experiment DB,
PV naming, the error tree) and is transitional: a device migrated to a
native EPICS IOC (the private repo geecs-epics) serves its own PVs under the
same `<experiment>:<device>:` names and leaves the gateway. Images and arrays
are not on CA: [GeecsPvaGateway](../GeecsPvaGateway) serves them over
pvAccess.

In production as a systemd unit (template + `@` instances for experiment
instances), configured whole-experiment from the DB, with derived channels
from the configs repo, archive deadbands, a monitor-delivery watchdog and a
restart PV.

## Documentation

- **[`PV_CONTRACT.md`](PV_CONTRACT.md)** — the normative contract every CA
  client relies on; every claim is pinned by a test.
- **[`DEPLOYMENT.md`](DEPLOYMENT.md)** — launching, config resolution, the
  deployment and its risks, the client recipe (Windows included), smoke
  tests, the unit, troubleshooting.
- **[`DESIGN.md`](DESIGN.md)** — why the gateway exists, the caproto
  decision, and the gap list.
- **`CLAUDE.md`** — the developer context.
- The docs site: [client overview](../docs/geecs_gateway/client_overview.md),
  [image PVs](../docs/geecs_gateway/image_pvs.md).

## Try it (offline, no hardware or lab network)

```bash
poetry install
poetry run python -m geecs_ca_gateway.demo
```

The demo runs an in-process `FakeGeecsServer`, self-checks both data paths, then
serves PVs you can poke with real CA tools (`caget`/`camonitor`/`caput`).

```bash
poetry run pytest        # offline tests (fake server)
```
