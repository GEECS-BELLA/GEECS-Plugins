# GEECS Plugin Suite

**The software around GEECS on the BELLA Center beamlines at LBNL.**

[GEECS](https://bella.lbl.gov/) (the Generalized Equipment and Experiment
Control System) drives the beamlines' devices: LabVIEW devices described by
the experiment database, and native EPICS IOCs. The GEECS Plugin Suite is
what they plug into: the access layer that serves them as EPICS PVs, scan
acquisition on Bluesky, scan data and one analysis core, and the web pages
operators use. Each package is independent; together they run from a device
to a logbook entry.

## Where to start

<div class="grid cards" markdown>

-   :material-camera-iris:{ .lg .middle } **Run a scan**

    ---

    Pick a preset or compose a scan in the GEECS Scanner, submit it to the
    Bluesky queueserver, watch it live, move a device — or submit the same
    presets from your own scripts.

    [:octicons-arrow-right-24: GEECS Scanner](web_services/scanner.md) ·
    [Running scans](web_services/scanner.md#running-a-scan)

-   :material-chart-areaspline:{ .lg .middle } **Analyze data**

    ---

    Edit a recipe in the configurator, preview it and run it on a scan
    from the Data Portal, or a day at a time through the analysis worker.

    [:octicons-arrow-right-24: Analysis tutorial](tutorials/analysis.md) ·
    [The analysis core](analysis/core.md)

-   :material-monitor-dashboard:{ .lg .middle } **Operate the beamline**

    ---

    The operator surfaces: applications for scans, data, notes and configs;
    control views over Canopy for devices.

    [:octicons-arrow-right-24: Operator surfaces](web_services/index.md) ·
    [Control screens](web_services/screens.md)

-   :material-bug-outline:{ .lg .middle } **Troubleshooting & development**

    ---

    Common scan failure modes, getting a development environment, and the
    skills that encode the repo's workflows.

    [:octicons-arrow-right-24: Troubleshooting](web_services/scanner.md#when-something-is-wrong) ·
    [Getting started](tutorials/getting_started.md) ·
    [Skills](skills/overview.md)

</div>

## How the suite is organised

```mermaid
flowchart TB
    subgraph devices["Devices"]
        LV[LabVIEW GEECS devices]
        IOC[Native EPICS IOCs]
    end
    subgraph access["Access"]
        Core[GEECS-Core]
        GW[CA / PVA gateways]
    end
    subgraph acq["Acquisition"]
        Engine[GeecsBluesky<br/>scan engine]
    end
    subgraph data["Data & analysis"]
        Folder[(scan folder + Tiled)]
        AC[GEECS-Analysis<br/>analysis core]
    end
    subgraph surfaces["Operator surfaces"]
        Apps[Applications<br/>Scanner · Portal · Logbook · Configurator · Interlocks · Troubleshoot]
        Views[Control views<br/>Canopy · GeecsScreens · Control Room]
    end

    LV --> Core --> GW
    GW -->|PVs| Engine
    IOC -->|PVs| Engine
    GW -->|PVs| Views
    IOC -->|PVs| Views
    Engine --> Folder --> AC
    Apps --> Engine
    Apps --> Folder
```

| Layer | Package | Docs |
|---|---|---|
| Access | GEECS-Core — wire protocol, experiment DB, PV naming, `GeecsDevice` | [Overview](geecs_core/overview.md) |
| | GeecsCAGateway, GeecsPvaGateway — LabVIEW devices as PVs (transitional) | [Client overview](geecs_gateway/client_overview.md) · [Camera images](geecs_gateway/image_pvs.md) |
| | GeecsFrameRelay — a camera host's frames to viewers, capped per camera | [Native devices](acquisition/native_devices.md) |
| | GEECS-Schemas — every config document's schema, the native-device registry included | [Overview](geecs_schemas/schemas_overview.md) · [Reference](geecs_schemas/schema_reference.md) |
| | Native EPICS devices — what this repo holds for the IOCs | [Native devices](acquisition/native_devices.md) |
| Acquisition | GeecsBluesky — the scan engine | [Scan engine](acquisition/engine.md) |
| | GeecsScanner — the operator's application for it | [GEECS Scanner](web_services/scanner.md) |
| Data & analysis | GEECS-Data-Utils — finding and reading scan data | [Overview](geecs_data_utils/overview.md) |
| | GEECS-Analysis — the one analysis core, and its runners: post-scan, live on a device's stream, in the optimizer | [Analysis core](analysis/core.md) |
| | ScanAnalysis, GeecsAnalysisWorker — post-scan analysis, a scan or a day | [Scan Analysis](scan_analysis/overview.md) |
| Applications | GEECS-DataPortal, GeecsLogbook, GeecsConfigurator, GEECS-Interlocks, GeecsTroubleshoot | [Data Portal](web_services/data_portal.md) · [Logbook](web_services/logbook.md) · [Configurator](web_services/configurator.md) · [Interlocks](web_services/interlocks.md) · [Troubleshoot](web_services/troubleshoot.md) |
| Control views | GeecsCanopy, GeecsScreens, GeecsControlRoom | [Control screens](web_services/screens.md) · [Control Room](web_services/control_room.md) · [Authoring](geecs_canopy/authoring.md) |
| Platform | deployment, GeecsArchiver, the site profile | [Fleet map](platform/fleet_map.md) · [Site profile](platform/site_profile.md) |
| Agents | GEECS-MCP (maintenance), skills | [MCP server](geecs_mcp/overview.md) · [Skills](skills/overview.md) |

The [data-flow map](sites/data_flow/index.html) draws the whole picture on
one page.

## Two kinds of operator surface

- **Applications** — web services on one shared kit, each owning a
  workflow: the scanner, the Data Portal, the logbook, the configurator,
  the interlocks page.
- **Control views** — device screens over Canopy, whose GEECS module is
  the one write path. New control screens are written in **GeecsScreens**,
  the preferred route for new operator interfaces. The Control Room is the
  experiment's home and device pages; its YAML screens are expected to move
  to GeecsScreens.

## Native IOCs and the private repo

Migrated devices are native EPICS IOCs. Their instances, hosts and facility
runbooks live in the private repo `geecs-epics`; this suite holds what they
plug into — the registry schema, the scan engine's native devices, Canopy's
directory adapter, the device pages and screens, the archiver's registry
pass and live analysis. See [Native devices](acquisition/native_devices.md).

---

*GEECS — Copyright © 2016, The Regents of the University of California,
through Lawrence Berkeley National Laboratory.*
