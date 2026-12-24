# GEECS-Plugins

The software around GEECS (the Generalized Equipment and Experiment Control
System) on the BELLA Center laser-plasma accelerator beamlines at Lawrence
Berkeley National Laboratory. GEECS devices are either LabVIEW devices,
described by the experiment database, or native EPICS IOCs. This repository
holds what they plug into: the access layer that serves them as EPICS
process variables (PVs), scan acquisition built on
[Bluesky](https://blueskyproject.io/), scan data and analysis, and the web
pages operators use. It is developed and run by the BELLA Center beamline
teams: a monorepo of independent Python packages managed by
[Poetry](https://python-poetry.org/), plus one pnpm project (`GeecsScreens/`).

## Packages, by layer

**Access** — reaching the devices.

| Package | Purpose | Entry point / port |
|---|---|---|
| `GEECS-Core/` | The access library: UDP/TCP wire protocol, experiment DB, PV naming, the one error tree, a synchronous device client, a fake server for tests | library |
| `GEECS-Schemas/` | Pydantic schemas for every configs-repo document: scans, analysis recipes, screens, interlocks, the native-device registry, logbook entries | library |
| `GeecsCAGateway/` | Serves LabVIEW devices' scalars as Channel Access PVs (readback + setpoint). Transitional, until a device moves to an IOC | `geecs-ca-gateway` |
| `GeecsPvaGateway/` | pvAccess server on each camera host: LabVIEW images and arrays as NTNDArray PVs. Transitional | `geecs-pva-gateway` |
| `GeecsFrameRelay/` | One relay per camera host serving its cameras' frames to viewers, within stream and rate caps it checks against the host's link | `geecs-frame-relay` |

**Acquisition** — running scans.

| Package | Purpose | Entry point / port |
|---|---|---|
| `GeecsBluesky/` | The scan engine: devices (native ones included) as ophyd-async devices, the plans, shot control, the queueserver worker, the Tiled writer, the queue client | queueserver worker; `geecs-tiled-writer` |
| `GeecsScanner/` | The operator's application for the engine: submit, watch and stop scans | `geecs-scanner`, :8300 |

**Data and analysis** — one analysis core, several runners.

| Package | Purpose | Entry point / port |
|---|---|---|
| `GEECS-Data-Utils/` | Finds and reads scan data: paths, the scan catalog, stacks, the shot table, binning | library; `geecs-himg` |
| `GEECS-Analysis/` | The analysis core: one recipe of steps and a measure, run by every consumer below | library |
| `ScanAnalysis/` | Runs recipes post-scan over a scan folder: task queue, scan analyzers, the job runner | library |
| `GeecsAnalysisWorker/` | HTTP service running a day's analysis for the Data Portal | `scan-analysis-worker`, :8900 |
| `GeecsLiveAnalysis/` | Runs a recipe on every frame of a device's stream and serves the results as PVs | `geecs-live-analysis` |
| `GEECS-DataPortal/` | Web scan browser: days, scans, plots, images; previews and runs analysis on request | `geecs-data-portal`, :8200 |
| `GEECS-LogTriage/` | Deterministic scan-log error triage into a report | `geecs-log-triage` |

**Operator surfaces** — see [the two kinds](#two-kinds-of-operator-surface).

| Package | Purpose | Entry point / port |
|---|---|---|
| `GeecsWebTheme/` | The look and layout kit every web surface uses | library |
| `GeecsLogbook/` | Web logbook: a scans book over scan folders and an ops book | `geecs-logbook`, :8400 |
| `GeecsConfigurator/` | The one editor for configs-repo documents, saving through a GitHub App | `geecs-configurator`, :8800 |
| `GeecsCanopy/` | SLAC's Canopy as the display backend: deploy recipe, directory adapter, the GEECS module at `/geecs` (the one write path) | `geecs-canopy` |
| `GeecsScreens/` | PV control screens as Canopy Screen IR documents: offline preview and the live bundle Canopy serves. The preferred route for new operator interfaces | `pnpm preview`, `pnpm build` |
| `GeecsControlRoom/` | The facility's front page, and the device pages, presets and setups over Canopy | `geecs-control-room`, :8700 |

**Platform** — what the services run on.

| Package | Purpose | Entry point / port |
|---|---|---|
| `GeecsArchiver/` | Deploy recipe for the EPICS Archiver Appliance and the tool that derives its archive set | `geecs-archiver` |
| `GEECS-Interlocks/` | Software interlock server: reports SAFE / WARNING to Master Control and the shot gate, never acts on devices; web page with Arm and Reload | `geecs-interlocks serve` |
| `GeecsTroubleshoot/` | Click what is wrong with a device, an IOC or a scanner: read-only checks run and are posted to the operations logbook | `geecs-troubleshoot`, :8950 |

**Paused and legacy.**

| Package | Purpose | Entry point / port |
|---|---|---|
| `GEECS-MCP/` | **Maintenance only** (no new features, kept working) until the foundational work is complete. MCP server for AI agents, a thin HTTP client of the scanner, portal and logbook | `python -m geecs_mcp` |
| `LogMaker4GoogleDocs/` | **Legacy**: Google Docs experiment-log uploader, being replaced by `GeecsLogbook/` | library |

Each package has its own `README.md`, `CLAUDE.md` and `CHANGELOG.md` and is
versioned independently. Ports are the reference deployment's; a site sets
its own (`docs/platform/fleet_map.md`).

## Two kinds of operator surface

- **Applications** — FastAPI services on the `GeecsWebTheme` kit: the
  scanner, the Data Portal, the logbook, the configurator, the interlocks
  page. Each owns a workflow over records, files or queues.
- **Control views** — PV screens with designed layouts, served by Canopy
  (`GeecsCanopy`, whose GEECS module is the one write path). New control
  screens are written in `GeecsScreens`. `GeecsControlRoom` is the
  experiment's home and device pages; its YAML screens are expected to move
  to `GeecsScreens`. A screen binds PVs and never computes.

## Native EPICS devices and the private repo

Devices still on LabVIEW reach EPICS through the two gateways. Migrated
devices are native EPICS IOCs that serve their own PVs; their instances,
hosts, decisions and facility runbooks live in the private repo
`GEECS-BELLA/geecs-epics`. This repo holds everything those IOCs plug into:
the registry schema (`geecs_schemas.epics`), GeecsBluesky's native devices,
Canopy's directory adapter, the Control Room's device pages and
GeecsScreens, the archiver's registry pass, and live analysis. No facility
value from that repo is copied here.

## Dependencies

Arrows mean "imports" (dotted: an optional extra). Edges point down the
layers and packages on one row never import each other; `.importlinter`
enforces this on every commit.

```mermaid
graph TD
  subgraph surfaces["Surfaces"]
    Scanner[GeecsScanner]
    Portal[GEECS-DataPortal]
    Logbook[GeecsLogbook]
    ControlRoom[GeecsControlRoom]
    Configurator[GeecsConfigurator]
    Interlocks[GEECS-Interlocks]
    Troubleshoot[GeecsTroubleshoot]
    Worker[GeecsAnalysisWorker]
    MCP["GEECS-MCP (maintenance)"]
  end
  subgraph services["Services"]
    Bluesky[GeecsBluesky]
    ScanAnalysis
    CAGW[GeecsCAGateway]
    PVAGW[GeecsPvaGateway]
    Archiver[GeecsArchiver]
    Canopy[GeecsCanopy]
    Triage[GEECS-LogTriage]
    Live[GeecsLiveAnalysis]
  end
  subgraph analysis["Analysis core"]
    Analysis[GEECS-Analysis]
  end
  subgraph foundations["Foundations (no intra-repo imports)"]
    Core[GEECS-Core]
    DataUtils[GEECS-Data-Utils]
    Schemas[GEECS-Schemas]
    Theme[GeecsWebTheme]
  end
  Scanner --> Bluesky & Schemas & Core & Theme
  Portal --> Analysis & DataUtils & Schemas & Theme
  Portal -.-> ScanAnalysis
  Logbook --> DataUtils & Schemas & Theme
  ControlRoom --> Schemas & Theme
  Configurator --> Schemas & Core & Theme
  Interlocks --> Core & Schemas & Theme
  Troubleshoot --> Schemas & Theme
  Worker --> ScanAnalysis
  Bluesky --> Core & DataUtils & Schemas
  Bluesky -.-> Analysis
  ScanAnalysis --> Analysis & DataUtils & Schemas
  CAGW --> Core & Schemas
  PVAGW --> Core & DataUtils
  Archiver --> Core & Schemas
  Canopy --> Core & Schemas
  Triage --> DataUtils
  Live --> Analysis & DataUtils & Schemas
  Analysis --> DataUtils & Schemas
```

GEECS-MCP imports nothing in the repo: it calls the scanner, portal and
logbook over HTTP. `LogMaker4GoogleDocs` stands alone. Nothing imports a
gateway, live analysis or the analysis worker: they are services. GeecsScreens
is not Python; it reads the Screen IR profile from GEECS-Schemas and the
theme from GeecsWebTheme as files, and talks to Canopy over HTTP.

## How the pieces fit at run time

- **Devices**: LabVIEW devices are spoken to through `GEECS-Core`; the **CA
  gateway** and the **PVA gateways** serve them as PVs. Native IOCs serve
  their own.
- **Scans**: the **scanner** submits to the **queueserver worker**
  (`GeecsBluesky`), which runs Bluesky plans against those PVs. Each scan
  gets a numbered folder in a date-structured tree on the data share, and the
  **Tiled writer** registers each run in a [Tiled](https://blueskyproject.io/tiled/) catalog.
- **Analysis**: the **Data Portal** browses scan folders and runs analysis on
  request, a scan at a time or a day at a time through the **analysis
  worker**; **live analysis** serves a recipe's results per frame as PVs.
- **Control**: **Canopy** carries live values to the Control Room and
  GeecsScreens, and its GEECS module is the one write path. The **archiver**
  keeps between-scan history; the **interlock server** reports to Master
  Control and the shot gate.
- **Configuration**: every config document lives in the configs repo and is
  edited through the **configurator**. The **logbook** shows each day's scans
  beside operator notes.
- The end-to-end picture is the
  [data-flow map](https://geecs-plugins.readthedocs.io/en/latest/sites/data_flow/).

## Getting started

Python 3.11 and Poetry are required; Node and pnpm only for `GeecsScreens/`.

```bash
poetry install                        # at the root: the analysis packages, Bluesky, docs and lint tools
(cd GeecsCAGateway && poetry install) # services and web surfaces install in their own directory
poetry run pre-commit install         # once: ruff, pydocstyle, import contracts on every commit
(cd GeecsScreens && pnpm install)     # the screens project (see its AUTHORING.md)
```

The pre-commit hooks auto-fix files and abort a plain `git commit` when they
do; `scripts/commit.sh -m "..."` applies the fixes, re-stages and commits.

Code that touches the data share, the experiment DB or the gateways reads a
client config at `~/.config/geecs_python_api/config.ini`; its keys and the
service-host counterpart (`/etc/geecs/site.env`) are in
[docs/platform/site_profile.md](docs/platform/site_profile.md).

```bash
./scripts/check.sh      # lint + tests for what changed, picking each package's env as CI does
poetry run mkdocs serve # the documentation site, locally (root env)
```

- [Getting started tutorial](docs/tutorials/getting_started.md) — the step-by-step version; or type `/get-started` in Claude Code.
- [CONTRIBUTING.md](CONTRIBUTING.md) — branching, review, and the PR process.
- [CLAUDE.md](CLAUDE.md) — instructions for AI agents (each package has its own).

## Where things live

- **Documentation:** <https://geecs-plugins.readthedocs.io/en/latest/>, built
  from [docs/](docs/).
- **Deployment:** [docs/platform/fleet_map.md](docs/platform/fleet_map.md)
  lists every service and where its recipe lives; [deploy/](deploy/) holds the
  shared host bootstrap, and each service keeps its recipe in its package.
- **Not packages:** `scripts/` (check, commit and audit tools), `tests/`
  (repo-wide contract tests), `Planning/` (live design notes, deleted when
  the work lands).
- **Issues:** [GitHub issues](https://github.com/GEECS-BELLA/GEECS-Plugins/issues).

## License

*** Copyright Notice ***

“GEECS (Generalized Equipment and Experiment Control System)”, Copyright (c) 2016, The Regents of the University of California, through Lawrence Berkeley National Laboratory (subject to receipt of any required approvals from the U.S. Dept. of Energy).  All rights reserved.

If you have questions about your rights to use or distribute this software, please contact Berkeley Lab's Innovation & Partnerships Office at  IPO@lbl.gov.

NOTICE.  This Software was developed under funding from the U.S. Department of Energy and the U.S. Government consequently retains certain rights. As such, the U.S. Government has been granted for itself and others acting on its behalf a paid-up, nonexclusive, irrevocable, worldwide license in the Software to reproduce, distribute copies to the public, prepare derivative works, and perform publicly and display publicly, and to permit other to do so.

See [LICENSE.txt](LICENSE.txt).
