# Getting started

This page takes you from nothing to a working GEECS-Plugins development
setup: the toolchain, the repo, the one config file everything reads,
and a smoke test that proves it all works. It is also the reference the
repo's AI tooling uses when it helps a new developer get set up.

!!! tip "You don't have to do this alone"
    This repo is developed heavily with AI coding agents. If you have
    [Claude Code](https://claude.com/claude-code) installed, you can
    clone the repo, launch `claude` from the repo root, and type
    `/get-started` — the agent will walk you through everything on this
    page interactively, fix problems as they come up, and help you plan
    your first project. And if you're ever confused or stuck, contact
    the maintainer — questions are welcome.

## What you need first

- **git** — on macOS it ships with Xcode command-line tools; on Windows
  use [Git for Windows](https://git-scm.com/download/win).
- **Python 3.11** — specifically 3.11 (`>=3.11,<3.12`); a newer or older
  Python will fail with a version error at install time. Install from
  [python.org](https://www.python.org/downloads/) alongside any other
  Pythons you have.
- **Poetry** — the package manager used throughout:
  [installation instructions](https://python-poetry.org/docs/#installation).

## Get the code

```bash
git clone https://github.com/GEECS-BELLA/GEECS-Plugins.git
cd GEECS-Plugins
```

!!! note "One mainline"
    `master` (the default branch you just cloned) is the single active
    development line — no branch switch needed. The pre-cutover legacy
    scanner lives at the tag `legacy-scanner-final` if you ever need it.
    See `CONTRIBUTING.md` at the repo root for the branch topology.

If you'll work on analyzer configurations, also clone the sister config
repo **as a sibling directory** (several tools expect it at
`../GEECS-Plugins-Configs/`):

```bash
cd ..
git clone https://github.com/GEECS-BELLA/GEECS-Plugins-Configs.git
cd GEECS-Plugins
```

## Install

From the repo root:

```bash
poetry install
poetry run pre-commit install
```

The first command builds the main development environment (GEECS-Analysis,
ScanAnalysis, GEECS-Data-Utils, and friends run from it). The second
installs the git hooks that auto-format code on commit.

Some packages keep their own environment instead — `GeecsBluesky`,
`GeecsCAGateway`, `GeecsScanner` and others are installed by running
`poetry install` inside that package's directory. You only need those
when you work on them; `scripts/check.sh` knows which is which.

!!! warning "The most common setup failure"
    If any poetry command prints *"Current Python version (3.x) is not
    allowed"*, your default `python` is not 3.11. Point poetry at the
    right interpreter and reinstall:

    ```bash
    poetry env use /path/to/python3.11
    poetry install
    ```

## The config file

Everything in the suite reads one small INI file — the *client half* of
the [site profile](../platform/site_profile.md) (a service host's
`site.env` is the other half; the two carry the same facility values):

```
~/.config/geecs_python_api/config.ini
```

Create the directory and file if they don't exist. A representative
file (ask a teammate or the maintainer for the right values for your machine —
the data path in particular depends on how the data share is mounted):

```ini
[Paths]
geecs_data = Z:/data/
GEECS_DATA_LOCAL_BASE_PATH = Z:/data/
scanner_config_root_path = C:/path/to/GEECS-Plugins-Configs
scan_analysis_configs_path = C:/path/to/GEECS-Plugins-Configs/scan_analysis_configs

[Experiment]
expt = Undulator
rep_rate_hz = 1

[tiled]
uri = http://192.168.6.22:8000
api_key = <ask the Tiled admin>

[epics]
ca_addr_list = 192.168.6.22

[pva]
addr_list = 192.168.6.100 192.168.7.161 192.168.8.197

[qserver]
host = 192.168.6.22

[archiver]
url = http://192.168.6.22:17665
```

(The lab addresses above are the HTU reference deployment's; the
[Site Profile](../platform/site_profile.md) says what changes per
facility. A service host's `config.ini` is rendered from its `site.env`
by `deploy/bootstrap_host.sh` with these same keys.)

What each section is for, and who reads it:

| Section / key | Purpose | Read by |
|---|---|---|
| `[Paths] geecs_data` | Root of the experiment data share; also where `Configurations.INI` (database credentials) lives | Everything that touches scan data or the GEECS database |
| `[Paths] GEECS_DATA_LOCAL_BASE_PATH` | The data share as mounted on *this* machine (scan-folder resolution; `scripts/lab_status.sh`'s mount probe) | GEECS-Data-Utils `GeecsPathsConfig`, the fleet scripts |
| `[Paths] data_root_experiment` | The one experiment whose `Y{YYYY}` folders sit directly in the data root rather than in a folder of its own name (optional; a data tree that predates the convention). Every machine that writes or reads that experiment's scans needs the same key. The root is compared by spelling: a scan folder given under another spelling of it (a UNC path against a drive letter) is tagged with the root folder's name | GEECS-Data-Utils `ScanPaths` (the worker's scan claim, the portal, the logbook, ScanAnalysis) |
| `[Paths] geecs_tiled_host_data_base_path` | The data share as mounted on the **Tiled host**, only when that differs from this machine's mount: the Tiled writer registers each stream's Parquet table by the Tiled host's path. Unset = same mount | GeecsBluesky `geecs-tiled-writer` |
| `[Paths] scan_analysis_configs_path` | Analyzer/diagnostic YAMLs in the configs repo | ScanAnalysis, the data portal (its analysis runs and previews) |
| `[Paths] scanner_config_root_path` | The configs repo root (scanner configs, derived channels, experiment defaults) | GEECS Scanner, GeecsBluesky, the CA gateway |
| `[Paths] frog_dll_path`, `frog_python32_path`, `frog_launcher` | Grenouille/FROG retrieval (optional): Kane's 32-bit `FROG.dll`, the 32-bit (embeddable) Windows Python that loads it, and — on Linux only — the command that runs that Python, e.g. `env WINEDEBUG=-all wine` (needs 32-bit Wine; unset runs it directly, as on Windows) | ScanAnalysis `scan_analysis.services.frog_dll_retrieval.FrogDllRetrieval`; ScanAnalysis builds it for `frog` recipes (the Data Portal, the task queue) |
| `[Paths] wavekit_sdk_path`, `wavekit_python_path`, `wavekit_configs_path`, `wavekit_launcher` | HASO wavefront reconstruction (optional, the `haso` measure): Imagine Optic's WaveKit 4.3 directory on the software share (`wavekit_py/` + `dlls/x64/`), the 64-bit Windows Python 3.8 (with the SDK's numpy 1.19) that imports it, the directory of per-sensor `.dat`/`.lift` files a recipe's `sensor_config` names, and — on Linux only — the command that runs that Python in a **64-bit** Wine prefix, e.g. `env WINEDEBUG=-all wine` (Wine's default prefix, win64 on Ubuntu, shared with the FROG worker) or with `WINEPREFIX=<dir>` for one of its own. `geecs-wavekit-doctor` checks all four; the runbook is [HASO](../analysis/haso.md) | ScanAnalysis `geecs_data_utils.wavekit.HasoWaveKit`; ScanAnalysis builds it for `haso` recipes (the Data Portal, the task queue) |
| `[Experiment] expt` | Your experiment's GEECS name (e.g. `Undulator`) | Nearly everything |
| `[Experiment] rep_rate_hz` | Machine rep rate, for shot-count estimates | GEECS Scanner, GeecsBluesky |
| `[tiled] uri`, `[tiled] api_key` | Tiled data-server access (optional) | GeecsBluesky, the Data Portal |
| `[epics] ca_addr_list` | EPICS client addressing (optional, gateway clients) | GeecsBluesky and other CA clients |
| `[archiver] url` | The Archiver Appliance's base URL (optional; `http://<host>:17665`). Absent = this site runs no appliance; the fleet probes print a skip row. On a service host it is rendered from `site.env` (`GEECS_ARCHIVER_HOST`). Phoebus takes the matching `pbraw://<host>:17665/retrieval` by hand in its settings | `geecs-archiver` (onboarding, status), `scripts/lab_status.sh` / `scripts/fleet_status.sh` |
| `[pva] addr_list` | The camera servers running a PVA image gateway — the deployed fleet (optional). A DB roster host absent here counts as *not deployed*. Any process that imports `geecs_bluesky` exports it (with `file_plugin_addr_list`) into `EPICS_PVA_ADDR_LIST` at import, with `EPICS_PVA_AUTO_ADDR_LIST=YES` unless `[pva] pva_auto_addr_list` says otherwise (an explicit environment variable wins); Phoebus still takes the value by hand in its settings | `geecs-pva-gateway fleet` (the probe `scripts/fleet_status.sh` calls; it searches exactly these hosts), the fleet-screen generator, every GeecsBluesky-importing process's PVA search |
| `[pva] file_plugin_addr_list` | Of the fleet, the boxes whose gateway serves the file plugin: the worker makes their cameras plugin-backed (HDF5 stacks) and searches them for the `…:hdf1:` PVs. Absent = no plugin-backed camera. On a service host it is rendered from `site.env` (`GEECS_PVA_FILE_PLUGIN_ADDR_LIST`) | GeecsBluesky (the namespace's plugin rule, the PVA address export) |
| `[analysis] worker_cap` | The most worker processes one scan-analysis run may use on this machine, and the budget an analysis worker's side-by-side tasks share (optional; default: one core fewer than the machine has). A recipe's `scan.workers` asks, this caps; small scans run serially regardless | ScanAnalysis (`CoreScanAnalyzer`, wherever it runs: the Data Portal, the task queue) |
| `[qserver] host` | The queueserver worker machine — scans submit to the RE Manager there. Without this section the scanner page opens but cannot reach the manager. Optional per-address overrides: `control_addr` (`tcp://host:60615`), `info_addr` (`tcp://host:60625`), `doc_addr` (`host:5568`) | GEECS Scanner (a queueserver client) |
| `[mcp] scanner_url`, `portal_url`, `logbook_url` | The three services an agent's MCP server is a client of (`http://<host>:8300`, `:8200`, `:8400`). Only the machine running `geecs-mcp` needs them — the services box, or an OSPREY machine in stdio mode. On a service host they are rendered from `site.env` (`GEECS_SERVICES_HOST`); an unset key makes that service's verbs answer `service_unreachable` | GEECS-MCP (and nothing else: it reads no other section) |

Database credentials are **not** stored here: tools follow
`[Paths] geecs_data` to the `Configurations.INI` file on the data share
and read the `[Database]` section there. If the data share is mounted
and `geecs_data` is right, database access follows automatically.

## Prove it works

**Offline** (no lab network needed) — run the gateway's self-checking
demo against an in-process fake device:

```bash
cd GeecsCAGateway
poetry install
poetry run python -m geecs_ca_gateway.demo
```

Success looks like two `[self-check]` lines confirming the round trip;
the demo then keeps serving its fake PVs until you stop it with
`Ctrl-C` — it is a server, so it won't exit on its own. If the
self-check lines appeared, your toolchain is healthy end to end.

**On the lab network (or VPN)** — prove the config → database chain with
a three-line query:

```python
from geecs_core.db.geecs_db import GeecsDb

devices = GeecsDb.get_all_experiment_variables("Undulator")
print(f"{len(devices)} devices tracked")
```

Run it from the `GeecsCAGateway` directory with
`poetry run python your_script.py`. A device count means config file,
data share, and database all line up.

!!! note "Off the lab network?"
    Database and device calls block for over a minute before timing out
    when the lab isn't reachable. Everything offline — installs, tests,
    the fake-server demo, working with already-copied data — works
    fine from anywhere.

## Contributing your work

The full workflow contract is `CONTRIBUTING.md` at the repo root; the
short version for a new developer:

- Work on a branch, never directly on `master`. New developers
  get a personal branch (`users/<yourname>`) that feature work merges
  into; moving work from there into the mainline is a reviewed pull
  request.
- Commit with `./scripts/commit.sh -m "..."` after `git add` — a plain
  `git commit` is aborted by the auto-formatting hooks by design.
- Run `./scripts/check.sh` before opening a pull request; it runs the
  same lint and tests the CI does.

If you work with an AI agent, it knows all of this — the repo ships
agent instructions (`CLAUDE.md` files) and skills (`/land`, `/check`,
`/env-doctor`) that encode the workflow, so you can let it drive the
mechanics while you watch.

## Where to next

- [Operator surfaces](../web_services/index.md) — the pages themselves need
  nothing installed; a new machine trusts the site's certificate authority
  once, or camera images stay blank.
- [Analysis tutorial](analysis.md) — the end-to-end walkthrough:
  configure an analyzer, run it on a real scan, get summary figures.
- [Home page](../index.md) — the map of what each package does and how
  they fit together.
- [Camera images over PVA](../geecs_gateway/image_pvs.md) — how to
  consume live camera images in three lines of `p4p`.
