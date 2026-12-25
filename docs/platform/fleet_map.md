# Fleet Map

What runs where, and how the pieces talk to each other. This is the
operations-level picture of the GEECS-Plugins service fleet: when
something is down, start here to find the host, the port, the health
check, and the runbook.

Each service's authoritative deployment guide lives next to its code in
the repository (linked in the table below) — this page is the map, not
the manual. It is also the *intended* picture; for the *observed* one —
which checkout, branch, commit, and package version each host is
actually running, and whether a service was restarted after its
checkout last moved — run `scripts/fleet_status.sh` (the
`/fleet-status` skill, gated on `/lab-status`) and reconcile drift
back into this table.

!!! note "Snapshot"
    The host cells were re-observed on **2026-11-03** from the services
    box's unit list; later changes are in the git history.
    When a service moves, deploys, or a new one lands, update this page in
    the same PR, and the [Data Flow Map](../sites/data_flow/index.html)'s
    `INFO` entry with it; `scripts/fleet_status.sh` is how you check it
    still matches. The page's history is in git.

## The picture

The diagram below is the operations view: hosts, ports and links. For the
same fleet drawn as a *data flow*, with a clickable detail panel per
component, see the [Data Flow Map](../sites/data_flow/index.html), which does
not yet draw the live analyses, the frame relays or the interlock server
(this page is current).

```mermaid
flowchart TB
    subgraph clients["Operator & analysis machines (Windows / macOS / Linux)"]
        browser["Web browser"]
        nb["Python / notebooks"]
        phoebus["Phoebus (history, PV probes)"]
        osprey["OSPREY agents"]
    end

    subgraph central["Central lab server — 192.168.6.14 (Ubuntu 22.04)"]
        db[("GEECS MySQL DB")]
    end

    subgraph services["Services box — 192.168.6.22 (Ubuntu 24.04)"]
        cagw["CA gateway<br/>:5064 (GeecsCAGateway)"]
        tiled["Tiled catalog<br/>:8000 (+ /ui)"]
        qs["Queueserver stack<br/>RE Manager :60615 / :60625<br/>doc stream :5568<br/>Redis (loopback)"]
        writer["geecs-tiled-writer<br/>(GeecsBluesky, no port; local spool)"]
        scanner["GEECS Scanner<br/>:8300 (GeecsScanner)"]
        portal["GEECS Data Portal<br/>:8200 (GEECS-DataPortal)"]
        aworker["Analysis worker<br/>:8900 loopback (GeecsAnalysisWorker)"]
        logbook["GEECS Logbook<br/>:8400 (GeecsLogbook)"]
        configurator["Configurator<br/>:8800 (GeecsConfigurator)"]
        canopy["Canopy + GEECS module<br/>:8600 (GeecsCanopy)"]
        controlroom["Control Room<br/>:8700 (GeecsControlRoom)"]
        interlocks["Interlock server<br/>:5001 / :8650 (GEECS-Interlocks, planned)"]
        troubleshoot["Troubleshoot<br/>:8950 (GeecsTroubleshoot)"]
        archiver["Archiver Appliance<br/>:17665 (GeecsArchiver)"]
        mcp["GEECS-MCP server<br/>:8100"]
    end

    subgraph iochosts["IOC hosts (Linux; the private geecs-epics repo)"]
        iocs["Native EPICS IOCs<br/>(migrated cameras, scopes, motors, supplies)"]
        live["Live analyses<br/>(GeecsLiveAnalysis)"]
        relay["Frame relays<br/>HTTPS :8890 (GeecsFrameRelay)"]
    end

    subgraph camsrv["Camera servers (Windows, LabVIEW)"]
        cams["GEECS camera devices"]
        pvagw["PVA image gateway<br/>(GeecsPvaGateway)<br/>TCP 5075 / UDP 5076"]
    end

    subgraph devhosts["Device hosts (Windows, LabVIEW)"]
        devs["GEECS devices"]
        mc["Master Control"]
    end

    nas[("Data share (NAS)<br/>scan folders, per-shot files")]
    configs[("Configs repo")]

    devs -- "GEECS wire protocol" --> cagw
    cams -- "GEECS wire protocol" --> cagw
    cams -- "IMAQ frames" --> pvagw
    db -- "served set, limits, vartypes" --> cagw

    cagw -- "CA (ophyd-async devices)" --> qs
    iocs -- "CA / PVA (their own PVs)" --> qs
    pvagw -- "pvAccess (NTNDArray)" --> qs
    cagw -- "CA (readback panel)" --> scanner
    cagw -- "CA (the gateway's devices)" --> canopy
    iocs -- "CA" --> canopy
    live -- "CA (analysis PVs)" --> canopy
    iocs -- "PVA raw stream" --> live
    iocs -- "PVA raw stream, while watched" --> relay
    relay -- "HTTPS :8890, frames direct (no box)" --> browser
    cagw -- "CA monitors: the archive set" --> archiver
    iocs -- "CA monitors: the registry's set" --> archiver
    archiver -- "history" --> phoebus
    archiver -- "getData.json" --> nb

    canopy -- "Hare WebSocket, module routes<br/>(every write: the put route)" --> controlroom
    controlroom -- "HTTP :8700" --> browser
    controlroom -- "GET" --> troubleshoot
    troubleshoot -- "one entry a case" --> logbook
    devs -- "GEECS wire protocol" --> interlocks
    interlocks -- "SAFE / TRIPPED" --> mc
    interlocks -. "shot gate" .-> qs

    scanner -- "queue API (local)" --> qs
    nb -- "queue API" --> qs
    osprey -- "MCP tools" --> mcp
    mcp -- "HTTP" --> scanner

    qs -- "documents, per shot" --> writer
    writer -- "registration at the run's close" --> tiled
    writer -. "heartbeat (a warning, never a gate)" .-> scanner
    qs -- "scan claim, ScanInfo, s-file export" --> nas
    qs -- "file-plugin PVs" --> pvagw
    pvagw -- "per-scan HDF5 stacks" --> nas
    iocs -- "per-scan HDF5 stacks" --> nas
    cams -- "native file saving" --> nas
    devs -- "native file saving" --> nas

    tiled -- "catalog reads" --> portal
    tiled -- "catalog reads" --> nb
    nas -- "SMB mount" --> portal
    nas -- "SMB mount" --> nb
    portal -- "day runs, watch (HTTP)" --> aworker
    aworker -- "analysis output" --> nas
    portal -. "plot send" .-> logbook
    nas -- "scan folders read, logbook/ mirror written" --> logbook
    configurator -- "commits (operator) / PRs" --> configs
    configs -- "the live checkout" --> qs
    configs -- "screens, policy, registry" --> canopy

    portal -- "HTTP :8200" --> browser
    logbook -- "HTTP :8400" --> browser
    scanner -- "HTTP :8300" --> browser
    configurator -- "HTTP :8800" --> browser
    tiled -- "HTTP API / web UI" --> browser
```

Arrows follow the **primary flow of data or commands** over each link
(readings toward their readers, submissions toward the queue); `:SP`
setpoint writes travel against the readback arrows, over the same
connections.

The services box took the worker-side services over on 2026-10-30 and
Tiled followed; the CA gateway followed on 2026-11-15, and the GEECS DB
is LabVIEW infrastructure and stays where GEECS puts it. Canopy, the
Control Room, the configurator and the analysis worker were set up on the
box afterwards. The native IOC hosts and their live analyses are the
private geecs-epics repo's: it holds their instances, hosts and runbooks;
this page draws them only as a group. The way back to
the central server is the private geecs-epics repo's services-box
runbook; it lapses once the central server's disabled units are removed.

## The services

The **Checkout** column names the git clone a service runs from;
`<root>` is the host's `GEECS_CHECKOUT_ROOT` from `site.env` (the service
account's home on the services box) — see
[one clone per service](#one-clone-per-service) below for why each
service gets its own. What *changes per facility* in this table — hosts,
experiment, account, checkout root, timezone — and where each of those
values lives is the [Site Profile](site_profile.md); the units are
rendered from it, never edited by hand.

| Service | Host | Checkout | Port(s) | Supervision | Health check | Runbook |
|---|---|---|---|---|---|---|
| CA gateway (GeecsCAGateway) | 192.168.6.22 (the services box, since 2026-11-15; on 192.168.6.14 before) | `<root>/gateway-checkout` | CA 5064/5065 | systemd `geecs-ca-gateway` | heartbeat + per-device `CONNECTED` PVs; `systemctl status` | [GeecsCAGateway/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCAGateway/DEPLOYMENT.md) |
| Tiled catalog | 192.168.6.22 (the services box, since 2026-10-30) | — (pip install; `~/tiled/config.yml`) | HTTP 8000 | systemd `tiled` | `GET /api/v1/`; web UI at `/ui` | [GeecsBluesky/TILED_SETUP.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/TILED_SETUP.md) |
| Queueserver worker (RE Manager + Redis + doc proxy) | 192.168.6.22 (the services box) | `<root>/qs-checkout` | ZMQ 60615 (control), 60625 (console stream), 5568 (documents); Redis loopback-only | systemd `geecs-qserver` + `geecs-qserver-ready` (oneshot: opens the worker environment and asserts the plan list after every manager start) | `qserver status` from any client env — **ready** means the worker environment exists (`worker_environment_exists` true) *and* the allowed-plan list is non-empty; a running unit with a closed environment refuses every plan (`scripts/fleet_status.sh` reports both, #793) | [GeecsBluesky/qserver/deploy/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/qserver/deploy/DEPLOYMENT.md) |
| GEECS-MCP server (HTTP mode) — the agent's write entry point where it is deployed, over the scanner, portal and logbook APIs (one server, bound to the main experiment's scanner; an agent at an experiment instance speaks that scanner's HTTP API directly) | 192.168.6.22 (beside the three services it calls; stdio mode remains available per machine) | baked non-editably from the **worker's** clone `<root>/qs-checkout` into `<root>/geecs-mcp-venv`; a thin HTTP client that resolves nothing itself, so it needs no config-truth parity — it reaches the scanner, the portal and the logbook by URL (`config.ini [mcp] scanner_url / portal_url / logbook_url`) | HTTP 8100 (`/mcp`) | systemd `geecs-mcp` | tool call `scan_status` from an agent | [GEECS-MCP/deploy/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-MCP/deploy/DEPLOYMENT.md) |
| GEECS Data Portal (GEECS-DataPortal) — memory ceiling from `site.env`; links to the logbook and sends Plot-tab figures into a scan's entry (`--logbook-url`, absolute and reachable from this process; also from operators' browsers unless `--logbook-browser-url` names the browser's address), no longer hosts it; the Plot tab's working copies in its `StateDirectory` (`/var/lib/geecs-data-portal/settings`), its shared sets in the configs repo (`--configs-root`), shared by Save as through the configurator (`--configurator-url`) | 192.168.6.22 (the services box) | `<root>/portal-checkout` | HTTP 8200 | systemd `geecs-data-portal` | `GET /health` (catalog probe); any day page in a browser | [GEECS-DataPortal/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-DataPortal/DEPLOYMENT.md) |
| GEECS Logbook (GeecsLogbook) — the scans book over scan folders + the ops book; its own process since 2026-09-13 (before: a router in the portal at `/log`). Entries in the unit's `StateDirectory` (`/var/lib/geecs-logbook`: `logbook.db` + `attachments/`, **the irreplaceable part — back it up**), mirrored to `<experiment>/logbook/` on the share | 192.168.6.22 (with the portal) | `<root>/portal-checkout` (the portal's clone, own poetry env in `GeecsLogbook/` — a pull there is a deploy of both; restart both) | HTTP 8400 | systemd `geecs-logbook` | `GET /health` → `ok`, `version`, `writable` (true on a deployed host); `GET /` → 307 to today | [GeecsLogbook/deploy/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsLogbook/deploy/DEPLOYMENT.md) |
| GEECS Scanner (GeecsScanner) — the web scanner console: submit / watch / stop scans from a browser, over `geecs_bluesky.qs_client`; runs from the **worker's** checkout so it submits against the plan surface that checkout defines | 192.168.6.22 (co-located with the RE Manager) | `<root>/qs-checkout` | HTTP 8300 | systemd `geecs-scanner` | `GET /health` (`readiness` must read `ready`; `tiled_writer.state` is the writer's word, below); `GET /api/status` | [GeecsScanner/deploy/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsScanner/deploy/DEPLOYMENT.md) |
| Tiled writer (`geecs-tiled-writer`, GeecsBluesky) — registers each run from the engine's spool (`/var/lib/geecs-tiled-writer/spool`, the `StateDirectory` the queueserver unit shares) in Tiled at the run's close, off the engine thread (~25 s per run on the SQLite catalog); each stream's table is one Parquet file in the scan folder (`ScanNNN/ScanDataScanNNN-<stream>.parquet`), registered from the server's `readable_storage` like the camera stacks (GeecsBluesky 0.110.0; `--tables appendable` = the stock SQL table); the spool waits through a dead writer or a Tiled outage, so its heartbeat is a **warning, never a gate** | 192.168.6.22 (beside the RE Manager: the spool is a local directory) | `<root>/qs-checkout` (the worker's package and env; a pull there is a deploy of both — restart both) | — (no port) | systemd `geecs-tiled-writer` | the scanner's `GET /health` → `tiled_writer` (`state` `ok` / `degraded` / `failed`, `pending`, `failed`, `last_ok`, `stale`) and its "tiled writer" chip; on the host `cat /var/lib/geecs-tiled-writer/heartbeat.json` (`last_sweep` within ~6 s — or `registering` naming the run it is on, for its ~25 s; `pending` 0–1 between runs) and `journalctl -u geecs-tiled-writer` ("registered in X s" per run); `scripts/fleet_status.sh` reports the row from `/health` | [GeecsBluesky/qserver/deploy/DEPLOYMENT.md § The Tiled writer](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/qserver/deploy/DEPLOYMENT.md#the-tiled-writer) |
| Archiver Appliance (GeecsArchiver) — upstream's EPICS Archiver Appliance in its official container, a CA client of the gateway archiving the readbacks of the experiment's served variables, `:SP` setpoints, `connected` status and derived channels (the set derived by `geecs-archiver onboard` from the GEECS DB and, for native-IOC devices, the configs repo's registry; it reruns after a DB or registry change — the same reflex as the gateway restart). Continuous between-scan history; Tiled stays the per-run record | 192.168.6.22 (the services box) | `<root>/archiver-checkout` holds the `geecs-archiver` CLI and the conf templates only — the unit runs `docker compose` from `/etc/geecs/archiver` and never reads the clone | HTTP 17665 (`/mgmt` management UI + API, `/retrieval` data) | systemd `geecs-archiver` (Requires `docker.service`) | `geecs-archiver status`; `GET /mgmt/bpl/getVersions` + `getApplianceMetrics`; `journalctl -u geecs-archiver`; Phoebus Data Browser history behind a live PV | [GeecsArchiver/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsArchiver/DEPLOYMENT.md) |
| Canopy (GeecsCanopy) — SLAC's Canopy as the display backend, in a derived image pinned by digest, with the GEECS device module at `/geecs` (gated writes, the SQLite journal, presets over Squirrel); its own Postgres 16 and Redis 7 on loopback 5433 / 6380 | 192.168.6.22 (the services box) | `<root>/canopy-checkout` is the image's build context only: the unit runs `docker compose` from `/etc/geecs/canopy` | HTTP 8600 (`/hare`, `/squirrel`, `/raccoon`, `/geecs`; Hare's WebSocket `/hare/v1/ws/pvs`; the GeecsScreens viewer at `/screens` where `GEECS_CANOPY_SCREENS_DIR` is set) | systemd `geecs-canopy` (Requires `docker.service`) | `GET /health`; with the display key `GET /hare/v1/health/summary` → `"backend": "epics"` | [GeecsCanopy/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md) |
| Control Room (GeecsControlRoom) — the operator home and the screens renderer, a client of Canopy with the display's read key; every write through the module's put route | 192.168.6.22 (beside Canopy) | `<root>/control-room-checkout` | HTTP 8700 | systemd `geecs-control-room` | `GET /healthz` → `ok`; the home's Not live / In alarm lists | [GeecsControlRoom/README.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsControlRoom/README.md#deploy) |
| Configurator (GeecsConfigurator) — every configs-repo document drawn from its schema, its tier deciding what a save does (a commit to main as the operator, a PR for the maintainer); setups captured, diffed and applied through the scanner; the editor the portal, the scanner and the Control Room embed. Reached from any browser on the lab network like the portal and the scanner. The deployed shape: bound to the lab interface (`GEECS_CONFIGURATOR_BIND`), with `GEECS_CONFIGURATOR_CORS_ORIGINS` listing the scanner's and the portal's browser origins, the bind set per box (DEPLOYMENT.md's Once per services box, step 2), the origins added at the configs-root switch (`deploy/site.env.example`'s loopback bind is a front-door install's, its list the port origins still in use beside one) | 192.168.6.22 (the services box) | `<root>/configurator-checkout` | HTTP 8800 | systemd `geecs-configurator` | `GET /healthz` (`commits`, `credential`, `main`, `share`, `owns`) | [GeecsConfigurator/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md) |
| Analysis worker (GeecsAnalysisWorker) — batch-runs analysis groups over a day's scans for the portal's day page ("Analyze this day"); starts idle, and watches a day for new scans only once an operator starts a watch. The API is unauthenticated, so it listens on loopback and the portal reaches it there (`--analysis-worker-url`); deployed only where `GEECS_ANALYSIS_WORKER_PORT` is set | 192.168.6.22 (the services box, since 2026-11-20) | `<root>/analysis-worker-checkout` | HTTP 8900 (loopback) | systemd `geecs-analysis-worker` | `GET /health` (`ok`, the experiment, the configs folder, active jobs) | [GeecsAnalysisWorker/README.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsAnalysisWorker/README.md) |
| Troubleshoot (GeecsTroubleshoot) — an operator picks what is wrong with a device, an IOC or a scanner; read-only checks run over the other services and a second press posts the result to the operations logbook. Listens on loopback, behind the front door; deployed only where `GEECS_TROUBLESHOOT_PORT` is set | 192.168.6.22 (the services box, since 2026-12-23) | `<root>/troubleshoot-checkout` | HTTP 8950 | systemd `geecs-troubleshoot` | `GET /healthz`; `geecs-troubleshoot check` names each source | [GeecsTroubleshoot/README.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsTroubleshoot/README.md) |
| Troubleshoot's Claude service (GeecsTroubleshoot, optional) — runs the read-only Claude sessions of the case pages; holds the model's key and an ssh key the IOC hosts know, so it has an account of its own (`geecs-troubleshoot-chat`). **Not deployed yet**; the page shows it only where `GEECS_TROUBLESHOOT_CHAT_PORT` is set | the services box (planned) | `/var/lib/geecs-troubleshoot-chat/GEECS-Plugins` | HTTP 8951 (loopback) | systemd `geecs-troubleshoot-chat` | `GET /healthz`; the `Claude` row of `geecs-troubleshoot check` | [GeecsTroubleshoot/README.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsTroubleshoot/README.md#claude-on-a-cases-page) |
| Interlock server (GEECS-Interlocks) — watches device values and external UDP status packets against one configuration and reports SAFE / TRIPPED to Master Control on a TCP stream (report only: Master Control decides what a trip stops); its page shows the verdict and carries Arm and Reload with the operator's name. **Not deployed yet**: the unit exists, deployed only where `GEECS_INTERLOCKS_CONFIG` is set | the services box (planned) | `<root>/interlocks-checkout` | TCP 5001 (Master Control's stream, the GEECS DB's entry), HTTP 8650 (the page), TCP 5002 (the shot gate, when `GEECS_INTERLOCKS_GATE_PORT` is set), the configuration's UDP ports | systemd `geecs-interlocks` (`Type=notify`, watchdog fed by the evaluation loop) | `GET /healthz`; `geecs-interlocks listen <host>:5001` | [GEECS-Interlocks/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-Interlocks/DEPLOYMENT.md) |
| Front door — one TLS reverse proxy naming the web surfaces `https://<name>/<path>` (`/` the Control Room, `/<experiment>/scanner` and `/logbook`, `/portal`, `/config`, `/canopy`); browser URLs use it, server-to-server URLs stay on the ports, and every surface still answers on its own port. Each browser machine trusts the site's CA once, which covers the frame relays too | 192.168.6.22 (the services box, since 2026-11-16) | — (not installed by this repo: the site's own proxy; the GEECS-BELLA sites run geecs-epics' Ansible role `front_door`, host nginx) | HTTPS 443 (by name), HTTP 80 (the CA certificate, else a redirect) | systemd `nginx` | every route fetched by name over TLS (the role's last task) | [Site Profile § A front door](site_profile.md#a-front-door) |
| PVA image gateways (GeecsPvaGateway) | each deployed camera server — the roster is the DB (endpoints hosting the experiment's image devices: 11 for Undulator on 2026-09-04), the deployed set is `config.ini [pva] addr_list` (9); the other 2 hosts are *not deployed* (cameras only nominally, no instance installed) and show as such on the screen and in `scripts/fleet_status.sh` | — (installs from the lab's shared "Active Version" clone on the data share; per host only a baked venv — **the share clone's checked-out commit is the fleet pin**) | pvAccess TCP 5075 / UDP 5076 | NSSM service `GeecsPvaGateway` (auto-start, pull-on-restart) | fleet status Phoebus screen (`deploy/fleet_status_undulator.bob`, generated per experiment by `deploy/gen_fleet_status.py`) | [GeecsPvaGateway/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsPvaGateway/DEPLOYMENT.md) |
| Native EPICS IOCs — migrated devices (cameras, scopes, motors, supplies) serving their own PVs in the experiment's namespace, never through the gateways; listed in the configs repo's `native_devices.yaml` | the IOC hosts (Linux; named in the private geecs-epics repo) | — (images from the `ioc-*` repos; instances in geecs-epics) | CA and PVA, per IOC | per the private repo (containers under systemd) | the device's PVs; its Control Room device page | the private geecs-epics repo's host runbook |
| Live analyses (GeecsLiveAnalysis) — one pythonSoftIOC per analysis, running a GEECS-Analysis recipe on every frame of a device's PVA stream and serving the results as PVs | the device's IOC host | — (the published image, pinned by digest) | the analysis's PVs | the IOC host's compose, with a restart policy | the analysis's frame counters; its Control Room live-analysis page | [GeecsLiveAnalysis/README.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsLiveAnalysis/README.md) |
| Frame relays (GeecsFrameRelay) — one per camera host, serving its cameras' frames to browsers directly over HTTPS, reading a camera's raw stream only while watched, within a per-host budget that reserves the scan writes first (rule 7) and per-camera stream and rate caps; the Control Room's camera pages, loop pages and camera panels read them (`GEECS_CONTROL_ROOM_FRAME_RELAYS` maps a camera to its relay). A browser that does not trust the site's CA (the front door's, which signs the relays too) loads the pages with the **camera images blank** | each camera IOC host | — (the published image, pinned by digest; each host's profile in the private geecs-epics repo) | HTTPS 8890 | the IOC host's compose, with a restart policy | `GET /status` (the budget's terms and total, holds, streams) | [GeecsFrameRelay/README.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsFrameRelay/README.md#deploy) |
| GEECS MySQL DB | 192.168.6.14 | — | 3306 | LabVIEW/GEECS infrastructure (not managed by this repo) | `scripts/lab_status.sh` (a handshake-completing probe — never a bare TCP connect, see below); any `GeecsDb` client connect | — |
| Data share (NAS) | NAS appliance | — | SMB | storage infrastructure (not managed by this repo) | mount visible, scan folders resolvable | — |
| GEECS LabVIEW devices | Windows device hosts | — | GEECS wire protocol (UDP/TCP) | Master Control / device GUIs | device `CONNECTED` PV via the gateway | — |

## Logs and troubleshooting

A systemd unit logs to the journal: `journalctl -u <unit>` on its host (the
Supervision column names the unit). A unit that runs `docker compose`
(Canopy, the archiver) also has its containers' own logs, `docker compose
logs` from the unit's directory, and so do the IOCs, live analyses and
frame relays on the IOC hosts.

When a service is down, its runbook's troubleshooting section:

| Service | Section |
|---|---|
| CA gateway | [DEPLOYMENT.md § 6. Troubleshooting](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCAGateway/DEPLOYMENT.md#6-troubleshooting) |
| Queueserver worker | [qserver/README.md § Troubleshooting](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/qserver/README.md#troubleshooting) |
| Scanner | [When something is wrong](../web_services/scanner.md#when-something-is-wrong) |
| Data Portal | [DEPLOYMENT.md § Troubleshooting](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-DataPortal/DEPLOYMENT.md#troubleshooting) |
| Logbook | [DEPLOYMENT.md § Health and troubleshooting](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsLogbook/deploy/DEPLOYMENT.md#health-and-troubleshooting) |
| Archiver | [DEPLOYMENT.md § 6. Troubleshooting](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsArchiver/DEPLOYMENT.md#6-troubleshooting) |
| Control Room: a camera image blank, a write refused | [When the image is blank](../web_services/control_room.md#when-the-image-is-blank), [When a write is refused](../web_services/control_room.md#when-a-write-is-refused) |

The rest have no section of their own: their health check (the table above)
and the journal are the way in.

!!! warning "Never probe the MySQL port with a bare TCP connect"
    MySQL counts every connection that opens TCP to 3306 and drops without
    completing the handshake against `max_connect_errors` (default 100).
    Past the limit it refuses every connection from that address with
    error 1129 — `Host '…' is blocked because of many connection errors;
    unblock with 'mysqladmin flush-hosts'` — until a DB admin runs
    `FLUSH HOSTS` on the server. The server sees every VPN client as the
    VPN pool's NAT address, so the counter is **shared across everyone on
    VPN**: one `nc` / `/dev/tcp` watch loop blocks the DB for all of them,
    and the block outlives the loop (live incident 2026-09-04: the operator
    console's DB health chip went DOWN for every VPN user). Successful logins reset
    the counter and a refused login is not counted; only connect-and-drop
    is. `scripts/lab_status.sh` therefore probes the DB with
    `scripts/mysql_probe.py` — a bounded, real handshake — and the shared
    `port_open` in `scripts/lib/net_probes.sh` refuses port 3306.
    `1129` in a `GeecsDb` error or a service's journal means the block, not a
    network fault: ask the DB admin for `FLUSH HOSTS` (raising
    `max_connect_errors` server-side is the owner's call). This admonition
    is the one statement of the rule — the probe scripts and the
    `/lab-status` skill point here rather than retelling it.

!!! warning "Never read a whole run on the services box"
    An ad-hoc `run["primary"].read().to_dataframe()` on an image run's
    Tiled composite node (then wrapped as a `read_primary_dataframe`
    helper, since removed), run over ssh on the services host,
    materialised the whole primary stream into pandas — image columns
    included, and the outer product of two camera stacks of different
    shapes — to 14 GB on what was then a 16 GB host:
    the kernel OOM-killed the probe, then the portal, and Tiled stopped
    answering until the probe was killed (2026-09-11, live incident). The
    host runs Tiled, the portal and the queueserver, and an exploratory
    read competes with all of them for the same memory. Read scalar
    columns only (`read_primary_scalars` in GEECS-Data-Utils; the portal's
    run page did the same full read before #836), one shot's frame at a
    time, or run the probe on a client machine over the VPN. When the
    portal is slow or refuses and nothing was deployed: `free -m`,
    `ps -eo pid,rss,unit,args --sort=-rss | head` (a `session-N.scope`
    python far above every unit is the probe) and
    `journalctl -k --since "1 hour ago" | grep -i oom`.

## Experiment instances

A second experiment runs as `<unit>@<Instance>` beside the main units
(gateway, worker + readiness, Tiled writer, scanner, logbook), with its
values in `/etc/geecs/experiments/<Instance>.env` and its state under
`/var/lib/geecs-experiments/<Instance>/` —
[Site Profile](site_profile.md#a-second-experiment-on-the-same-hub) has the
model and the port slots; `deploy/experiment.sh list` shows what is up.
`/fleet-status` lists each instance's units as rows of their own
(`… @<Instance>`) and reads each instance scanner's `/health` for its
manager's readiness, once the host has named the instance and its port.
The units run from the same clones as the main experiment's: the
render-time `GEECS_INSTANCE_CHECKOUT_ROOT` that let the multi-experiment
proof run from clones of its own was dropped from the reference
deployment's `site.env` once the arc was on `master` (2026-11-04).

The reference deployment has one instance, **PulsedWire** — the
pulsed-wire bench, DB experiment **TestStand** (renamed from "Test stand
default" on 2026-11-15), slot 1 — on the
services box (192.168.6.22):

| Unit | Port |
|---|---|
| `geecs-ca-gateway@PulsedWire` | CA **5164** — its own gateway, so a bench client lists `192.168.6.22:5164` in `[epics] ca_addr_list` |
| `geecs-qserver@PulsedWire` | 0MQ control 60715, info 60725; documents 5668 |
| `geecs-scanner@PulsedWire` | HTTP **8310** (`/health` carries `readiness` and `experiment`) |
| `geecs-logbook@PulsedWire` | HTTP **8410** |
| `geecs-tiled-writer@PulsedWire` | — (its spool is under the instance's state dir) |

`geecs-interlocks@<Instance>` is available but not deployed: an instance
in slot *N* serves its stream on 5001+100*N*, its page on 8650+*N* and,
optionally, its shot gate on 5002+100*N*
([GEECS-Interlocks/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-Interlocks/DEPLOYMENT.md)).

Its scans land under `<data root>/TestStand/` (the DB experiment's data
folder, beside the LabVIEW-era TestStand data) and its presets and
profiles under the configs repo's
`scanner_configs/experiments/TestStand/`. The scanner on 8300
knows nothing of it.

## One clone per service

When several services from this monorepo share a host, **each service
family runs from its own clone** of GEECS-Plugins (and installs its own
Poetry env inside it). This is deliberate, not accumulation:

- **A pull for one service must never change the code under another
  running service.** Units run with `Restart=on-failure`: with a shared
  working tree, deploying service A would leave service B one crash
  away from auto-restarting onto code nobody validated for B.
- **Deploy cadence differs per service.** The portal iterates in days;
  the CA gateway is control-room-critical and moves rarely; the worker
  moves only at hardware-verified milestones. Each clone sits pinned at
  its service's last *verified* deploy — a per-service rollback point,
  not drift.
- One deliberate exception, with its own isolation story: the MCP
  server is built from the worker's checkout but installs
  **non-editably into its own baked venv** — a pull never mutates code
  under the running service. (It resolves no configs itself any more:
  it is an HTTP client of the scanner, the portal and the logbook.) The Windows PVA fleet
  inverts the pattern entirely: no per-host clones, one shared
  "Active Version" clone as the fleet pin, baked per-host venvs.
- A linked `git worktree` is **not** a clone: it shares branch refs with
  the clone it hangs off, so a pull in one can move the other's HEAD
  without a checkout (the 2026-09-03 gateway incident). The bootstrap
  refuses to provision from one and `/fleet-status` flags it — see the
  [Site Profile](site_profile.md).
- The clone names are fixed by the [Site Profile](site_profile.md)
  (`gateway-checkout`, `portal-checkout`, `qs-checkout`, `archiver-checkout`,
  `canopy-checkout`, `control-room-checkout`, `configurator-checkout`, `analysis-worker-checkout`,
  `troubleshoot-checkout`,
  `interlocks-checkout`); only the root
  is the site's choice (`GEECS_CHECKOUT_ROOT` — the service account's
  home, or `/opt/geecs`). One clone per service family, wherever it
  lives.

A clone is deployed by `git pull` (or checkout of a pinned ref) +
`poetry install` **with the extras that service needs** (each runbook
names them; e.g. the portal's analysis runs and scan-type plots need
`--extras "analysis render"`) + `systemctl restart <unit>`. Never `git pull` a
clone that isn't the one your service runs from.

### Fresh-host bootstrap

`deploy/bootstrap_host.sh` is the executable form of this list: from one
`site.env` ([Site Profile](site_profile.md)) it creates the per-service
clones, installs each service's Poetry env with its extras inside its
package directory, bakes the MCP venv, renders the service account's
`config.ini` (only if absent), and renders every unit into a staging
directory — all unprivileged and rerunnable — then prints the root steps
(install `site.env` and the units, `daemon-reload`, `enable --now`).

The gotchas it bakes in, collected from live deploys and kept here so
they are not re-learned when the script is read in a hurry:

1. Create the dedicated service account; install everything as that
   account (units run as it; Poetry keys venvs under the invoking user).
   Python 3.11 and `~/.local/bin/poetry` per the runbooks.
2. One clone per service family, named for the service
   (`<root>/<service>-checkout`); per-clone `poetry install` **inside the
   package directory**, with that service's extras.
3. `~/.config/geecs_python_api/config.ini` per the
   [Getting started](../tutorials/getting_started.md) reference — it
   feeds every service (CA address, Tiled URI/key, data-share path,
   qserver address, config-repo paths). The bootstrap renders it from
   `site.env`; the Tiled API key is entered by hand.
4. Non-login shells (plain `ssh host 'cmd'`, systemd) don't have
   `~/.local/bin` on `PATH` — the units carry Poetry's absolute path
   (`GEECS_POETRY`). On the reference host the **service account's**
   login shell does not add it either (`ssh <host> 'bash -lc "command -v
   poetry"'` as that account → not found, 2026-09-13), so a hand-run or
   remote command that must not depend on the account's dotfiles reads
   `GEECS_POETRY` from `site.env` (the logbook runbook shows the form via
   `deploy/site_env_lib.sh`); an interactive session where `poetry`
   resolves can keep using it.
5. A GEECS-Plugins-Configs checkout consumed from the data share is
   typically Windows-authored (CRLF): set `core.autocrlf true` on that
   checkout before pulling from Linux, or every file reads as locally
   modified and pulls abort. Never "fix" the line endings in place —
   LabVIEW consumers read the same files.
6. Share paths carry spaces (`.../Active Version/...`): `site.env`
   quotes them and the rendered units inherit the quoting.
7. Run the runbook's health check before calling a service deployed,
   then `scripts/fleet_status.sh` from a client — every row should read
   systemd / clean clone / matching versions. Update this page's table
   in the same PR.

### Moving the services to another host

The migration *is* the bootstrap: a `site.env` for the new host, the
bootstrap run there, the root steps, then the clients pointed at it.
Nothing about the old box migrates but its recipe, and the old box keeps
running until the new one passes `/fleet-status` — that is what makes
every step reversible. Two shapes, by what follows the worker family:

- **The worker family and the CA gateway move together** (queueserver,
  MCP, portal, logbook, and the gateway: scan mode requires the worker and
  the gateway on one host — `check_gateway_host` in GeecsBluesky refuses a
  scan-mode run otherwise, which is the shape the fleet was in from
  2026-10-30 to 2026-11-15); Tiled and the DB stay where they are. Bring
  the units up on the new host in the order below, verify, then stop them
  on the old box. The new `site.env` carries the gateway's serving
  interface and beacon address. Client side: `[qserver] host` in every
  `config.ini`, the portal's address, OSPREY's MCP profile URL and the
  first `[epics] ca_addr_list` entry change (and every Phoebus settings
  file with the gateway's address); `[tiled] uri` does not.
- **Tiled follows too.** Every client's `[tiled] uri` changes as well.

Either way the gateway runbook says what a gateway move or restart does to
CA clients — monitors reconnect on their own; a routed or VPN Phoebus
display can look stuck until it is reopened
([GeecsCAGateway/DEPLOYMENT.md](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCAGateway/DEPLOYMENT.md)).

Order for the worker family and the gateway, on the new host, in one
window with no scan running:

1. **Redis first, as the runbook's distro unit** (`systemctl enable --now
   redis-server`, [qserver runbook](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsBluesky/qserver/deploy/DEPLOYMENT.md)).
   The launch script's own daemonized Redis is a fallback only: it lives
   in the `geecs-qserver` cgroup and dies with every unit restart, taking
   the queue and history with it. An inactive `redis-server` unit on a
   service host is a finding — `scripts/fleet_status.sh` reports it as the
   `Redis` row, and `deploy/bootstrap_host.sh` prints the package's root
   steps when the unit is not enabled. Do not carry a `dump.rdb` from a
   newer Redis onto an older one; start empty instead (the runbook's
   notes give the RDB-version reason).
2. **`geecs-ca-gateway`** beside the old one (the new `site.env` carries
   its serving interface and beacon; a client sees only the hosts its CA
   list names, so two gateways can overlap). The worker's environment open
   connects to its PVs, so it comes before the worker. The check:
   `cagateway:heartbeat` ticking and `devices_connected` matching the old
   host's (the 2026-11-15 move: 86 against 91, the difference five devices
   disabled in the DB that morning).
3. **`geecs-qserver`** (it pulls in `geecs-qserver-ready`); `qserver
   status` (readiness, not just the port) is the check. Then
   **`geecs-tiled-writer`** beside it — the same clone and env, the spool
   is a local directory of that host; `heartbeat.json` under
   `/var/lib/geecs-tiled-writer` within a few seconds is the check.
4. **`geecs-mcp`** from a venv baked on the new host, then
   **`geecs-data-portal`**, **`geecs-logbook`**.
5. `scripts/fleet_status.sh` from a client pointed at the new host: every
   row systemd, clean clone, matching versions, nothing UNMANAGED. Then
   stop and disable the old box's units, and rewrite this page's table to
   the observed truth in the same PR.

The same order, minus the client changes, is the one that kept each
step reversible on the 2026-09-04 same-box promotion (hand-started
processes → units): queueserver family, MCP, portal, and the gateway
last and only with the owner's go — last because nothing changed hosts
that day. On the 2026-11-15 gateway move it came first, beside the old
one, and the clients were switched after its heartbeat and device count
were checked.

## How the planes connect

The fleet is easiest to reason about as five planes, each with one
transport:

**Control plane — Channel Access.** For devices still on LabVIEW the CA
gateway is the scalar access layer: it subscribes to every enabled GEECS
device over the GEECS wire protocol and serves readbacks plus `:SP`
setpoints as CA PVs. The GEECS MySQL DB feeds it the served set (devices,
variables, limits, types). A device migrated to a native EPICS IOC serves
its own PVs in the same namespace, and clients reach it directly. Either
way, every reader — the scan worker's ophyd-async devices, the scanner's
readback panel, Canopy, the Archiver — sees PVs.

**Display and operator-write plane — Canopy.** Canopy reads the PVs and
gives the Control Room (and the GeecsScreens viewer) live values over
Hare's WebSocket. Every operator write goes through the GEECS module's put
route on Canopy, which checks it (policy, allow list, hazard, run lock,
limits), writes it once and journals it under the operator's name.

**Image plane — pvAccess.** Live camera frames deliberately bypass the
services box: each camera server runs its own PVA gateway serving that
host's LabVIEW cameras (a native camera's IOC serves its own) as NTNDArray PVs (gated subscriptions, latest-wins).
Viewers connect point-to-point; 2 MB frames never transit the control
plane.

**Orchestration plane — the queue.** Scans exist as queue items
submitted to the RE Manager's queue (ZMQ, port 60615). The scanner and
notebooks are peer clients of the same queue API — the MCP server
submits through the scanner's HTTP API, never the queue directly; the
worker executes plans against the PVs and streams
progress on the document (5568) and console-output (60625) ports.

**Data plane — the share plus the catalog.** During a scan, devices
save per-shot files natively to the data share while the worker writes
scan folders, `ScanInfo`, and the exported s-file (written from the run's
own rows at its close — no Tiled round trip); every document of the run
is spooled to a local file on the worker and, at the run's close,
`geecs-tiled-writer` registers it in the Tiled catalog, which is the
queryable index over what was taken (a run appears there ~30 s after it
ends; nothing reads a running run from Tiled). The PVA gateways' file plugin (#806) adds the second image
path: on each camera server the gateway writes one HDF5 frame stack per
camera per scan into the scan folder, driven by the worker over the
areaDetector file-plugin PVs (the camera is a stock ophyd-async
`StandardDetector`; the run's documents reference the stack), alongside
the native files while PNG dual-write lasts; proprietary-format devices
— HASO, scopes — keep native saving.
Analysis reads any of these surfaces: files via the mounted share,
frame stacks via `geecs_data_utils` `scan_stack`, scalars and metadata
via Tiled. The Data Portal is the zero-install reader over the same
surfaces — runs and scalars from the catalog, per-shot files from the
share — for anyone with a browser, and the analysis worker runs a day's
analysis on the portal's request.

## Client configuration in one place

Every client machine points at the fleet through the same file,
`~/.config/geecs_python_api/config.ini` — the CA gateway address
(`[epics] ca_addr_list`), the deployed PVA image-gateway hosts
(`[pva] addr_list`), the Tiled URI and API key (`[tiled]`), the
data-share path (`[Paths] geecs_data`), and the queueserver address
(`[qserver]`). See the
[Getting started](../tutorials/getting_started.md) tutorial for the
canonical reference.
