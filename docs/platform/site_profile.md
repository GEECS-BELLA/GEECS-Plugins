# Site Profile

What changes when this fleet is deployed somewhere else, and where each
of those values lives. The [Fleet Map](fleet_map.md) is the *intended*
picture of one deployment; this page is the contract that lets the same
fleet be stood up on a new box, on a different network, or at a
different GEECS facility without forking any file in the repository.

!!! note "Reference deployment"
    HTU/Undulator on the services box (the DB on the central lab server;
    the CA gateway joined the box on 2026-11-15) is the worked example
    throughout the docs. Its
    values appear in runbooks and templates only as **examples** — the
    rule below is what makes that safe.

## The rule: one home per facility value

A facility value — experiment name, gateway address, serving interface,
timezone, data-share mount, configs-repo path, service account, checkout
root — lives in exactly one of two places. Committed files may carry it
only as an example or a placeholder.

| Side | Home | Who reads it |
|---|---|---|
| **Client** | `~/.config/geecs_python_api/config.ini` — `[Experiment]`, `[Paths]`, `[epics] ca_addr_list`, `[scan_mode] client_ip` (only when the devices know the worker host by another address than the one the gateway's sets leave from), `[pva] addr_list` / `file_plugin_addr_list`, `[Paths] geecs_tiled_host_data_base_path` (only when the Tiled host mounts the data share elsewhere than the worker — the writer's Parquet tables are registered by the Tiled host's path), `[look]` (`inventory`, `ssh_user`; the read-only GEECS-MCP), `[tiled]` (`uri`, `api_key`), `[qserver]`, `[mcp]`, `[archiver] url` (only where the site runs an Archiver Appliance), `[Paths] data_root_experiment` (only where one experiment's `Y{YYYY}` folders sit directly in the data root), `[analysis] worker_cap` (reference: [Getting started](../tutorials/getting_started.md)) | every Python client and every service process; `scripts/lab_status.sh`, `scripts/fleet_status.sh` |
| **Host** | `/etc/geecs/site.env` — one file per service host, from [`deploy/site.env.example`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/deploy/site.env.example) | every systemd unit (`EnvironmentFile=`), `deploy/render_units.sh`, `deploy/bootstrap_host.sh` |

On a service host `site.env` is the root: the bootstrap renders the
service account's `config.ini` *from* it on a fresh host, and on an
existing host prints the diff between the file and the rendered form so
a stale config is seen and reconciled by hand (the file is never
overwritten — it also holds the hand-entered Tiled key). Client machines
keep their own `config.ini` exactly as before.

The vendor programs the analysis core runs out of process — Kane's
FROG.dll and Imagine Optic's WaveKit — are configured on the **client**
side of that table, as `[Paths] frog_*` and `[Paths] wavekit_*` keys of
the analysis host's `config.ini` (the Data Portal's service account): the
SDK's location on the software share, the Windows Python that runs it,
the sensor-configuration directory, and the launcher that runs it under
Wine (`env WINEDEBUG=-all wine`, with `WINEPREFIX=<dir>` when the host
wants a prefix of its own). The prefix is the host's choice, named once
in that launcher and nowhere in the repository; `geecs-wavekit-doctor`
creates it and its engine directory. The keys
are listed with the others in [Getting started](../tutorials/getting_started.md);
the WaveKit install is the [HASO runbook](../analysis/haso.md).

What is **not** a site value: the fleet's port numbers. The fleet map
fixes them (CA 5064, Tiled 8000, portal 8200, MCP 8100, logbook 8400,
queueserver 60615/60625/5568, PVA 5075/5076, archiver 17665) and every
client assumes them. Nor are the units' state directories
(`/var/lib/geecs-logbook` for the entries, `/var/lib/geecs-tiled-writer`
for the Tiled spool, `/var/lib/geecs-archiver` for the appliance's
configuration store): the same
path on every host, declared by `StateDirectory=` in the units — the
spool's is also set explicitly as `GEECS_TILED_WRITER_STATE` in the three
units that share it (queueserver, writer, scanner), never in `site.env`.

## What `site.env` carries

Two kinds of keys, documented line by line in the example file:

- **Runtime values** — exported into every service process by systemd.
  The variable *names* are the ones the services and EPICS actually
  read (`GEECS_EXPERIMENT`, `QS_EXPERIMENT`, `EPICS_CA_ADDR_LIST`,
  `EPICS_CA_AUTO_ADDR_LIST`, `EPICS_CAS_INTF_ADDR_LIST`,
  `EPICS_CAS_BEACON_ADDR_LIST`, `TZ`, `GEECS_QS_DOC_ADDR`,
  `GEECS_CONFIGS_ROOT` for the portal's analyzer configs), so nothing is
  re-mapped. To check what a unit gets: `systemctl show <unit> -p
  EnvironmentFiles` names the file, `cat /etc/geecs/site.env` shows the
  values (`systemctl show-environment` is the *manager's* environment and
  never reflects an `EnvironmentFile=`).  One runtime key is optional
  and absent from the example on purpose: `QS_CONTROL_ADDR`
  (`tcp://host:60615`) points `geecs-qserver-ready` at a manager that
  is not on loopback; the readiness unit reads only this key for its
  address, never the client `config.ini`.
- **Install-time values** — the service account and its home, the
  checkout root, the absolute poetry path, the repo URL, the Tiled URI,
  the queueserver host, the PVA image fleet and its file-plugin boxes
  (`GEECS_PVA_ADDR_LIST`, `GEECS_PVA_FILE_PLUGIN_ADDR_LIST` → the
  rendered `[pva]` section, from which `geecs_bluesky` exports
  `EPICS_PVA_ADDR_LIST` at import), the data-share mount, the
  configs-repo path, the portal's memory ceiling
  (`GEECS_PORTAL_MEMORY_HIGH` / `GEECS_PORTAL_MEMORY_MAX`, rendered into
  the unit's `MemoryHigh=` / `MemoryMax=` — resource directives take no
  variables either), and the archiver's address and data root
  (`GEECS_ARCHIVER_HOST` → `appliances.xml` and the rendered `[archiver]
  url`; `GEECS_ARCHIVER_DATA_ROOT` → the compose bind mounts; both filled
  by `GeecsArchiver/deploy/render_conf.sh`, the package's own renderer for
  its non-unit conf, which the bootstrap calls). `GEECS_ARCHIVER_JAVA_OPTS`
  is a runtime key of the archiver alone: `docker compose` reads it from the
  unit's environment at start; so are the `GEECS_CANOPY_*` keys
  (GeecsCanopy's bind, port, front-door prefix and DB switch). One Canopy
  value is not in the recipe: `GEECS_CANOPY_SCREENS_DIR`, the built
  GeecsScreens bundle Canopy serves at `/screens/`, is set by hand on the
  host where the bundle is served (GeecsCanopy's `DEPLOYMENT.md`
  § "Optional operator-screen bundle"). The `GEECS_CONTROL_ROOM_*` keys are
  read by that process itself at start. The `GEECS_INTERLOCKS_*` keys are
  GEECS-Interlocks' `DEPLOYMENT.md`'s.  These fill the unit templates' placeholders and
  the rendered `config.ini`; they are harmless in the process
  environment.
- **Secrets are never site values.** `site.env` is installed world-readable,
  so a password or an API key has a file of its own beside it, mode 0600 and
  owned by the service account: `/etc/geecs/canopy/secrets.env` for
  GeecsCanopy (its `secrets.env.example` lists the keys, placeholders only),
  read by the containers through `env_file:`, and
  `/etc/geecs/control-room/secrets.env` for GeecsControlRoom's display read
  key (`GEECS_CONTROL_ROOM_READ_KEY`), the unit's second `EnvironmentFile=`;
  never interpolated into a unit or a compose file. The configurator's
  GitHub App key is the same kind of file, `/etc/geecs/configurator/github-app.pem`
  (mode 0600), named by `GEECS_CONFIGURATOR_GITHUB_APP_KEY_FILE`.

Syntax is systemd `EnvironmentFile=` syntax, which is stricter than
shell: `KEY=VALUE` per line, comments **only on their own lines** (a
trailing `# comment` becomes part of the value), quote values with
spaces, no expansion.

## The systemd gotcha that shapes the unit templates

systemd expands `${VAR}` from `EnvironmentFile=` **only in command
arguments**. It does not expand in `WorkingDirectory=`, `User=`,
`Environment=` lines, or the executable path (the first token of
`ExecStart=`). So every unit template has two kinds of holes:

| Hole | Filled | Examples |
|---|---|---|
| `@PLACEHOLDER@` | at render time, by `deploy/render_units.sh` (one `sed`) | `@SERVICE_USER@`, `@SERVICE_HOME@`, `@CHECKOUT_ROOT@`, `@POETRY@`, `@SITE_ENV@`, `@PORTAL_MEMORY_HIGH@`, `@PORTAL_MEMORY_MAX@`; the instance templates' `@EXPERIMENTS_DIR@` (`GEECS_EXPERIMENTS_DIR`, default `/etc/geecs/experiments`) and `@INSTANCE_CHECKOUT_ROOT@` (`GEECS_INSTANCE_CHECKOUT_ROOT`, default `GEECS_CHECKOUT_ROOT`) |
| `${VARIABLE}` | at start, by systemd from `site.env` | `--experiment ${GEECS_EXPERIMENT}`, `--doc-addr ${GEECS_QS_DOC_ADDR}`, `--processing-configs "${GEECS_CONFIGS_ROOT}/scan_analysis_configs"` (quoted: substituted as one argument, spaces survive) |
| `$VARIABLE` (unbraced) | at start, by systemd from `site.env` | `$GEECS_PORTAL_EXTRA_ARGS`, `$GEECS_LOGBOOK_EXTRA_ARGS` — split on whitespace into several arguments; unset adds nothing. For optional flag lists only (the portal's `--logbook-url`, `--logbook-browser-url` and `--configurator-browser-url`) |

Values that services read from the environment directly (the EPICS
addressing, `TZ`, `QS_EXPERIMENT`) need no hole at all — `EnvironmentFile=`
delivers them.

## Checkout layout

`<checkout root>/<service>-checkout/` — one clone per service family:

| Clone | Services | Why |
|---|---|---|
| `gateway-checkout` | CA gateway | control-room-critical, moves rarely |
| `portal-checkout` | Data Portal **and** the logbook (its own unit and poetry env inside `GeecsLogbook/`) | iterates in days; the two web viewers ship together — a pull is a deploy of both, so restart both |
| `archiver-checkout` | the Archiver Appliance's `geecs-archiver` CLI and its conf templates | the appliance itself is upstream's container: `geecs-archiver.service` runs `docker compose` from `/etc/geecs/archiver` and never reads the clone, so its uptime does not depend on a checkout; the clone is where onboarding runs and the conf is rendered from |
| `canopy-checkout` | Canopy (`geecs-canopy`): the derived image's build context and `render_conf.sh` | the unit runs `docker compose` from `/etc/geecs/canopy`, like the archiver; a pull changes nothing until `dc build` and a restart |
| `control-room-checkout` | the Control Room and the screens (`geecs-control-room`) | the surface that writes to devices (through the module on Canopy): it never moves with the portal's pulls |
| `configurator-checkout` | the configurator (`geecs-configurator`) | it commits to the configs repo and owns the live checkout the other services read (below): it never moves with another service's pull |
| `interlocks-checkout` | the interlock server (`geecs-interlocks`), deployed only where `GEECS_INTERLOCKS_CONFIG` is set | it reports to Master Control: it never moves with another service's pull |
| `analysis-worker-checkout` | the analysis worker (`geecs-analysis-worker`), deployed only where `GEECS_ANALYSIS_WORKER_PORT` is set; `GEECS_ANALYSIS_WORKER_TASKS` is how many tasks it runs at once (default 1), within `[analysis] worker_cap` | it runs a day's analysis, so the code it runs never moves with the portal's pull. The portal's Analysis tab runs ScanAnalysis from `portal-checkout`: pull the two together when a batch and a single run must agree |
| `troubleshoot-checkout` | Troubleshoot (`geecs-troubleshoot`), deployed only where `GEECS_TROUBLESHOOT_PORT` is set | it must answer while another service is being moved |
| `qs-checkout` | queueserver worker **and** the Tiled writer (`geecs-tiled-writer`: the same package, `GeecsBluesky`, the same poetry env — the consumer half of the worker's document spool); also the MCP server's install source and the web scanner's (`geecs-scanner`, a client of the plan surface this checkout defines) | the MCP bakes a non-editable venv (`<root>/geecs-mcp-venv`) from it so a pull never mutates code under the running server; the writer shares the worker's env on purpose (one spool line format, one env — a pull there is a deploy of both, so restart both) |

The root is the site's choice (`GEECS_CHECKOUT_ROOT`): the service
account's home costs no sudo; `/opt/geecs` is the same layout with one
`chown`. The rule and its reasons are in the fleet map's
[one clone per service](fleet_map.md#one-clone-per-service) section. The
configs repo (`GEECS-Plugins-Configs`) is **not** cloned per service: it
is data, read at runtime. Before the configurator's switch,
`GEECS_CONFIGS_ROOT` points at the share's clone, the one LabVIEW reads
too. After it, the Linux services read the configurator's live checkout
(`<STATE_DIR>/live`, accepted commits of main only), and the configurator
fast-forwards the share's clone for LabVIEW, read-only for everyone else
([Switching the configs root](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md#switching-the-configs-root)).

**A clone means a clone, not a `git worktree`.** A linked worktree shares
its object store *and its branch refs* with the clone it was made from.
If the same branch ends up checked out in both — git allows that only
via `--ignore-other-worktrees` or `--force`, which is how the 2026-09-03
state arose (`qs-checkout` was a worktree of the gateway's clone, both
on `master`) — a `git pull` in one moves the other's HEAD with no
checkout, and that service runs an older tree than its HEAD claims. The
bootstrap detects a linked worktree (or an unreadable `.git`), warns,
and **skips every stage for the services that clone hosts** (no env, no
unit, no `enable` line), ending with the warning again. Replace it in a
maintenance window: stop its services, `git -C <main clone> worktree
remove --force <dir>` (or move it aside and `git -C <main clone>
worktree prune`), rerun `deploy/bootstrap_host.sh` — it clones and
installs — then start the services. `/fleet-status` flags a worktree on
every run (`WORKTREE of <clone>` in the row's notes).

## Standing up a host

```bash
# as the service account, on the new host: the worker's clone is the one
# you run the bootstrap from (it is one of the clones the bootstrap owns —
# never make another, unmanaged clone just to hold the script)
git clone https://github.com/GEECS-BELLA/GEECS-Plugins.git <root>/qs-checkout && cd <root>/qs-checkout
cp deploy/site.env.example ~/site.env && $EDITOR ~/site.env
deploy/bootstrap_host.sh ~/site.env          # clones, envs, config.ini, staged units — no sudo
# then the root lines it prints: site.env → /etc/geecs, units → /etc/systemd/system, enable
scripts/fleet_status.sh                      # from any client: every row systemd / clean / matching
```

`bootstrap_host.sh` is idempotent: rerun it after editing `site.env` or
after a clone appears; it fetches existing clones but never moves their
HEAD (a pull is a deploy — do it per service, deliberately, then restart
that unit). Each unit is rendered from **its own service's clone**, so a
unit always matches the code it runs even when the clones sit at
different pins; re-rendering a unit is part of that service's deploy.
The script itself, and the list of services it knows, are the clone's
you run it from: run it from a clone at least as new as the service
being staged (an older clone answers `--only: unknown service` for a
service added since, and without `--only` never stages it). A pull of an
editable install is half a deploy until the restart (the running process
reads the new templates under its old code), so pull, bootstrap, install
the staged units and restart in one go. A
clone pinned *before* the templated units exist has no template to
render: the render refuses it by name ("not a site-profile template")
rather than passing the old hand-edit unit through — pull that clone
forward first. The fleet map's bootstrap gotchas (poetry off the service account's
`PATH`, CRLF on the share-mounted configs checkout, quoting share paths
with spaces) are baked into the scripts and the example file.

What the bootstrap does **not** do for `canopy` and `control-room`, in this
order (each step lives in its runbook; this list only points there):

- fill `/etc/geecs/canopy/secrets.env` ([Canopy §3](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md#3-keys)) and the
  Control Room's read-key file `/etc/geecs/control-room/secrets.env` ([its Deploy](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsControlRoom/README.md#deploy));
- create the read-only GEECS DB user and type its URL line into Canopy's
  secrets file ([§4](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md#4-the-geecs-db-transitional)): a facility's own DB
  is a different URL, no code;
- `dc build` and `alembic upgrade head` ([§2](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md#2-first-install));
- mint the module's Squirrel key ([§2](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md#2-first-install), [§3a](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md#3a-the-device-module-geecs));
- enable `geecs-canopy`, then `geecs-control-room` ([§2](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md#2-first-install));
- `squirrel-sync`, `--check` first ([§3a](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md#3a-the-device-module-geecs)).

The bootstrap installs the configurator read-only (over
`GEECS_CONFIGS_ROOT`) once `GEECS_CONFIGURATOR_PORT` is set. Its commit
path is manual, in this order (the org's GitHub App, ruleset, `validate`
check and `CODEOWNERS` come first, once per org: [Once per org](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md#once-per-org)):

- install this box's own App key under `/etc/geecs/configurator`
  ([Once per services box](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md#once-per-services-box), step 1);
- set the commit-path and ownership keys in `site.env`
  (`GEECS_CONFIGURATOR_EXPERIMENTS` / `_ANALYSIS_FOLDERS`, the box's own
  committer e-mail; the same section, step 2);
- set `GEECS_CONFIGURATOR_SHARE_CLONE` **before the first start with the
  commit path on** (`STATE_DIR` set; step 4),
  then install, render and start (step 5);
- run the trial on a throwaway branch before the box commits to main
  (step 6);
- switch the Linux services' configs root to the live checkout
  ([Switching the configs root](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md#switching-the-configs-root)).

## A second experiment on the same hub

A second experiment is an **instance**: its own CA gateway, queueserver
worker (+ readiness), Tiled writer, scanner and logbook, beside the main
experiment's units and never instead of them. Tiled, the Data Portal
(`?experiment=`), the archiver and Canopy stay shared.

- **Its values have one home**: `/etc/geecs/experiments/<Instance>.env`
  (keys and the port scheme in `deploy/experiments.env.example`), read by
  the `<unit>@.service` templates *after* `site.env`, so it overrides the
  site for that instance only. `<Instance>` is a slug; the DB experiment
  it serves (`GEECS_EXPERIMENT`) may differ from it, and it is the name the
  scan folders, the configs folder, the logbook and the configurator's
  scanner-URL key (`Exp=url`) use. **An experiment's name carries no
  spaces**: letters, digits, `_`, `.` and `-` only. `experiment.sh up` and the
  configurator's `GEECS_CONFIGURATOR_EXPERIMENTS` refuse any other; a DB
  experiment named otherwise is renamed in the DB first.
- **Ports come from a slot** `N` (1..9; the main experiment is slot 0, the
  stock ports): CA `5064+100N`, 0MQ `60615+100N` / `60625+100N`, documents
  `5567+100N` / `5568+100N`, scanner `8300+10N`, logbook `8400+10N`.
- **One verb, as root**: `sudo deploy/experiment.sh up <Instance>
  --db-experiment '<DB name>' --address <this host> --broadcast <its
  broadcast>` (code steps as the service account) writes the file,
  renders the six units (all or none), warns about devices enabled in more
  than one live experiment (`geecs_core.db.overlap`, read-only), scaffolds
  the configs folder when absent, and enables `<unit>@<Instance>`; `down`
  stops them and keeps file, state, configs and data; `list` shows them.
- **Clients reach its gateway** by adding `<host>:<CA port>` to their CA
  address list (and the site's, for the archiver and Canopy).
- **Collisions are refused before anything is cloned, installed or
  enabled.** `up` refuses:
  - the main experiment (by DB name or instance name) while its plain
    worker or gateway units run on this host;
  - a second running instance of the same DB experiment;
  - a slot whose ports are taken (TCP, plus the CA port's UDP), unless the
    instance itself already holds them.

  These checks see this host only; a plain family on another host is the
  operator's to rule out.
- All six instance units are poetry-run processes. An instance unit that
  ever runs a container instead needs `stop_grace_period` in compose and
  `SuccessExitStatus=143` on the unit (the archiver's #1219 pattern).
  Without them a stop is a SIGKILL that reads as a failure.
- `GEECS_INSTANCE_CHECKOUT_ROOT` (render-time) lets instances run from
  clones of their own. It exists for the multi-experiment proof, while the
  arc's code is not yet on the main clones' ref — a **transitional
  exception**: once promoted, one clone serves every experiment and the key
  is dropped from `site.env` (done on the reference deployment 2026-11-04;
  the render-time key stays available for the next proof).

### Moving an experiment from plain units to an instance

The main experiment's units are plain (`geecs-qserver.service`, …). Moving it
onto `<unit>@<Name>` is the maintainer's run, between scans, in this order so
two copies of the worker or the logbook never run at once:

1. Drain the queue; `systemctl disable --now` the plain units of the family
   being moved (manager + readiness, Tiled writer, scanner, logbook).
2. Move their state into the instance's tree:
   `/var/lib/geecs-tiled-writer` → `/var/lib/geecs-experiments/<Name>/engine`
   (spool, `scan_mode.json`), `/var/lib/geecs-scanner` → `…/scanner`,
   `/var/lib/geecs-logbook` → `…/logbook` (the notes store). The plan list
   is regenerated at the first environment open.
3. If clients must not change, write `/etc/geecs/experiments/<Name>.env` by
   hand before the first `up`: start from the example, then set
   `GEECS_INSTANCE_SLOT=0`, the stock ports (5064, 60615/60625, 5567/5568,
   8300, 8400) and `QS_REDIS_PREFIX=qs_default` (the plain manager's queue
   and history, the stock prefix). Then run `sudo deploy/experiment.sh up
   <Name>` **without** the creation flags; it reuses the file. `list`, then
   a `count`.
4. Only then delete the plain unit files.

A gateway moved onto the hub as an instance is a **client** change: each
client's `config.ini` `[epics] ca_addr_list` (and the site's
`EPICS_CA_ADDR_LIST`, and Phoebus settings) names the hub's `host:port`.
Scan mode needs the worker and the gateway on one host
(`check_gateway_host`); a per-experiment gateway instance on the hub is
what satisfies it for a worker that runs there.

## A front door

A front door gives the services box's web surfaces names instead of
`http://<address>:<port>`. It is one reverse proxy on the box holding
:443 with TLS, which routes by path, for example:

| Path | Service |
|---|---|
| `/` | Control Room (8700) |
| `/<experiment>/scanner`, `/<experiment>/logbook` | that experiment's scanner and logbook (its slot's ports) |
| `/portal`, `/config`, `/canopy` | the portal (8200), the configurator (8800), Canopy (8600) |
| `/troubleshoot` | Troubleshoot (8950) |

`<experiment>` is the experiment's name in lowercase. Nothing in this
repository installs the proxy. A site provides it, and the GEECS-BELLA
sites run geecs-epics' Ansible role `front_door` (its
Ansible runbook, "Front door": the internal CA, the
certificates, DNS, a new facility's checklist; trusting the CA on each
browser machine is its workstation runbook, `runbooks/workstation.md` in
its docs). The same CA signs the
camera hosts' frame relays, so one trust per machine covers both. This
section is what the GEECS services need from any proxy, and what changes
in `site.env` when one arrives.

**What the proxy must do**

- **Strip each prefix** before forwarding, and name it in
  `X-Forwarded-Prefix`: every GEECS FastAPI surface builds its links from
  that header (`geecs_web_theme.web`).
- **Canopy is stripped too.** `GEECS_CANOPY_ROOT_PATH=/canopy` makes
  uvicorn's `--root-path` add the prefix back, so it expects the request
  *without* it: behind `--root-path /canopy`, `/docs` answers and
  `/canopy/docs` is a 404.
- **No `--root-path` on a GEECS surface behind a proxy that sends the
  header** — remove it when switching to the header. The flags are not
  one shape: the portal's, the Control Room's and the configurator's go
  to `uvicorn.run`, which prepends the prefix to every request, and the
  header's middleware then prepends it again (`/portal/portal/…`, every
  page a 404). The logbook's and the scanner's go to
  `FastAPI(root_path=…)`, where the header does override the flag, but
  that flag is for a proxy that keeps the prefix
  (`geecs_web_theme.web`'s middleware docstring). Verified with uvicorn
  0.52.4, 2026-11-16 and 2026-11-20.
- **Keep the browser's `Host`**, port included when it is not 443:
  the surfaces build their redirects and absolute links from `Host`,
  and nothing here reads `X-Forwarded-Host`. Caddy keeps it by default;
  nginx sends the upstream's (`127.0.0.1:8200`) unless told
  `proxy_set_header Host $http_host;`, and a trailing-slash redirect then
  sends the browser to `https://127.0.0.1:8200/portal/…` (reproduced
  2026-11-20).
- **Pass WebSocket upgrades** (`Upgrade`, `Connection`, HTTP/1.1):
  Hare's `/canopy/hare/v1/ws/pvs` is one.
- **Send `X-Forwarded-Proto`**, and let uvicorn trust it from the
  proxy's address. uvicorn trusts only `FORWARDED_ALLOW_IPS`
  (default `127.0.0.1`). A service the proxy reaches on the lab address
  rather than loopback, such as the configurator bound to the lab interface, needs
  that address listed. Otherwise its redirects say `http://`.

**What changes in `site.env`**

Each service URL is either a **browser** URL (a link or a page the
operator's browser opens) or a **server** URL (one process calling
another). Browser URLs move to the name. Server URLs stay on the
services' own addresses, so no process has to trust the front door's
certificate and no call depends on the proxy.

| Key | Kind | Without a front door | With one |
|---|---|---|---|
| portal `--logbook-url` (`GEECS_PORTAL_EXTRA_ARGS`) | server (the plot send), and the link base when there is no browser URL | `http://<host>:8400` | unchanged |
| portal `--logbook-browser-url` | browser | omitted | `https://<name>/<experiment>/logbook` (absolute) |
| portal `--configurator-browser-url` | browser | `http://<host>:8800` | `https://<name>/config` |
| scanner `--portal-url` (`GEECS_SCANNER_EXTRA_ARGS`) | browser | `http://<host>:8200` | `https://<name>/portal` |
| scanner `--configurator-url` | server | `http://<configurator bind>:8800` | unchanged |
| scanner `--configurator-browser-url` | browser | `http://<host>:8800` | `https://<name>/config` |
| scanner `--control-room-browser-url` | browser | `http://<host>:8700` | `https://<name>` |
| `GEECS_CONFIGURATOR_CONTROL_ROOM_URL` | browser | `http://<host>:8700` | `https://<name>` |
| `GEECS_TROUBLESHOOT_BROWSER_URL` | browser | `http://<host>:8950` | `https://<name>/troubleshoot` |
| `GEECS_TROUBLESHOOT_LOGBOOK_BROWSER_URLS` | browser | `<Experiment>=http://<host>:8400` | `<Experiment>=https://<name>/<experiment>/logbook` |
| `GEECS_CONTROL_ROOM_CANOPY_URL` | server | `http://127.0.0.1:8600` (no prefix: `--root-path` adds it) | unchanged |
| `GEECS_CONTROL_ROOM_CANOPY_BROWSER_URL` | browser | `http://<host>:8600` | `https://<name>/canopy` |
| `GEECS_CONTROL_ROOM_SCANNER_URL` | server | `http://127.0.0.1:8300` | unchanged |
| `GEECS_CONTROL_ROOM_SCANNER_BROWSER_URL` | browser | `http://<host>:8300` | `https://<name>/<experiment>/scanner` |
| `GEECS_CONTROL_ROOM_PORTAL_URL`, `_LOGBOOK_URL`, `_CONFIG_EDITOR_URL` | browser | `http://<host>:<port>` | `https://<name>/portal`, `/<experiment>/logbook`, `/config` |
| `GEECS_CONTROL_ROOM_TROUBLESHOOT_URL` (the Restart links) | browser | `http://<host>:<port>` | `https://<name>/troubleshoot` |
| `GEECS_CONTROL_ROOM_TRANSPORT_URL` (the home's **Transport** link) | browser | `http://<host>:8600/screens/transport.html` | `https://<name>/canopy/screens/transport.html` |
| `GEECS_CONFIGURATOR_SCANNER_URL`, `_PORTAL_URL` | server | loopback | unchanged |
| `GEECS_SURFACES` (the top bar's page menu, every surface) | browser | `Label=http://<host>:<port>` entries, `;`-separated | the same labels at `https://<name>/…` |
| `GEECS_CONFIGURATOR_CORS_ORIGINS` | browser origins | the scanner's and the portal's `http://<host>:<port>` | unchanged: through the proxy the embedded editor is same-origin and needs no entry, and a scanner or portal still opened on its port loads the editor from the name cross-origin, so keep those port origins while the ports are used |
| `GEECS_CANOPY_ROOT_PATH` | | empty | `/canopy` |
| `FORWARDED_ALLOW_IPS` | | absent (uvicorn's `127.0.0.1`) | `127.0.0.1,<the address the proxy dials>` |
| config.ini `[mcp]` URLs | server | `http://<host>:<port>` | unchanged |

**The order.** First, the proxy answers every path but `/canopy` by
name; the old `<host>:<port>` addresses keep working throughout. Then,
between scans, edit `site.env` (a dated backup first) and restart:

1. Canopy, then add the `/canopy` route (it 404s until Canopy runs with
   its root path);
2. the Control Room, whose browser URL for Canopy is now that route;
3. the portal, each scanner (`geecs-scanner`, `geecs-scanner@<Instance>`)
   and the configurator;
4. the logbooks and the interlocks pages (each `@<Instance>` too), for
   `GEECS_SURFACES` alone: the proxy reaches them on loopback, which
   uvicorn trusts already.

The queueservers keep running. Check that each surface's cross-links (the
Control Room's home, a portal run page's "log ↗", the scanner's portal
link, the top bar's page menu) carry the name.

**A new experiment** behind a front door: `deploy/experiment.sh up` prints
its two routes. Add them to the proxy, and the instance's scanner inherits
the site's scanner flags. An `--interlocks-url` among them is the main
experiment's interlock server, which the instance's scanner refuses: give the
instance its own `GEECS_SCANNER_EXTRA_ARGS`, naming its own server or none and
repeating the site's other flags (the key replaces the site's whole value).

## Onboarding a second facility

1. Copy `deploy/site.env.example`; change every value; keep every key —
   except the three `GEECS_ARCHIVER_*` keys, which a site without an
   Archiver Appliance deletes (the bootstrap then skips the archiver).
2. Give every client machine a `config.ini` per
   [Getting started](../tutorials/getting_started.md) with that
   facility's experiment, gateway address, Tiled URI, queueserver host,
   and data path.
3. Run the bootstrap on the service host; do the root steps, then the
   manual steps for Canopy, the Control Room and the configurator
   ([Standing up a host](#standing-up-a-host)).
4. The configurator: the org's GitHub App is shared, and the new box gets
   its own private key. Set `GEECS_CONFIGURATOR_EXPERIMENTS` and
   `GEECS_CONFIGURATOR_ANALYSIS_FOLDERS` to this facility's own, and give the
   box its own committer e-mail; add the facility's folders to the configs
   repo's `CODEOWNERS`; keep analysis recipe stems unique across facilities;
   run the per-box trial before the box commits to main
   ([The rule: a box owns its experiments](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md#the-rule-a-box-owns-its-experiments),
   [Once per org](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md#once-per-org),
   [Once per services box](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsConfigurator/DEPLOYMENT.md#once-per-services-box)).
5. Names for the web surfaces, when the site wants them: the proxy and
   its certificates first, then `site.env` ([A front door](#a-front-door)).
   Every surface works on its own port until then.
6. Experiment-specific *code* (analyzers, scan-database filters) follows
   the existing per-experiment package pattern
   (`analyzers/<Experiment>/`), not this profile.
7. The first real second site will find a value this page missed. Add
   it to `site.env.example` and here in the same PR — that is the
   contract growing, not breaking.

## Decided, and deferred deliberately

Settled while the profile was built (2026-09), so nobody re-litigates
it by accident: `site.env` lives at `/etc/geecs/site.env` and the units
are **system** units. A user-scope variant (`~/.config/geecs/site.env`,
`systemctl --user`) would avoid root entirely but survives neither a
reboot without lingering nor a change of login user; the root steps are
the few lines the bootstrap prints.

Deferred, on purpose, until something forces them:

- **Containers.** Only the HTTP-shaped services (portal, MCP, Tiled) are
  candidates, and only if a host migration proves painful; `site.env` is
  exactly what a compose file would consume, so nothing here is wasted.
  The CA gateway, the PVA gateways, and the queueserver stay on bare
  systemd with host networking (EPICS UDP, the GEECS wire protocol, SMB
  mounts) — and there is nobody to run a container platform. **The one
  exception (2026-10-02): the Archiver Appliance** runs as upstream's
  official image under `geecs-archiver.service` — Docker Engine and the
  compose plugin from Ubuntu's packages (never Docker Desktop), one unit,
  host networking, the image tag pinned in the repo; "platform" here is
  one package and one unit, and the bootstrap checks for it. The reason:
  upstream's image is its documented, CI-built artifact with Tomcat and the
  JDK pinned, so an upgrade is a tag bump, while the native path would make
  the JVM and Tomcat ours to maintain (Ubuntu's packages lack the Tomcat it
  needs). The deployed shape is `GeecsArchiver/DEPLOYMENT.md` § 1.
- **Passwordless sudo for deploys.** A `sudoers.d` rule letting the
  service account run `systemctl {daemon-reload,restart,start,stop}
  geecs-*` would remove the owner's step from routine restarts. Worth it
  on a dedicated services box; the owner's decision, not a phase.

## Keeping the repository honest

- Root `CLAUDE.md` carries this as a cross-package invariant; `/land`'s
  scope check flags a diff that adds a lab literal (`192.168.`,
  `Undulator`, a service home path, a timezone) anywhere but a docstring,
  an example block, or an `analyzers/<Experiment>/` package.
- The runbooks describe *how to render and install*, not values to
  type. When one needs a concrete value it says "from `site.env`".
- `/fleet-status` is the acceptance test: after any host change, every
  row reads systemd, a clean clone, and matching installed/pyproject
  versions.
