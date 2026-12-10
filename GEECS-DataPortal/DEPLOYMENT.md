# GEECS Data Portal — deployment runbook

One service, one host: the portal runs on the worker host — the fleet
map (`docs/platform/fleet_map.md`) is the authority on which machine
that is at any given time. On the services box it happens to share a
machine with Tiled and GEECS-MCP, so the ports read `:8000` Tiled,
`:8100` MCP, **`:8200` portal** — but only the portal's own port is
load-bearing; nothing below assumes Tiled is local. Anyone on the lab
network browses to `http://<host>:8200/`.

The portal is **read-only except explicit analysis runs** (see
`CLAUDE.md`): it renders the Tiled catalog and reads per-shot files off
the data share, never creates anything on the scans path, and — only
when started with `--processing-configs` and the `analysis` extra —
runs a ScanAnalysis analyzer on a scan when a user clicks Run on the
Analysis tab. That run writes what ScanAnalysis writes (figures under
`analysis/ScanNNN/`, s-file columns, some analyzers' derived subfolders
inside the scan folder), so **where analysis runs are enabled the share
must be mounted read-write**; a read-only mount makes every run fail —
or, for analyzers that swallow write errors, finish `done` with missing
outputs. Without `--processing-configs` the portal never writes, and a
read-only mount is the right choice on a dedicated viewer host.

A run in flight cannot be interrupted: on `systemctl stop/restart` the
portal refuses new runs, logs the in-flight one, and the process exits
when that run finishes. systemd's default `TimeoutStopSec` (90 s)
would then SIGKILL a long analysis mid-write (s-file merge, HDF5) — set
`TimeoutStopSec=` in the unit to the longest analysis you expect, or
restart between runs.

## Prerequisites

- Ubuntu with **Python 3.11** and **Poetry** on the service account
  (same account and tooling as the other services on the box).
- `~/.config/geecs_python_api/config.ini` with a `[tiled]` section
  (`uri`, `api_key`), read because the unit passes `--tiled` (without it
  the portal lists the share's scan folders alone — the default, for a
  laptop that cannot reach Tiled; a unit installed before `--tiled`
  existed lists folders only until it is re-rendered, which every deploy
  does), and a `[Paths]` section whose
  `geecs_data_local_base_path` points at the mounted data share —
  the same file every GEECS-Plugins package reads.
- The data share mounted at that path (e.g. `/mnt/<share>/data/`) —
  read-write if analysis runs are enabled (above).
- For the Images tab's processing selector and the Analysis tab's
  runs: `poetry install -E analysis` (ScanAnalysis and its closure;
  GEECS-Analysis and GEECS-Schemas are installed either way) and
  `--processing-configs <scan_analysis_configs tree>` on the command
  line. Omit both for a read-only viewer.
- Port **8200** free (`ss -tlnp | grep 8200`).

## Install

The portal runs from its own repo checkout so it can be upgraded
without touching the checkouts other services run from (the
queueserver-worker precedent). Give the checkout a portal-specific
name — on a box that also runs the CA gateway, a checkout named plain
`~/GEECS-Plugins` is likely the *gateway's* running checkout, and this
runbook's Upgrade step must never `git pull` that one. The site
profile fixes the name: `<root>/portal-checkout`, where `<root>` is
`GEECS_CHECKOUT_ROOT` from the host's `site.env`
(`docs/platform/site_profile.md`); paths below use that.

**Run every command in this section as the service account** (the
`User=` of the unit): Poetry keys the project venv under the invoking
user's cache, so an env installed by an admin account is invisible to
the service and the unit crash-loops on an empty env while admin-side
checks pass.

```bash
cd <root>/portal-checkout/GEECS-DataPortal
poetry env use python3.11
poetry install --extras "analysis render"
poetry run playwright install chromium
```

The `render` extra installs Playwright: a scan type's **plot sets** (the
Plot and Images pages' pictures) are drawn by the pages themselves in a
headless Chromium (`geecs_portal.render`), which loads this portal at
its own address (`http://127.0.0.1:8200` on a wildcard bind) and refuses
every request the page makes that is not a read. Its browser is a
download of its own, into the service account's cache
(`~/.cache/ms-playwright`, about 100 MB): `poetry run playwright install
chromium`, as the service account, once per Playwright version (an
upgrade that moves the version says so when a render fails). On a server
install without a desktop the browser's system libraries are missing
once; an administrator installs them with
`sudo $(poetry env info -p)/bin/playwright install-deps chromium`. Without
the extra or the browser, the plot sets are listed in the draft under
*Not posted* with the reason, and the recipes' figures still go.
`--render-browser chrome` uses an installed Google Chrome instead;
`none` turns the drawing off. `deploy/bootstrap_host.sh` downloads the
browser after the portal's install. One render at a time, on the analysis
thread, each set given at most `render.TIMEOUT_SECONDS` (120 s) all in, so
a type of several sets can hold the thread that long per set. The browser
is started per set and closed after it, **inside the unit's memory cap**
(a few hundred MB while it draws, more for a full-resolution Images grid,
and the tiles it asks for fill the portal's own caches, released after the
sets): leave that headroom under `MemoryHigh` on a host that posts plot
sets. The renderer dials the portal at its bind address with no
`--root-path`, and takes that prefix off every request the page makes.

**Deploy order.** A scan type file with `plot_sets` does not load in a
portal older than this (its schema refuses the field, and the type, its
recipes included, drops out of the list). The configurator judges every
commit it fetches with its own GEECS-Schemas, so an older configurator
refuses such a commit pushed to the configs repo ("Extra inputs are not
permitted"), and while it sits on `main` saves on the box that owns the
type's experiment are blocked (another facility's box moves past it).
Deploy both, the portal and the configurator (`git pull` in its checkout,
then restart `geecs-configurator`), before a type with plot sets reaches
the configs repo by any route.

The `analysis` extra installs ScanAnalysis for the Images tab's
**processing selector** (0.13.0+) and the Analysis tab. The feature
needs both the extra and the scan-analysis configs tree on the command
line; the rendered unit supplies the latter from the site profile —

```
--processing-configs "${GEECS_CONFIGS_ROOT}/scan_analysis_configs"
```

(`GEECS_CONFIGS_ROOT` is the configs repo on the data share, quoted
because the lab's share paths contain spaces; systemd substitutes the
quoted `${VAR}` as one argument). The argument is unconditional in the
rendered unit and the bootstrap always installs the extra: there is no
raw-images-only configuration to maintain by hand (a rendered unit is
never edited — a re-render is part of every deploy). A missing or
misconfigured tree logs a startup WARNING naming the path and the
selector hides itself; nothing else changes.

Smoke-test in the foreground before installing the unit:

```bash
poetry run geecs-data-portal --tiled --experiment Undulator
# in another shell:
curl -s http://localhost:8200/health
```

`/health` returns the catalog probe — `ok` requires the Tiled server
reachable with the configured key (with `--tiled`, as the unit runs it;
without it the probe is the scan folders'). Then load a real day page in a
browser and open one run's image gallery (exercises the share mount).

## The Plot tab's settings sets

Two kinds. **Shared sets** (`shared/<name>` on the page) are files in the
configs repo, `scanner_configs/experiments/<experiment>/plot_settings/<name>.yaml`:
the unit reads them from `--configs-root "${GEECS_CONFIGS_ROOT}"`, and
**Save as** shares one through the configurator, a commit to the repo's main
under the viewer's name (the operator tier), which every portal reading the
repo then lists. Save as needs `--configurator-url http://127.0.0.1:<the
configurator's port>` in `GEECS_PORTAL_EXTRA_ARGS` (the configurator as this
process reaches it; deploy the configurator with GEECS-Schemas' `plot_settings`
kind first); without it Save as is refused, saying so. The portal never
writes the configs tree. Sets this host kept before shared sets existed stay
listed under "On this host"; share one by opening it and using Save as onto
its name, once.

**Working copies** are each viewer's own set, saved on every pick and never
committed: a JSON file per viewer — the portal's one durable write outside
the analysis tree. The folder is the service's own state directory: the unit
declares `StateDirectory=geecs-data-portal geecs-data-portal/settings`
and passes `--settings-dir %S/geecs-data-portal/settings`
(`/var/lib/geecs-data-portal/settings`). The unit names the `settings`
folder itself, not only its parent, so systemd creates both when the
service starts and owns them to the service account: the folder exists
from the first start of the rendered unit, before any set is saved, is
the same on every host and is not a `site.env` value. Sets saved in an
older location (the data share's `DataPortal/settings/`, or a checkout's
`user data/DataPortal/settings/`) are copied in by hand, once, after
that first start: `sudo cp <old folder>/*.json
/var/lib/geecs-data-portal/settings/`, then `sudo chown <service
account>: /var/lib/geecs-data-portal/settings/*.json`. The sets are never on the data share and never in the
checkout, so a redeploy or a re-clone leaves them alone; back the
directory up with the host. A portal started by hand, with no
`--settings-dir`, keeps its sets in the user's state folder
(`~/.local/state/geecs-data-portal/settings`, or
`%LOCALAPPDATA%\geecs-data-portal\settings` on Windows).

## systemd unit

`deploy/geecs-data-portal.service` is a **template**: render it from the
host's `site.env` with `deploy/render_units.sh` (or let
`deploy/bootstrap_host.sh` do the whole host), then install the rendered
unit and `enable --now` it — see the
[Site Profile](../docs/platform/site_profile.md). The account, checkout
root, poetry path, experiment, timezone, and the memory ceiling all come
from `site.env`; nothing site-specific is typed into the unit by hand.

**Memory ceiling.** The rendered unit carries `MemoryHigh=` and
`MemoryMax=` from `GEECS_PORTAL_MEMORY_HIGH` / `GEECS_PORTAL_MEMORY_MAX`
(both required; 3G / 4G in the example for a 16 GB host shared with
Tiled, MySQL and the queueserver). Above HIGH systemd throttles and
reclaims the portal; at MAX it kills it and `Restart=on-failure` brings
it back — so a runaway portal evicts itself before the kernel picks a
victim, and the victim is the portal rather than Tiled (#834). The unit
also sets `MemorySwapMax=0`: without it the portal throttled above HIGH
is pushed into swap as well and takes the host's swap with it; it does
not make a runaway reach MAX — a process throttled at HIGH stalls there
with swap off too (**Unresponsive but `active (running)`** below).
Portal analysis runs execute in this process. Since ScanAnalysis 1.38.0
(#1003) a run streams — it holds one running frame per product, not
every processed frame, so a 3600-shot 600×600 camera run needs a few
hundred MB, not ~10 GB — and a recipe's `scan.workers` may spawn a
process pool. Those workers are children of this unit, so they count
inside HIGH/MAX too, and each one imports the analysis stack (a few
hundred MB) before it reads a frame. Size the pool with the ceiling:
set `[analysis] worker_cap` in the service account's `config.ini`
(the default is every core but one — on a 4 GB MAX, two workers is the
honest number), never in a recipe. To change the numbers: edit `site.env`, re-render, `daemon-reload`, restart. For a
quick change without a re-render, `sudo systemctl set-property
geecs-data-portal MemoryMax=6G` writes a persistent drop-in;
`systemctl revert geecs-data-portal` removes it. `systemctl status`
shows the current `Memory:` line against the cap.

**Unresponsive but `active (running)`.** If pages time out while the
unit reports running, check whether the portal is pinned at its memory
line: `systemctl status geecs-data-portal` (`Memory:` at `high:` with
`available: 0B`),
`cat /sys/fs/cgroup/system.slice/geecs-data-portal.service/memory.{current,swap.current}`
and `ps -o stat,wchan:30 -p <MainPID>` — all read-only. A `D` state in
`mem_cgroup_handle_over_high` is the wedge: the process is throttled at
HIGH and never reaches MAX, so nothing kills it and `Restart=` never
fires — with swap on, the excess goes into swap as well (2026-09-25:
3 GB resident plus the host's whole swap); with swap off it stalls at
HIGH just the same (2026-09-29, 2026-10-07). A plain `systemctl restart` then sits in the stop
timeout (`TimeoutStopSec`), because the process cannot page itself back
in to shut down cleanly; skip it with
`sudo systemctl kill -s KILL geecs-data-portal` and the pending restart
proceeds (a healthy portal answers `/` with a 307 to `/day/<today>`). On a
host whose unit predates `MemorySwapMax=0`,
`sudo systemctl set-property geecs-data-portal MemorySwapMax=0` applies
it without a re-render. Every wedge so far was an Analysis-tab run of a
large stack in this process; the runs now stream and release their memory
and the ceiling and swap settings above were changed for it (#1004,
#1056, #1059). Before calling residual memory a leak, compare the
cgroup's `memory.stat` `anon` against `file`: `file` is the reclaimable
page cache of the stacks read. (Observed 2026-09-25, live incident;
recurred 2026-09-29 and 2026-10-07.)

Verify:

```bash
systemctl status geecs-data-portal
curl -s http://localhost:8200/health
journalctl -u geecs-data-portal -n 20
```

## Behind a reverse proxy (OSPREY panels, etc.)

The portal is prefix-agnostic: mount it under any path and every link,
form, image, `/api` fetch, and redirect carries the prefix. Configure
the proxy to **strip the prefix and name it** in `X-Forwarded-Prefix`
(the Grafana/JupyterHub convention) — nginx example:

```
location /portal/ {
    proxy_pass http://<worker-host>:8200/;
    proxy_set_header X-Forwarded-Prefix /portal;
    proxy_set_header Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
}
```

`Host` must stay the browser's (with its port): the portal's redirects
are built from it, and nginx's default — the upstream's address — sends
the browser to `<worker-host>:8200` after a trailing-slash redirect.
`X-Forwarded-Proto` is trusted only from `FORWARDED_ALLOW_IPS`.

The header is per-request and needs no portal-side config; any mount
name works, including ones that collide with portal route heads
(`/run`, `/api`, …). Malformed header values (not root-absolute, `//`,
whitespace, query/fragment characters) are ignored rather than
propagated into page links.

Two proxy shapes, one setting each — they are **not interchangeable**
(the rule lives in `geecs_web_theme.web`'s middleware docstring):

- **Prefix-stripping** (the nginx block above; Caddy `handle_path`):
  forwards `/run/…` and sends the header. **No flag** — remove
  `--root-path` when switching to the header: uvicorn prepends it to
  every request and the header's middleware prepends the prefix again,
  so every page 404s (`/portal/portal/…`; reproduced 2026-11-20).
- **Prefix-stripping without the header**: start the service with
  `geecs-data-portal --root-path /portal`. The flag goes to
  `uvicorn.run`, which adds the prefix back to every request, so the
  portal answers `/run/…` and `/theme/…` and 404s `/portal/…`
  (verified with uvicorn 0.52.4, 2026-11-16; this page said the
  opposite before, which held for `FastAPI(root_path=…)`, the logbook's
  and the scanner's shape). A prefix-preserving proxy has no setting
  here: make it strip and send the header.

The header does not override the flag here: never set both. A proxy that
does **not** strip the prefix must not send the header either (the
symptom of either misconfiguration is loud: every page 404s).

For a panel health LED, probe `GET /health` — 200 always (the JSON
`ok` field reports the catalog probe, so a down Tiled shows as a
degraded catalog, not a dead portal).

## Upgrade

```bash
cd <root>/portal-checkout && git pull      # the portal's clone only — never another service's
cd GEECS-DataPortal && poetry install --extras "analysis render"
sudo systemctl restart geecs-data-portal
```

**Do the three in one go.** The package is installed editable, so the
running portal reads the pulled templates and static files at once, under
its old code: until the restart a page whose template changed can answer
500. The logbook runs from the same clone the same way
(`GeecsLogbook/`, its own environment and unit), so a pull is a deploy of
both: install and restart both. On a services host,
`deploy/bootstrap_host.sh <site.env> --only portal,logbook` does the two
installs and renders both units; run it straight after the pull, install
the units it staged, and restart.

When the unit template changed (`git diff` on
`deploy/geecs-data-portal.service`), re-render and reinstall it before the
restart. A unit from before the settings sets moved has no
`--settings-dir`: the portal then saves them in the service account's own
state folder (`~/.local/state/geecs-data-portal/settings`), not the unit's.

Name **both** extras on every install: `poetry install --extras` removes the
optional packages of every extra it is not given, so an install with
`analysis` alone uninstalls Playwright. (Drop `analysis` only on a
deployment that deliberately runs without the processing selector, and
`render` on one that posts no scan type's plot sets.)

## Testing a branch beside the deployed instance

A UI change (a confirmation step, a progress badge) is clicked in a
browser against real scans before it merges, without touching the
deployed unit: a second portal on another port runs the branch's sources
against the same Tiled catalog and share and a copy of the configs tree.
About five minutes, no deploy (proven 2026-09-29, PR #1028).

1. Sources: `rsync -a --delete --exclude __pycache__` each changed
   package's *source directory* (`GEECS-DataPortal/geecs_portal`,
   `GEECS-Data-Utils/geecs_data_utils`, `ScanAnalysis/scan_analysis`, …)
   from the branch to `/tmp/<name>/pr/<Package>/<package>/` on the host —
   a few MB, seconds. (`--info=progress2` is not in macOS's stock rsync;
   plain `-a`.)
2. Configs: `/etc/geecs/site.env` cannot be `source`d (its
   `GEECS_PORTAL_EXTRA_ARGS` line is unquoted and multi-word), so grep the
   keys — `ROOT=$(grep '^GEECS_CONFIGS_ROOT=' /etc/geecs/site.env | cut -d= -f2- | tr -d '"')`
   — then `mkdir -p /tmp/<name>/configs && cp -r "$ROOT/scan_analysis_configs" /tmp/<name>/configs/`
   (the directory first: on a fresh `/tmp/<name>`, `cp -r` would otherwise
   make `configs` the copy itself and step 4's path would not exist) and
   drop any new recipe into the copy. The Tiled URI and the data root
   are not read from the environment: the bootstrap renders them into the
   service account's `~/.config/geecs_python_api/config.ini` and the
   portal reads that file, so run the instance as that account, or with
   `HOME` set to its home as the unit does (`Environment=HOME=`). Read
   `TZ` from `site.env` the same way and export it.
3. Interpreter: the deployed env's python (`poetry env info -p` from
   `<root>/portal-checkout/GEECS-DataPortal`; poetry is not on a
   non-login ssh `PATH`, so call it by its full path).
4. Launch from a **neutral cwd** (`cd /tmp/<name>`):
   `PYTHONPATH=<the pr directories, the portal's first> <python> -m
   geecs_portal --host 0.0.0.0 --port 8201 --experiment <Experiment>
   --processing-configs /tmp/<name>/configs/scan_analysis_configs
   --logbook-url <the deployed logbook>`. `python -m`
   puts the cwd first on `sys.path`: launched from the checkout, the
   deployed `geecs_portal` shadows the branch's (health OK, new keys
   missing) — `python -c "import geecs_portal; print(geecs_portal.__file__)"`
   from the same cwd tells.
5. Keep the ssh session open for the instance's life (`nohup` and
   `setsid` did not survive the session closing); stop it with
   `pkill -f "[p]ort 8201"` (the bracket keeps the pattern from matching
   the shell running it).
6. Check from a client: `curl http://<host>:8201/health`,
   `/api/run/jump/<day>?prefer=<scan>` for the run uid, then the browser
   on `/run/<uid>?tab=analysis`. The deployed `:8200` unit is untouched
   throughout.

A file copied from the share with `cp -R` gets a fresh mtime: a copied
`.himg` looks young to the compaction age guard for a minute.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `/health` reports a catalog error | Tiled down, or `[tiled]` uri/api_key wrong — `curl http://<tiled-host>:8000/api/v1/` |
| Day pages load, images 404 | share not mounted (or moved) at `geecs_data_local_base_path`; a 404 on one shot with others fine is the exact-match rule working (that device missed the shot) |
| Slow day listings | measure `list_runs` against the catalog first — the fix is a portal-side cache, not a schema change |
| Unit crash-loops at start | `status` shows **217/USER** — the installed unit is a pre-profile file (or a copy from an old staging run) with the generic `User=`; the clone it came from predates the templated units — pull it forward, re-render with `deploy/render_units.sh`, reinstall (site profile page). Wrong absolute Poetry path in `ExecStart` (`status` shows 203/EXEC); env installed by a different account than `User=` (empty venv — reinstall as the service account); or port 8200 already taken. A down Tiled does **not** exit the service — that shows up as the `/health` row above |
| Plot tab: **Copy plot to clipboard downloads a PNG instead** | The portal is served over plain `http://`, and every browser gates clipboard *image* writes on a secure context, so `navigator.clipboard` does not exist on the page — the button says so in its tooltip and its note, and degrades to the 2× download. No page-side workaround exists (the legacy `execCommand` copy carries text only). To get a real bitmap copy, reach the portal from a secure origin — see **Clipboard copy and the secure-context rule** below |
| Pages time out or refuse while the unit is `active (running)` | the process is wedged at its memory ceiling — **Unresponsive but `active (running)`** under the systemd unit above: read the cgroup counters, then `systemctl kill -s KILL` (a plain restart hangs in the stop timeout) |
| Evening scans 404 (or resolve oddly) while daytime scans work | host timezone differs from the scanner hosts' — daily folders are named by the scanner's local date. `site.env` sets `TZ`; keep it matching the lab's zone |

The fleet-map page (`docs/platform/fleet_map.md`) carries the
service's row — host, port, health check — and must be updated in the
same PR when this deployment moves or changes.

## Getting a plot out of the Plot tab

Two buttons on the plot's modebar, and they are not interchangeable.

**Send plot to this scan's log entry** is the one that works on the
deployed portal. The browser hands the PNG to the portal and the portal
calls the logbook's own API server-to-server, so nothing depends on the
page's origin and the logbook needs no CORS headers. It requires an
**absolute** `--logbook-url` (`http://<host>:8400`): the portal has to
dial the logbook itself, and a path-shaped base (`/log`) describes the
browser's front door, not an address this process can reach. With a path
base the run page still links to the logbook, but the send button is
hidden — `GET /api/run/{uid}` reports this as `logbook_send`.

That one URL serves **both** audiences, so it must be reachable from the
portal process *and* from operators' browsers. `http://localhost:8400`
satisfies the send gate on a single-host deployment and passes every
test, then hands every operator a dead scan-card link and a dead "open
the entry" button after a successful send. Name the host.

**Copy plot to clipboard** only works when the page is a *secure
context* — `https://`, or a `localhost` host. Browsers expose the
clipboard-image API nowhere else, so on the plain-HTTP deployment
`navigator.clipboard` does not exist, the button's tooltip says it will
download, and it downloads the 2× PNG. There is no page-side workaround:
the legacy `execCommand("copy")` path carries text only.

## The logbook link (`--logbook-url`)

The logbook is **its own service** (GeecsLogbook 0.10.0: unit
`geecs-logbook`, port 8400, entries in `/var/lib/geecs-logbook`; runbook
`GeecsLogbook/deploy/DEPLOYMENT.md`). The portal no longer mounts it —
`/log` on the portal's port is nobody's route — and knows it only as a
URL: `--logbook-url` is the logbook's base, and the run page links each
scan to its card there (`<base>/day/YYYY-MM-DD#ScanNNN`; `GET
/api/run/{uid}` carries the same URL as `logbook`). An absolute URL
(`http://<host>:8400`) is used as given; a path (`/log`, once the fleet's
front door routes it to the logbook) is same-origin and carries the
portal's own proxy prefix. Without the flag there is no link. Set it on
the host through `GEECS_PORTAL_EXTRA_ARGS` in `site.env`.

**Behind a front door that serves the logbook on its own path**
(`https://<name>/<experiment>/logbook`, not under the portal's prefix),
the browser and this process reach the logbook at different addresses:
keep `--logbook-url` the address the portal dials
(`http://127.0.0.1:8400`) and add `--logbook-browser-url
https://<name>/<experiment>/logbook` (absolute: a path would be taken as
the portal's own origin and prefix, and is refused at start). Every link
the page or a send reply hands out uses the browser URL; the send still posts to
`--logbook-url`, so the portal never has to resolve the front door's
name or trust its certificate. The link is
built for runs of `--experiment` alone: the logbook serves one
experiment's share and scan numbers restart per experiment.

Since portal 0.28.0 the same flag also enables **sending a plot** to a
scan's entry (`POST /api/run/{uid}/logbook`, the Plot tab's modebar) —
the portal's third write verb, and the only one that leaves this
process. Sending needs the absolute form of the URL, for the reason in
§ Getting a plot out of the Plot tab. The portal writes as whoever the
browser named, and the logbook's 20 MiB attachment cap applies (the
portal refuses over 8 MiB first, with its own message).

**Upgrading a host that ran `--scan-log`** (portal 0.22–0.26): the flag
and the `log` extra are gone, so the old `GEECS_PORTAL_EXTRA_ARGS` value
fails argument parsing at start — replace `--scan-log` with `--logbook-url
…` in `site.env`, re-render the unit, and move the entries out of
`/var/lib/geecs-data-portal` per the logbook runbook **before** starting
the portal on the new unit (the unit's `StateDirectory` is that folder
again, for the Plot tab's settings sets under `settings/`; the logbook's
files have no place in it).


## The analysis documents: edited in the configurator

The portal writes no configs. The Analysis tab's **edit** opens a recipe or a
`.himg` job in the configurator's embedded editor (groups: its **configurator ↗** link) when
`GEECS_PORTAL_EXTRA_ARGS` carries `--configurator-browser-url
http://<this host>:<the configurator's port>` (the configurator as the browser
reaches it; the configurator then lists this portal's origin in
`GEECS_CONFIGURATOR_CORS_ORIGINS`); without it there is no edit button. The
save is the configurator's (the operator as git author, its tier, its dry
run), and that dry run is this portal's `/api/analysis/validate`, reached at
`GEECS_CONFIGURATOR_PORTAL_URL` (`GeecsConfigurator/DEPLOYMENT.md`). The old
`--config-editor` and `--config-editor-read-only` flags are gone: a site.env
still carrying either fails argument parsing at start, so drop them from
`GEECS_PORTAL_EXTRA_ARGS` before the portal restarts on this version.
