# GeecsCAGateway — Deployment

How the gateway is launched, where it currently runs, how clients point at it,
how to check it is alive, and what the production shape should become. The PV
semantics clients rely on are in `PV_CONTRACT.md`; design rationale is in
`DESIGN.md`.

---

## 1. Launching the gateway

```bash
cd GeecsCAGateway
poetry install                     # caproto + pydantic + mysql-connector; no ophyd/bluesky
poetry run python -m geecs_ca_gateway --experiment Undulator
```

(`geecs-ca-gateway` is also installed as a console script — same entry point.)

Actual CLI flags (`geecs_ca_gateway/__main__.py`):

| Flag | Default | Meaning |
|---|---|---|
| `--experiment NAME` | *required* | GEECS experiment name; also the PV namespace prefix |
| `--all-variables` | off | Expose every device variable, not just the `get='yes'` monitoring set |
| `--no-settable` | off | Do *not* add settable (control-surface) variables to the subscribed set |
| `--include-disabled` | off | Include devices not `enabled` in the experiment |
| `--derived-channels PATH` | configs-repo convention if present | Load a geecs-schemas YAML/JSON derived-channel overlay and expose computed read-only numeric PVs |
| `--show-missing` | off | Keep the transport's "missing variable(s)" notices (quiet by default — subscribed-but-idle variables are normal for monitoring) |
| `--set-timeout SECONDS` | `600` | Ceiling on waiting for a device's *executed* reply to a `:SP` put that converges (a positive DB tolerance; `PV_CONTRACT.md` §2, #906). Must stay above every CA client's own put wait; the 1.5 s command-ACK budget is separate and fixed. Per-host override: append it to the unit's `ExecStart` |
| `--plain-set-timeout SECONDS` | `120` | The same ceiling for every other `:SP` put (no DB tolerance: applied and answered at once). Short so a lost reply holds that device's sets for two minutes, not the long ceiling; keep it above every client's wait for such a set — GeecsBluesky's `CaMotor` waits 90 s for a catalog-only motor (`kind: motor`, no DB tolerance) |
| `--log-level LEVEL` | `INFO` | Python logging level |

Startup is fault-tolerant per device: unreachable devices are not fatal (their
PVs sit INVALID and reconnect automatically), a device whose UDP bind fails is
skipped loudly (readbacks still stream; its `:SP` puts raise), and a device
whose DB spec cannot be built is skipped with a warning. See
`PV_CONTRACT.md` §7.

### Config resolution

The gateway reads no config file of its own. Everything comes from:

1. **`~/.config/geecs_python_api/config.ini`** — `[Paths] geecs_data` points at
   the GEECS user-data directory (the same file every GEECS-Plugins package
   reads).
2. **`{geecs_data}/Configurations.INI`** — `[Database]` section
   (`ipaddress`, `port`, `name`, `user`, `password`) for the MySQL connection.
3. **The GEECS database** — the source of truth for the served set: devices,
   endpoints, variables, types, units, limits, settability. On a DB change,
   restart the gateway (this matches the existing master-GUI reboot pattern;
   hot reload is a later nicety).

Optional derived readbacks come from a schema-validated overlay file in the
configs repo. By convention, the gateway auto-loads:

```text
GEECS-Plugins-Configs/
  scanner_configs/
    experiments/
      <Experiment>/
        gateway/
          derived_channels.yaml
```

The file is not a replacement for the DB; it only adds computed numeric PVs on
top of the DB-backed raw device set. Same-device inputs are computed from one
coherent source frame:

```yaml
schema_version: 1
derived_channels:
  - device: TargetChamberPressure
    variable: Pressure
    expression: "10**(v - 6)"
    inputs:
      - symbol: v
        device: U_VacuumGauge
        variable: "AI_mean.Channel 0"
    egu: Torr
    precision: 6
    description: "Convectron pressure from U_VacuumGauge analog input 0"
```

Cross-device derived PVs use latest-value semantics and must declare
`stale_after`. The gateway recomputes when any input updates, and the status
loop marks the output `INVALID/UDF` if any input is missing or stale even when
all sources go quiet. These are advisory software-status PVs, not hard safety
interlocks:

```yaml
schema_version: 1
derived_channels:
  - device: LaserPermit
    variable: OK
    expression: "pressure < 1e-5 and ready > 0"
    inputs:
      - symbol: pressure
        device: TargetChamberPressure
        variable: Pressure
      - symbol: ready
        device: Amp4Shutter
        variable: Ready
    stale_after: 2.0
    description: "Latest-value advisory status for laser shots"
```

The configs repo root is resolved the same way as scanner configs:
`GEECS_SCANNER_CONFIG_DIR` may point directly at
`scanner_configs/experiments`, `GEECS_PLUGINS_CONFIGS` may point at the
configs repo root, or `~/.config/geecs_python_api/config.ini`
`[Paths] scanner_config_root_path` may point at the configs repo root. If the
conventional file is absent, the gateway starts normally with no derived PVs.
Use `--derived-channels /path/to/file.yaml` only to override the convention.

For the systemd service, keep a checked-out configs repo on the gateway host
and ensure one of those resolution paths is configured; then a normal restart
reloads both the DB-backed raw PVs and the derived overlay.

MySQL access uses the pure-Python connector (`use_pure=True`) — the C extension
has crashed silently on the lab Windows machines.

### Experiment selection and `subscribed_only` semantics

The default served set is the experiment's **per-shot monitoring subset**: each
enabled device's `get='yes'` variables from `expt_device_variable` (~377 PVs
for Undulator instead of the ~8600-variable firehose), **plus** each of those
devices' settable variables (the *control surface* — camera
`save`/`localsavingpath`, magnet setpoints — which clients need for writes
regardless of what is monitored; disable with `--no-settable`).

A device with **zero** `get='yes'` variables is *not* dropped: it keeps its
settable variables (an empty monitoring list is not "no PVs"), so the `:SP`
control surface of a device nobody logs per shot still exists. A device that
would expose nothing at all (nothing subscribed, nothing settable) is skipped
entirely — no idle TCP/UDP connections. Config building costs three batched
DB queries total (endpoints, variable metadata, get-list), not per-device
lookups, so startup is quick even for 100+ device experiments. The rule
itself lives in `geecs_core.db.served_set` (shared with the archiver and the
Bluesky namespace): get-list names match case-insensitively, non-scalar
variables are never served, and the first qualifying DB row per name wins.

### Network scoping

Which subnet the CA server serves/beacons on is controlled by the standard
EPICS server env vars, set in the deployment environment:

```bash
export EPICS_CAS_INTF_ADDR_LIST="192.168.6.22"     # serve only on the lab interface
export EPICS_CAS_BEACON_ADDR_LIST="192.168.6.255"  # beacon to the lab subnet
```

Serving CA only on the intended subnet is the write-safety residual from
`DESIGN.md` — value limits are enforced at both layers (gateway `DBR_CTRL`
drive limits + the GEECS device-side backstop, `PV_CONTRACT.md` §2), but
there is no CA-level auth.

---

## 2. Current dev deployment — and its risks

The gateway runs on the services box, **192.168.6.22**, since 2026-11-15,
beside the worker-side services and Tiled, which moved there on 2026-10-30
(`docs/platform/fleet_map.md`). The GEECS MySQL database, which the gateway
reads at startup, stays on the central lab server **192.168.6.14**. Until
the move the gateway ran there beside the database; the first three risks
below were that arrangement's, kept as the record of why it moved, the
fourth spans both hosts, and the last is the box's own:

- **Single point of failure, with the DB (until 2026-11-15).** One host
  outage took down device PVs (Bluesky scans, Phoebus displays) *and* the
  experiment DB at once — and with the DB, every device-configuration read
  the gateway and the scanner make. Nothing else in the lab restored either
  of them automatically.
- **Resource contention (until 2026-11-15).** MySQL and the gateway's
  asyncio loop shared CPU/RAM/disk I/O. The gateway is light (~100
  updates/s), but a runaway query degraded both together.
- **Upgrade coupling (until 2026-11-15).** An OS upgrade or reboot for
  either service was downtime for both, and Python/library upgrades on a
  shared host risk cross-breaking environments — the one of the three that
  still holds on the box: keep each service in its own venv/poetry env.
- **Storage growth.** MySQL grows slowly; logs grow steadily. The gateway
  itself is stateless (everything rebuilds from the DB at startup) — it needs
  no storage beyond logs. Tiled's growth with every scan is the services
  box's concern: its catalog and metadata database live on that host's local
  disk, never on the data share (SQLite over SMB/NFS is a corruption
  lottery), and the scan tables and stacks it serves stay on the share —
  `GeecsBluesky/TILED_SETUP.md` has the layout.
- **One box (since 2026-11-15).** On the services box the gateway shares
  the host with the worker, Tiled, the archiver and every web surface: one
  outage stops every scan-side service at once, and Tiled's write bursts and
  the archiver's JVM share the gateway's CPU and disk. Accepted with eyes
  open: the box is sized for it and is configuration-managed, watched and
  backed up nightly, none of which the central server was (the facility
  repo's services-box runbook has the figures); a gateway elsewhere bought no resilience, since without the worker
  nothing scans; and scan mode requires the worker and the gateway on one
  host in any case (`check_gateway_host`, GeecsBluesky — the constraint the
  2026-10-30 split violated for scan-mode runs). What is worth keeping off
  the box is a watcher of it.

---

## 3. Client-side recipe — new-client onboarding

Everything a fresh client machine (lab network or VPN) needs, in the order a
new user wants it: raw PV access first, then the shared config file, then
Tiled readback. Battle-tested on the Windows control machines and over
routed VPN (live sessions since 2026-07-06).

**A client needs nothing from GEECS-Plugins.** That is the whole point of
the gateway: GEECS is consumed as standard EPICS PVs and standard Tiled
HTTP, so the monorepo is only required on machines that *submit scans*:

| Task | What you install | From this repo |
|---|---|---|
| Read / write PVs | any CA client — `pip install caproto`, pyepics, EPICS base `caget`, Phoebus | nothing |
| Live displays | Phoebus (point `EPICS_CA_ADDR_LIST` at the gateway) | nothing |
| Read scan data | `pip install "tiled[client]"` + the API key | nothing |
| Submit scans | the GEECS Scanner page (`:8300` on the worker host) / `geecs_bluesky.qs_client` | a browser / repo checkout + poetry |

### First contact — PVs with nothing but a CA client

No repo checkout and no config file required; any Channel Access client
works. The caproto CLI tools are the lightest install:

```bash
python -m venv ca && source ca/bin/activate
pip install caproto

export EPICS_CA_ADDR_LIST=192.168.6.22   # directed name search — routes over VPN
export EPICS_CA_AUTO_ADDR_LIST=NO        # don't also broadcast on your local subnet

caproto-get undulator:cagateway:version undulator:cagateway:uptime
caproto-monitor undulator:cagateway:heartbeat   # ticks every 5 s; Ctrl-C to stop
```

```powershell
# PowerShell equivalent (same shell that runs the client)
$env:EPICS_CA_ADDR_LIST = "192.168.6.22"
$env:EPICS_CA_AUTO_ADDR_LIST = "NO"
caproto-get undulator:cagateway:version
```

If the heartbeat ticks, you are connected — continue with the §4 smoke tests
to poke real device PVs.

PV names are `experiment:device:variable` with every component lowercased
from the GEECS names, and each settable variable additionally exposes
`…:SP` for writes — the normative naming/typing/alarm contract is
`PV_CONTRACT.md`. The served set is the experiment's `get='yes'` monitoring
subset plus each device's settable control surface (§1), so a variable
visible in GEECS Master Control is usually reachable here under its
lowercased name.

**Always write with put-completion** (`caput -c`, caproto-put's default,
aioca `wait=True`, ophyd-async `set()`). A fire-and-forget write returns
before anything is checked or forwarded, so any rejected set *looks*
successful to that client. Rejections come in two layers
(`PV_CONTRACT.md` §2/§7): out-of-DB-range values fail at the CA layer
itself (`:SP` PVs serve and enforce the DB span as `DBR_CTRL` drive
limits — visible to put-completion writers and the gateway log only),
while *device-side* failures (interlocks, local mode, device limits the
DB doesn't express) additionally stamp the `:SP` PV with a
`WRITE`/`INVALID` alarm and record their message on
`experiment:device:last_set_error` (read with `caget -S`).

**Off-subnet (VPN) notes.** CA name search with an explicit address list is
*directed unicast* UDP, which routes over VPN — this is why the recipe above
works off-subnet. Server *beacons* ride UDP broadcast and do **not** cross
routed paths, so a long-lived display (Phoebus) that was searching while the
gateway was down can look stuck for minutes after the gateway returns;
restart the display (§5). The Python stack issues fresh searches per polling
cycle and recovers on its own. Keep `EPICS_CA_AUTO_ADDR_LIST=NO` — a
broadcast on your home/VPN subnet finds nothing and is never what you want.

### Point the Python stack at the gateway

Preferred — the shared GEECS config file, so the gateway host lives with the
other infrastructure addresses instead of in every shell:

```ini
# ~/.config/geecs_python_api/config.ini
[epics]
ca_addr_list = 192.168.6.22
# ca_auto_addr_list = NO    # optional; defaults to NO when applied from here
```

`geecs_bluesky` applies this **at package import** (before any CA library
loads — libca reads the env when its context is created): it sets
`EPICS_CA_ADDR_LIST` from `ca_addr_list`, and `EPICS_CA_AUTO_ADDR_LIST`
(default `NO` — a directed address list plus broadcast is rarely intended).

**An exported `EPICS_CA_ADDR_LIST` always wins** over the config value
(`os.environ.setdefault` semantics) — so a shell override for testing behaves
as expected, and a stale export can silently shadow the config: check the env
first when name resolution misbehaves.

### Running scans (dev branch)

The Scanner-GUI backend toggle formerly documented here
(`GEECS_USE_BLUESKY`, `GEECS_BLUESKY_ACQUISITION_MODE`) is **gone on
`dev`**: the Bluesky/CA path is the only engine, the legacy Scanner GUI is
un-launchable, and acquisition mode is declared per scan in the
`ScanRequest` itself (`acquisition: free_run | strict`) rather than by
environment variable — a request declares intent. Scans are submitted from
the **GEECS Scanner** web page (`GeecsScanner`) or headless through the
queue client (`geecs_bluesky.qs_client`).

### Tiled — reading scan data back

Every Bluesky scan's documents (start/stop metadata plus the per-shot
scalar event table) land in the Tiled catalog on the services box,
`http://192.168.6.22:8000`. Client needs: `pip install "tiled[client]"`
and the API key — ask the gateway operator; the key is deliberately not in
this public repo.

```ini
# ~/.config/geecs_python_api/config.ini — the scanner reads this same section
[tiled]
uri = http://192.168.6.22:8000
api_key = <ask>
```

```python
from tiled.client import from_uri

c = from_uri("http://192.168.6.22:8000", api_key="<key>")
run = c.values().last()        # most recent scan
run.metadata["start"]          # scan number, device list, mode, applied defaults…
from geecs_data_utils.tiled_catalog import read_primary_scalars
df = read_primary_scalars(run["primary"])   # per-shot scalar table
```

(Never `run["primary"].read()` on a run with camera data: under the
deployed Tiled's composite-container layout it downloads every camera
stack and per-frame attribute array and `.to_dataframe()` outer-joins
their dimensions — a two-camera run took the worker host down, #834.
`read_primary_scalars` reads the `internal` table part only, which is how
the repo's own readers get the per-shot table.)

A generic web catalog browser is served at `http://192.168.6.22:8000/ui`
(first visit: `/ui?api_key=<key>` — the server moves the key into a cookie
and strips the URL). `GeecsBluesky/TILED_SETUP.md` is the canonical Tiled
reference — the client recipe as well as server-side state and upgrade
notes; if this quickstart and that file ever disagree, trust that file.
The scan-shaped browsing workflow (day → Scan NNN → plot columns) is
the Data Portal's.

### Windows notes

- **The caRepeater PATH warning is benign.** On first CA use you may see
  `Unable to spawn caRepeater` / caRepeater-not-in-PATH. The executable ships
  *inside* the `epicscorelibs` wheel (which `aioca` bundles — no system EPICS
  install exists to put it on PATH). Everything works without the repeater
  when a single CA client runs per host; to silence the warning, add its
  directory to PATH. Locate it with:

  ```powershell
  poetry run python -c "import pathlib, epicscorelibs; print(next(pathlib.Path(epicscorelibs.__file__).parent.rglob('caRepeater*')))"
  ```

- **Firewall rules** — Channel Access uses:

  | Port | Protocol | Purpose |
  |---|---|---|
  | 5064 | UDP | name-resolution search (client → gateway) |
  | 5064 | TCP | circuit: data, monitors, puts |
  | 5065 | UDP | server beacons |

  Client machines need outbound UDP+TCP 5064 to the gateway host (and UDP 5065
  inbound for beacons, though clients work without them). Windows Defender
  prompts on first use — allow for the lab (private) network profile.

- **Reachability check** (TCP side only — `Test-NetConnection` cannot probe
  UDP, so name resolution can still fail with this green):

  ```powershell
  Test-NetConnection 192.168.6.22 -Port 5064
  ```

---

## 4. Smoke tests — "is it alive?"

Copy-pasteable, using the caproto CLI tools. Run them from the gateway's own
environment (`poetry run` from `GeecsCAGateway/`) or from any client venv
with `caproto` installed (§3 first-contact recipe — drop the `poetry run`
prefix); plain `caget`/`caput` from EPICS base work identically. Substitute
your experiment/device.

```bash
# 1. Gateway process up and serving? (heartbeat ticks every 5 s)
poetry run caproto-get undulator:cagateway:version undulator:cagateway:uptime
poetry run caproto-monitor undulator:cagateway:heartbeat   # Ctrl-C after a couple of ticks

# 2. Is a given device live behind it?
poetry run caproto-get undulator:u_s1h:connected           # → Connected
poetry run caproto-get undulator:cagateway:devices_connected

# 3. Readback streaming? (should tick with the device's ~1–5 Hz stream)
poetry run caproto-monitor undulator:u_s1h:current

# 3b. Derived readback loaded from the configs repo? (example: target chamber)
poetry run caproto-get -a undulator:targetchamberpressure:pressure

# 4. Write path (pick a harmless settable variable; put-completion = GEECS
#    convergence, so this blocks until the device converges)
poetry run caproto-get undulator:u_s1h:current             # note the value
poetry run caproto-put undulator:u_s1h:current:SP <same value>
```

Interpretation:

- Step 1 fails → gateway down, or name resolution broken
  (`EPICS_CA_ADDR_LIST`, firewall — §3).
- Step 2 shows `Disconnected` / MAJOR → gateway fine, that device off or
  unreachable; readbacks are stale (INVALID) until it returns.
- Step 3 silent but step 2 `Connected` → the variable simply isn't streaming
  right now (analysis off, idle scope) — normal for a monitoring gateway.
- Step 4 raises → see `PV_CONTRACT.md` §7 (a put failure is a *GEECS* set
  failure or a startup UDP-bind skip, reported honestly).

No `python -m geecs_ca_gateway.smoke` helper is shipped: a useful one needs a
CA client dependency and network-timeout handling that don't fit in a
hermetically-testable ~60 lines, and the four commands above cover the need.
(Offline, `python -m geecs_ca_gateway.demo` remains the self-checking
no-hardware smoke test.)

---

## 5. Target production shape

### Two facilities, two stacks (decided 2026-07-10)

BELLA runs two facilities on two independent Linux centers, each hosting
its own MySQL with the identical schema. The deployment decision: **one
gateway + Tiled stack per facility machine — separate deployments,
consolidated recipe.**

- Gateway placement is dictated by physics: it speaks UDP/TCP to that
  facility's devices and reads that facility's local MySQL. No cross-subnet
  routing project.
- Fault isolation: one facility's incident or maintenance never stops the
  other's DAQ. The experiments run on different schedules; coupling their
  infrastructure means coordinating maintenance forever.
- The config chain supports this natively: per-machine `config.ini` →
  `Configurations.INI` → local DB; per-control-machine CA `addr_list`; the
  `[Experiment:]` PV prefix keeps the namespaces distinct.
- The solo-maintainer investment goes into the **recipe** — this document
  plus `deploy/`, versioned in git — so standing up the second facility is
  an hour's work and both stay in lockstep.
- Consolidation, where anyone wants it, belongs at the **viewer** — a
  Phoebus Data Browser listing both facilities' archiver URLs — never at
  the access layer. The facilities' networks do not meet, so each runs its
  own Archiver Appliance (`GeecsArchiver/PLAN.md` § 6), and the per-
  experiment PV prefix keeps the two archives disjoint by construction. A
  central Tiled is a possible later analytics consolidation — not now
  (writes fail soft, but mixed topology means two mental models).

Rollout order: facility #1 (HTU/Undulator, where all hardware verification
lives) cuts over and soaks first; facility #2 then serves as the recipe's
first true test. Pre-work: one sanity pass that nothing assumes a single
global gateway host.

### systemd unit

The unit for the lab deployment ships in
[`deploy/geecs-ca-gateway.service`](deploy/geecs-ca-gateway.service), with
install/verify/upgrade steps in [`deploy/README.md`](deploy/README.md):

```bash
# the unit is a template: render it from the host's site.env first
<root>/gateway-checkout/deploy/render_units.sh /etc/geecs/site.env ~/deploy-staging   # or <root>/qs-checkout/deploy/bootstrap_host.sh
sudo install -m 0644 ~/deploy-staging/geecs-ca-gateway.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now geecs-ca-gateway
```

- `Restart=on-failure` + `RestartSec=10` is enough: startup is cheap and
  idempotent (config rebuilds from the DB; clients' CA monitors reconnect
  automatically when the server returns). Config building is three batched DB
  queries, so PVs appear within seconds of start.
- A **restart is also the upgrade and the DB-resync mechanism**: `git pull &&
  poetry install && systemctl restart geecs-ca-gateway` — matching the
  existing GEECS master-GUI reboot pattern for device-set changes. Two former
  reasons to bounce the gateway heal on their own since 0.20.0 (#611): a
  half-open subscription (frozen readbacks, working `:SP`, no alarm — TCP
  keepalive now resets it within about a minute), and a device app
  re-registered on a different endpoint (re-resolved from the DB once the
  reconnect backoff hits its ceiling). Restart remains the mechanism for
  added/removed devices and variables.
- **DB edits don't need shell access**: any CA client can write the
  `[experiment:]cagateway:restart` PV (devIocStats `SYSRESET` pattern) and
  the gateway exits with code 86, which the unit's `RestartForceExitStatus`
  turns into a relaunch — serving the freshly edited device/get-list set a
  few seconds later. A Phoebus button, a GUI menu action, or a one-liner:

  ```bash
  caproto-put undulator:cagateway:restart Restart
  ```
- Later sharding for fault isolation = more units with different
  `--experiment`/subsystem configs; CA name resolution makes this invisible to
  clients (DESIGN.md).

### Host reboots and network mounts (verified live 2026-07-15)

The gateway host typically holds the configs repo on a NAS mount (the
derived-channels overlay resolves through it — §1). That makes the mount a
**boot-order dependency with a silent failure mode**: a hand-mounted share
(no fstab entry), or an fstab mount attempted while the NAS is down,
simply isn't there when the service starts — and the gateway then starts
*normally with no derived PVs* (by design). The only symptom is the
derived channels missing; every other PV is healthy. This exact chain
happened after a 2026-07-15 site power cycle where the NAS came up after
the gateway host.

Make the whole chain self-healing once:

```bash
# root-only credentials file (never put the password in fstab):
#   /root/.smb-credentials   (chmod 600)  containing username=/password=/domain=
# fstab entry — the three options are the point:
//<nas-host>/<share>  /mnt/<share>  cifs  credentials=/root/.smb-credentials,_netdev,nofail,x-systemd.automount  0  0
sudo systemctl daemon-reload
```

- `x-systemd.automount` mounts **on first access** instead of once at
  boot — a NAS that comes up hours after the host is a non-event.
- `nofail` keeps a dead NAS from wedging boot; `_netdev` orders after
  networking.
- Teach the unit the dependency so a missing mount *delays* the gateway
  instead of silently starting it configless:
  `sudo systemctl edit geecs-ca-gateway` →
  `[Unit]` / `RequiresMountsFor=/mnt/<share>`.

Verify the cycle without rebooting: `umount` the share, `systemctl start
mnt-<share>.automount` (at boot it arms itself; mid-session you start it
once), then `ls` the mountpoint — the listing should trigger the mount.
After fixing, `systemctl restart geecs-ca-gateway` and confirm a derived
PV answers.

One client-side footnote for off-subnet operators (VPN/routed): after a
gateway restart, long-lived displays (Phoebus) can look stuck for minutes
because CA beacons don't cross routed paths — restart the display. Details
in §3's off-subnet notes.

### Log expectations

journald captures stdout (`%(asctime)s %(levelname)s %(name)s: %(message)s`).
A healthy steady state is **quiet**. What you should see:

- Startup: `from_geecs_experiment(...): built N/M device spec(s)`,
  `serving N PV(s) across M device(s)`, `opened UDP to N/M device(s)`,
  `started N subscription supervisor(s)`, then one `X: subscription live` per
  device.
- State changes only, once per episode: `X: unreachable/dropped; retrying (up
  to every 30s)` (warning) and `X: reconnected` (info). No per-attempt
  tracebacks for devices that are simply off.
- An ERROR `CA monitor delivery STALLED` block, then an exit with status
  87: the monitor-delivery watchdog (§6, *Gets answer, no monitors*).
- One-time warnings worth acting on: `PV name collision` (fatal),
  `UDP bind/connect ... failed — starting without it` (that device's `:SP` is
  dead until restart), per-variable coercion/enum-mismatch warnings (DB type
  hygiene), `Discarding UDP reply ...` (a slow device blew its exe budget).

Anything *chatty* at steady state is a bug or a DB hygiene problem — the
"missing variable(s)" notices are already filtered by default.

### Archiver volume — pointer

When the Archiver Appliance lands, per-PV archive-rate control belongs in the
**MDEL/ADEL (archive event mask) split or the appliance's sampling policies —
not in the value deadband**, which must stay 0.0 (suppressing real
sub-tolerance motion from live monitors was a shipped production bug). The full
plan, including the `DBE_LOG`-gated-by-DB-tolerance option, is in `DESIGN.md`
→ "Honest gaps / next steps" → *Archive-rate control*.

## 6. Troubleshooting

Three failures seen live, each with a check that tells it from a device that
is simply off (§4 step 2).

### A device has no PVs

The served set is enumerated **once, at startup**:
`GatewayConfig.from_geecs_experiment` reads the DB when the process starts
and never again. A device added to the experiment, or enabled, after that
has no PVs — a name search times out and a client shows it not connected —
until the gateway restarts (`systemctl restart geecs-ca-gateway` or the
`cagateway:restart` PV, §5). Compare `[experiment:]cagateway:uptime` with
when the DB row changed; the startup line `built N/M device spec(s)`
(§5 log expectations) counts what the running process enumerated.

Rule out a spelling before chasing connectivity. The variable name in a
scan-variable target must match the device type's DB spelling, and
families differ by a character: an ESP301 axis is `Position.Axis 1` (a
space), an Aerotech axis `Position.Axis1` (no space). The scanner's
submit preflight now refuses a reference the worker's device tree lacks,
naming it with "check the spelling"
(`geecs_bluesky.qs_client.submit_preflight`); the original symptom — a
`NotConnectedError` on `position_axis1` against the served
`position_axis_1` — predates that check. (Both causes observed
2026-09-02, live incident, one masking the other.)

A device with no `get='yes'` rows serves its settable variables only —
§1, *Experiment selection and `subscribed_only` semantics*.

### Gets answer, no monitors

Symptom: every monitor client goes quiet at once with every channel still
connected (the archiver records nothing and reports each PV connected, a
display holds its last values, a scan's first monitor read times out)
while `caget` answers with fresh values. Diagnosis: `caproto-monitor
[experiment:]cagateway:heartbeat` prints nothing, not even the current
value, while `caproto-get` on it advances every 5 s.
`scripts/lab_status.sh --hardware` makes this check (`gateway answers
gets but its monitors are not flowing`), and a scan submit refuses in
this state (the preflight's `gateway_monitors` check).

**The known cause is handled per client.** A client that stops reading
its socket (a busy Jupyter kernel, a sleeping laptop with the
connection still open) used to park caproto's one monitor-delivery
loop for every client. The gateway now disconnects a client whose
circuit queue is full (10000 updates) and that takes no update for 2 s
(`circuits.UNREAD_GRACE_S`); every other client's monitors pause for at
most those 2 s. It logs one WARNING:

```
CA client 192.168.6.42:51234 took no monitor update for 2.0 s with its queue full (10000 updates, 512 subscriptions). Disconnecting it so delivery to every other client continues; it must reconnect.
```

followed by caproto's `Disconnected from client at ...`. The same host
repeating (on a new port each time: a reconnect is a new connection)
means that client reconnects and stops reading again; find and fix it.
A slow client (one that reads, but slower than its updates arrive) is
not disconnected while it still takes about one send batch (up to
about 64 kB) every 2 s: while its queue is full it paces delivery to
every client, as caproto does, without tripping the watchdog. Slower
than that with a full queue, it gets the WARNING above although it is
reading (a thin VPN link with many subscriptions is the likely case). To find it,
`ss -tn state established '( sport = :<CA port> )'` on the host lists
each client with its send queue; the slow one holds a large `Send-Q`.

**The watchdog is the backstop.** A watchdog in the process
(`geecs_ca_gateway/watchdog.py`) reads caproto's context-wide monitor
queue every second; once it has watched that queue hold updates for 30 s
with none taken, it logs one ERROR block and exits with status **87**, which the
unit's `Restart=on-failure` relaunches 10 s later. 87 is a failure to
systemd (86, the restart PV's, is a clean relaunch), so the journal shows
`Main process exited, code=exited, status=87/n/a` and the unit's restart
counter (`systemctl show -p NRestarts geecs-ca-gateway`) counts it. A
quiet gateway (nothing changing, or nobody subscribed) never trips it:
an empty queue is idle, not stalled. Only time the watchdog watched
counts, so a process that was paused (a VM snapshot, a debugger, a
`SIGSTOP`) is not restarted for the pause. It runs on the event loop it
watches: a loop blocked outright (not parked in an `await`) is not
detected, and the 30 s hard-exit timer is armed only after a detection.
With the per-client disconnect in place, an ERROR block means a cause
not yet known: keep it for the issue.

**A repeating stall is a quiet restart loop.** systemd's default start
limit is never reached at one restart a minute, so nothing stops it;
that is kept on purpose (restarting beats staying down). Spot it with
`systemctl show geecs-ca-gateway -p NRestarts` climbing (it also counts
the restart PV's, status 86) and the ERROR block repeating with the same
client address on its `waiting on` line.

Read the block with `journalctl -u geecs-ca-gateway | grep -A60 'delivery
STALLED'`. This one is from the localhost reproduction (the test's 1 s
limit and 50-entry client queues; in service, 30 s and 10000), trimmed:

```text
ERROR geecs_ca_gateway.gateway: CA monitor delivery STALLED: the context subscription queue has held updates for 1.0 s with none taken (depth 5445, 115 taken since start). Every client is without monitors; gets still answer. Exiting with status 87 for a service restart.
delivery loop is waiting on circuit: 127.0.0.1:52620 connected=True queue=50/50 FULL events_on=True subscriptions=1 delivery_task=running
circuits (2):
  127.0.0.1:52619 connected=True queue=0/50 events_on=True subscriptions=1 delivery_task=running
  127.0.0.1:52620 connected=True queue=50/50 FULL events_on=True subscriptions=1 delivery_task=running
asyncio tasks (16), grouped by await chain:
  ...
  [1 task(s)] Task-11
      caproto/server/common.py:949 in subscription_queue_loop
      caproto/server/common.py:971 in _subscription_queue_iteration
      caproto/server/common.py:1107 in _subscription_queue_send
      python3.11/asyncio/queues.py:120 in put
  ...
  [1 task(s)] Task-26
      caproto/server/common.py:450 in subscription_queue_loop
      caproto/server/common.py:193 in send
      caproto/asyncio/server.py:79 in _send_buffers
      caproto/asyncio/utils.py:97 in send
      python3.11/asyncio/streams.py:377 in drain
      python3.11/asyncio/streams.py:172 in _drain_helper
```

- The first line: how long delivery stood still and how many updates
  were waiting.
- `delivery loop is waiting on circuit:` names the client whose full
  queue the loop is parked on. That client is the trigger: note its
  address and what runs there.
- One line per circuit: client address, whether caproto still counts it
  connected, its subscription-queue depth against its cap (`FULL` at the
  cap), whether the client has events on, its subscription count, and
  the state of its own delivery task.
- Every asyncio task's await chain, identical chains grouped. The
  context's loop ending in `_subscription_queue_send` → `queues.py ... in
  put` is the park; a circuit's own loop ending in `streams.py ... in
  drain` is a client that is not reading (here the `FULL` one).

**The cause, reproduced on localhost (caproto 1.3.0, the version the
package's lock pins):** caproto delivers every monitor update, the value
on subscribe included, through one context-wide task that awaits a
`put` on each subscribed circuit's bounded queue (10000 entries). A
client that stops reading its socket (a suspended process, a laptop
asleep on the VPN, a wedged client thread) fills its circuit's queue; the
`put` then waits, and caproto's `except QueueFull` never runs because an
awaited `put` does not raise. Every other client loses monitors, gets
still answer (each circuit's own command loop), and the context queue
grows without bound (the memory rise). When that client then
disconnects, caproto cancels its delivery task with the queue still
full, so nothing ever takes from it again and the park is permanent with
no socket backlog left to see. `tests/test_watchdog.py::test_one_unread_client_parks_monitors_for_every_client`
pins it on caproto's stock context. Both stalls on the deployed gateway
(2026-11-22/23) showed exactly this: the loop waiting on one remote
circuit at `queue=10000/10000 FULL`, every other circuit at 0. The
per-client disconnect above (`geecs_ca_gateway/circuits.py`) is the fix.

### Readbacks frozen while `:SP` writes work

Symptom: a device's readbacks stop updating while `:SP` writes still work
and the hardware moves, with no alarm. Diagnosis: monitor the readback
(`caproto-monitor` / `camonitor`) while wiggling `:SP` — `:SP` events
arrive and the readback stays silent across a real excursion ⇒ the
gateway's GEECS TCP subscription to that device app is half-open (the
device app restarted without a FIN; the usual cause on a gateway up for
weeks). A quiet readback alone is not the tell: GEECS pushes on change, so
a static value produces no events; and `[experiment:]cagateway:heartbeat`
ticking proves CA delivery to the client works.

Since 0.20.0 (#611) TCP keepalive resets the dead peer within about a
minute and the ordinary drop path takes over (INVALID readbacks,
`:connected` MAJOR, supervised reconnect). If it does not heal, restart
the gateway — `caproto-put [experiment:]cagateway:restart Restart`
rebuilds every subscription at the cost of a few seconds of CA disconnect
fleet-wide; monitors reconnect on their own. A `:SP` that still shows the
old value does not rule this out: after a put through the gateway the
device itself read the new value while both the readback and its `:SP`
PV showed the old one for minutes, so verify the device's state with a
direct GEECS read, never the gateway alone. (Observed 2026-08-17, live
incident, cleared by the restart the same day; the `:SP` nuance on the
test stand, 2026-10-14.)
