# GeecsArchiver — Deployment

How the Archiver Appliance is installed on a service host, how its archive
set is onboarded, and how it is operated. The design rules are this
package's `CLAUDE.md`; the appliance's own documentation is
<https://epicsarchiver.readthedocs.io/>. Every facility value below comes
from the host's `site.env` (`docs/platform/site_profile.md`) — nothing in
this runbook is a value to type.

---

## 1. What runs

One systemd unit, `geecs-archiver`, running upstream's official container
(`ghcr.io/archiver-appliance/epicsarchiverap:singletomcat-<version>`, pinned
in `deploy/compose.yaml.in`) under `docker compose` with host networking.
The appliance is a Channel Access client of the CA gateway and nothing
else: it reads `EPICS_CA_ADDR_LIST` from `site.env` like every other CA
client and reconnects on its own through gateway restarts.

| | |
|---|---|
| Port | 17665 — management UI/API (`/mgmt`) and data retrieval (`/retrieval`) |
| Conf | `/etc/geecs/archiver/` — `compose.yaml`, `appliances.xml` (rendered), `policies.py`, `server.xml`, `context.xml`, `archappl.properties` (static) |
| Configuration store | `/var/lib/geecs-archiver/archappl.jdbm2` (the unit's `StateDirectory`; a cache — the record is §3) |
| Archive data | `GEECS_ARCHIVER_DATA_ROOT/sts` (short-term, hourly partitions) → `GEECS_ARCHIVER_DATA_ROOT/lts` (long-term, yearly); no medium-term store |
| Logs | `journalctl -u geecs-archiver` (Tomcat's stdout) |
| Health | `geecs-archiver status`; `curl http://<host>:17665/mgmt/bpl/getApplianceMetrics` |

The management UI and its `/mgmt` API are unauthenticated and can pause and
re-archive PVs: keep port 17665 on the lab subnet (optionally bind the
connector with `address=` in `deploy/server.xml`) and never forward it or put
it behind the front door.

---

## 2. Install

### Prerequisites (root, once per host)

```bash
sudo apt install docker.io docker-compose-v2        # Engine + the compose plugin; never Docker Desktop
sudo usermod -aG docker <service account>            # the unit runs compose as the service account
sudo systemctl enable --now docker
```

The bootstrap checks all three and prints these lines when any is missing.
The group applies to the unit at its next start; an interactive shell
needs a new login. Outbound HTTPS to `ghcr.io` is needed for the first
pull and for upgrades.

### The bootstrap does the rest (as the service account)

`deploy/bootstrap_host.sh` owns the archiver like every other service:
it clones `<root>/archiver-checkout`, installs the `geecs-archiver` CLI's
environment, checks the Docker prerequisite above (and prints the root
lines for it when it is missing), renders the unit from `site.env`
through `deploy/render_units.sh` and the appliance's conf
(`compose.yaml`, `appliances.xml`, beside the static files) through this
package's `deploy/render_conf.sh`, renders the service account's
`config.ini` with the `[archiver] url`, and prints the root steps.
`site.env` needs the archiver's three keys beside the fleet's usual ones (on a host whose `config.ini` already exists, the bootstrap appends the missing `[archiver]` section and changes nothing else)
(`deploy/site.env.example` documents them):

```ini
GEECS_ARCHIVER_HOST=<the address every client reaches the appliance at>
GEECS_ARCHIVER_DATA_ROOT=/srv/geecs-archiver
GEECS_ARCHIVER_JAVA_OPTS=-Xmx1g
```

Work on a copy, as the repo's recipe does (`/etc/geecs/site.env` is
root's; the bootstrap's first root line installs the copy over it):

```bash
cp /etc/geecs/site.env ~/site.env && $EDITOR ~/site.env      # add the three keys
cd <root>/qs-checkout          # the bootstrap runs from one of the clones it owns
deploy/bootstrap_host.sh ~/site.env --only archiver
```

It is unprivileged and rerunnable. Its printed root lines are, in
substance (the Docker lines of § Prerequisites first, when Docker was
not ready):

```bash
sudo install -D -m 0644 ~/site.env /etc/geecs/site.env
sudo install -m 0644 ~/deploy-staging/*.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo install -d -m 0755 /etc/geecs/archiver && sudo install -m 0644 ~/deploy-staging/archiver/* /etc/geecs/archiver/
sudo install -d -o <service account> -g <service account> -m 0750 "$GEECS_ARCHIVER_DATA_ROOT"/sts "$GEECS_ARCHIVER_DATA_ROOT"/lts
sudo systemctl enable --now geecs-archiver
```

`render_conf.sh` fills the service account's uid/gid into the compose file
(the container's Tomcat runs as that user) — render **on the service
host**, which the bootstrap does; it warns when the account does not exist.
By hand, the two renders are `GeecsArchiver/deploy/render_conf.sh SITE_ENV
OUT` and `deploy/render_units.sh SITE_ENV OUT GeecsArchiver/deploy/geecs-archiver.service`.

### First start

```bash
journalctl -u geecs-archiver -f          # the four web apps deploy in ~1 min
curl -s http://localhost:17665/mgmt/bpl/getVersions
```

`getVersions` answering with four matching version strings is "up". The
management UI is `http://<host>:17665/mgmt/ui/index.html`.

---

## 3. Onboarding the archive set

The archive set is **derived**, not maintained: `geecs-archiver onboard`
reads the experiment from the GEECS database with the same queries the CA
gateway serves from and reconciles the appliance with the result. Run it
from any machine with database access and a `config.ini` naming the
appliance:

```ini
[archiver]
url = http://<host>:17665
```

```bash
geecs-archiver list --experiment Undulator              # what the rule wants (database only)
geecs-archiver onboard --experiment Undulator --dry-run # the plan: archive / resume / retune / pause / abort
geecs-archiver onboard --experiment Undulator           # apply, then wait for the new PVs to connect
```

What the rule includes and excludes is `geecs_archiver.archive_set`'s
docstring; the experiment's exceptions go in the configs repo as
`scanner_configs/experiments/<Experiment>/archiver/archive_policy.yaml`
(a `geecs_schemas.ArchivePolicy`; absent = defaults). **Rolling out:**
start with the policy's `exclude` set to everything but a curated dozen,
watch a real lab week (disk growth, engine CPU, retrieval latency in
`status`), then widen.

`onboard` never deletes: a PV the rule stops wanting is **paused**, and only
PVs under this experiment's prefix are touched. Pausing more than ten PVs in
one run needs `--yes` (a half-empty device table must not pause the
experiment silently). A PV someone archived by hand from the appliance's UI
is paused on the next run unless it is listed in the policy's `include` —
the rule plus the committed policy is the configuration of record, so put
the exception there, not in the appliance. A request the rule stops wanting that
never connected (a device retired before its IOC answered) has no data to
keep, so it is **aborted** instead (`abortArchivingPV`), under the same
guard; the next run requests it again if it returns to the set.

**The drift alarm.** A requested PV the gateway does not serve never answers
on CA, so the appliance cannot complete its archive request: it stays in the
appliance's **never-connected list** (`getNeverConnectedPVs`) indefinitely.
`onboard` reads that list on **every** run — not only after a submission —
prints each wanted PV found there as `! never connected`, and exits 1. Fix
the rule or the gateway, not the appliance. Exit status: 0 ok · 1 drift
(or a refused request) · 2 usage (no experiment/URL, or an unguarded mass
pause) · 3 the appliance did not answer.

**After a GEECS database change** (a device added, a `get` flag edited):
restart the gateway (its restart PV) and rerun `onboard`. Two commands, one
change. Rerunning when nothing changed is a no-op.

---

## 4. Operations

- **Health.** `geecs-archiver status` (versions, PV counts, event and data
  rates, this experiment's disconnected PVs); the management UI; the unit's
  journal. The appliance's disconnected-PV list is the archiver-side
  mirror of the gateway's `connected` PVs. The daily checks: § 7, item 6.
- **Gateway restart.** Normal. The appliance logs the disconnect, reconnects
  by itself and records the outage as connection-lost / regained fields on
  the first sample after (pilot: a 14 s gap). No action.
- **Disk.** The one metric that pages. Watch `GEECS_ARCHIVER_DATA_ROOT`
  (yearly files under `lts/`); the ETL's out-of-space default *deletes
  source streams*, so alert well before. Sizing: a sample costs about 20
  bytes, so one PV stored every second is about 1.7 MB/day. A PV that does
  not change costs nothing; one that posts noise or a counter every second
  costs as much as real data. The first facility measured 200 MB/day on
  2,462 PVs, 79% of it IOC heartbeats, before "The configuration" below;
  under it, the heartbeats alone fell to about 3 MB/day; a 2 TB mirror
  lasts decades either way.
- **Storage.** Protocol-buffer files (upstream's default; its Parquet
  backend is a later, per-store choice that Phoebus and the retrieval API
  would not notice). The long-term store stays on the host's local mirror:
  a share-mounted LTS is untested under the ETL and needs a soak first.
  The LTS is append-only yearly files per PV; how to back them up is § 7,
  item 5.
- **Configuration backup.** The store under `/var/lib/geecs-archiver` is a
  cache; the record is the rule plus the committed policy (its `include`
  list is where a hand-added PV belongs). `geecs-archiver export-config
  --out <path>` snapshots the appliance's own view (JSON; `importConfig`
  restores it) for a like-for-like restore after a disk loss. It holds
  every PV's type info but not the appliance's aliases (an IOC alias is
  archived under its source record): save `mgmt/bpl/getAllAliases` beside
  it. `importConfig` restores no aliases, so after a restore each one is
  added back with `mgmt/bpl/addAlias`; without them the history stays under
  the source names, but no longer answers to the alias. A nightly job
  writing both to the data share is the intended shape (what to copy:
  § 7, item 5).
- **Upgrade.** Bump the tag in `deploy/compose.yaml.in` in a reviewed PR,
  pull the clone, re-render, reinstall `/etc/geecs/archiver`, then
  `sudo systemctl restart geecs-archiver` (compose pulls the new image on
  the way up). Read upstream's release notes for persistence-format or
  Tomcat changes first. Weekly upstream images are never deployed.
- **Stop / start.** `sudo systemctl stop geecs-archiver` runs `compose
  down`. Tomcat flushes the short-term store on shutdown, and the timeout
  that governs it is `stop_grace_period: 170s` in `compose.yaml` (compose's
  own default, 10 s, SIGKILLs it mid-flush); the unit's `TimeoutStopSec=180`
  only bounds the whole stop.

---

## 5. Reading the history

- **Phoebus Data Browser**, in the facility's `settings.ini`:
  ```ini
  org.csstudio.trends.databrowser3/urls=pbraw\://<host>:17665/retrieval|GEECS archiver
  org.csstudio.trends.databrowser3/archives=pbraw\://<host>:17665/retrieval|GEECS archiver
  ```
  Restart Phoebus; right-click any live PV → Data Browser.
- **Browser:** `http://<host>:17665/retrieval/ui/viewer/archViewer.html`.
- **Python:** `GET /retrieval/data/getData.json?pv=<pv>&from=<ISO>&to=<ISO>`
  → `[{"meta": {...}, "data": [{"secs", "nanos", "val", "severity", "status"}, …]}]`.
  Stored timestamps are the gateway's GEECS timestamps, not receive time.

---

## 6. Troubleshooting

| Symptom | Meaning |
|---|---|
| `onboard` exits 1 with `! never connected` PVs | The rule derives a PV the gateway does not serve (the appliance's never-connected list). Compare with the gateway's log at startup; the served-set rule changed on one side |
| `onboard` exits 2, "refusing to pause or abort N PVs" | The derived set shrank by more than the guard — usually a database maintenance state. Check `geecs-archiver list`; rerun with `--yes` only if the shrink is real |
| `onboard`/`list` exits 2, "the configs repository's … folder cannot be found" | The configs share is unmounted or the path is wrong — never read as "no native devices". Check `config.ini [Paths] scanner_config_root_path` (or `GEECS_PLUGINS_CONFIGS` / `GEECS_SCANNER_CONFIG_DIR`) and the mount |
| `onboard` exits 3 | The appliance did not answer (`geecs-archiver status`; the unit's journal) |
| Engine log: `Cannot determine DBR type for pv …localsavingpath` | A `path` (char-array) PV reached the appliance. The rule excludes them; something submitted it by hand — pause it |
| Appliance up, every PV disconnected | `EPICS_CA_ADDR_LIST` in `site.env` does not name the gateway, or the gateway is down (`caget <exp>:cagateway:heartbeat` from the host) |
| `docker compose up` fails on `17665` in use | A hand-started pilot (`pkill -f quickstart_tomcat`) or another service on the port |
| Permission denied writing `storage/…` or `persistence/…` | The data root or state directory is not owned by the service account, or the compose `user:` ids are stale — re-render on the host |
| `onboard`: `no appliance URL` | Set `config.ini [archiver] url` (or `GEECS_ARCHIVER_URL`) |
| Startup samples dated days ago | By design: a PV's first stored sample carries its own last-change timestamp, flagged `startup` |

---

## 7. The configuration

What every facility's appliance runs, measured on the first (2026-12-15).
Items 1, 2, 5 and 6 are this package's and the experiment's policy file;
item 3 is the family files' (GEECS-Schemas); item 4 is the IOCs', and
the facility repo (geecs-epics) applies it. This section is the one home
of these rules; the facility repo points here.

1. **The appliance.** `deploy/` as rendered, `sampleBufferCapacityAdjustment`
   5.0 among it: a buffer sized for 1 Hz dropped samples from any faster PV;
   5.0 holds to about 5 Hz. A PV posting faster gets its own
   `sampling_overrides` entry with `sampling_period: 0.1` (MONITOR uses the
   period only to size its buffer; `minimumSamplingPeriod` allows 0.1).
   The value is read when a channel is created, so a change needs a restart
   (a few minutes with no archiving), and the drop counters start again
   from zero.
2. **Counters once a minute.** Every experiment's `archive_policy.yaml`
   carries:

   ```yaml
   sampling_overrides:
     - match: "*:heartbeat"
       sampling_period: 60
       sampling_method: SCAN
   ```

   The devIocStats heartbeats and the gateway's tick every second and were
   most of the volume. A dead IOC still shows: the appliance records a
   disconnect per PV whatever the method. `devices_connected` stays on
   every change, so a short dropout is not lost.
3. **Duplicates out of the set.** A role that is a fixed function of
   another archived role of the same device (the same quantity in another
   unit, or an archived value minus an archived setpoint) and posts as
   often is not archived: the loop contract's `value_display` and `error`.
   A device computed from another device's PVs (the chicane's R56) is not
   such a duplicate: its records are what operators set and read.
4. **The archive deadband is the record's `ADEL`.** The appliance sends no
   deadband of its own (CLAUDE.md), so a readback scanned periodically
   stores its noise unless its record sets one. The rule: 5-10 times the
   readback's noise measured over a quiet night (the 99th percentile of
   the change between consecutive samples), rounded to 1, 2 or 5 times a
   power of ten; 0 for per-shot beam data, whose every sample is the
   record. A gateway PV's deadband is the DB's `archive_deadband` column.
5. **The backup** (§ 4's "Storage" and "Configuration backup" say what is
   stored). The yearly `lts/` files only grow: copy them with
   `rsync --append-verify` (only the new tail; a file whose source shrank is
   never copied over) and alarm on one that shrank. A versioned backup
   (`--backup-dir`) keeps a whole copy of every file each night, which is
   most of the archive per night. `sts/` (up to two hours) is not copied.
   The configuration store is a cache: back up `export-config` and
   `getAllAliases` (the export holds no aliases), not the live JDBM2 file.
6. **The checks.** Daily: `getEventRateReport` (a PV over about 0.5 events/s
   that is not beam data wants an `ADEL`), `getPVsByDroppedEventsBuffer`
   (any non-zero count is lost data), the archive's GB/day, and the disk.

## 8. Second facility

Copy `deploy/site.env.example`, set every value (the archiver keys
included), run the install above, then `geecs-archiver onboard
--experiment <theirs>`. One appliance per facility; the per-experiment PV
prefix keeps the archives disjoint, and a Data Browser that reaches both
networks can list both `pbraw://` URLs.
