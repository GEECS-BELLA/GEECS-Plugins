# GEECS-Core — Design

`geecs-core` is the GEECS access **library**: the code every consumer of GEECS
devices needs, and nothing else. It was extracted from `GeecsCAGateway`
(2026-08-20) when a fourth consumer (the thin `GeecsDevice` client replacing
the deprecated GEECS-PythonAPI) made the "library parts inside a service
package" arrangement untenable — installing a thin TCP wrapper should not drag
caproto along, and the gateway's own DESIGN.md had carried this extraction as
a known gap since the transport first moved there.

## What lives here

```
geecs_core/
  exceptions.py     # contract: the one GeecsError tree (stdlib-only)
  pv_naming.py      # contract: GEECS→PV naming rules (stdlib-only) —
                    #   producer (gateways) and consumers (Bluesky) import
                    #   THIS module; naming must never drift by copy
  configs_repo.py   # the client site profile (config.ini) and the configs
                    #   repository's per-experiment files (stdlib-only)
  shot_gate.py      # contract: the shot gate's frame, protocol v1 (stdlib-
                    #   only) — GEECS-Interlocks renders it, GeecsBluesky's
                    #   ShotGate (and the scanner's chip) reads it; one
                    #   module, so the two sides never drift by copy
  epics_env.py      # config.ini [epics]/[pva] → EPICS_*_ADDR_LIST, applied
                    #   before a CA client imports aioca (stdlib-only) —
                    #   every CA client that takes its addressing from
                    #   config.ini (GeecsBluesky, the lab probes)
  transport/        # layer 1 — the UDP/TCP wire protocol, asyncio-native,
                    #   stdlib-only (GeecsUdpClient, GeecsTcpSubscriber) +
                    #   scan_mode (Master Control's scan-mode device
                    #   protocol, client side: the ScanStart/ScanEnd
                    #   multicaster, the acknowledgement listener and the
                    #   port-6342 path server — #1084)
  db/               # layer 2 — the experiment MySQL database (GeecsDb,
                    #   blocking, lazy mysql-connector) + alarms.py (the
                    #   pydantic model for the ca_alarm_limits table) +
                    #   the three DB rules every consumer shares:
                    #   variable_types (a variable's effective type),
                    #   scalar_policy (a device's subscribed get='yes' list)
                    #   and device_streams (which non-scalar variables a
                    #   devicetype captures / never serves)
                    #   + served_set (which variables the CA gateway serves)
  client/           # layer 3 — the entry-level synchronous GeecsDevice
                    #   over layers 1+2, and the one place a background
                    #   event loop bridges sync callers to the async
                    #   transport
  testing/          # FakeGeecsServer / FakeGeecsDevice — an in-process
                    #   UDP+TCP server speaking the real wire protocol, so
                    #   every consumer can test offline — and
                    #   FakeScanModeGroup / FakeScanModeDevice, the device
                    #   side of scan mode (acknowledges, connects, answers
                    #   keepalives, takes the pushed paths)
```

## The three rules

1. **Dependencies flow strictly downward.** `client` imports `transport` and
   `db`; `transport` and `db` import only the root contracts; nothing in this
   package imports `client`. External consumers (the gateways, GeecsBluesky,
   GeecsScanner) use layers 1–2 and the contracts; only end-user scripts use
   `client`. A change that wants an upward or sideways import is in the wrong
   place.

2. **One sync/async bridge point.** `transport/` is pure asyncio and owns no
   threads or loops; `db/` is plain blocking calls. `client/` is the only
   module allowed to bridge the two (its shared background loop). Services
   with their own event loop (the gateways) consume `transport` natively and
   must never touch `client`.

3. **Admission rule.** New code belongs here only if *every* consumer of GEECS
   devices needs it. Gateway config models, derived channels, CA/PVA channel
   machinery, PV serving → the gateway packages. Scan orchestration, ophyd
   devices → GeecsBluesky. Anything analysis- or scan-folder-shaped →
   ScanAnalysis/data-utils. When in doubt, leave it out — this package's value
   is what it refuses to contain. One recorded exception: `db/alarms.py`
   carries CA alarm *evaluation* logic whose only consumer is the CA gateway —
   it rides here because `AlarmLimits` is `GeecsDb.get_ca_alarm_limits`'s
   return type and splitting the model from its own methods would be worse.
   A second, admitted on the `scalar_policy` precedent: `db/device_streams.py`
   (which non-scalar variables a devicetype captures, and which arrays it
   never serves) is read by the worker and by the PVA gateway — two
   consumers that may not import each other; the CA gateway serves scalars
   only and never reads it.
   A third: `db/served_set.py`, the CA gateway's served set, read by the CA
   gateway, the archiver and the worker namespace so the three cannot drift.
   A fourth: `transport/scan_mode.py` and its fake in `testing/` — Master
   Control's scan-mode device protocol, whose only consumer today is the
   worker (#1084). Admitted as wire protocol: stdlib-only, with an offline
   fake every consumer's tests can import, and expected to shrink when the
   device-side contract that issue describes replaces the TCP channel.
   A fifth, on the `pv_naming` precedent: `shot_gate.py`, the shot gate's
   frame (a permission-to-fire server's verdict, read before every fire).
   Its producer (GEECS-Interlocks) and its consumers (GeecsBluesky's
   reader, the web scanner's chip) may not import each other, and before
   it lived here the server's test loaded the client's source by path to
   keep the two in step. Admitted as a contract: stdlib-only, the frame
   alone — the reader, its connection and the freshness rule stay in
   GeecsBluesky, what a server puts in the frame stays in the server.

Two supporting conventions:

- **Import hygiene**: `import geecs_core.transport` must stay stdlib-only. The
  package `__init__` re-exports the exception tree eagerly (stdlib) and
  everything heavier lazily — do not add eager imports of `db` or `client`
  there.
- **Configuration**: credentials resolve via the fleet-standard chain
  `~/.config/geecs_python_api/config.ini` → `[Paths] geecs_data` →
  `{geecs_data}/Configurations.INI` `[Database]`; a process that is no
  GEECS client (the Canopy container's read-only user) passes its own with
  `geecs_db.use_credentials()`. The directory name is a
  historical fossil of the package that first defined it — it is a
  fleet-installed contract; do not rename it. `GEECS-Data-Utils` keeps its own
  independent read of the *paths* half — deliberately not unified, because
  data-utils must stay dependency-free and analysis machines legitimately have
  the paths half without lab-network access.

## Wire-protocol knowledge

The protocol quirks (exe-reply correlation, the `nval,`/`nvar` frame anchors,
`"no error,"` status, lossy numeric coercion, local-IP detection) are
documented on the transport modules themselves and pinned by this package's
tests; the operational history behind them lives in
`GeecsCAGateway/CLAUDE.md` ("Wire-protocol quirks that bit us").
Master Control's scan-mode protocol (`transport/scan_mode.py`) was captured
live rather than read from code — issue #1084 carries the capture; every
byte the module's tests assert is from it.

## What the DB's columns actually mean

Three tables describe a variable, and their columns are easy to confuse —
this section exists because a reading of them cost a day (2026-09-22).

**`devicetype_variable` / `variable` — `set` is "user settable".** It says
whether the variable can be changed **live during operations**. Some settings
are configured once and never set live — a communications route, a channel
enable on a scope — and those are not user settable. It is not a scan
concept, and it has nothing to do with whether anything can *read* the
variable. `variable` is the per-instance override and replaces its
devicetype row **wholesale** (`_merge_variable_rows`) — every field except
`archive_deadband`, whose unset instance value falls back to the type's.

**`devicetype_variable` / `variable` — `defaultvalue` is the configured
value.** For a variable that is not set live, this *is* the device's state:
`PicoscopeV2`'s `Enable.Ch<X>` is which channels are wired, which is why the
capture gate reads it (`db/device_streams.py`). Resolve it the same way as
everything else: instance row if present, else the devicetype default.

**`expt_device_variable` — only `get` matters to the gateway.** It says
the experiment subscribes this variable, which is what makes the CA gateway
serve a PV for it. Its `set`, `startvalue` and `endvalue` describe
scan-boundary writes that **the device itself** performs on the
`ScanStart` / `ScanEnd` commands of GEECS scan mode — whoever sends them:
Master Control, or the Bluesky worker under a trigger profile with
`use_scan_mode` (the worker reads them only as a preflight cross-check
against the profile's own writes, `get_scan_boundary_writes`). They are
not a statement about the variable, and outside scan mode they do
nothing. A row whose `set` is `no` carries no live meaning in its value
columns at all.

**Do not infer device state from a served PV that the device never pushes.**
A subscribed variable the device does not include in its push frame leaves
its PV at the initial value — for an enum, index 0, which is whatever the
first choice happens to be. On `Enable.Ch<X>` (choices `on,off`) that reads
`on` for every channel, wired or not. The DB row is the honest source for a
configuration fact; a readback is the honest source only for something the
device actually publishes.
