# GeecsCAGateway — PV Contract

This is the **normative contract** between the gateway (PV producer) and every
Channel Access client — GeecsBluesky's CA-backed ophyd-async devices, the
Archiver Appliance (GeecsArchiver), Canopy's transitional GEECS DB source,
Phoebus and other displays, ad-hoc `caget`/`camonitor` use.
Clients (including GeecsBluesky) *consume* this contract; the gateway owns it.
If gateway behavior and this document disagree, one of them has a bug — fix it
here or there, never by letting them drift silently.

Every claim below is traceable to code, and every stated example is pinned by a
test — see the [test map](#pinned-by-test-map) at the end. Items marked
**(PR #452)** describe behavior that lands with the `fix/strict-shot-plausibles`
branch (gateway 0.5.2), which merges before this document does.

Code anchors: `geecs_core/pv_naming.py` and `geecs_core/transport/`
(the shared access library, `GEECS-Core/`), plus this package's `config.py`,
`channels.py`, `gateway.py`. Design rationale lives in `DESIGN.md`; operations
in `DEPLOYMENT.md`.

---

## 1. PV naming

### Namespace

```
[experiment:]device:variable          readback
[experiment:]device:variable:SP       setpoint (only when the variable is settable)
[experiment:]device:variable          derived readback (when declared)
[experiment:]device:connected         per-device status
[experiment:]cagateway:<suffix>       gateway self-diagnostics
```

Example: `undulator:u_s1h:current` and `undulator:u_s1h:current:SP`.

Every name **component** is lowercase (see normalization below); the only
uppercase in the PV namespace are the fixed structural literals — the `:SP`
setpoint suffix and the `.DESC` description-field suffix.

- `:` is the **reserved namespace separator**, applied only between components
  (`pv_naming.pv_name`). It never appears inside a component.
- The experiment prefix is optional at the model level (`DeviceSpec.experiment`);
  the production entry point (`python -m geecs_ca_gateway --experiment NAME`)
  always sets it, so deployed PVs are three-component. Falsy parts (`None`/`""`)
  simply drop out of the join.
- The device component defaults to the GEECS device name
  (`DeviceSpec.pv_prefix`); the variable component defaults to the GEECS
  variable name (`VariableSpec.pv_suffix`). Both can be overridden per-spec
  (`prefix=` / `pv=`) for curation.

### Component normalization (`pv_naming.normalize_component`)

Within a single component, only `[a-z0-9_]` survives. The exact
transformation is:

1. Leading/trailing whitespace is stripped.
2. Every **run** of characters outside `[A-Za-z0-9_]` — spaces, dots, dashes,
   parentheses, slashes, anything — collapses to a **single** underscore
   (regex `[^A-Za-z0-9_]+` → `_`).
3. Leading and trailing underscores produced by step 2 are stripped.
4. The result is **lowercased**. Case carries no meaning anywhere in GEECS,
   and folding it here makes every derived name case-insensitive to operator
   input: any casing of a GEECS name resolves to the same PV.

Examples (each pinned by a test):

| GEECS name           | PV component     | Why it matters |
|----------------------|------------------|----------------|
| `Trigger.Source`     | `trigger_source` | **The dot is critical**: EPICS parses `.` as the record/field separator, so `Dev:Trigger.Source` would read as field `.Source` of record `Dev:Trigger` |
| `Jet X pos`          | `jet_x_pos`      | spaces |
| `Beam-Current (A)`   | `beam_current_a` | run of ` (` collapses to one `_`; trailing `)` stripped |
| `  padded  name  `   | `padded_name`    | whitespace + run collapsing |
| `MiXeD Case`         | `mixed_case`     | case-folded — PVs are case-insensitive to operator input |

This policy lives in **`geecs_core.pv_naming`** — the one module both the
gateway (producer) and GeecsBluesky's CA devices (consumer) import — so the two
sides can never drift.
GeecsBluesky's event-column mangling (`safe_name`) delegates to the same
function, so a GEECS name mangles identically into a PV component and an
event-document column component (pinned by
`GeecsBluesky/tests/test_utils.py::test_safe_name_agrees_with_the_pv_naming_contract`).

**GEECS-native names are the canonical vocabulary.** Configs, schemas, the
DB, and every user-facing surface speak raw GEECS names; PV names (and event
columns) are derived one-way encodings produced only by this module. Tools
needing the reverse direction use the manifest (below), never string surgery.

### The mapping is lossy — use the manifest

`Trigger.Source`, `Trigger Source`, and `trigger source` normalize to the
same PV component.
**Never reverse-engineer a GEECS name from a PV string.** The gateway holds the
authoritative bidirectional map in `GeecsCaGateway.manifest`
(`PV → (device, geecs_var, kind)` where kind is `"readback"`, `"setpoint"`,
`"derived"`, or `"status"`). For derived PVs, the manifest device is the
source GEECS device whose frame drives the calculation.

### Setpoint PVs — `:SP`

A variable whose **`devicetype_variable.set`** flag is `yes` gets a companion
setpoint PV at the literal suffix `:SP` appended to the full readback name
(`pv_naming.setpoint_pv`, the one place the suffix is applied; the suffix is
deliberately uppercase — a fixed structural literal, not a name component).
Non-settable variables (including the intrinsic timestamp variables) have
**no** `:SP` PV.

Table precision (three DB tables carry a `set` flag with different meanings):
**capability is an inheritance chain** — `devicetype_variable` defines the
type default (settability, min/max/units/tolerance/choices) which every
device instance inherits **unless overridden by a row in `variable`** (the
per-instance definition table). `expt_device_variable.set` is a
per-experiment *scan-write policy* flag (Master Control's scan start/end
machinery) and plays no role in `:SP` creation; `expt_device_variable.get`
selects the monitored/readback subscription set.

The gateway resolves this chain **whole-row** (maintainer-confirmed
semantics, 2026-07-07): when a `variable` row exists for a device+variable
(linked via `variable.devicetype_variable_id`), *every* served field —
settability, name, units, limits, tolerance, choices — comes from that
instance row, with no field-level fallback to the type defaults (an instance
row with NULL limits means that instance has no limits). Instance rows are
ground truth; an instance row with no surviving type link (NULL or dangling
`devicetype_variable_id`) defines an instance-only variable and is served
too. Pinned by the inheritance-chain tests in `tests/test_geecs_db.py`.

### Per-device status PVs — `CONNECTED`, `LAST_SET_ERROR`

Every device gets a connection-state PV: `[experiment:]device:connected`.

- Type: enum with `enum_strings = ["Disconnected", "Connected"]`
  (index 0 = Disconnected, 1 = Connected).
- Severity: `NO_ALARM` while connected; **`MAJOR_ALARM`** with status `COMM`
  while the device's TCP subscription is down.
- Client-read-only.

Every device with at least one settable variable additionally gets
`[experiment:]device:last_set_error` — the most recent failed GEECS set's
message (e.g. `U_S1H/Current: Error occurred during setCurrent - -100.0 -
value not in range (5.000000,-5.000000)`).

- Type: long-string (char-array, capacity 512, UTF-8) — the messages exceed
  the 40-char `DBR_STRING` cap; read with `caget -S`.
- **Sticky**: it is *not* cleared by a later successful set — the `:SP`
  channel's `WRITE`/`INVALID` alarm carries the current/cleared state (§7),
  this PV is the forensic record of what the last failure said. Empty string
  until the first failure. One PV per device (GEECS serializes one command
  per device), so the message names the variable.
- Client-read-only; timestamped at failure time.

### Gateway self-diagnostics — the reserved `CAGateway` namespace

`[experiment:]cagateway:{uptime, heartbeat, devices_connected, version}`
(devIocStats-style; updated by a 5 s status loop; `UPTIME` in seconds,
`VERSION` is the installed package version). The `CAGateway` device component
is **reserved**: a real GEECS device whose PVs would land there trips the
collision guard at startup rather than silently clobbering the status PVs.
The names are minted by `geecs_core.pv_naming.gateway_status_pv`; `heartbeat`
and `devices_connected` are the status the archiver derives
(`GATEWAY_ARCHIVED_STATUS`), and `restart` (below) is a command, never archived.

**`[experiment:]cagateway:restart`** is the one *client-writable* PV in the
namespace (the devIocStats `SYSRESET` pattern): an enum with states
`["Idle", "Restart"]`. Writing `Restart` (label or index 1) makes the gateway
shut down cleanly and exit with the restart code (86); under the shipped
systemd unit that is an automatic relaunch, which — because the served set
rebuilds live from the GEECS database at startup — is also the **DB-resync
mechanism** after a device/get-list edit. Writing `Idle`/0 is a no-op.
Expect a few seconds of CA disconnect; monitors reconnect automatically.
Outside systemd (a foreground run) the process simply exits.

### Long-string (path) PVs

EPICS `DBR_STRING` caps at 40 characters, and GEECS save paths routinely exceed
that. Path-typed variables are therefore served as **char-array PVs**
(`ChannelChar`, capacity 512, UTF-8) per the standard EPICS long-string
convention (areaDetector `FilePath` does the same). Clients should read/write
them as long strings (`caget -S`, ophyd-async handles it natively). Plain
`string` variables stay native 40-char string PVs.

**Images are not served by this gateway.** Image-typed variables are exposed
as **NTNDArray PVs over pvAccess** by `GeecsPvaGateway/` — distributed
instances on the camera servers, minting names with this same `pv_naming`
policy (`undulator:uc_amp2_ir_input:image`), so the namespace is one flat
contract across both protocols. See that package's README/CLAUDE.md for the
image-side behavior (gated subscriptions, latest-wins delivery, timestamps).

---

## 2. Readbacks vs setpoints

```
GEECS device  --TCP push stream (~1–5 Hz)-->  readback PV   (caget / camonitor)
GEECS device  <--blocking UDP set-----------  setpoint PV   (caput :SP)
```

### Readbacks

- Driven exclusively by the device's TCP subscription stream; the gateway fans
  each push frame into the device's readback PVs.
- **Client-read-only** (CA access rights = READ). A `caput` to a readback fails
  cleanly at the client. This is load-bearing: a client write that *stuck*
  would poison the change-suppression cache and freeze the PV at the client's
  value until the hardware next changed (a real, shipped bug — fixed in 0.5.0).
- `caget` serves the cached last value; `camonitor` receives a post per changed
  frame. There is no polling of the device.

### Setpoints

- A `caput` to `…:SP` is forwarded to the device over GEECS's **blocking UDP
  set** *before* the value is stored locally. GEECS sets do not return until
  the device reports convergence (or an error), so **CA put-completion means
  GEECS convergence** — `caput -c` / ophyd-async `set().wait()` block for the
  physical move.
- If the GEECS set fails (rejection, error, timeout), the setter raises, the
  value is **not** stored, and the CA put fails. Correct put semantics: a
  failed put leaves the setpoint PV unchanged. The failure is also published
  as channel state — `:SP` alarm `WRITE`/`INVALID` plus the device's
  `LAST_SET_ERROR` message PV — because a **no-callback write cannot see the
  put fail** (see §7, set-failure observability).
- **Write with put-completion** (`caput -c`, aioca `wait=True`, ophyd-async
  `set()`) whenever you care about the outcome. A plain fire-and-forget
  `caput` returns before the GEECS exchange even starts; its failure surfaces
  only in the CA client library's asynchronous exception handler and the
  alarm/error PVs above. This is Channel Access protocol semantics, not a
  gateway limitation.
- **Set reply ceiling: 600 s default for a converging set, configurable** (`GeecsCaGateway(set_timeout_s=…)`,
  CLI `--set-timeout SECONDS`). A GEECS set has two device replies and the
  ceiling bounds only the second: the command **ACK** (1.5 s, unchanged —
  a dead or refusing device still fails the put in ~1.5 s) and the
  **executed** reply, the device's verdict, sent only once the move
  converged or failed. Only the device knows how long that takes (a 19 mm
  stage move answered `no error` at 32 s — Scan009 of 26_0914, #906 — which
  the former 30 s budget failed and then discarded as stale), so the ceiling
  is minutes, not a liveness signal: the put waits for the device's reply and
  the reply's own status decides. **The ceiling is longer than any client's
  own wait** — the CA client bounds that (the #906 design of record gives
  GeecsBluesky's `CaMotor` a 300 s hard ceiling on its reply wait, bounded by
  readback progress; today's shipped constant is 30 s), and a reply the
  gateway has discarded can never reach a client still waiting for it; keep
  any `--set-timeout` override above every client's wait. The async put
  costs the CA server nothing while it waits, but **exchanges are serialised
  per device** (GEECS devices take one command at a time): an acknowledged
  set whose reply never arrives holds that device's setpoint channel for the
  ceiling, and later `:SP` puts to the same device queue behind it and fail
  at their own client budgets (the device itself would have rejected them at
  once, in ~1.5 s). A reply lost on the wire, or a device that ACKs and then
  never replies, turns that into a ceiling-long stall for the device's sets —
  its readbacks are unaffected. **That ceiling is a converging set's**: a
  variable with a positive DB `tolerance` (`VariableSpec.converges`, the
  worker's `CaMotor` rule, one function: `geecs_core.db.variable_types.has_set_tolerance`).
  **Every other set waits the plain ceiling, 120 s default**
  (`plain_set_timeout_s`, CLI `--plain-set-timeout SECONDS`): the device
  applies it and answers at once, and its clients wait seconds (ophyd's 10 s
  default put, the trigger box's 10 s), so a lost reply holds the device's
  sets for two minutes, not the long ceiling — a lost reply to a
  camera's `Save` put held every later set to that camera for ten minutes,
  and every scan in between failed on it. A move the catalog alone makes a
  motor (`kind: motor` with no DB tolerance) waits the plain ceiling too,
  which outlasts `CaMotor`'s 90 s wait for a reply before it takes the
  readback's word (its still-moving wait past 90 s and its paused-device path,
  each up to 300 s, are capped at it); a
  DB tolerance restores the long one. A write from Phoebus or `caput -c` to
  such a variable that takes longer fails the put and sets
  `LAST_SET_ERROR`, though the device completes the set. Gets keep the transport's short
  10 s default: a read that takes 10 s *is* a dead device.
- The setpoint PV reflects the last *successfully forwarded* put, not the
  device readback. Read state from the readback PV; the `:SP` value is the
  commanded value.
- Write safety — **layered, gateway mirror + GEECS backstop**. `:SP` channels
  serve the DB `min`/`max` span as standard EPICS **control (drive) limits**
  (`DBR_CTRL` metadata — Phoebus sliders bound themselves, ophyd-style
  clients can validate before putting) and enforce them **pre-forward**: an
  out-of-range put fails at the CA layer (`CannotExceedLimits`) before any
  UDP traffic reaches the device. **Rejection, never clamping** — a native
  EPICS `ao` record clamps to `DRVL`/`DRVH`, but clamping here would move
  hardware to a value the client never commanded; failing the put is the
  deliberate choice (and caproto's native semantics). The pre-forward
  ordering is equally deliberate — enforcement inside the value store would
  run *after* the forward, so with DB limits tighter than the device's, the
  hardware would move and the put would then fail.
  - Pre-forward rejection is a *client* error (§7): no `:SP` alarm, no
    `LAST_SET_ERROR` entry — those mirror device-side outcomes only.
  - Control limits are served only for well-formed spans (both bounds
    present, `lo < hi`). Missing, one-sided, or degenerate (`lo == hi`)
    DB rows leave the `:SP` unenforced — a bad row must never brick an
    axis. (`lo == hi` is also caproto's "limits disabled" sentinel.)
  - **GEECS device-side enforcement remains the guaranteed backstop and
    the authority** — unchanged, and it also covers limits the DB doesn't
    express (interlocks, local mode, drift between a DB edit and the next
    gateway restart). A put inside the DB span that the device rejects
    fails with the device's error and drives the §7 alarm/`LAST_SET_ERROR`
    machinery exactly as before.
  - **Drift cuts both ways.** A DB span looser than the device's is
    harmless (the backstop catches it). A DB span *wrong-tight* — or
    widened after the gateway started — hard-blocks valid sets at the CA
    layer until the gateway restarts (restart *is* the DB-resync
    mechanism, §"self-diagnostics"/`RESTART`). Fix the row, bounce the
    gateway.
  - Readback PVs keep the same span as **display** limits only, never
    control limits — see §4 (faithful out-of-range readbacks, e.g. NaN,
    must publish).

---

## 3. Timestamps

### PVs carry GEECS acquisition time, not gateway receive time

Every readback post from a push frame is stamped with a wall-clock timestamp
extracted from the frame via the device's **timestamp ladder**
(`DeviceSpec.timestamp_vars`, default `["acq_timestamp", "systimestamp"]`):

- `acq_timestamp` — true shot time; present only on triggered devices.
  Preferred.
- `systimestamp` — present on every device. Fallback.

Both are LabVIEW-epoch (1904-01-01) seconds; the gateway converts to Unix epoch
by subtracting `2_082_844_800`. A missing rung falls through to the next; a
non-positive (pre-1970, i.e. implausible) result is rejected and also falls
through. If no rung yields a plausible time, caproto defaults to receive time.

### The timestamp variables are also PVs — carrying the RAW LabVIEW value

`Device:acq_timestamp` and `Device:systimestamp` exist as float readback PVs on
every device, holding the **raw LabVIEW-epoch value** (not Unix-converted).
That is deliberate: the same raw value is stamped on saved external assets
(images), so these PVs are the per-device acquisition/synchronicity signal.
They are read-only and have no `:SP`.

### The `0.0` pre-acquisition placeholder

Every float readback channel (including `acq_timestamp`) initializes to `0.0`
before its first update. Clients must treat a **non-positive** `acq_timestamp`
as "no acquisition yet", never as a shot at the epoch. GeecsBluesky's
`CaAcqTimestampReadable` reads non-positive as `None` for exactly this reason.
(Non-triggered devices never push `acq_timestamp`, so their PV stays `0.0`
forever — normal, not an error.)

### Frame-completeness ordering guarantee (PR #452)

**All data variables of a push frame are posted to their PVs before the frame's
timestamp variable(s).** Each PV write is an `await`; without this ordering, a
frame that happened to list `acq_timestamp` first could complete a strict-mode
Bluesky `CaTriggerable.trigger()` on the new shot id while the data PVs still
held the previous frame — pairing shot N's id with shot N−1's values.

Contract for clients: **a monitor callback on `acq_timestamp` (or
`systimestamp`) observes the completed frame** — every data PV of that frame
already holds the frame's values. Among the data variables themselves, device
payload order is preserved (the reorder is a stable sort on
"is-a-timestamp-variable").

Clients must therefore trigger/latch on the timestamp PVs, not on a data PV,
when they need whole-frame consistency. (Cross-*device* correlation remains out
of scope — that is Bluesky's job, see DESIGN.md "scope boundaries".)

### Derived numeric channels

The gateway can load a `geecs-schemas` `DerivedChannels` YAML/JSON overlay from
the configs repo convention
`scanner_configs/experiments/<Experiment>/gateway/derived_channels.yaml` (or an
explicit `--derived-channels PATH` override). That overlay exposes additional
read-only float PVs computed from one source device's numeric push-frame
values, or from multiple source devices with explicit latest-value freshness
semantics.

- A derived channel has one output PV (`device`, `variable`, optional
  `experiment`/`pv` override) and one arithmetic expression.
- Inputs bind expression symbols to `(device, variable)` sources.
- Same-device inputs are **frame-coherent**. The gateway evaluates the
  expression once per source frame, after raw data PVs are posted and before
  that frame's timestamp PVs are posted. Therefore a client latching on the
  source device's timestamp observes raw and derived values from the same
  completed frame.
- Cross-device inputs use **latest-value semantics**. A cross-device derived
  PV recomputes when any input source updates, using the latest cached numeric
  values from the other sources. Such entries must declare `stale_after`
  seconds; if any input is missing or older than that window, the output PV is
  `INVALID_ALARM` / `UDF`. Freshness is also reevaluated by the gateway status
  loop, so a completely quiet input set cannot leave the last computed value
  looking live indefinitely.
- The expression subset is numeric arithmetic only: literals, input symbols,
  `+ - * / % **`, comparisons, boolean `and` / `or` / `not`, unary `+/-`, and
  a small whitelist of `math` functions such as `sqrt`, `exp`, `log`, and
  `log10`. Arbitrary Python, attributes, indexing, and conditionals are
  rejected during gateway startup. Boolean/status expressions are stored as
  `1.0` or `0.0` on the float PV.
- Inputs may be subscribed solely for the calculation; they do not need to be
  exposed as their own readback PVs.

Example Convectron-style declaration shape:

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
```

Derived PV alarm states differ intentionally from raw float readbacks before
first data: a derived output starts at `INVALID_ALARM`/`UDF` until its first
successful computation, rather than serving a valid-looking `0.0` placeholder.
Once live, successful computations write `NO_ALARM`. Failure modes are:

| Condition | Derived PV severity / status |
|---|---|
| Never successfully computed, missing/empty input, or non-numeric input | `INVALID_ALARM` / `UDF` |
| Expression runtime failure, such as division by zero | `INVALID_ALARM` / `CALC` |
| Source device TCP subscription dropped / unreachable | `INVALID_ALARM` / `COMM` |
| Recovery after any failure | Next successful computation writes `NO_ALARM` even when the numeric value is unchanged |

Repeated failures with the same INVALID status do not re-publish on every
source frame; the gateway publishes the transition and keeps the PV invalid
until a successful computation clears it.

Enum/string bad-state expressions and shot-synchronized analysis products are
outside v1. If inputs need a shared shot id, compute the result in analysis,
not as a gateway derived PV.

---

## 4. Type mapping

### DB `variabletype` → PV dtype

The resolution rule is `geecs_core.db.variable_types.effective_vartype`
(GEECS-Core ≥ 0.5.0) — one function shared by this gateway, the PVA gateway
and GeecsBluesky, so a client's declared type always matches the served PV.
The canonical DB source is `devicetype_variable.choice_id` → the `choice`
table (ids 1–4 base types, 5+ option lists); `variabletype` is secondary.

| DB `variabletype` | dtype    | caproto channel | Notes |
|-------------------|----------|-----------------|-------|
| `numeric`         | `float`  | `ChannelDouble` | precision + EGU from DB |
| `string`          | `string` | `ChannelString` | native 40-char string |
| `path`            | `path`   | `ChannelChar` (512, UTF-8) | long-string convention, §1 |
| `choice`          | `enum`   | `ChannelEnum`   | options from the `choice` table |
| `image`, `1darray`| —        | **skipped**     | not scalar CA data |
| *(absent/unknown)*| `float`  | `ChannelDouble` | default |

Resolution quirks (all DB-driven, all pinned by tests):

- The `choice` table's low IDs double as **type descriptors**: when the
  `choices` column is a bare descriptor word (`numeric`, `string`, `path`,
  `image`, `1darray`), it is the *authoritative* type — even when
  `variabletype` says `choice`. (`variabletype='choice'` + `choices='image'`
  is an image variable streaming raw bytes, not a one-option enum.)
- A blank `variabletype` with a real comma-separated option list infers `enum`.
  (Known DB defect, 2026-09-09: 18 Undulator rows carry `variabletype='numeric'`
  with a filter-wheel style list and are served as floats; the fix is
  `variabletype='choice'` in the DB, which flips gateway and clients together.)
- A `choice` with no options, more than **16** options, or any option label
  longer than **26** characters cannot be a CA enum (`DBR_ENUM` limits) and
  degrades to a plain string PV — the option text still round-trips verbatim;
  only the dropdown is lost.
- `int` exists as a dtype (served as `ChannelInteger`) but is reachable only
  via an explicit `dtypes=` override — the DB never produces it.
- Metadata: DB `units` → EGU; DB `min`/`max` → limits, split by channel kind.
  **Readbacks: display limits only, never control limits** — caproto enforces
  control limits on write and would reject faithful-but-out-of-range
  readbacks, notably `NaN` from a failed online analysis, which the contract
  requires be *reported*, not clamped. **Setpoints: the span is additionally
  served and enforced as control (drive) limits** when well-formed (§2).
  GEECS device-side enforcement remains the guaranteed backstop on sets (§2).

### Description — the `.DESC` field

A variable's DB `description` (from the per-instance `variable` table,
resolved through the capability inheritance chain like every other field) is
served as the standard EPICS `.DESC` field: a read-only `<pv>.DESC` string
channel, so `caget undulator:u_s1h:current.DESC` returns the text and Phoebus
/ the archiver pick it up automatically. Only variables with a non-empty
description get a `.DESC` entry (no empty descriptions are served). The text
is clipped to the EPICS **DBR_STRING 40-character** limit at both the DB
column (`VARCHAR(40)`) and in the gateway.

`.DESC` carries **stable identity only** — it is a mutable label with no
history (an edit leaves no archived trace), so time-varying provenance (a
recalibration, a filter swap) belongs in git-tracked config or the elog, not
here. Setpoint (`:SP`) and status PVs do not carry `.DESC`.

### Enum resolution — readback (string → index), **(PR #452)** order

GEECS speaks the option *string* on the wire; CA speaks the option *index*.
Readback resolution (`channels.enum_index`) is, in order:

1. **Exact label match** — wire text equals a choice verbatim.
2. **Numeric-value match** — if the wire text parses as a number, compare by
   *value* against every choice that itself parses as a number: `"2.000000"`
   matches the label `"2"`. Devices stream numeric option values in arbitrary
   float formatting (DG645-style trigger configs have labels like
   `["1", "2", "5"]`), so a numeric label is matched by **value**, never
   mistaken for an index — treating `"2.0"` as index 2 would silently select
   `"5"`.
3. **Index fallback** — *only* when no choice is numeric (e.g. labels
   `["Off", "On"]` with wire value `"1"`), a numeric wire value is interpreted
   as the option index.

If numeric labels exist but nothing value-matches, the update is **skipped with
a warning** (returns `None`) rather than guessed. Unresolvable values never
move the PV.

Setpoint direction (`enum_geecs_value`): a CA put by index or by label maps to
the GEECS option string, which is what the UDP set carries.

### Verbatim wire-text passthrough

String, path, **and enum** variables reach the gateway as the **exact raw wire
text** — they are excluded from the stream's numeric coercion, which is lossy
for text: `'007'` → `7` → `"7"`, `'1.10'` → `"1.1"`, `'1e5'` → `"100000.0"`.
Contract: **`'007'` stays `'007'`** on a string PV, and a numeric-looking enum
label like `"1.0"` survives verbatim for `enum_index`. Numeric variables keep
the historical coercion (int when integral and undotted, else float).

### Float deadband policy — default 0.0

- The per-variable monitor deadband defaults to **0.0**: every frame whose
  value *changed* posts; only **exact repeats** (and NaN→NaN) are suppressed,
  so a static device costs no CA/archiver traffic while every real change is
  visible. At the ~1–5 Hz GEECS stream rate, bandwidth is a non-issue.
- **The DB `tolerance` field is a *set-convergence* criterion, never a monitor
  deadband.** Through 0.5.0 it was wired as the deadband and suppressed real
  sub-tolerance motion from every value monitor — including recorded scan rows
  and s-files (observed live on a magnet PSU: it moved, the readback froze).
  Fixed in 0.5.1; do not reintroduce. Archive-volume control is the separate
  archive deadband below.
- After a reconnect the suppression cache is cleared, so the **first frame
  always posts** even if unchanged (this also clears INVALID severity).
- A non-zero deadband remains available per-variable (`VariableSpec.deadband`)
  as explicit curation; nothing DB-driven sets one.

### Archive deadband — `DBE_LOG` only (the EPICS ADEL)

- A float readback whose DB row carries **`archive_deadband`** (a column on
  `devicetype_variable` and `variable`, beside `tolerance`) flags a change
  `DBE_LOG` only when it moved **more than the deadband from the last
  archived value**, or is the first frame since (re)connect, crosses NaN, or
  carries an alarm transition. Every other change is flagged `DBE_VALUE`
  alone. The Archiver Appliance subscribes `DBE_LOG | DBE_ALARM`, so it skips
  those; displays, ophyd and scans (`DBE_VALUE | DBE_ALARM`) see **every**
  change exactly as above — the archive deadband never touches them.
- **NULL means no archive deadband**: every change is archived.
- **Inheritance is per field for this column alone**: a `variable` (instance)
  row whose `archive_deadband` is NULL takes the `devicetype_variable` value;
  an explicit instance value — `0` for "archive every change" — wins. Every
  other field still inherits wholesale.
- Writes the gateway does not flag (INVALID marking on disconnect) reach every
  subscriber, the archiver included. caproto 1.3.0 delivers every event to
  every monitor regardless of mask, so deadbanded channels apply the mask
  match themselves (`channels.archive_gated`), only for flagged writes.
- An alarm transition is flagged `DBE_ALARM` too, so alarm-only monitors see it —
  including the reconnect frame that clears a disconnect's INVALID/COMM on a
  readback with no curated alarm limits.
- A GEECS database without the column (another facility) reads it as NULL;
  the migration is `deploy/archive_deadband.sql`. NULL, `''` and a non-finite
  value are all "unset".

---

## 5. Alarm / severity policy

What severity means **today**:

| Condition | PV | Severity / status |
|---|---|---|
| Device TCP subscription live, no configured value alarm active | readbacks | `NO_ALARM` |
| Device TCP subscription live, configured scalar limit crossed | that numeric readback | configured severity (`MINOR_ALARM`, `MAJOR_ALARM`, or `INVALID_ALARM`) with status `LOW`, `LOLO`, `HIGH`, or `HIHI` |
| Device TCP subscription dropped / unreachable | all of that device's **readback** PVs | **`INVALID_ALARM`**, status `COMM` — data is stale, last value retained |
| Same event | that device's `CONNECTED` PV | value `Disconnected`, **`MAJOR_ALARM`**, status `COMM` |
| Recovery (first live frame / reconnect) | both | automatic return to live-value severity (`NO_ALARM` unless a configured value alarm is active) |

So: **INVALID on a readback means "not live", not "bad value"** — the held
value is the last known good one. `CONNECTED` is the explicit liveness signal
for Phoebus/alarm layers; prefer it over inferring liveness from data severity.

Value-based alarms are an explicit curated overlay from the optional
`ca_alarm_limits` MySQL table, keyed by `(experiment, device, variable)`.
Only non-null threshold columns apply. The gateway validates rows at startup,
attaches them only to served numeric readbacks, and treats the table as optional:
if it is absent during rollout, the IOC starts with no value alarms. DB `min` /
`max` remain display metadata and are **never** interpreted as alarm limits.
Curated alarm thresholds are evaluated only by the gateway overlay; they are not
exported as native DBR_CTRL alarm/warning limit metadata, because caproto would
otherwise run a second independent limit evaluator on every write.

**Not yet implemented** (be honest with your displays):

- No enum/string bad-state alarms yet; v1 value alarms are scalar limits only.
- The archive deadband (§4) covers float readbacks only; derived channels and
  int/enum/string PVs archive every change.
- A device merely going *quiet* raises no alarm and does not age severity —
  GEECS devices are legitimately silent for seconds (waiting on triggers, slow
  online analysis). Only an actual socket drop marks INVALID. The former gap —
  hard power-off with the socket left open (no TCP FIN) — is closed since
  0.20.0 by TCP keepalive on the subscription socket (pinned by
  `test_subscription_socket_has_keepalive`): the OS probes the idle peer and a
  dead one resets the connection, which surfaces as the ordinary drop path
  above. Detection latency is the keepalive budget (roughly a minute with the
  defaults: 30 s idle + 3 probes × 10 s), not instant. Probes are answered by
  a live peer's TCP stack even when the application is silent, so quiet
  devices still never alarm.
- Setpoint PVs carry no alarm semantics; a failed put raises at the client
  instead.

---

## 6. Collision rules

At `pvdb` build time (startup), every PV registers in the manifest:

- **Exact duplicates are tolerated**: the same `(device, geecs_var, kind)`
  registering the same PV twice is a no-op. The GEECS DB genuinely lists some
  variables more than once (real case: `U_GhostFilters`), and
  `from_db_metadata` also dedupes rows defensively.
- **Genuine collisions raise**: a *different* source mapping to an existing PV
  name (e.g. `Trigger.Source` and `Trigger Source` on one device, both
  normalizing to `trigger_source`) raises `ValueError` at startup. Never a
  silent clobber; the gateway refuses to start until the overlay renames one.
- **The status namespace is reserved**: per-device `…:connected` and the
  `[experiment:]cagateway:*` diagnostics go through the same guard, so a GEECS
  variable named `CONNECTED` or a device named `CAGateway` is a startup error,
  not a shadowed status PV.

---

## 7. Failure semantics

### Set-failure observability — alarm + `LAST_SET_ERROR`

Live-verified against real hardware (U_S1H `Current`, 2026-07-23): an
out-of-range set is ACKed `accepted` by the device, then fails in the exe
reply (`error,… value not in range …`). The gateway surfaces that outcome
three ways, so no client class is blind to it:

1. **Put-completion** (callback writers): the caput fails with
   `ECA_PUTFAIL`; the exception text carries the GEECS message. The value is
   not stored (§2).
2. **`:SP` channel alarm** (monitor clients): a failed set stamps the
   setpoint channel `WRITE`/`INVALID`; the next successful set clears it to
   `NO_ALARM`. Transitions only — repeated identical failures do not
   re-publish. Alarm-sensitive Phoebus widgets show the failure with no
   screen changes.
3. **`device:last_set_error`** (any reader): the failure message, sticky
   until overwritten by the next failure (§1).

Scope: the alarm/error PVs mirror **GEECS forward outcomes** only. A put the
gateway rejects before any UDP exchange (an uncastable value, or an
out-of-control-limits value — §2) fails the caput but leaves them untouched;
an unresolvable enum label forwards verbatim (§4) and alarms only when GEECS
rejects it. Fire-and-forget writes can never see
the put fail — that is CA protocol semantics; use put-completion (§2). The
alarm/`LAST_SET_ERROR` surface is a net for *device-side* failures only —
a pre-forward control-limit rejection is visible to put-completion writers
(and the gateway log) alone, so a fire-and-forget out-of-range write
vanishes without a PV trace. Accepted trade-off: the served `DBR_CTRL`
metadata lets well-behaved clients (sliders, ophyd-style limit checks)
refuse the value before ever putting.

### Per-device startup fault tolerance

- One device failing its UDP bind at `connect()` (e.g. an unroutable IP making
  local-interface detection fall back to `""` → `EADDRNOTAVAIL` on PPP/VPN
  links) is **logged loudly and skipped**; the other N−1 devices start
  normally. The skipped device's readbacks still stream over TCP; only its
  setpoint writes fail — with **`GeecsConnectionError`** ("bind failed at
  startup") — until the gateway restarts.
- Devices unreachable over TCP at startup are also non-fatal: the per-device
  supervisor retries with exponential backoff (0.5 s → 30 s cap by default),
  and the PVs sit at INVALID / `CONNECTED=Disconnected` until the device
  appears. Down/up transitions are logged once per episode, not per attempt,
  and posted once: a failed retry re-writes no readback already INVALID/COMM,
  no `CONNECTED` already in its state, and no unchanged
  `cagateway:devices_connected` count (each such write was an archived
  sample: a device left off posted every 30 s).
- Once a device's backoff hits its ceiling, the supervisor re-queries the
  device's endpoint from the GEECS DB before further dials (0.20.0, pinned by
  `test_endpoint_re_resolve_heals_moved_device`) — a device app that
  re-registered on a different host/port heals without a gateway restart, and
  its UDP set client follows the move. A failed re-resolve (DB unreachable)
  keeps the last known endpoint; restarting the gateway remains the resync
  mechanism for everything else (added/removed devices and variables).
- Whole-experiment config build (`from_geecs_experiment`) skips (with a
  warning) any device whose spec cannot be built from the DB.

### UDP reply correlation — and the uncorrelatable ACK

The GEECS set/get exchange is command → ACK (same port) → exe reply (port+1).
Exchanges on one device are serialized by a lock, but a **late** exe reply from
a timed-out exchange can arrive during the next one. Exe replies name their
variable (field 2, either bare `Var` or the hardware's command echo
`getVar`/`setVar` — both accepted), so each exchange only accepts replies
matching its own variable; everything else — including malformed replies with
fewer than four `>>` fields, which carry no attributable variable — is logged
at warning level and **discarded**, and a genuinely lost reply surfaces as an
exe timeout rather than a mis-attributed value.

**Documented limitation**: the ACK is a bare `accepted`/`ok` token with no
identifying field and *cannot* be correlated. A stale positive ACK from an
abandoned exchange is indistinguishable from the real one — and harmless, since
the real ACK is then dropped as stale and the exe stage still correlates by
variable. A stale *negative* ACK could spuriously fail an exchange that would
have succeeded; at GEECS's one-command-at-a-time pace this is accepted risk.

### TCP push-frame parsing — anchored on subscribed names

Push frames are `Dev>>shot>>var1 nval,val1 nvar,var2 nval,val2 nvar…`. Values
may contain commas (paths), `>>`, even newlines — so the frame is **not**
comma-tokenized. The parser anchors on the *subscribed variable names* (known
from the DB, never containing commas) followed by the literal ` nval,` token,
taking the value non-greedily up to the ` nvar` at a genuine pair boundary;
longer names are tried first so a name that is a prefix of another cannot
shadow it. Unsubscribed pairs in the frame are skipped cleanly.

**Documented residual ambiguity**, inherent to the wire format: a value that
itself contains the full boundary text `` nvar,<comma-free-text> nval,`` is
indistinguishable from a real pair boundary and will be truncated there. (The
legacy GEECS-PythonAPI parser truncates at the *first* ` nvar` regardless, so
this parser is strictly more tolerant.)

### A client that does not read its monitors is disconnected

A CA client must keep reading its circuit. Each circuit queues at most
10000 monitor updates (caproto's `MAX_TOTAL_SUBSCRIPTION_BACKLOG`)
waiting to be sent. A client whose queue is full and that takes no
update for 2 s is disconnected, and the gateway logs one WARNING naming
it. Its channels go disconnected; if the client is alive it reconnects,
resubscribes, and gets the current value on subscribe, never a stale
value presented as live. Other clients' monitors pause for at most
those 2 s per client disconnected. "Takes an update" is measured at
the gateway's queue, which moves one send batch (up to about 64 kB) at
a time: a client that is more than 10000 updates behind and reads less
than about one batch every 2 s is disconnected even though it is
reading. One that keeps up with that is not, but while its queue is
full it paces delivery to every client.

### Monitor-delivery stall: the gateway restarts itself

The backstop: if the gateway's CA server stops delivering monitor
events anyway (updates queued for clients and none taken for 30 s,
while gets still answer), the gateway logs the evidence and exits with
code 87; the service manager relaunches it. A client sees what any
gateway restart looks like: every channel disconnects, then reconnects
within seconds of the relaunch, and monitors resume with the current
value on subscribe. A gateway with nothing changing, or nobody
subscribed, never trips it.

### Stream-value fan-out failures

A frame value that cannot be coerced to its PV's dtype (a DB type mismatch), or
an enum value that does not resolve, is skipped with a **once-per-variable**
warning (not ~5 Hz spam); the PV keeps its previous value. A callback exception
never kills the listener.

---

## Pinned-by test map

All in `GeecsCAGateway/tests/` unless noted. Rows marked *(PR #452)* land with
that branch and are part of this contract's target behavior.

| Contract claim | Pinned by |
|---|---|
| Component normalization (dot, spaces, runs, strip, lowercase) | `test_naming.py::test_dot_becomes_underscore`, `::test_spaces_collapse_to_underscores`, `::test_mixed_bad_chars_collapse`, `::test_components_are_lowercased` |
| Event-column mangling delegates to the same policy | `GeecsBluesky/tests/test_utils.py::test_safe_name_agrees_with_the_pv_naming_contract` |
| `[experiment:]device:variable` assembly (lowercase), prefix optional, overrides | `test_naming.py::test_pv_name_for_with_experiment_prefix`, `::test_pv_name_for_without_experiment`, `::test_variable_spec_explicit_pv_wins`, `::test_device_prefix_defaults_to_name`; `test_pv_contract.py::test_pv_name_drops_falsy_parts_and_normalizes` |
| Manifest as authoritative map; `:SP` only when settable | `test_gateway.py::test_experiment_prefix_and_manifest`, `::test_pvdb_contains_readback_and_setpoint` |
| Genuine collision raises; exact duplicates tolerated | `test_gateway.py::test_pv_name_collision_raises`; `test_config_from_db.py::test_from_db_metadata_dedupes_duplicate_variables` |
| Reserved `CAGateway`/status namespace guarded | `test_gateway.py::test_pvdb_has_connected_and_gateway_status_pvs`; `test_pv_contract.py::test_status_pv_namespace_is_collision_guarded` |
| `cagateway:restart` triggers clean shutdown; `Idle` is a no-op; exit code 86 | `test_pv_contract.py::test_restart_pv_requests_clean_shutdown`; `test_gateway.py::test_run_returns_the_restart_code_on_restart_request`; `test_entrypoint.py::test_main_exits_with_the_run_status` |
| A client whose queue is full and takes nothing for the grace is disconnected with one WARNING; the others pause about one grace; a reading client rides out bursts above its backlog; no circuit or task is left by any disconnect | `test_watchdog.py::test_the_gateway_disconnects_an_unread_client_and_delivers_on`, `::test_a_reading_client_rides_out_bursts_above_its_backlog`, `::test_unread_circuits_are_cleaned_up`, `::test_reading_clients_that_hang_up_mid_traffic_leave_nothing`, `::test_a_busy_then_quiet_gateway_runs_on` |
| Monitor-delivery stall (updates queued, none taken for 30 s): evidence logged, exit 87 for a relaunch; a busy or quiet gateway runs on | `test_watchdog.py::test_one_unread_client_parks_monitors_for_every_client`, `::test_the_gateway_logs_the_evidence_and_exits_on_a_stall`, `::test_a_busy_then_quiet_gateway_runs_on`, `::test_a_stalled_queue_trips_at_the_limit`, `::test_a_busy_queue_never_trips`, `::test_a_quiet_queue_never_trips`, `::test_startup_is_not_a_stall`; `test_entrypoint.py::test_main_exits_with_the_run_status`, `::test_the_two_exit_statuses_differ` |
| Readbacks client-read-only; setpoints writable | `test_gateway.py::test_readback_channels_deny_client_writes` |
| Stream → readback; caput `:SP` → GEECS → readback | `test_gateway.py::test_stream_updates_readback`, `::test_setpoint_write_reaches_geecs` |
| Failed GEECS set ⇒ CA put fails, value not stored | `test_pv_contract.py::test_setpoint_put_failure_leaves_value_unstored` |
| Failed set alarms `:SP` WRITE/INVALID, success clears; pre-forward client errors don't alarm | `test_pv_contract.py::test_setpoint_put_failure_stamps_write_invalid_alarm`, `::test_client_value_error_does_not_alarm_setpoint` |
| Failure alarm published, transition-only; clear rides the value publish | `test_pv_contract.py::test_failed_set_alarm_is_published_on_transition_only` |
| Out-of-range set end-to-end: ACK accepted + exe error ⇒ put fails, alarm, sticky `LAST_SET_ERROR`; PV only on settable devices | `test_gateway.py::test_out_of_range_set_fails_put_alarms_sp_and_records_error`, `::test_last_set_error_pv_exists_only_for_settable_devices` |
| Minutes-long configurable set reply ceiling (an ACKed set answered at 32 s completes; a reply is dropped as stale only past the ceiling); 10 s get budget | `test_gateway.py::test_setpoint_write_uses_move_budget_timeout`, `::test_set_timeout_is_configurable`, `::test_acknowledged_set_replying_after_30s_completes_the_put`, `::test_reply_past_the_ceiling_is_the_only_stale_discard`, `::test_get_uses_standard_exe_timeout`; `test_entrypoint.py::test_set_timeout_flag` |
| The long ceiling for a converging set (positive DB tolerance) only; every other set waits the 120 s plain ceiling, configurable | `test_gateway.py::test_a_set_that_does_not_converge_waits_the_plain_ceiling`, `::test_plain_set_timeout_is_configurable`; `test_config_from_db.py::test_a_positive_db_tolerance_makes_a_set_converge`; `test_entrypoint.py::test_main_returns_normally_without_restart`; `GEECS-Core/tests/test_variable_types.py::test_has_set_tolerance` |
| Timestamp ladder, LabVIEW→Unix, implausible rejected | `test_gateway.py::test_extract_timestamp_converts_labview_to_unix`, `::test_extract_timestamp_ladder_prefers_first_present`, `::test_extract_timestamp_none_when_absent_or_implausible`; `test_config_from_db.py::test_timestamp_ladder_default_prefers_acq_then_sys` |
| PV stamped with device time; timestamp PVs carry raw LabVIEW value | `test_gateway.py::test_pv_timestamp_from_systimestamp`, `::test_timestamp_vars_exposed_as_pvs_with_raw_value` |
| `0.0` pre-acquisition placeholder | `test_pv_contract.py::test_float_readback_initializes_to_zero_placeholder` |
| Frame ordering: data before timestamps *(PR #452)* | `test_gateway.py::test_callback_posts_timestamp_variables_last` |
| Subscription socket keepalive (half-open detection, #611); reconnect endpoint re-resolve at backoff ceiling, resolver failure keeps old endpoint | `test_gateway.py::test_subscription_socket_has_keepalive`, `::test_endpoint_re_resolve_heals_moved_device`, `::test_endpoint_resolver_failure_keeps_old_endpoint`; `GEECS-Core/tests/test_transport.py::TestTcpSubscriber::test_keepalive_enabled_by_default`, `::test_keepalive_can_be_disabled` |
| Derived-channel manifest kind and numeric output PV metadata | `test_derived_channels.py::test_derived_pvdb_has_numeric_readback_and_manifest` |
| Derived-channel expression subset and cross-device `stale_after` schema rule | `test_derived_channels.py::test_expression_evaluator_supports_convectron_formula`, `::test_expression_evaluator_supports_status_logic`, `::test_expression_evaluator_bool_ops_publish_binary_floats`, `::test_expression_evaluator_rejects_non_numeric_python`, `::test_derived_channel_schema_requires_stale_after_for_cross_device` |
| Derived values evaluate from one source frame; derived-only inputs are subscribed without raw PVs | `test_derived_channels.py::test_derived_channel_updates_from_same_source_frame`, `::test_derived_only_input_is_subscribed_without_raw_pv` |
| Cross-device derived values use latest fresh inputs and invalidate on stale input or source disconnect | `test_derived_channels.py::test_cross_device_derived_channel_uses_latest_values`, `::test_cross_device_derived_channel_marks_stale_input_invalid`, `::test_cross_device_quiet_sources_mark_stale_invalid`, `::test_cross_device_source_disconnect_marks_dependent_derived_invalid` |
| Derived alarm states: initial/missing input UDF, expression failure CALC, reconnect recovery with unchanged value, repeated INVALID transition-only | `test_derived_channels.py::test_derived_pvdb_has_numeric_readback_and_manifest`, `::test_missing_derived_input_marks_invalid_udf`, `::test_derived_expression_failure_marks_invalid_calc`, `::test_derived_reconnect_clears_invalid_even_when_value_unchanged`, `::test_repeated_derived_failure_does_not_republish_invalid` |
| DB type mapping, descriptors, enum degradation, blank-type inference | `test_config_from_db.py::test_from_db_metadata_maps_variable_types`, `::test_choice_pointing_at_type_descriptor_is_skipped`, `::test_blank_variabletype_inferred_from_choices`, `::test_choice_without_options_falls_back_to_string`, `::test_choice_exceeding_ca_enum_limits_falls_back_to_string` |
| Long-string path PVs (>40 chars round-trip both directions) | `test_channels.py::test_cast_path_decodes_char_arrays`, `::test_path_readback_holds_long_string`, `::test_path_setpoint_forwards_full_text` |
| Enum label↔index both directions over the gateway | `test_channels.py::test_enum_index_maps_label_to_index`, `::test_enum_geecs_value_index_and_label`; `test_gateway.py::test_enum_readback_and_setpoint` |
| Enum numeric-label value-match, no index guess *(PR #452)* | `test_channels.py::test_enum_index_numeric_labels_match_by_value_not_index`, `::test_enum_index_numeric_labels_no_value_match_is_none`, `::test_enum_index_index_fallback_only_without_numeric_labels` |
| Verbatim text passthrough (`'007'`, `'1.10'`, `'1e5'`) | `test_transport.py::TestTcpSubscriber::test_string_value_reaches_callback_verbatim`, `::TestSubscriptionFrameParsing::test_string_dtype_values_pass_through_verbatim` |
| Deadband 0.0 from DB (`tolerance` never a deadband) | `test_pv_contract.py::test_db_tolerance_is_not_used_as_monitor_deadband` |
| Zero deadband: every change posts, exact repeats suppressed | `test_pv_contract.py::test_zero_deadband_posts_changes_suppresses_exact_repeats` |
| Explicit non-zero deadband suppression | `test_gateway.py::test_deadband_suppresses_small_changes` |
| Archive deadband: `DBE_LOG` only beyond the band (drift, first frame, NaN, alarm transitions), live monitors unthrottled; NULL archives every change; unflagged writes reach every monitor; its own DB field, `tolerance` untouched | `test_pv_contract.py::test_archive_deadband_gates_only_the_archivers_events`, `::test_alarm_change_inside_the_deadband_is_archived`, `::test_reconnect_clearance_reaches_alarm_only_monitors`, `::test_no_archive_deadband_reaches_every_monitor`, `::test_unflagged_writes_still_reach_the_archiver`, `::test_archive_deadband_comes_from_its_own_db_field` |
| `archive_deadband` per-field inheritance (NULL / `''` / non-finite = unset) (instance NULL → type value, explicit instance value wins); DB without the column reads NULL | `GEECS-Core/tests/test_geecs_db.py::test_archive_deadband_falls_back_to_the_type_row`, `::test_an_explicit_instance_archive_deadband_wins`, `::test_an_empty_or_non_finite_archive_deadband_is_unset`, `::test_a_database_without_the_column_reads_as_unset` |
| Limits split by kind (readback display-only + NaN reported; `:SP` control limits) | `test_config_from_db.py::test_pvdb_built_from_db_spec_has_limits`; `test_gateway.py::test_nan_readback_accepted_despite_limits` |
| Out-of-ctrl-limit put rejected pre-forward (no UDP, no alarm/`LAST_SET_ERROR`); degenerate spans stay unlimited; device backstop still alarms behind the gate | `test_pv_contract.py::test_out_of_ctrl_limit_put_rejected_before_forward`, `::test_missing_or_degenerate_db_span_stays_unlimited`; `test_gateway.py::test_ctrl_limit_gate_layers_with_device_side_rejection` |
| Optional `ca_alarm_limits` table; curated scalar alarms attach only to served numeric readbacks | `test_geecs_db.py::test_get_ca_alarm_limits_returns_validated_rows`, `::test_get_ca_alarm_limits_missing_table_is_fail_open`; `test_config_from_db.py::test_alarm_limits_validate_order_and_presence`, `::test_from_geecs_experiment_attaches_numeric_alarm_limits` |
| Value alarm severity/status on live readbacks; disconnect INVALID wins until next live frame | `test_gateway.py::test_value_alarm_limits_set_live_readback_severity`, `::test_invalid_liveness_overrides_value_alarm_until_live_frame` |
| INVALID on drop, auto-recovery; CONNECTED MAJOR while down | `test_gateway.py::test_reconnect_and_validity`, `::test_set_connected_updates_pv_severity_and_count` |
| A failed retry posts nothing new: INVALID, CONNECTED and the connected count on transition only | `test_pv_contract.py::test_repeated_disconnect_posts_the_transition_once`, `test_gateway.py::test_set_connected_posts_transitions_only` |
| Per-device bind-failure tolerance; clean caput error afterward | `test_gateway.py::test_one_device_bind_failure_does_not_abort_startup`, `::test_setpoint_write_without_udp_client_raises_cleanly` |
| UDP reply correlation, echo form, malformed/stale discard | `test_udp_reply_correlation.py` (whole module) |
| TCP parse anchoring: commas/`>>` in values, prefix names, unsubscribed pairs | `test_transport.py::TestSubscriptionFrameParsing` (whole class) |
| Uncoercible value: skip + warn once | `test_gateway.py::test_uncoercible_value_warns_once_and_skips` |
