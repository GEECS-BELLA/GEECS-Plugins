# GeecsPvaGateway — Developer Context for Claude

The **PVA peer of GeecsCAGateway**: a pvAccess server exposing GEECS camera
images — and, since 0.12.0, the devices' array variables (lineouts, scope
traces) — as NTNDArray PVs. Same access-layer doctrine as the CA gateway (DB is
the source of truth, `pv_naming` is the one naming policy, GEECS wire protocol
via GEECS-Core's transport), but deployed **distributed** — one instance per
Windows camera server, serving only that host's cameras — because a central
process relaying ~100 cameras is a bandwidth bottleneck (`GeecsCAGateway/
DESIGN.md`: "images stay off CA; data stays at the edge").

```
LabVIEW camera device --loopback TCP push--> this gateway --NTNDArray--> the scan worker / any PVA client
```

The central CA gateway and these instances are peers in one flat namespace:
CA/PVA search finds whichever server owns a PV; nothing proxies pixels.

This is **load-bearing production infrastructure, not a prototype**: deployed
fleet-wide for Undulator since 2026-08 (one NSSM instance per active camera
server; the scan worker's file-plugin stacks and live optimizer frames, and
any p4p/ophyd-async client, consume it live). Each instance retires with its
host: a camera server converted to a Linux IOC host serves its cameras
natively (areaDetector, from the IOC; the private repo geecs-epics) and
leaves `[pva] addr_list`.
Treat its externally observable behavior — PV names, NTNDArray shape,
instance-PV semantics — as a contract.

## Package Layout

```
geecs_pva_gateway/
  __main__.py   # geecs-pva-gateway --experiment NAME [--host IP] [--devices A,B]
                #   [--roster-interval S] [--list]
                #   + `geecs-pva-gateway fleet` (read-only fleet probe, fleet.py)
  config.py     # DeviceSpec / PvaGatewayConfig; DB-scoped served set
                #   (enabled devices on this host's IP with a stream variable:
                #   image-typed, or 1darray-typed and not excluded by
                #   geecs_core.db.device_streams — the exclusions are
                #   GEECS-Core's per-devicetype declaration)
  streams.py    # per-variable decode + shape: IMAQ for an image; the three
                #   array wire shapes (geecs_data_utils.io.arrays, sniffed)
                #   → float64 in physical units at native length (never
                #   padded; the plugin settles a stack's shape on the first
                #   fresh frame — re-declaring the held frame's, #1023 — and
                #   drops + counts a frame of another shape after that); a waveform's
                #   x0/dx/samples ride as NTNDArray attributes and, on an
                #   array variable's stack, as per-frame attributes
                #   (wave_x0 / wave_dx / wave_samples, NaN for non-waveforms)
  fleet.py      # fleet roster: camera servers from the DB per experiment,
                #   each marked deployed by config.ini [pva] addr_list
                #   (absent = not deployed: no instance, not an outage);
                #   probe_fleet/fleet_main = the `fleet` subcommand that
                #   scripts/fleet_status.sh calls (lines + one role= record)
  server.py     # GeecsPvaGateway + per-camera worker: gated + supervised
                #   subscription (+ :connected state per variable, DB endpoint
                #   re-resolve at the backoff ceiling, #854), decode off-loop,
                #   latest-wins posting (the last decoded frame is kept for
                #   the plugin's arm, #894), the served-set re-read on a
                #   timer over one live StaticProvider (#943),
                #   version/heartbeat/restart/devices instance PVs
                #   (restart -> exit 86)
  file_plugin.py # HdfFilePlugin (#806): one per stream variable, the
                #   areaDetector NDFileHDF5 PV set (+ Rewind, WriteStatus,
                #   WriteMessage) over a single writer thread; lossless
                #   intake before the latest-wins slot; NDFileHDF5 layout
  diff.py       # `geecs-pva-gateway diff`: plugin stacks vs native PNGs
                #   per scan (the rollout's parity check)
deploy/
  bootstrap.ps1   # one-time per-box setup (venv, firewall, NSSM service with
                  #   USERPROFILE override -> service-owned profile; installs
                  #   Python 3.11 itself when `py -3.11` is missing)
  launch.bat      # pull-on-restart launcher (fleet pins offline from the
                  #   share's wheel cache, then reinstall from the shared
                  #   GEECS-Plugins clone; its checked-out commit = fleet pin)
  requirements-fleet.txt # exact pins of external deps added after bootstrap
                  #   (the closure: --no-deps on both sides); h5py first
  stage_wheels.sh # downloads the pins' win_amd64/cp311 wheels into
                  #   <Active Version>/pva-wheels beside the share clone
  gen_fleet_status.py # --experiment X -> fleet_status_<x>.bob from
                  #   fleet.py's roster (DB + [pva] addr_list); rerun + commit
                  #   when the fleet changes, never hand-edit
  fleet_status_undulator.bob # GENERATED Phoebus fleet screen (HTU, the
                  #   reference deployment): version/heartbeat/restart per
                  #   deployed host, a "not deployed" label otherwise
tests/
  test_config.py  # scoping/naming units (fake DB rows, no network)
  test_fleet.py   # roster derivation, the [pva] addr_list deployed mark,
                  #   the generated screen's rows, the fleet probe's lines +
                  #   record and the `fleet` dispatch (fake DB/getter, no network)
  test_server.py  # end-to-end over a binary wire-format fake camera +
                  #   isolate=True PVA server
  test_entrypoint.py # CLI exit codes (incl. the restart code 86 contract),
                  #   the roster re-read's CLI wiring
  test_roster.py  # the served-set re-read (#943) over a scripted resolver:
                  #   add, remove, deferred removal mid-capture, last-good
                  #   set on a failed/slow read, the empty set, a device in
                  #   both sets kept, a colliding newcomer refused
  test_file_plugin.py # the PV contract pinned by the stock ophyd-async
                  #   ADHDFDataLogic over a real NDFileHDF5IO on pva://;
                  #   session semantics (arming on the held frame, the
                  #   first fresh frame's re-declare + post order, dedupe,
                  #   stale, rewind, counters, no directory creation, no
                  #   empty file)
  test_diff.py    # the parity tool
  test_deploy_files.py # the launcher's package list + wheel step, the pins'
                  #   consistency with pyproject (name and specifier)
```

## Architecture (one asyncio loop)

- **Per-device worker, per-variable subscriptions**: the worker owns the
  device's stream `SharedPV`s (images and arrays alike; an array PV is a
  1-D or `(n, 2)` float64 NTNDArray); each stream variable gets its own
  `GeecsTcpSubscriber` (loopback in production), **gated per variable** — p4p
  `onFirstConnect`/`onLastDisconnect` refcount client channels; zero clients
  on a variable ⇒ no subscription, no flatten/send in LabVIEW, no decode
  here — except the file plugin's one-frame seed at worker start (#1216). Watching `image` never costs anything for `processed image`.
- **Collision guard**: PV naming is lossy (normalization), so `run()` refuses
  to start if two (device, variable) sources land on one PV name — same
  doctrine as the CA gateway's manifest guard.
- **Supervision**: while gated on, a supervisor loop reconnects with
  exponential backoff (0.5→30 s) whenever `wait_disconnected()` returns —
  actual socket drops only; silence is not a drop (same doctrine as the CA
  gateway's device supervisors; a box ARMED through a long move pushes
  nothing for tens of seconds, #894). Each variable's `<image PV>:connected`
  (NTEnum `Idle` / `Disconnected` / `Connected`, MAJOR alarm while down)
  shows that subscription's state — `Idle` is "gated off, nothing known"
  (`Connected` with no client is the held-frame seed, below; a seed alone
  never posts `Disconnected`),
  so a client wanting the verdict holds a monitor on the image PV for one
  gating round-trip. Once the backoff sits at its ceiling the endpoint is
  re-asked of the DB (`endpoint_resolver`, the CA gateway's idiom) and a
  moved port redialed; a move off this host is logged, never adopted
  (#854).
- **Frame path**: push frame → timestamp ladder (`acq_timestamp` →
  `systimestamp`, LabVIEW→Unix, else receive time) → **latest-wins slot** per
  variable → decode (`streams.py`: IMAQ for an image, the array wire shapes
  at native length for an array) in the default executor, off
  the event loop → `pv.post(image, timestamp=...)`. A stalled consumer drops
  stale frames; nothing ever backlogs. Completeness lives in the GEECS file
  path, not this stream.
- **File plugin** (`file_plugin.py`, #806): a second consumer of
  the push frame with the *opposite* delivery contract — lossless within
  a capture session — branching off in `_on_frame` **before** the
  latest-wins slot. Per stream variable (image or array): the `NDFileHDF5IO` PV set under
  `<image PV>:hdf1:` (prefix minted by `geecs_core.pv_naming.hdf_plugin_prefix`),
  one writer thread owning all session state and the file handle (puts
  and frames only enqueue). `Capture=1` zeroes the session readbacks
  (`NumCaptured_RBV` first — the stock logic baselines on it, #853),
  retains the variable's subscription like a client and completes at
  once on the frame the worker already holds for the variable, declaring
  its shape as the stream geometry (#894: a strict run arms with the box
  ARMED and a gated run with it OFF, and a camera pushes nothing in
  either state — `UC_ModeImager`, ARMED 26 s, a fresh subscription, no
  push in 8 s — so waiting for a push at the arm failed the run's first
  prepare; the held frame is the fallback for exactly that). The held
  frame is as current as the variable's last subscription, which
  `Capture=0` released, so its shape is **provisional**: the session's
  first fresh frame re-declares the geometry (the `ArraySize*` /
  `DataType_RBV` PVs) when its shape differs — the MagSpec lineouts'
  energy axis changed between scans (#1023) — and the stack opens at that
  shape; the stale replay a new subscription is greeted with is
  stale-skipped before the shape is looked at, so only a real new frame
  re-declares; the geometry posts before `NumCaptured_RBV` advances (a
  reader that notices the first frame reads the current shape — the
  Bluesky side describes the stream lazily for that reason); once the
  stack is open its shape is fixed for the session and a frame of
  another shape is dropped and counted. The held frame is never written.
  A never-decoded variable waits `ARM_TIMEOUT_S` for its first push.
  Never-decoded used to be every camera after each gateway restart until
  its first session got a push. Now the worker **seeds** the held frame
  as it starts (`_DeviceWorker.seed`, at startup and for a roster
  newcomer, #1216): one retain per plugin variable, released by the
  first decoded frame. With the box free-running in STANDBY that costs
  one frame per variable. A quiet box (laser off) leaves the seed open
  and idle until the first shot. A seed that cannot get a frame lapses
  rather than hold the subscription: on an unreachable device (enabled in
  the DB, app down) at the first failed connect — no reconnect loop, no
  `Disconnected` alarm, no traceback — retried every roster tick at the
  roster's current endpoint (`note_endpoint`: a seed alone never reaches
  the supervisor's #854 re-resolve), so a camera app started after its
  gateway is seeded within a tick or two on whatever port (no retry with
  `--roster-interval 0`); after `SEED_DECODE_BUDGET` (3) undecodable
  frames in a row, for good. This is the one subscription no client
  asked for; `seed_held_frames=False` turns it off (tests that pin the
  gating). Frames are deduped on `acq_timestamp` and
  stale-filtered against a watermark set at `Capture=1` and moved by
  `Rewind` (truncate to N, drop older-stamped arrivals: the worker's zero
  at a fresh session — the deleted gated batch also trimmed with it; a
  strict refire never rewinds); `NumCaptured_RBV` posts after each frame is on disk, and an
  accepted frame clears `WriteStatus` / `WriteMessage` (they name the
  writer's state now, not a frame it refused shots ago — a `FilePath` put
  and `Capture=1` clear them too); `Capture=0` stamps the reconciliation
  counters and closes. Beside the
  two frame stamps the plugin writes the device's **subscribed scalars**
  per frame (`DeviceSpec.scalar_variables`, from
  `geecs_core.db.scalar_policy.GeecsDbScalarPolicy` filtered by
  `geecs_core.db.variable_types.scalar_attribute_variables` — the same
  rule the worker builds a device's row from; numeric types only, the
  timestamp ladder excluded) as `<device>-hdf-<variable>-<scalar>`
  `DOUBLE` attributes, declared in `NDAttributesFile` so the stock data
  logic describes them as stream columns; their values come from the
  frame's own TCP push (the one subscription is widened by the list,
  `_DeviceWorker.subscription_variables`), `NaN` when absent. Frames **and those attribute
  datasets** are written **compressed by default** (`Compression`
  defaults to `zlib` → shuffle + gzip level 1, built-in HDF5 filters,
  self-describing: no reader learns anything) — one switch governs both.
  For the attributes it is not a nicety: their chunk is
  `ATTRIBUTE_CHUNK` (16384) f8 slots that a scan fills a few dozen of,
  HDF5 commits the whole chunk on first write and rewrites every dirty
  chunk on the per-frame flush, so uncompressed they cost ~1.7 MB of
  SMB write traffic **per frame** to carry ~100 bytes of numbers.
  The chunk shape stays 16384 either way: ophyd-async hard-codes
  `chunk_shape=(16384,)` in the stream resource it hands Tiled
  (`epics/adcore/_data_logic.py` — "NDAttributes appear to always be
  configured with this chunk size"), so that is the chunking Tiled
  registers; the file has to match the declaration, not the other way
  round. Nothing *enforces* it — Tiled's consolidator validation is
  opt-in via a `_validate` parameter ophyd-async does not set, and runs
  `fix_errors=True` when it does run — so a mismatch corrupts the
  registered layout silently rather than failing. Compression is on
  because no client ever puts that PV — the
  stock `ADHDFDataLogic` does not; a client wanting raw frames puts
  `None` before `Capture=1`. Any of the eight areaDetector choices is
  *accepted* by the put; only those two survive the arm, and a third
  fails `Capture=1` with `WriteStatus=Write Error`.
  Never
  creates a directory (`CreateDirectory` is ignored); never HDF5 SWMR
  across SMB (`SWMRMode` accepted and ignored; flush per frame, file
  locking off). Served only where `h5py` imports (`file_plugin.available`).
- **Served-set re-read** (#943): the roster resolver (the CLI's
  `from_geecs_experiment` call, verbatim) is re-run off-loop every
  `ROSTER_INTERVAL_S` (60 s; `--roster-interval`, 0 = startup only) and
  the instance reconciled by device name: a newcomer gets a worker and
  its PVs are `add`ed to the one `StaticProvider` the server keeps (the
  startup collision guard applies — a colliding newcomer, or one whose
  rows cannot build a worker, is refused: logged once and skipped until
  its rows change, it leaves the set, or a removal frees a name — never
  rebuilt tick after tick, and a build that fails midway stops the
  plugins it already started; a newcomer joins `_workers` only once
  every PV is on the air — a registration that fails partway is rolled
  back whole through `_unregister`, the removal path, and retried next
  tick); a departed device has its worker stopped
  (subscriptions released, writer threads joined), its PVs `remove`d
  then `close(destroy=True)`d — unless a plugin session is open on it
  (`capturing_variables`), when the removal is deferred tick by tick;
  one device's failure never gates the rest of a tick. A device in both
  sets keeps its worker (endpoint moves are #854's; a changed shape —
  stream variables, or a non-empty scalar set that differs — is logged
  once, never churned; an empty scalar answer is the policy query
  degrading on a blip as often as a change, so it is not logged). The
  read runs on its own daemon thread (`_read_roster`), never the default
  executor: a query the DB never answers would park a pool thread the
  frame decode shares and that `asyncio.run` joins at exit — a
  `:restart` that never exits. A read that raises or outlives
  `_ROSTER_RESOLVE_TIMEOUT_S` keeps the last good set and is logged once
  per streak; a slow read is never overlapped, and one that never
  returns is abandoned after `_ROSTER_ABANDON_TICKS` (its thread left
  to die with the socket) so the re-read resumes. The read is
  `strict_scope`d: a box whose addresses are unknown, or no longer
  include the one its instance is named after, has *failed* the read
  (`LookupError`), never answered "nothing" — startup alone scopes to
  nothing and idles. The `:devices` PV posts every change.
- **Identity/control PVs**: `{experiment}:pvagateway:{host_token}:version|
  heartbeat|restart|devices` per instance — the fleet screen reads the
  first two (version skew, liveness), the fleet probe all but `restart`
  (`devices`, the served set, diffed against the DB roster); writing
  `:restart` exits 86 for the service manager to relaunch (rollout
  mechanism, `deploy/`). The four never move with the roster.

## Ground rules

- **Naming**: only via `geecs_core.pv_naming`. No local copies.
- **Transport**: only `geecs_core.transport`. Never GEECS-PythonAPI
  (deprecated, slated for deletion).
- **Non-scalars stay off the CA gateway; scalars stay off this one.** This
  package serves image-typed and `1darray`-typed variables only (the file
  plugin's control PVs are areaDetector's, per stream variable — not GEECS
  scalars). If PVA scalars ever happen, that is a deliberate design step
  (per-device-class PVA adoption, DESIGN.md), not a drive-by addition here.
- **Which arrays are served is the DB minus GEECS-Core's exclusions**
  (`geecs_core.db.device_streams`): never a per-host list, never an image.
  An instance whose host has no stream device idles on its identity PVs
  rather than exiting, and the set follows the DB on a timer — a DB edit
  never needs a restart to take effect (#943).
- **Text variables**: image and array variables must always be subscribed
  as `text_variables` — numeric coercion destroys binary payloads (and would
  turn a CSV lineout into its first number).
- The wire format is binary-hostile in known ways — decode quirks live in
  `geecs_data_utils.io.images` (name-repeat vs tail-anchored wrappers) and
  `geecs_data_utils.io.arrays` (the three array shapes, byte-exact), and
  the latin-1 byte↔str convention comes from the gateway transport (0.16.1).
  Do not re-derive any of them here.
- Repo-wide conventions apply (root `CLAUDE.md`): Pydantic v2, NumPy
  docstrings, `poetry version` + `CHANGELOG.md` at deploy/tag time, not per PR.

## Testing

```bash
cd GeecsPvaGateway
poetry install
poetry run pytest tests -q   # offline; fake binary push server + isolated PVA
```

The fake camera in `test_server.py` is local to the tests deliberately: the
shared `FakeGeecsServer` is ASCII-only, and these tests need binary image
payloads on the wire.

## Deployment

`DEPLOYMENT.md` is the Windows camera server runbook. The two hard-won rules:
services (session 0) cannot see per-user mapped drives, so the GEECS config
chain must resolve through a **local** `user data\Configurations.INI`; and
Windows never kills orphaned processes, so lifecycle belongs to the service
manager (NSSM), not to whoever launched the process.
