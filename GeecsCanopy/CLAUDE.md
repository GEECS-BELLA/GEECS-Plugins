# GeecsCanopy — Developer Context for Claude

SLAC's Canopy runs here as the display backend, unpatched, in an image
derived from upstream's by digest. This package holds what is GEECS's: the
deploy recipe, the Raccoon directory adapter and the in-process device
module at `/geecs`: the one write path (gates and journal), setups,
presets over Squirrel, and the Screen IR routes GeecsScreens' viewer reads. The adoption conditions that still bind are
stated where they apply below (no operator key carries Canopy `write`;
Squirrel stores and compares but never executes an operator's restore; every
Canopy-internal import listed in `canopy_surface.py`, checked at startup; the
image pinned by digest); `DEPLOYMENT.md` is the runbook.

## Layout

```
geecs_canopy/
  pin.py         CANOPY_IMAGE (digest) + CANOPY_COMMIT: the one record of the pin
  directory.py   GeecsDirectoryAdapter: Raccoon's three list calls, the grammar,
                 a per-source cache (cache_ttl_s, failures too) under a lock;
                 imports canopy.raccoon.adapters.base lazily
  native.py      NativeSource: native_devices.yaml + panel_devices.yaml joined
                 by device name, validated through GEECS-Schemas, families from
                 geecs_schemas.load_families()
  gateway.py     GatewaySource (TRANSITIONAL): the CA gateway's served set from
                 GeecsDb, credentials from GEECS_CANOPY_DB_URL; resolve() =
                 the module's DB devices (role = GEECS variable name)
  app.py         the api command: self-test, canopy.main:app + /geecs mounted,
                 tagged, Canopy's error handler; the ONE Hare implementation
  canopy_surface.py  every Canopy-internal name used + VERIFIED_IMAGE; self_test
  hare.py        the Hare Protocol (get, describe, put, watch): no Canopy import
  module.py      ModuleSettings (env GEECS_CANOPY_*), Module: devices from
                 data (NativeSource.resolve) + the gateway callable (60 s,
                 last good set kept), the operator policy, the tracker
  freshness.py   Tracker (internal broker client) and the verdicts
  gates.py       put_role: policy, allow, hazard, run lock, bounds, Hare, journal;
                 Refusal (the module's HTTP refusal) and settles() (the one rule)
  actions.py     Executor: the experiment's setups applied for an operator
                 (pre-check every step, then each set through put_role, rows
                 carrying the run's id); the last 100 runs in memory
  squirrel.py    SquirrelClient (Squirrel's REST, the service write key), derive():
                 the PV registry from the module's devices, reconcile() (add,
                 update, remove, --check): the registry is derived, never hand-edited
  cli.py         the `geecs-canopy` command: squirrel-sync (at deploy, after a
                 device-file change)
  presets.py     Presets over Squirrel's snapshots: list, save (Squirrel's job;
                 scope + operator + golden as description lines, a person's own
                 kept), a scope's devices (families from the roster, screens from
                 <experiment>/screens/), diff live vs saved with the registry's
                 tolerance, one golden per scope (journaled), restore as a
                 synthesized action run (differing rows, gates.settles rows last)
  journal.py     SQLite of GEECS-Schemas JournalEntry rows
  operator_screens.py  /v1/screens/{experiment}/documents/{name} and batched /state verdicts
  routes.py      mounts the screen router and serves /v1/devices (each device's prefix too), /v1/devices/{name}, .../put, /v1/journal,
                 /v1/actions, .../{name}/run, /v1/actions/runs/{id}[/stop],
                 /v1/presets, .../{id}/diff, .../{id}/golden, .../{id}/restore
  testing.py     the shared test doubles: FakeHare, FakeSquirrel, live(), write_documents, make_env
deploy/
  Dockerfile (+ .dockerignore)   FROM the pin; pip --python into /app/.venv
  compose.yaml.in   api + 2 workers + Postgres 16 + Redis 7, host networking
  geecs-canopy.service   unit TEMPLATE (rendered by deploy/render_units.sh)
  render_conf.sh    fills compose.yaml.in from site.env and pin.py
  secrets.env.example   the secrets file's keys, placeholders only
```

## Rules that hold here

- **From Canopy outward.** Raccoon's shapes, Hare's protocol and Squirrel's
  model are Canopy's. Where they lack something, the gap is an upstream
  candidate, never a bend of this package
  toward the parked bridge's catalog. Canopy is the host process, never a
  dependency: type against local Protocols and import Canopy lazily, so the
  package installs and tests without it.
- **Condition (a): no operator or front-end key ever carries Canopy
  `write`.** A key's `write` is key-wide and reaches Hare's PUT and
  Squirrel's restore directly, around every module guard. Operators and
  pages get `read` keys; `write` and `admin` are service and ops keys only.
  Squirrel is storage and compare, never the executor of an operator's
  restore. Its registry is derived from the module's devices by
  `geecs-canopy squirrel-sync` (every writable, non-command role's
  setpoint with its readback; `device` the GEECS name, `description` the
  step variable, tags family/source/axis) and never hand-edited; the one
  write key for its REST is the module's (`GEECS_CANOPY_SQUIRREL_KEY`).
  Its remove step is bounded as the archiver's: rows this derivation
  owns only (the experiment's prefix, its devices, or its `source` tag), never a DB-sourced row
  while the DB is off, more than `REMOVE_GUARD` removals only with `--yes`
  — because Squirrel deletes a row's saved values with it. A snapshot
  carries no tags of its own, so who saved it, its scope and the golden
  mark are lines in its description (`presets.describe`/`parse`); a
  restore is a synthesized action run (`Executor.submit`), never
  Squirrel's restore job.
- **One identity: the GEECS device name.** It is the Raccoon device name,
  the journal's key, a Squirrel label and a screen binding. A PV prefix is
  derived by the naming rule (`geecs_core.pv_naming.pv_name(experiment,
  device) + ":"`), never stored a second time; `panel_devices.yaml`'s
  `prefix` is for a bench device outside the registry only, and the adapter
  refuses it on a registry device. DB device names do not change while
  LabVIEW runs them; a rule for renaming native devices is the maintainer's
  to choose before the first production registration.
- **Two files, one directory.** `native_devices.yaml` (what the worker
  binds) and `panel_devices.yaml` (panel data) stay two documents, joined
  by device name here; a device in both names one family in both, which
  only a reader of both can enforce (`native.py`). Folding them is a push-2
  decision. Both, and the operator policy, are read through
  `geecs_core.configs_repo.settled_exists`: the configs root may be the
  configurator's live checkout, which a fast-forward rewrites by unlink and
  create, so a file missing mid-rewrite is never read as "none" (the
  compose mounts that checkout's git dir at its host path for the lock).
- **The GEECS DB is transitional.** It enters Canopy in `gateway.py` alone
  (`elementType=gateway`), with the gateway's own read-only queries and a
  read-only MySQL user from the secrets file, never a `config.ini`. It is
  deleted with the CA gateway when the last LabVIEW device retires. No
  other module imports `geecs_core.db.geecs_db` (the
  `canopy-db-is-transitional` import contract); the native path depends on
  nothing in the DB. The module gets the DB devices as a callable
  (`gateway.source_from_env`) from a wrapper — `app.py` or the
  `geecs-canopy` command — never by importing `gateway.py` itself; their writes take
  the same gates but the run lock (a DB device has none), their hazards
  come from the policy's `hazards`, and a setpoint without DB `min`/`max`
  is refused. One switch, `GEECS_CANOPY_DB`, turns the DB off for
  the directory and the module alike.
- **Routes and gates import no Canopy name**: `app.py`
  alone does, through `canopy_surface.NAMES`; a new Canopy name goes into
  that list in the same change. Every route needs Canopy read access only;
  the module's own policy decides writes. Every write, a push-2 restore's
  rows included, goes through `gates.put_role`, and no put reaches Hare without its
  `attempted` journal row; each request then leaves one outcome row naming
  it in `attempt` (unless the journal cannot take one). An operator
  sequence is a setup (GEECS-Schemas' `Setup`, `setups/<name>.yaml`, the
  file the worker's `apply_setup` reads, a queue client's alone now; one document, two executors, one
  step-variable grammar: `split_step_variable`, plus `actions.target()`'s
  two worker spellings: a name matched ignoring case, and a settable named
  by its readback, `current`, setting its tolerance-confirmed setpoint), applied by `actions.py`
  from a screen button or the Control Room's setups page: never by Bluesky, never scripted in a screen.
  A run's confirm is bound to what the operator was shown: the list's `digest`
  (`confirm_digest`: the steps' `setup_digest` and the hazard steps judged
  now) comes back with the run, a confirm without it is 428 `confirm_unbound`
  and a changed one 409 `setup_changed`, before any write. Each put carries
  the confirm only for a step the pre-check found hazardous (`StepRun.confirmed`):
  a step a policy change makes hazardous mid-run is refused at its put.
  Verdicts claim no more than the evidence: `live`; `stale` (channel up,
  the producing counter stopped); `off`; `not answering` (the IOC answers,
  the hardware behind it does not: the asyn connection flag, a device
  status PV); `unreachable` (no connection and no evidence why, so no
  restart is implied); `error` (alarm severity); `unknown`. `not running`
  waits for a source that confirms a process stopped; until then such a
  device reads `unreachable`. These rules are each pinned by a test in
  `tests/test_module.py`: freshness is the producing
  plugin's counter advancing (`ArrayCounter_RBV`), never a value changing,
  and a value whose `Compute*` flag is off reads `off`; disconnected is not
  stale (a dropped field reads `None`, the state `unknown`) and a known fault
  outranks a dropped field; NaN travels as `null`; an unreadable run lock
  refuses acquisition writes and a locked camera's refusal names the run;
  writes are allow-listed with context, not-permitted (403) before
  invalid (422); setpoint refusal lives in the IOC (`DRVL`/`DRVH`, and
  `HIHI`/`LOLO` at the ceiling ± one step with INVALID severity and IVOA),
  so the module's own gate fails closed on unread limits or
  bounds (severity refusal is the IOC's); a write that disturbs a cycle in progress (a DG645 delay
  aborts the delay cycle on every output of the box) is a hazard role,
  behind the confirm.
- **The pin is a fleet constant.** `pin.py` is the one record of the image
  digest and commit, bumped only in a reviewed PR after a rehearsal on the
  sim (DEPLOYMENT.md). The startup self-test and `canopy_surface.py`
  (every Canopy-internal import) read it; never `latest`.
- **Facility values have one home.** Non-secret values are `site.env` keys
  (`GEECS_CANOPY_BIND`, `_PORT`, `_ROOT_PATH`, `_DB`, plus the shared
  `GEECS_EXPERIMENT`, `GEECS_CONFIGS_ROOT`, EPICS and `TZ`); secrets are in
  `/etc/geecs/canopy/secrets.env`. No lab literal outside an example.

## Testing

`poetry run pytest tests -q` runs without Canopy (`tests/conftest.py`
stands in for its adapter base). Canopy's own contract suite runs where
Canopy is importable and `CANOPY_SOURCE` names a clone at the pin;
DEPLOYMENT.md §6 has the command.

`geecs_canopy.testing` is the one copy of the module's test doubles: this
suite's `env` fixture and GeecsControlRoom's contract test
(`tests/test_module_contract.py`, a dev-only path dependency) both build the
module with `make_env`. A route or field change here fails that suite in
the same PR (CI's leg selection runs it: dev groups count as edges); change
the Control Room's reader with it, never the test's expectation alone.

Operator Screen IR routes in `operator_screens.py` serve the module's
experiment. The document response includes logical reads and targets. The
batched state route returns role bindings and freshness verdicts; Hare supplies
values to the viewer. Multiple clients share short-lived device views. On the
put route an optional `experiment` query guards the screen's intent against a
different module. Existing callers can omit it. An accepted put that was
dispatched but has yet to settle carries `settled: false`.
`GEECS_CANOPY_SCREENS_DIR` (read in `app.py`) mounts a built viewer and its
site-supplied runtime config at `/screens` (front door `/canopy/screens/`);
the deploy recipe does not pass it (DEPLOYMENT.md § "Optional
operator-screen bundle"). The loopback acceptance test is
`GeecsScreens/sim/run.sh`, whose compose file sets it.
