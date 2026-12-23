# GeecsScanner

The web scanner console: submit, watch and stop GEECS scans from a browser.
The operator's application for the scan engine (GeecsBluesky): a FastAPI
service on the worker host over the queueserver client
(`geecs_bluesky.qs_client`), one of the GEECS applications on the web kit
(GeecsWebTheme). It replaced the PySide6 GEECS-Console (deleted 2026-09-14).

Operator page: [`docs/web_services/scanner.md`](../docs/web_services/scanner.md).
Developer context: `CLAUDE.md`. The plans it submits:
[GeecsBluesky](../GeecsBluesky/README.md).

## What it is

- **`geecs_scanner.service`** — pure Python over the injected client and
  configs resolver. `ScannerService` answers status, queue, history, config
  listings, the scan-variable catalog (each entry judged scannable against
  the worker's tree), preflight, submit (every preflight question acknowledged, the
  `SubmissionRecord` stamped into the run metadata), pause/resume/stop,
  clear. `StreamCache` consumes the worker's pickled document stream and the
  manager's console text; the progress picture is `geecs_bluesky.qs_client.progress`,
  shared with the MCP.
- **`geecs_scanner.web`** — the JSON API, `GET /api/events` (Server-Sent
  Events: `status`, `progress`, `console`), `/health`, and the kit served
  at `/theme`.

The page is one Jinja template (`templates/console.html`) and one script
(`static/scanner.js`) over that API; open `http://<host>:8300/` in a browser.

The submission document is the `geecs_schemas.Preset`: a device group, a
plan call, a trigger profile. The scanner expands it with the same
`expand_preset` every client uses and binds no device itself.

## Run it

```bash
poetry install
poetry run geecs-scanner --experiment <Experiment>        # the real manager, from config.ini [qserver]
poetry run geecs-scanner --demo                           # an in-memory manager that runs scans by itself
curl -s localhost:8300/api/status | jq
curl -N localhost:8300/api/events                         # watch the stream
```

`--demo` contacts nothing: it is how the API and the page are exercised
without a worker.

## Routes

| route | answers |
|---|---|
| `GET /` | **the page** — Current, New scan, Queue on the kit |
| `GET /health` | liveness, manager reachable, readiness word, version, the Tiled writer's word (`tiled_writer`, from its heartbeat; shown, never a gate) |
| `GET /api/status` | one manager poll + the readiness verdict |
| `GET /api/queue?history=` | running / waiting / finished rows, summarized |
| `GET /api/progress` | the latest-run picture (also on the event stream) |
| `GET /api/configs/{kind}` | `presets`, `trigger_profiles`, `scan_variables`, `actions`, `optimizer_configs` |
| `GET /api/configs/presets/{name}` | one preset document |
| `GET /api/scan-variables` | the catalog with `kind`, `scannable` and the `reason` when not (a reference the worker's device tree lacks) |
| `GET /api/devices` | every device reference the manager resolves |
| `GET /api/device-list` | every device, native and LabVIEW, with its variables: the name a setup stores and its other spellings, alias, units, limits, options, `writable`, `set_as` (the variable a set by a readback's name writes), `hazard`, the setpoint PV and the readback PV (`null`: written only, as a stop), and whether the device is connected (`null`: not known); `complete` is false while a source has never been read, and `detail` says why a part is missing. For any picker or validator |
| `POST /api/preflight` | validate + pre-check a preset; submits nothing |
| `POST /api/submit` | `{preset, acknowledged[], operator, clear_pending, append}` → the queued item (`append`: behind a started queue only); records the interlock configuration the server runs as `md.geecs.interlocks` |
| `GET /api/interlocks` | The interlock server's running and saved configurations (`enabled` false without `--interlocks-url`; `failed` when it does not answer or serves another experiment) |
| `POST /api/interlocks` | `{configuration, operator}` → switch the interlock server now; idle-only (409 while a plan runs or anything waits), the operator required |
| `POST /api/pause` · `/resume` · `/stop` · `/clear` | the verbs |
| `POST /api/queue/start` | start a stopped queue: the waiting items run, front first |
| `DELETE /api/queue/{uid}` | remove one waiting item (409 for the running one, 404 for an unknown uid) |
| `GET /api/settables` | every numeric settable of the experiment — the GEECS DB's and the native IOCs' scan axes (`native_devices.yaml`: a supply's settables, a motor's axes, units and limits from the records) — aliased first; the value is the canonical `Device:Variable` |
| `GET /api/readback?variable=&units=` | one live reading of the **readback** PV (never `:SP`), the gateway's or a native device's own (a scan axis, a family role, `<axis>.<role>`): value, stamp, age; `ok: false` with the reason in `detail` when nothing answers, the value is marked INVALID (a disconnected device's held value) or a native device has no such name |
| `POST /api/move` | `{variable, value, operator}` → one `mv` queue item; idle-only (409 while a plan runs or anything waits) |
| `GET /api/setups/{name}/diff` | each write of a setup against its live readback (`will_change`, `difference`); nothing written (the configurator's diff). No route applies a setup: the Control Room's setups page does, through Canopy |
| `POST /api/trajectory` | the preview of a sweep's points (body bounded at 256 KiB) |
| `GET /api/shot-gate?trigger_profile=` | the shot gate of the profile the form submits under, for the chip |
| `GET /api/optimization` · `POST /api/optimization/best` | the latest optimization iteration; move to a completed run's recorded best positions |
| `GET` · `PUT /api/scan-log-variables` | the shared scan-log list every scan records |
| `GET /api/logged-variables` | every variable of the experiment and whether scans record it (the picker) |
| `GET /api/calibration` | the stored `shot_offsets.yaml`, summarized |
| `POST /api/calibration/check` · `/measure` | `check_shot_sync` / `measure_shot_offsets` queue items over `{devices[], trigger_profile, tolerance_s | shots, write}`; idle-only |
| `POST /api/configs/presets/{name}` | `{preset, overwrite, operator}` → `presets/<name>.yaml` committed to the configs repo's main by the configurator (`--configurator-url`) as the operator's; 409 `exists` without `overwrite`, 409 `conflict` when it changed meanwhile; refused with no configurator |
| `POST /api/preflight/trigger-profile` | `{document, preset?}` → the worker's checks of an **unsaved** trigger profile (the configurator's dry run): the schema, the trigger-box adapter, its devices' liveness; with a preset, that preset's full preflight under the draft. Queues nothing |
| `POST /api/environment/reopen` | `{operator, reason, restart_gateway}` → close and reopen the worker environment so it re-reads the GEECS DB's devices, trigger profiles, the scan-variable catalogue, the native-device registry, the panel devices and the shot offsets (the configurator's apply, the page's Refresh devices); the lists kept from the DB are read again. `restart_gateway` (default false, needs `operator`) also restarts the experiment's CA gateway between the close and the open; `gateway_restarted` says whether it came back. Idle **and** empty only (409 otherwise, and while the environment is closed); held under the service lock; every verb that queues is refused with `reopening` meanwhile, and so is one begun before it that reaches the lock after; the queue is started after if items wait. `/api/status` says `reopening` meanwhile |
| `GET /api/events?since=&once=` | the SSE stream: `status`, `progress`, `log`, `console` |

The OpenAPI document at `/openapi.json` is the contract; this table is the
map. Errors are `{"error": {"kind", "message", ...}}` with the kind mapped to a
status: `invalid_request` 400, `not_found` 404, `policy_refusal` 409,
`manager_unreachable` 503.

## Deploy

Its own process, port 8300, unit `geecs-scanner`, beside the portal (8200)
and the logbook (8400). See `deploy/DEPLOYMENT.md`.
