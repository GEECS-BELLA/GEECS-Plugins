# GEECS-Interlocks

The software interlock server. It watches device values and external
status packets against one named configuration, and **reports** the
verdict to Master Control on a TCP stream. It never pauses a scan or
writes to a device: what a trip stops is Master Control's decision. It runs
headless (`geecs-interlocks serve`) as one systemd unit per experiment
(`deploy/`, `DEPLOYMENT.md`; not deployed yet, per the fleet map), with a
page on the kit whose only actions are Arm and Reload; configurations are edited in the
configurator (`interlocks`, tier `operator`: a save commits to the
configs repo's main, unreviewed). The operator's view is
`docs/web_services/interlocks.md`; this file holds the rules for changing
the code.

## Layout

| Module | What it owns |
|---|---|
| `conditions.py` | The pure verdict: `evaluate(condition, Inputs, tripped=)` → `Verdict`. No I/O, no clock |
| `monitor.py` | The loop: one tick (`TICK_S`), every interlock's state, one immutable `Snapshot` per tick, events, per-check trends, arming |
| `sources.py` | `DeviceSource`: one `GeecsDevice` subscription per device, first connection retried in the background |
| `external.py` | UDP listeners (`ExternalSignals`), owned by the engine |
| `engine.py` | The unit: file, source, monitor, stream, listeners; `reload(path)`, `switch(name)` |
| `wire.py`, `status_server.py` | Master Control's frames and the stream that sends them |
| `gate.py` | What this server puts in the shot gate's frame (the frame itself is `geecs_core.shot_gate`) |
| `config.py` | `config.ini [interlocks]` settings and the configuration paths |
| `present.py` | The words every reader uses: the verdict line, values, the kit's state words, the stall rule |
| `web/` | The page on the kit, and its two actions (`POST /api/arm`, `/api/reload`) |
| `notify.py` | systemd's notify protocol: `READY=1`, the watchdog fed by the loop (`Monitor(on_tick=)`) |
| `demo.py` | `--fake-devices`: fake GEECS devices, their scripted values, the fake UDP sender |

## Rules

- **Fail-safe, everywhere.** Not heard from yet, disconnected, silent past
  `stale_after_s`, not a finite number, an external signal before its first
  packet or after one it cannot read, a settings check not armed: all
  unsafe. A new condition kind or input path states its unsafe cases first
  and tests them.
- **A start is a trip.** The server cannot know whether an interlock was
  tripped before it started or reloaded, so `waiting` evaluates with the
  hysteresis band (`tripped=True`) and reaches `ok` only through
  `settling`. Pinned in `tests/test_monitor.py::TestStart`.
- **Report only.** The `interlocks-edges` import contract keeps scan
  execution, analysis and the other surfaces out. No route acts on the
  experiment: the page's two actions act on the server alone.
- **An action is a person's, named and confirmed.** `POST /api/arm`
  (`{operator, interlock?}`, `Monitor.arm`) and `POST /api/reload`
  (`{operator, config?}`: `Engine.reload` of the running file, or with
  `config` `Engine.switch` to a configuration saved beside it — a name
  `GET /api/configs` lists, never a path; the web scanner's interlock
  dropdown sends it, and refuses a server whose `experiment` there is not its own; a switch lasts until the next start, which runs the
  `--config` file; the server checks nothing about scans, so the scanner's
  idle-only rule binds its own switches alone) refuse a blank operator (400), log the operator with the outcome, and
  answer the engine's own message (`ActionOut`: 200 done, 409 refused). The
  page asks for the name (remembered in the browser), confirms in
  the kit's dialog, sends once and never retries. The Arm buttons show only
  when an enabled interlock holds settings (`armable`): limits come from the
  file, so a configuration without a settings check has nothing to arm. A reload, like a start,
  leaves every settings check unarmed.
- **One snapshot, many readers.** The stream and the page draw the
  monitor's snapshot and compute no verdict of their own, so they never
  disagree. A new reader reads `Engine.snapshot()`.
- **Master Control's frame holds one keyword.** Master Control fires a shot
  on a new frame holding `SAFE` (and treats no frame as unsafe), so every
  frame holds exactly one keyword, its leading word: `SAFE` for an
  all-clear, `WARNING! TRIPPED` otherwise. "safe" / "warn" inside a name,
  reason or packet is broken up by `wire.clean`, and the server's own
  reasons are worded so they never need cleaning (`clear again`, `alarm`).
  The original server's per-interlock `SAFE: <name>` form is gone: it put
  `SAFE` in a frame while another interlock was tripped. Pinned over every
  mix of states in `tests/test_wire.py`.
- **The shot gate is a second stream, never a change to Master Control's.**
  With `--gate-port` (site.env `GEECS_INTERLOCKS_GATE_PORT`; blank: no gate,
  never config.ini's, so an instance with its key unset cannot bind the
  main experiment's gate; the flag absent: config.ini's `gate_port`) the
  same snapshot is served on that port, on the stream's host, as the JSON v1
  frame GeecsBluesky's `ShotGate` reads (`gate.py`); a trigger profile's
  `shot_gate {host, port}` names it, and the scan worker holds each strict
  fire for it. One `StatusServer`, two renderers. A `data_stamp` is when
  the oldest device reading an interlock rests on arrived (wall clock),
  read before the inputs so it can only undersell freshness, never make old
  data look fresh; external signals add none (they report on a change), and
  an interlock reading no device carries the tick's time.
  The worker compares it with its own clock: same host, or agreeing clocks.
  The frame's body is `geecs_core.shot_gate` (`render_frame`), the module
  the worker parses with, so the two sides cannot drift: never build the
  JSON here, and a change to the frame is a change there (it bumps `v`).
  The length prefix is `wire.frame`'s, the same `>I` the reader expects;
  nothing here holds the reader's 64 KiB cap (`MAX_FRAME`), which only
  hundreds of armed interlocks or very long diagnostics would reach (the
  readers would then drop every frame: closed, but with no reason shown).
  `tests/test_gate.py::TestShotGateReadsIt` reads this server's frames
  with that parser.
- **UDP listeners outlive a reload.** Senders transmit only on a change, so
  a rebuilt listener would forget the last state and read unsafe until the
  next one. A reload that names a port it cannot bind is refused whole, and
  a failed reload closes only the ports it opened.
- **A listener never outlives its loop with a state.** A receive error is
  logged and retried (`external.RECV_BACKOFF_S`); a loop that ends other
  than by `stop()` makes every reading on its port unsafe ("listener
  stopped"), a sender's never heard from included, and
  `ExternalSignals.open` (a reload) replaces it with a fresh listener.
- **A packet reads safe only when its first word is `safe`** (any case, a
  whole word: `safety` and `safe_mode` are not; punctuation ends the word,
  so `safe: false` and `safe=0` read safe, on purpose). What follows is information for operators
  (`safe stage1 parked`); every other packet is unsafe (`stage1 safe`,
  `not safe`, `moving`), so a sender needs no hazard keyword, and no packet
  keeps the last state. The operators' rule (2026-11-25), replacing the
  `warning` / negation vocabulary. Pinned in
  `tests/test_external.py` and `tests/test_monitor.py`.
- **A stalled evaluation trips the stream.** Past `present.STALL_S` (ten
  ticks) without a new snapshot, judged on the snapshot's monotonic stamp
  (`Snapshot.mono`) so a wall-clock step cannot hide it, `StatusServer`
  sends `render_stalled` instead of re-sending the last verdict. Every
  reader treats an old snapshot as no snapshot.
- **A stream keeps accepting until it is stopped.** An accept error or a
  thread that cannot start is logged and retried after
  `status_server.ACCEPT_BACKOFF_S`. One peer address holds at most
  `status_server.MAX_PER_PEER` (4) connections: its next one closes its
  oldest, so a consumer reconnecting past half-open sockets always gets
  back in. Each stream serves at most `status_server.MAX_CLIENTS` (16) in
  all and closes a connection beyond it at once, so idle connections
  cannot exhaust the process.
- **The page never keeps a verdict it stopped hearing.** Past 2 s without
  a snapshot it says "No signal", shows the last verdict with its time and
  greys every chip (`web/static/interlocks.js`).
- **Logging has one owner.** `main` configures it (stderr, which journald
  keeps under a unit); uvicorn runs with `log_config=None`, because its own
  config replaces the handlers already installed.
- **Arming records the moment, so it is a person's act.** `config_change`
  holds the settings seen when it is armed. `--arm-at-start` arms the first
  values that arrive and must never run in an automatic restart (a unit's
  `ExecStart`): it would arm a setting someone had just changed. The server
  refuses it when `NOTIFY_SOCKET` is set (under systemd), exit 2, which the
  unit's `RestartPreventExitStatus` keeps from looping.
- **A start a restart cannot fix exits 2.** A missing or invalid file, a
  blank `--config`, no experiment: `serve` logs why and returns
  `EXIT_REFUSED`, so the unit stops `failed` instead of looping. A blank
  host argument is no value (the config.ini or `127.0.0.1` default), never
  every interface. At run time a missing file still reads as no interlocks.
- **`/healthz` is healthy only while it evaluates something:** 503 with a
  `reason` when the snapshot is stalled or no interlock is armed.
- **The actions take JSON only** (`_json_only`, 415 otherwise): a
  cross-origin `text/plain` POST needs no preflight, so the check is the
  server's own, not left to the FastAPI version.
- **The watchdog is fed by evaluations, not by the process.** Under the
  unit (`Type=notify`, `WatchdogSec`), `Monitor._loop` calls `on_tick` after
  each evaluation that succeeds (rate-limited in `Notifier.watchdog`), so a
  stalled or failing loop gets the server restarted. Never feed it from
  another thread.
- **An external signal names its sender.** `ExternalCondition.sender` is
  required (an IPv4 address; a host name or a blank is refused), and the
  condition reads only that address's packets: each sender keeps its own reading on the listener, so
  a stray host (or a forgotten `--fake-devices` run) can neither clear the
  signal nor overwrite its last state.
- **Facility values have one home:** ports and bind hosts come from `config.ini [interlocks]`; without them every server listens
  on `127.0.0.1` only.

## Running and testing without the lab

`serve --fake-devices` runs `geecs_core.testing.FakeGeecsServer` devices
through the real subscribe path and starts a fake UDP sender; `listen
HOST:PORT` prints what Master Control receives. The tests need no extras
and no network.

## Owed on hardware

- Whether a real device's subscription delivers frames between changes, so
  `stale_after_s` times receipt rather than activity (`acq_timestamp`). The
  shot gate depends on it too: a device that sends only on a change never
  stamps a verdict after a fire, so every gated shot would hold until the
  profile's `hold_pause_s` and pause the run (closed, but unusable).
- Master Control firing on this server's frames with several interlocks
  armed. Its maintainer has said (on #1403) that it needs a new `SAFE`
  frame for each shot, treats a missing stream as unsafe, reconnects, and
  finds the server's address and port in the GEECS database; the lab test
  confirms it against this server.
