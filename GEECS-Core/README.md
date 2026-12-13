# GEECS-Core

The GEECS access library: everything a Python consumer of GEECS devices
needs, and nothing else.

- **`geecs_core.transport`** — the GEECS UDP/TCP wire protocol, asyncio-native
  and stdlib-only: `GeecsUdpClient` (get/set with ACK + exe-reply correlation),
  `GeecsTcpSubscriber` (framed `Wait>>` push subscriptions) and `scan_mode`
  (Master Control's scan-mode protocol, client side: `ScanModeMulticaster`,
  `ScanModeAckListener`, `ScanModeServer`).
- **`geecs_core.db`** — `GeecsDb`, the experiment MySQL database client
  (device endpoints, variable metadata, experiment rosters; credentials via
  the standard `~/.config/geecs_python_api/config.ini` chain), and the DB
  rules every consumer shares: `variable_types`, `served_set` (what the CA
  gateway serves), `scalar_policy`, `device_streams` (capture streams),
  `settables` (the movable picker's list), `overlap` (devices enabled in two
  live experiments).
- **`geecs_core.pv_naming`** — the one shared GEECS→EPICS PV naming policy.
- **`geecs_core.shot_gate`** — the shot gate's frame (protocol v1), the one
  module GEECS-Interlocks renders with and GeecsBluesky parses with.
- **`geecs_core.configs_repo`** — where the configs repo is and the
  per-experiment files it holds; **`geecs_core.epics_env`** — the client
  EPICS address list from `config.ini`.
- **`geecs_core.exceptions`** — the one `GeecsError` tree.
- **`geecs_core.testing`** — `FakeGeecsServer`/`FakeGeecsDevice`, an
  in-process server speaking the real wire protocol for offline tests, and
  `FakeScanModeGroup`/`FakeScanModeDevice`, the device side of scan mode.
- **`geecs_core.client`** — `GeecsDevice`, the entry-level synchronous
  get/set/subscribe client for scripts and notebooks (see its module
  docstring for the threading model and reserved `state` keys).

Consumers: the two gateways (the LabVIEW devices' CA and PVA servers),
GeecsBluesky, GeecsScanner, GEECS-Interlocks, GeecsArchiver, GeecsCanopy,
GeecsConfigurator, and end-user scripts (via `client`). `DESIGN.md` holds the
layering rules and what does *not* belong here; `CLAUDE.md` the developer
context. Docs site: [overview](../docs/geecs_core/overview.md) and the
[device basics notebook](../docs/geecs_core/examples/geecs_device_basics.ipynb).

```bash
cd GEECS-Core
poetry install
poetry run pytest tests -q   # offline — no hardware, no lab network
```
