# GeecsBluesky

The GEECS scan engine: a native [Bluesky](https://blueskyproject.io/)
application over [ophyd-async](https://ophyd-async.readthedocs.io/) devices,
run as a bluesky-queueserver worker. A stock `RunEngine` runs a small set of
registered plans; the only GEECS line in the acquisition path is the fire
between trigger and wait. GeecsScanner is the operator's application for it.

Devices reach the engine two ways, both as stock EPICS signals:

- **GEECS DB devices** (still on LabVIEW) through the PVs that
  [GeecsCAGateway](../GeecsCAGateway) serves — and, for images and arrays,
  [GeecsPvaGateway](../GeecsPvaGateway).
- **Native EPICS devices** (migrated to IOCs; instances in the private repo
  geecs-epics) directly at their IOC's PVs, from the configs repo's registry
  (`native_devices.yaml`). See `NATIVE_DEVICES.md`.

## A tour

- `namespace.py` — `GeecsNamespace`: every device of the experiment as a
  long-lived noun. An acquirer is a `GeecsDetector` (`devices/detector.py`, a
  stock `StandardDetector`), a scalar-only device a `CaSnapshotReadable`,
  every settable a Movable child (`U_S1H.current`).
- `devices/` — `ShotControl` (the trigger box as a Movable over the trigger
  profile's states), the native kinds (`native.py`: `NativeCamera`,
  `NativeArrayDetector`; `native_motor.py`; `native_setpoint.py`), the shot
  witness (`witness.py`) and the GEECS scan-mode control (`scan_mode.py`).
- `plans/` — the registered plans (`plan_names.GEECS_PLAN_NAMES`: `count`,
  `sweep`, `optimize`, and the utilities `mv`, `apply_setup`,
  `release_scan_mode` and the two shot-offset calibration plans), bound in
  `registry.py`. `on_demand.py` is the strict slot (one shot-table row per
  fire), `fly.py` the fly mode, `shot_gate.py` the hold for a shot gate's
  permission, `scan_mode.py` the GEECS scan-mode bracket, `claim_scan.py` the
  scan-number claim (the one place a `scans/ScanNNN/` folder comes into
  existence).
- `run_engine.py` — `make_run_engine`: the RunEngine with `connect_on_demand`,
  the ScanInfo / s-file / `scan.log` callbacks and the Tiled spool.
- `qserver/` — the queueserver worker (startup profile, units,
  `qserver/deploy/DEPLOYMENT.md`); `qs_client/` — the manager client every
  GEECS client uses (`submit_plan`, `submit_preset`, the pre-submit
  preflight).
- `optimization/` — the native Xopt ask/tell driver behind `optimize` (the
  `optimize` extra).

## Documentation

- `CLAUDE.md` — the design of record: the plans, acquisition modes (strict,
  fly), the shot gate, scan mode, the GEECS scan, the worker, Tiled.
- `EVENT_SCHEMA.md` — the GEECS keys a run's documents carry (the contract).
- `NATIVE_DEVICES.md` — the design note for native EPICS devices.
- `TILED_SETUP.md` — reading runs back from Tiled.
- The docs site: [the scan engine](../docs/acquisition/engine.md),
  [native EPICS devices](../docs/acquisition/native_devices.md),
  [the scanner](../docs/web_services/scanner.md).

## Installation

```bash
cd GeecsBluesky
poetry install --extras "ca tiled"
```

Point clients at the CA gateway with `[epics] ca_addr_list` in
`~/.config/geecs_python_api/config.ini` (applied at package import), or
export `EPICS_CA_ADDR_LIST`, which always wins.

## Submitting a scan

Scans run in the worker; a client queues them. The operator path is the
scanner (presets, the preflight questions). From a script:

```python
from geecs_bluesky.qs_client import make_queue_client

client = make_queue_client(user="my-notebook")   # [qserver] in config.ini
result = client.submit_plan(
    "count", args=[["UC_Amp4_IR_input"], 5], kwargs={"trigger_profile": "<profile>"}
)
print(result.ok, result.message)
```

`client.submit_preset(preset)` queues a saved `geecs_schemas.Preset` the way
the scanner does. The in-process path — the startup profile's
`make_run_engine(claim=True)` + `plans.registry.bind_plans` — is exercised by
`tests/test_phase0_hardware.py` and `tests/test_phase1_hardware.py`.

## Running the tests

```bash
poetry run python -u -m pytest tests   # hermetic (ophyd-async mock backends)
```

No lab network or gateway is needed: shots are simulated with
`set_mock_value` on `acq_timestamp` (`tests/ca_mock_helpers.py`). The
hardware acceptance is explicit (hardware-marked, arms the machine trigger):

```bash
GEECS_HW_SCAN_VARIABLE=U_S1H:Current GEECS_HW_SCAN_START=-1 GEECS_HW_SCAN_END=1 \
GEECS_HW_SCAN_STEP=0.5 GEECS_HW_SAVE=1 \
poetry run python -u -m pytest tests/test_phase0_hardware.py -m hardware -s
```
