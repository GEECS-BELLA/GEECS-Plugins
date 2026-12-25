"""Hermetic tests for the RE Manager startup profile (issue #640).

No lab, no redis, no queueserver process. Most tests here run
``qserver/startup/startup.py`` in-process via ``runpy.run_path`` the same
way the manager's worker would import it, with the experiment-resolution
and Tiled-subscription config chains monkeypatched so nothing depends on
this machine's ``~/.config/geecs_python_api/config.ini``.

The import-order test is the exception: it shells out to
``_qserver_startup_probe.py`` in a fresh interpreter. The module's own
docstring calls the ``geecs_bluesky``-before-``aioca`` ordering
load-bearing, but by the time any in-process test function runs, both are
already cached in this test session's ``sys.modules`` from earlier
collection — an in-process ``runpy.run_path`` here could never actually
observe first-import order, only appear to.
"""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

STARTUP_PATH = (
    Path(__file__).resolve().parents[1] / "qserver" / "startup" / "startup.py"
)
_PROBE_PATH = Path(__file__).resolve().parent / "_qserver_startup_probe.py"


@pytest.fixture(autouse=True)
def _no_tiled_subscription(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stub out the Tiled spool subscription — its config chain is not hermetic.

    ``subscribe_tiled_spool`` never reaches the network, but *reading* its
    config (``geecs_data_utils.tiled_catalog.read_tiled_config``) touches
    the same ``config.ini`` this test suite otherwise avoids entirely.
    Startup profile testing is about the profile's own wiring, not Tiled's
    config resolution, so it is stubbed rather than routed through a real
    or fake config file.
    """
    monkeypatch.setattr(
        "geecs_bluesky.tiled.integration.subscribe_tiled_spool",
        lambda *a, **kw: None,
    )
    # No 0MQ publisher in-process: a connected-but-peerless PUB socket makes
    # the zmq context's teardown block (linger) for the next test's whole
    # timeout — the residual one-test stall of #812.
    monkeypatch.setenv("QS_DOC_PUBLISH_ADDR", "OFF")
    # The DB-backed device namespace is exercised by its own test below;
    # every other in-process run skips it (no GEECS DB here).
    monkeypatch.setenv("QS_DEVICE_NAMESPACE", "off")
    # There is no CA gateway here: the in-process tests that build a
    # namespace would otherwise stall in the background telemetry's warm-up
    # for the full default budget.  The connect still happens (and fails,
    # and is logged); it just fails promptly.
    monkeypatch.setenv("QS_CONNECT_TIMEOUT", "0.1")
    # The environment stamp (removed at every open, written at its end)
    # lands in the test's own folder, never the developer's state dir.
    monkeypatch.setenv("GEECS_TILED_WRITER_STATE", str(tmp_path))


def test_startup_profile_defines_re_and_plans_headless(tmp_path: Path) -> None:
    """QS_EXPERIMENT resolves the experiment; RE and the stock plans land in the namespace.

    Also asserts the load-bearing import order documented at the top of
    ``qserver/startup/startup.py``: ``geecs_bluesky`` (which sets
    ``EPICS_CA_ADDR_LIST`` from config) must be imported, and that variable
    must be set, before ``aioca`` is first imported. Run as a subprocess so
    both modules start uncached — see the module docstring above.
    """
    # The probe asks the manager's own plan discovery what it sees.
    pytest.importorskip("bluesky_queueserver")
    config_dir = tmp_path / "home" / ".config" / "geecs_python_api"
    config_dir.mkdir(parents=True)
    (config_dir / "config.ini").write_text("[epics]\nca_addr_list = 127.0.0.1\n")

    env = dict(os.environ)
    env["QS_EXPERIMENT"] = "TestExp"
    env["QS_DEVICE_NAMESPACE"] = "off"  # no DB in the hermetic probe
    env["QS_DOC_PUBLISH_ADDR"] = "OFF"
    env["HOME"] = str(tmp_path / "home")
    env.pop("EPICS_CA_ADDR_LIST", None)
    env.pop("EPICS_CA_AUTO_ADDR_LIST", None)

    result = subprocess.run(
        [sys.executable, str(_PROBE_PATH), str(STARTUP_PATH)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "PROBE_OK" in result.stdout, result.stdout + result.stderr


def test_startup_profile_fails_loud_without_an_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither QS_EXPERIMENT nor config.ini's [Experiment] expt: fail at import."""
    monkeypatch.delenv("QS_EXPERIMENT", raising=False)

    class _NoExperimentConfig:
        def __init__(self, *args, **kwargs) -> None:
            self.experiment = None

    monkeypatch.setattr(
        "geecs_data_utils.GeecsPathsConfig", _NoExperimentConfig, raising=False
    )

    with pytest.raises(RuntimeError, match="No GEECS experiment configured"):
        runpy.run_path(str(STARTUP_PATH), run_name="__not_main__")


def test_gen_list_of_plans_and_devices_succeeds_on_startup_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The manager's own profile-load check passes against the startup dir.

    Skipped unless the optional ``qserver`` extra (``bluesky-queueserver``)
    is installed — the default CI job (``poetry install --with dev``) does
    not pull it in, only ``poetry install --with dev -E qserver`` does.
    """
    pytest.importorskip("bluesky_queueserver")
    monkeypatch.setenv("QS_EXPERIMENT", "TestExp")

    from bluesky_queueserver.manager.gen_lists import gen_list_of_plans_and_devices

    out_name = "startup_existing_plans_and_devices.yaml"
    gen_list_of_plans_and_devices(
        startup_dir=str(STARTUP_PATH.parent),
        file_dir=str(tmp_path),
        file_name=out_name,
        overwrite=True,
    )

    assert (tmp_path / out_name).exists()


def test_stock_plans_pass_manager_validation_over_namespace_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real ``queue add`` item for a registered plan validates against the profile.

    The manager re-evaluates each plan's signature at submission; the
    bound plans' annotations are plain builtins, so ``count([cam], 3)``
    validates with the namespace devices as the allowed devices — the
    queue-item contract the clients build on.  Uses the manager's
    own ``_process_plan``/``validate_plan`` pair (the exact code path
    behind ``queue add``); private queueserver API, accepted for a pin
    this specific.
    """
    pytest.importorskip("bluesky_queueserver")
    pytest.importorskip("aioca")
    from bluesky_queueserver.manager.profile_ops import (
        _process_plan,
        existing_plans_and_devices_from_nspace,
        validate_plan,
    )

    from geecs_bluesky.namespace import GeecsNamespace

    monkeypatch.setenv("QS_EXPERIMENT", "TestExp")
    monkeypatch.setenv("QS_DEVICE_NAMESPACE", "db")
    monkeypatch.setattr(
        GeecsNamespace,
        "from_experiment",
        classmethod(lambda cls, exp, **kw: cls(_make_roster())),
    )
    ns = runpy.run_path(str(STARTUP_PATH), run_name="__not_main__")
    plans, devices, *_ = existing_plans_and_devices_from_nspace(nspace=ns)
    assert {"count", "sweep", "mv"} <= set(plans)
    assert "UC_TestCam" in devices and "U_S1H" in devices
    for name, args, kwargs in (
        ("count", [["UC_TestCam"], 3], {}),
        (
            "sweep",
            [["UC_TestCam"]],
            {
                "sweep": {
                    "trajectory": {
                        "kind": "axes",
                        "axes": [
                            {
                                "kind": "range",
                                "axis": "U_S1H.current",
                                "start": -1,
                                "stop": 1,
                                "num": 5,
                            }
                        ],
                    }
                }
            },
        ),
        ("mv", ["U_S1H.current", 0.0], {}),
    ):
        processed = _process_plan(ns[name], existing_devices={}, existing_plans={})
        ok, msg = validate_plan(
            {"name": name, "args": args, "kwargs": kwargs, "item_type": "plan"},
            allowed_plans={name: processed},
            allowed_devices=devices,
        )
        assert ok, (name, msg)


def test_no_registered_plan_exposes_a_string_annotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every registered plan's annotations must be resolved objects, not strings.

    This is the root cause of a defect hardware found while every unit test
    passed (#861). The manager builds a pydantic model from each plan's
    signature at submission and evaluates the annotations **in its own
    namespace**. A plan defined in a module using ``from __future__ import
    annotations`` hands it strings like ``"Sequence[Any]"``, which it cannot
    resolve — `queue add` then fails with "`Model` is not fully defined; you
    should define `Sequence`". The stock ``bluesky.plans`` verbs are immune
    only because that module does not postpone its annotations.

    Checked as a property of the whole registered tuple rather than per
    plan, so a plan added later cannot drift out of it — which is exactly
    how the two calibration plans slipped past the queue-item test below,
    which named only ``count`` / ``scan`` / ``mv``.
    """
    pytest.importorskip("bluesky_queueserver")
    pytest.importorskip("aioca")
    import inspect

    from geecs_bluesky.namespace import GeecsNamespace
    from geecs_bluesky.plan_names import GEECS_PLAN_NAMES

    monkeypatch.setenv("QS_EXPERIMENT", "TestExp")
    monkeypatch.setenv("QS_DEVICE_NAMESPACE", "db")
    monkeypatch.setattr(
        GeecsNamespace,
        "from_experiment",
        classmethod(lambda cls, exp, **kw: cls(_make_roster())),
    )
    ns = runpy.run_path(str(STARTUP_PATH), run_name="__not_main__")
    stringly = {}
    for name in GEECS_PLAN_NAMES:
        for param, spec in inspect.signature(ns[name]).parameters.items():
            if isinstance(spec.annotation, str):
                stringly.setdefault(name, []).append(f"{param}: {spec.annotation!r}")
    assert not stringly, (
        "these plans expose unresolved string annotations, which the manager "
        f"cannot build a model from: {stringly}"
    )


def test_the_calibration_plans_validate_a_real_queue_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact `queue add` the acceptance submits, through the manager's path."""
    pytest.importorskip("bluesky_queueserver")
    pytest.importorskip("aioca")
    from bluesky_queueserver.manager.profile_ops import (
        _process_plan,
        existing_plans_and_devices_from_nspace,
        validate_plan,
    )

    from geecs_bluesky.namespace import GeecsNamespace

    monkeypatch.setenv("QS_EXPERIMENT", "TestExp")
    monkeypatch.setenv("QS_DEVICE_NAMESPACE", "db")
    monkeypatch.setattr(
        GeecsNamespace,
        "from_experiment",
        classmethod(lambda cls, exp, **kw: cls(_make_roster())),
    )
    ns = runpy.run_path(str(STARTUP_PATH), run_name="__not_main__")
    _plans, devices, *_ = existing_plans_and_devices_from_nspace(nspace=ns)
    for name, args, kwargs in (
        (
            "measure_shot_offsets",
            [["UC_TestCam"]],
            {"trigger_profile": "p", "shots": 10, "write": False},
        ),
        ("check_shot_sync", [["UC_TestCam"]], {"trigger_profile": "p"}),
    ):
        processed = _process_plan(ns[name], existing_devices={}, existing_plans={})
        ok, msg = validate_plan(
            {"name": name, "args": args, "kwargs": kwargs, "item_type": "plan"},
            allowed_plans={name: processed},
            allowed_devices=devices,
        )
        assert ok, (name, msg)


_ROW = {
    "settable": False,
    "variabletype": None,
    "choices": "numeric",
    "tolerance": None,
    "units": "",
    "min": None,
    "max": None,
}


@pytest.fixture(autouse=True)
def _no_db_for_scan_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The scan-mode control reads the ``expt`` row at environment open; fake it like the roster.

    The state file goes under ``tmp_path``: the profile's ``release_stale``
    unlinks it, and the default would be this account's real record.
    """
    from geecs_bluesky.devices.scan_mode import ScanModeControl

    monkeypatch.setenv("GEECS_SCAN_MODE_STATE", str(tmp_path / "scan_mode.json"))
    monkeypatch.setattr(
        ScanModeControl,
        "from_experiment",
        classmethod(
            lambda cls, exp, *, path_provider, device_endpoints, **kw: cls(
                exp,
                endpoint=None,
                path_provider=path_provider,
                device_endpoints=device_endpoints,
            )
        ),
    )


def _make_roster():
    from geecs_bluesky.namespace import DeviceRoster

    return DeviceRoster(
        experiment="TestExp",
        variables={
            "UC_TestCam": [
                {**_ROW, "name": "trigger", "settable": True, "choices": "on,off"},
                {**_ROW, "name": "MeanCounts"},
                {**_ROW, "name": "exposure", "settable": True, "tolerance": 0.0},
            ],
            "U_S1H": [
                {**_ROW, "name": "Current", "settable": True, "tolerance": 0.05},
            ],
        },
        types={"UC_TestCam": "Point Grey Camera", "U_S1H": "Magnet PS"},
        subscribed={"UC_TestCam": ["MeanCounts"], "U_S1H": ["Current"]},
    )


def test_startup_exports_the_device_namespace_and_installs_connect_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Devices from the roster land in the namespace/__all__; connect_on_demand is outermost."""
    pytest.importorskip("aioca")  # the roster builds CA devices
    from geecs_bluesky.namespace import GeecsNamespace
    from geecs_bluesky.preprocessors import connect_on_demand

    monkeypatch.setenv("QS_EXPERIMENT", "TestExp")
    monkeypatch.setenv("QS_DEVICE_NAMESPACE", "db")
    monkeypatch.setattr(
        GeecsNamespace,
        "from_experiment",
        classmethod(
            lambda cls, exp, **kw: cls(
                _make_roster(), motor_targets=kw.get("motor_targets")
            )
        ),
    )
    from geecs_bluesky.config_resolver import ConfigsRepoResolver
    from geecs_schemas.scan_variables import ScanVariables

    catalog = ScanVariables.model_validate(
        {
            "schema_version": 1,
            "variables": {
                "Exposure": {"target": "UC_TestCam:exposure", "kind": "motor"},
            },
        }
    )
    monkeypatch.setattr(
        ConfigsRepoResolver, "scan_variable_catalog", lambda self: catalog
    )
    import logging

    logging.getLogger("geecs_bluesky").setLevel(
        logging.NOTSET
    )  # the profile must set it
    ns = runpy.run_path(str(STARTUP_PATH), run_name="__not_main__")
    assert "U_S1H" in ns and "U_S1H" in ns["__all__"]
    # the scan-mode control is built from the roster's endpoints and bound
    # into the plans (disabled here: the fixture gives it no endpoint)
    assert ns["_scan_mode"] is not None and not ns["_scan_mode"].enabled
    assert "release_scan_mode" in ns and "release_scan_mode" in ns["__all__"]
    assert ns["U_S1H"].current.name == "u_s1h-current"
    # the catalog's kind: motor opt-in reached the build (DB tolerance 0 → CaMotor)
    from geecs_bluesky.devices.ca.motor import CaMotor

    assert isinstance(ns["UC_TestCam"].exposure, CaMotor)
    # the package speaks at INFO outside runs (a manual mv's moves, #915)
    assert logging.getLogger("geecs_bluesky").level == logging.INFO
    funcs = [getattr(p, "func", p) for p in ns["RE"].preprocessors]
    assert funcs[-1] is connect_on_demand and funcs.count(connect_on_demand) == 1


def _native_startup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entry) -> dict:
    """Run the profile against a configs root holding a native device registry."""
    pytest.importorskip("aioca")
    from geecs_bluesky.namespace import GeecsNamespace

    (tmp_path / "TestExp").mkdir(exist_ok=True)
    (tmp_path / "TestExp" / "native_devices.yaml").write_text(
        f"schema_version: 1\ndevices:\n  UC_NativeCam: {entry}\n"
    )
    monkeypatch.setenv("GEECS_SCANNER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("QS_EXPERIMENT", "TestExp")
    monkeypatch.setenv("QS_DEVICE_NAMESPACE", "db")
    monkeypatch.setattr(
        GeecsNamespace,
        "from_experiment",
        classmethod(
            lambda cls, exp, **kw: cls(
                _make_roster(),
                path_provider=kw["path_provider"],
                native_devices=kw["native_devices"],
                panel_devices=kw["panel_devices"],
            )
        ),
    )
    return runpy.run_path(str(STARTUP_PATH), run_name="__not_main__")


def _panel_columns(ns: dict) -> list[str]:
    return [h for d in ns["namespace"]._archived for h in d._column_headers.values()]


def test_startup_records_the_archived_measurements_of_the_panel_datas_devices(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "TestExp").mkdir()
    (tmp_path / "TestExp" / "panel_devices.yaml").write_text(
        "schema_version: 1\ndevices:\n  U_Jet: {family: easydriver}\n"
    )
    ns = _native_startup(
        monkeypatch, tmp_path, "{kind: aravis_camera, trigger_source: line1}"
    )
    assert _panel_columns(ns) == ["U_Jet current", "U_Jet voltage"]


def test_startup_opens_without_an_unreadable_panel_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog
) -> None:
    (tmp_path / "TestExp").mkdir()
    (tmp_path / "TestExp" / "panel_devices.yaml").write_text("devices: [not a map\n")
    ns = _native_startup(
        monkeypatch, tmp_path, "{kind: aravis_camera, trigger_source: line1}"
    )
    assert _panel_columns(ns) == []
    assert "panel devices not loaded" in caplog.text


def test_startup_builds_the_native_registry_into_the_namespace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from geecs_bluesky.devices.native import NativeCamera

    ns = _native_startup(
        monkeypatch, tmp_path, "{kind: aravis_camera, trigger_source: line1}"
    )
    assert isinstance(ns["UC_NativeCam"], NativeCamera)
    assert "UC_NativeCam" in ns["__all__"]


def test_startup_refuses_a_broken_native_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Configured but broken is not "no native devices": the environment does not open."""
    from geecs_bluesky.exceptions import GeecsConfigurationError

    with pytest.raises(GeecsConfigurationError, match="native_devices.yaml"):
        _native_startup(
            monkeypatch, tmp_path, "{kind: aravis_camera, trigger_source: line2}"
        )
