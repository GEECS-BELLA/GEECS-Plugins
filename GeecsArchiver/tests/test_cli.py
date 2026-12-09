"""The command line, with the database and the appliance faked."""

import json

import httpx
import pytest
from geecs_core.testing import patch_geecs_db

from geecs_archiver import cli
from geecs_archiver.archive_set import ArchiveCandidate, ArchiveSet
from geecs_archiver.native import RegistryPass

BASE_SET = [
    ArchiveCandidate(
        "undulator:u_s1h:current", "U_S1H", "Current", "readback", "float"
    ),
    ArchiveCandidate(
        "undulator:u_s1h:connected", "U_S1H", "connected", "status", "enum"
    ),
]


@pytest.fixture(autouse=True)
def empty_configs_checkout(tmp_path_factory, monkeypatch):
    """An experiment folder with no registry: the CLI refuses an unresolvable one."""
    root = tmp_path_factory.mktemp("configs")
    (root / "Undulator").mkdir()
    monkeypatch.setenv("GEECS_SCANNER_CONFIG_DIR", str(root))


def fake_build(experiment, *, policy, extra=(), registry=None, **_):
    return ArchiveSet([*BASE_SET, *extra], RegistryPass())


class Appliance:
    def __init__(self):
        self.archived = {"undulator:u_s1h:connected", "undulator:old:pv"}
        self.never_connected = []
        self.aliases = {}
        self.requests = []
        self.paused = []
        self.aborted = []

    def handler(self, request: httpx.Request) -> httpx.Response:  # noqa: C901, PLR0912
        path = request.url.path
        if path.endswith("/getAllPVs"):
            return httpx.Response(200, json=sorted(self.archived))
        if path.endswith("/getPVStatus"):
            # As the real appliance: one comma-separated ``pv``; a repeated
            # ``pv`` parameter is read as its first value only.
            rows = []
            for pv in request.url.params.get("pv", "").split(","):
                if pv in self.paused:
                    rows.append({"pvName": pv, "status": "Paused"})
                elif pv in self.archived:
                    rows.append(
                        {
                            "pvName": pv,
                            "status": "Being archived",
                            "connectionState": "true",
                            "samplingPeriod": "1.0",
                            "isMonitored": "true",
                        }
                    )
                elif pv in self.never_connected:
                    rows.append({"pvName": pv, "status": "Initial sampling"})
                else:
                    rows.append({"pvName": pv, "status": "Not being archived"})
            return httpx.Response(200, json=rows)
        if path.endswith("/archivePV"):
            body = json.loads(request.content)
            self.requests.extend(body)
            for r in body:
                if "ghost" in r["pv"]:
                    self.never_connected.append(r["pv"])
                else:
                    self.archived.add(r["pv"])
            return httpx.Response(
                200,
                json=[
                    {"pvName": r["pv"], "status": "Archive request submitted"}
                    for r in body
                ],
            )
        if path.endswith("/pauseArchivingPV"):
            self.paused.append(request.url.params["pv"])
            return httpx.Response(200, json={"status": "ok"})
        if path.endswith("/abortArchivingPV"):
            self.aborted.append(request.url.params["pv"])
            self.never_connected.remove(request.url.params["pv"])
            return httpx.Response(200, json={"status": "ok"})
        if path.endswith("/getAllAliases"):
            return httpx.Response(
                200,
                json=[
                    {"aliasName": a, "srcPVName": src}
                    for a, src in self.aliases.items()
                ],
            )
        if path.endswith("/getNeverConnectedPVs"):
            return httpx.Response(
                200, json=[{"pvName": pv} for pv in self.never_connected]
            )
        if path.endswith("/getVersions"):
            return httpx.Response(
                200, json={"mgmt_version": "Archiver Appliance Version 2.4.1"}
            )
        if path.endswith("/getApplianceMetrics"):
            return httpx.Response(
                200, json=[{"pvCount": str(len(self.archived)), "status": "Working"}]
            )
        if path.endswith("/getCurrentlyDisconnectedPVs"):
            return httpx.Response(200, json=[])
        if path.endswith("/exportConfig"):
            return httpx.Response(
                200, json=[{"pvName": pv} for pv in sorted(self.archived)]
            )
        return httpx.Response(404)


@pytest.fixture
def appliance(monkeypatch):
    app = Appliance()
    monkeypatch.setattr(cli, "build_archive_set", fake_build)
    real_init = cli.MgmtClient.__init__

    def patched_init(self, base_url, *, timeout=30.0, transport=None):
        real_init(
            self, base_url, timeout=timeout, transport=httpx.MockTransport(app.handler)
        )

    monkeypatch.setattr(cli.MgmtClient, "__init__", patched_init)
    monkeypatch.setenv("GEECS_ARCHIVER_URL", "http://fake:17665")
    # The configs repository is the autouse empty checkout, never the user's.
    return app


def test_list_prints_the_derived_set(appliance, capsys):
    assert cli.main(["list", "--experiment", "Undulator"]) == 0
    out = capsys.readouterr().out
    assert "undulator:u_s1h:current" in out and "readback" in out


def test_onboard_dry_run_sends_nothing(appliance, capsys):
    assert cli.main(["onboard", "--experiment", "Undulator", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "+ undulator:u_s1h:current" in out
    assert "- pause  undulator:old:pv" in out  # planned, under this experiment's prefix
    assert appliance.requests == [] and appliance.paused == []


def test_onboard_applies_and_verifies(appliance, capsys):
    rc = cli.main(["onboard", "--experiment", "Undulator", "--wait", "1"])
    assert rc == 0
    assert [r["pv"] for r in appliance.requests] == ["undulator:u_s1h:current"]
    assert appliance.paused == ["undulator:old:pv"]
    assert "archived+connected 1" in capsys.readouterr().out


def test_onboard_no_pause_keeps_strays(appliance):
    appliance.never_connected.append("undulator:cam:gone")
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--no-pause", "--wait", "0"])
        == 0
    )
    assert appliance.paused == [] and appliance.aborted == []
    assert "undulator:cam:gone" in appliance.never_connected  # the request is kept


def test_onboard_reports_a_stuck_request_on_every_run(appliance, monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "build_archive_set",
        lambda *a, **k: fake_build(
            *a,
            extra=[
                ArchiveCandidate(
                    "undulator:u_ghost:x", "U_Ghost", "x", "readback", "float"
                )
            ],
            **k,
        ),
    )
    # first run (no wait): the ghost is submitted and this run returns before the
    # appliance's type probe can list it as never-connected (verify, or the next run,
    # is where the alarm fires)
    assert cli.main(["onboard", "--experiment", "Undulator", "--wait", "0"]) == 0
    assert "undulator:u_ghost:x" in appliance.never_connected
    capsys.readouterr()
    # second run: nothing new to send, but the drift is reported, not hidden behind a no-op
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--wait", "0"])
        == cli.EXIT_DRIFT
    )
    assert "never connected: undulator:u_ghost:x" in capsys.readouterr().out
    assert (
        appliance.requests.count(
            {
                "pv": "undulator:u_ghost:x",
                "samplingperiod": "1",
                "samplingmethod": "MONITOR",
            }
        )
        == 1
    )


def test_mass_pause_needs_yes(appliance, capsys):
    appliance.archived |= {f"undulator:stray:{i}" for i in range(cli.PAUSE_GUARD + 1)}
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--wait", "0"])
        == cli.EXIT_USAGE
    )
    assert appliance.paused == [] and appliance.requests == []
    assert "refusing to pause" in capsys.readouterr().err
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--wait", "0", "--yes"]) == 0
    )
    assert len(appliance.paused) == cli.PAUSE_GUARD + 2


def test_onboard_never_pauses_the_record_a_wanted_alias_is_archived_under(
    appliance, monkeypatch, capsys
):
    """2026-12-09: a --yes run paused native records the rule wants, under their other name."""
    alias, source = "undulator:p:A:Range_RBV", "undulator:p:SCOPE1:A:Range_RBV"
    wanted = [
        ArchiveCandidate(alias, "p", "A:Range_RBV", "readback", "float", "registry"),
        ArchiveCandidate(
            "undulator:z:m1.VAL", "z", "m1", "setpoint", "float", "registry"
        ),
    ]
    monkeypatch.setattr(
        cli, "build_archive_set", lambda e, **kw: fake_build(e, extra=wanted, **kw)
    )
    appliance.archived |= {source, "undulator:z:m1", alias, "undulator:z:m1.VAL"}
    appliance.aliases = {alias: source}
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--wait", "0", "--yes"]) == 0
    )
    assert appliance.paused == ["undulator:old:pv"]


def test_converged_appliance_plans_no_pause(appliance, capsys):
    """2026-11-03: after a mass pause, the next dry run still planned every pause again."""
    appliance.archived |= {f"undulator:stray:{i}" for i in range(cli.PAUSE_GUARD + 1)}
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--wait", "0", "--yes"]) == 0
    )
    capsys.readouterr()
    assert cli.main(["onboard", "--experiment", "Undulator", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "pause 0," in out and f"paused {cli.PAUSE_GUARD + 2}" in out
    assert "- pause" not in out


def test_never_connected_strays_are_aborted_under_the_guard(appliance, capsys):
    """#1248: a retired device's requests are aborted, dry-run first, then with --yes."""
    gone = [f"undulator:cam:gone{i}" for i in range(cli.PAUSE_GUARD)]
    appliance.never_connected += gone
    # with the stray pause, one over the guard: printed, refused without --yes
    rc = cli.main(["onboard", "--experiment", "Undulator", "--dry-run"])
    captured = capsys.readouterr()
    assert rc == cli.EXIT_USAGE and "x abort  undulator:cam:gone0" in captured.out
    assert "refusing to pause or abort 11" in captured.err
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--wait", "0"])
        == cli.EXIT_USAGE
    )
    assert appliance.aborted == [] and appliance.paused == []
    assert (
        cli.main(["onboard", "--experiment", "Undulator", "--wait", "0", "--yes"]) == 0
    )
    assert appliance.aborted == gone and appliance.never_connected == []


def test_status_and_export(appliance, capsys, tmp_path):
    assert cli.main(["status", "--experiment", "Undulator"]) == 0
    assert "2.4.1" in capsys.readouterr().out
    out = tmp_path / "cfg.json"
    assert cli.main(["export-config", "--out", str(out)]) == 0
    assert out.read_text().count("pvName") == 2


def test_missing_url_is_a_usage_exit(monkeypatch, capsys):
    monkeypatch.delenv("GEECS_ARCHIVER_URL", raising=False)
    monkeypatch.setattr(cli.config, "archiver_url", lambda config_path=None: None)
    assert cli.main(["status", "--experiment", "Undulator"]) == cli.EXIT_USAGE
    assert "no appliance URL" in capsys.readouterr().err


def test_unreachable_appliance_is_exit_3(monkeypatch, capsys):
    monkeypatch.setenv("GEECS_ARCHIVER_URL", "http://fake:17665")
    real_init = cli.MgmtClient.__init__

    def down(request):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(
        cli.MgmtClient,
        "__init__",
        lambda self, base_url, *, timeout=30.0, transport=None: real_init(
            self, base_url, timeout=timeout, transport=httpx.MockTransport(down)
        ),
    )
    assert cli.main(["status", "--experiment", "Undulator"]) == cli.EXIT_UNREACHABLE
    assert "getVersions" in capsys.readouterr().err


def test_malformed_or_missing_policy_is_a_usage_exit(appliance, tmp_path, capsys):
    bad = tmp_path / "archive_policy.yaml"
    bad.write_text("- exclude: ['a:*']\n")  # a list root, not a document
    assert (
        cli.main(["list", "--experiment", "Undulator", "--policy", str(bad)])
        == cli.EXIT_USAGE
    )
    assert "cannot load a configuration document" in capsys.readouterr().err
    assert (
        cli.main(
            [
                "list",
                "--experiment",
                "Undulator",
                "--policy",
                str(tmp_path / "absent.yaml"),
            ]
        )
        == cli.EXIT_USAGE
    )


def configs_checkout(tmp_path, monkeypatch, *, native, panels=""):
    folder = tmp_path / "Undulator"
    folder.mkdir()
    (folder / "native_devices.yaml").write_text(native)
    if panels:
        (folder / "panel_devices.yaml").write_text(panels)
    monkeypatch.setenv("GEECS_SCANNER_CONFIG_DIR", str(tmp_path))


def test_list_no_db_derives_the_registry_offline(tmp_path, monkeypatch, capsys):
    from geecs_core.db import geecs_db

    def refuse(*_a, **_k):
        raise AssertionError("the DB was read")

    monkeypatch.setattr(
        geecs_db.GeecsDb, "get_experiment_devices", staticmethod(refuse)
    )
    configs_checkout(
        tmp_path,
        monkeypatch,
        native="devices:\n  ADTEST_CAM1: {kind: aravis_camera, trigger_source: software}\n",
        panels="devices:\n  ADTEST_CAM1: {family: ad_camera_chain, ioc: adtest-cam1}\n",
    )
    assert cli.main(["list", "--experiment", "Undulator", "--no-db"]) == 0
    captured = capsys.readouterr()
    assert "undulator:adtest_cam1:cam1:Gain_RBV" in captured.out
    assert "ADTEST-CAM1:HEARTBEAT" in captured.out
    assert "registry" in captured.out.splitlines()[0]
    assert "db 0, registry 14 (DB not read" in captured.err


def test_list_prints_a_native_include(tmp_path, monkeypatch, capsys):
    """A PV only the policy names is listed in plain text, as in JSON."""
    configs_checkout(tmp_path, monkeypatch, native="devices: {}\n")
    policy = tmp_path / "archive_policy.yaml"
    policy.write_text(
        "schema_version: 1\ninclude: [undulator:bcaveict_charge:charge_pC_RBV]\n"
    )
    argv = ["list", "--experiment", "Undulator", "--no-db", "--policy", str(policy)]
    assert cli.main(argv) == 0
    captured = capsys.readouterr()
    (line,) = captured.out.splitlines()
    assert line.split()[:3] == [
        "undulator:bcaveict_charge:charge_pC_RBV",
        "include",
        "include",
    ]
    assert "native include 1" in captured.err


def test_list_json_carries_the_source(tmp_path, monkeypatch, capsys):
    configs_checkout(
        tmp_path, monkeypatch, native="devices:\n  M: {kind: epics_motor, axes: [x]}\n"
    )
    assert cli.main(["list", "--experiment", "Undulator", "--no-db", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["source"] for r in rows} == {"registry"} and len(rows) == 5


def test_a_device_both_passes_own_is_a_drift_exit(tmp_path, monkeypatch, capsys):
    patch_geecs_db(
        monkeypatch, devices={"M": ("h", 1)}, variables={"M": []}, subscribed={}
    )
    configs_checkout(
        tmp_path, monkeypatch, native="devices:\n  M: {kind: epics_motor, axes: [x]}\n"
    )
    assert cli.main(["list", "--experiment", "Undulator"]) == cli.EXIT_DRIFT
    err = capsys.readouterr().err
    assert "! conflict: M:" in err and "db 0, registry 0" in err


def test_never_connected_names_the_source(appliance, monkeypatch, capsys):
    ghost = ArchiveCandidate(
        "undulator:m:x.RBV", "M", "x:rbv", "readback", "float", "registry"
    )
    monkeypatch.setattr(
        cli, "build_archive_set", lambda *a, **k: fake_build(*a, extra=[ghost], **k)
    )
    appliance.never_connected.append(ghost.pv)
    rc = cli.main(["onboard", "--experiment", "Undulator", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DRIFT
    assert (
        "never connected: undulator:m:x.RBV  [registry] (the rule wants it; its IOC"
        in out
    )
    assert "+ undulator:m:x.RBV  [registry]" not in out  # pending, not resent
    assert "db 2, registry 1" in out


def test_an_unresolved_registry_device_is_a_drift_exit(tmp_path, monkeypatch, capsys):
    configs_checkout(
        tmp_path,
        monkeypatch,
        native="devices:\n  CAM: {kind: aravis_camera, trigger_source: line0}\n",
        panels="devices:\n  CAM: {family: motor_record, axes: [x]}\n",
    )
    assert cli.main(["list", "--experiment", "Undulator", "--no-db"]) == cli.EXIT_DRIFT
    assert "! unresolved: CAM" in capsys.readouterr().err


def test_a_registry_file_that_is_not_yaml_is_a_usage_exit(
    tmp_path, monkeypatch, capsys
):
    configs_checkout(tmp_path, monkeypatch, native="devices: [unclosed\n")
    assert cli.main(["list", "--experiment", "Undulator", "--no-db"]) == cli.EXIT_USAGE
    assert "cannot load a configuration document" in capsys.readouterr().err


@pytest.mark.parametrize("where", ["unset", "absent"])
def test_an_unresolvable_configs_folder_is_a_usage_exit_never_an_empty_registry(
    appliance, tmp_path, monkeypatch, capsys, where
):
    # An unmounted share must not read as "no native devices": onboard
    # would then pause every native PV's history.
    appliance.archived.add("undulator:m:x.RBV")
    monkeypatch.delenv("GEECS_SCANNER_CONFIG_DIR")
    if where == "absent":
        monkeypatch.setenv("GEECS_SCANNER_CONFIG_DIR", str(tmp_path / "unmounted"))
    else:
        monkeypatch.delenv("GEECS_PLUGINS_CONFIGS", raising=False)
        monkeypatch.setattr(cli.config, "scanner_configs_base", lambda: None)
    rc = cli.main(["onboard", "--experiment", "Undulator", "--yes"])
    assert rc == cli.EXIT_USAGE
    assert "configs repository" in capsys.readouterr().err
    assert appliance.paused == []


def test_an_unresolved_registry_device_changes_nothing_on_the_appliance(
    appliance, monkeypatch, capsys
):
    """Review #1237: an unresolved device's existing history is never paused."""
    native_pv = "undulator:cam:cam1:Gain_RBV"
    appliance.archived.add(native_pv)

    def unresolved_build(experiment, *, policy, **_):
        return ArchiveSet(
            list(BASE_SET), RegistryPass(unresolved=["CAM: panel prefix bench:cam:"])
        )

    monkeypatch.setattr(cli, "build_archive_set", unresolved_build)
    rc = cli.main(["onboard", "--experiment", "Undulator", "--yes", "--wait", "0"])
    assert rc == cli.EXIT_DRIFT
    assert appliance.paused == [] and appliance.requests == []
    assert "refusing to change the appliance" in capsys.readouterr().err


def test_a_native_include_never_connected_names_its_ioc():
    from geecs_archiver.archive_set import ArchiveCandidate
    from geecs_archiver.cli import _never_connected

    pv = "undulator:bcaveict_charge:charge_pC_RBV"
    desired = {
        pv: (ArchiveCandidate(pv, "", "", "include", "unknown", "include"), None)
    }
    line = _never_connected(pv, desired)
    assert "[include]" in line and "its IOC does not serve it" in line
