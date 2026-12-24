"""Pin the resolver's config-listing surface (#666).

Non-GUI clients (the scan MCP, notebooks) need to enumerate the
experiment's presets / trigger profiles / optimizer configs — the
listing lives beside the resolution it feeds: sorted YAML stems, and every
missing layer (configs root, experiment folder, kind folder) reads as an
empty list, never an exception.
"""

from __future__ import annotations

import pytest
import yaml

from geecs_bluesky.config_resolver import ConfigsRepoResolver

PRESET = {
    "schema_version": 1,
    "name": "smoke",
    "devices": [{"device": "UC_Cam", "save_images": True}],
    "plan": {"name": "count", "kwargs": {"num": 3}},
}


@pytest.fixture
def repo(tmp_path):
    """A minimal configs-repo experiments root with one experiment."""
    exp = tmp_path / "TestExp"
    for folder, names in {
        ConfigsRepoResolver.PRESET_FOLDER: ["Amp4In", "BCave"],
        ConfigsRepoResolver.TRIGGER_FOLDER: ["HTU-LaserOFF"],
        ConfigsRepoResolver.OPTIMIZER_FOLDER: ["bayes_jet"],
    }.items():
        d = exp / folder
        d.mkdir(parents=True)
        for name in names:
            doc = (
                {
                    "vocs": {
                        "variables": {"Motor:Current": [-1, 1]},
                        "objectives": {"score": "MINIMIZE"},
                    },
                    "measurements": {"score": {"signal": "Meter:Value"}},
                    "generator": {"name": "random"},
                }
                if folder == ConfigsRepoResolver.OPTIMIZER_FOLDER
                else {}
            )
            (d / f"{name}.yaml").write_text(yaml.safe_dump(doc))
    return tmp_path


def test_listings_return_sorted_stems(repo):
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    assert resolver.list_presets() == ["Amp4In", "BCave"]
    assert resolver.list_trigger_profiles() == ["HTU-LaserOFF"]
    assert resolver.list_optimizer_configs() == ["bayes_jet"]


def test_yml_suffix_counts_and_others_do_not(repo):
    folder = repo / "TestExp" / ConfigsRepoResolver.PRESET_FOLDER
    (folder / "Extra.yml").write_text("{}\n")
    (folder / "notes.txt").write_text("not a config\n")
    (folder / "README.md").write_text("docs\n")
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    assert resolver.list_presets() == ["Amp4In", "BCave", "Extra"]


def test_missing_kind_folder_is_empty(repo):
    import shutil

    shutil.rmtree(repo / "TestExp" / ConfigsRepoResolver.PRESET_FOLDER)
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    assert resolver.list_presets() == []


def test_missing_experiment_is_empty(repo):
    resolver = ConfigsRepoResolver("NoSuchExp", experiments_root=repo)
    assert resolver.list_presets() == []


def test_listed_yml_names_round_trip_through_resolution(repo):
    # The listings count .yml files, so resolution must accept them too:
    # a listed name that resolve_* refuses on spelling alone is a
    # client-facing trap.
    exp = repo / "TestExp"
    (exp / ConfigsRepoResolver.PRESET_FOLDER / "YmlSet.yml").write_text(
        yaml.safe_dump(PRESET)
    )
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    assert "YmlSet" in resolver.list_presets()
    preset = resolver.resolve_preset("YmlSet")
    assert [d.device for d in preset.devices] == ["UC_Cam"]
    assert preset.plan.name == "count" and preset.plan.kwargs == {"num": 3}


def test_io_failure_mid_scan_is_empty(repo, monkeypatch):
    # The never-raises contract covers the scan itself, not just root
    # resolution — an SMB blip / permissions failure during iterdir must
    # read as empty (review finding).
    from pathlib import Path

    def boom(self):
        raise PermissionError("share blipped")

    monkeypatch.setattr(Path, "iterdir", boom)
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    assert resolver.list_presets() == []


def test_unresolvable_configs_root_is_empty(monkeypatch):
    # No experiments_root override and the production resolution raises
    # (no env var, no config.ini entry) — listing reads empty, never raises.
    monkeypatch.setattr(
        "geecs_bluesky.config_resolver.scanner_configs_base",
        lambda: (_ for _ in ()).throw(RuntimeError("unconfigured")),
    )
    resolver = ConfigsRepoResolver("TestExp")
    assert resolver.list_presets() == []
    assert resolver.list_trigger_profiles() == []


def test_resolve_preset_refuses_a_legacy_document(repo):
    from pydantic import ValidationError

    folder = repo / "TestExp" / ConfigsRepoResolver.PRESET_FOLDER
    (folder / "old.yaml").write_text(
        yaml.safe_dump({"mode": "noscan", "shots_per_step": 3, "save_sets": ["A"]})
    )
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    with pytest.raises(ValidationError):
        resolver.resolve_preset("old")


def test_resolve_preset_missing_raises_with_kind(repo):
    from geecs_bluesky.exceptions import GeecsConfigurationError

    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    with pytest.raises(GeecsConfigurationError, match="preset 'nope'"):
        resolver.resolve_preset("nope")


# ------------------------------------------------------------------- setups


def _write_setup(repo, name, steps, *, suffix=".yaml"):
    folder = repo / "TestExp" / "setups"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}{suffix}").write_text(
        yaml.safe_dump({"schema_version": 1, "name": name, "steps": steps})
    )


def test_setups_are_read_fresh_and_resolved_by_name(repo):
    from geecs_bluesky.exceptions import GeecsConfigurationError

    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    assert resolver.setups() == {}  # no folder: none, and none created
    assert not (repo / "TestExp" / "setups").exists()
    _write_setup(repo, "low_power", [{"do": "wait", "seconds": 1}], suffix=".yml")
    setup, setups = resolver.resolve_setup("low_power")
    assert setup.name == "low_power" and set(setups) == {"low_power"}
    assert resolver.setup_repo_path("low_power") == (
        "scanner_configs/experiments/TestExp/setups/low_power.yml"
    )
    with pytest.raises(GeecsConfigurationError, match=r"Known setups: \['low_power'\]"):
        resolver.resolve_setup("high_power")
    (repo / "TestExp" / "setups" / "broken.yaml").write_text("name: other\nsteps: []\n")
    with pytest.raises(GeecsConfigurationError, match="cannot be read"):
        resolver.setups()


def test_the_panel_devices_absent_are_empty_and_invalid_refuse(repo):
    from geecs_bluesky.exceptions import GeecsConfigurationError

    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    assert resolver.resolve_panel_devices().devices == {}
    (repo / "TestExp" / "panel_devices.yaml").write_text(
        "devices: {X: {family: nope}}\n"
    )
    with pytest.raises(GeecsConfigurationError, match="panel devices"):
        resolver.resolve_panel_devices()


@pytest.mark.parametrize(
    "verb",
    ["resolve_panel_devices", "resolve_native_devices", "resolve_operator_policy"],
)
def test_an_unreachable_configs_root_is_never_an_empty_document(tmp_path, verb):
    """An unmounted share raises, so a reader keeps its last good copy; no file is an empty one."""
    from geecs_bluesky.exceptions import GeecsConfigurationError

    root = tmp_path / "experiments"
    resolver = ConfigsRepoResolver("TestExp", experiments_root=root)
    with pytest.raises(GeecsConfigurationError, match="not reachable"):
        getattr(resolver, verb)()
    root.mkdir()  # reachable, no experiment folder: nothing declared
    assert getattr(resolver, verb)().model_dump(exclude_defaults=True) == {}


#: The retired shot-control dialect: one device, ``{variable: {state: value}}``.
LEGACY_TRIGGER = {
    "device": "U_DG645_ShotControl",
    "variables": {"Trigger.Source": {"SCAN": "Internal", "OFF": "Single shot"}},
}


#: A hand-written new-layout profile that forgot its schema_version.
UNVERSIONED_TRIGGER = {
    "name": "HTU-LaserOFF",
    "states": {
        "OFF": [
            {
                "device": "U_DG645_ShotControl",
                "variable": "Trigger.Source",
                "value": "Single shot",
            }
        ]
    },  # fmt: skip
}


@pytest.mark.parametrize(
    "document",
    [LEGACY_TRIGGER, {}, UNVERSIONED_TRIGGER],
    ids=["legacy", "empty", "unversioned"],
)
def test_a_trigger_profile_without_schema_version_is_refused_naming_its_file(
    repo, document
):
    from geecs_bluesky.exceptions import GeecsConfigurationError

    folder = repo / "TestExp" / ConfigsRepoResolver.TRIGGER_FOLDER
    (folder / "HTU-LaserOFF.yaml").write_text(yaml.safe_dump(document))
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    with pytest.raises(GeecsConfigurationError) as caught:
        resolver.resolve_trigger_profile("HTU-LaserOFF")
    message = str(caught.value)
    assert str(folder / "HTU-LaserOFF.yaml") in message
    # true of every case: the version is what is missing; the dialect is a usual cause
    assert "has no schema_version, which is required" in message
    assert "retired legacy shot-control dialect" in message


def test_a_new_schema_trigger_profile_loads_as_written(repo):
    document = {
        "schema_version": 2,
        "name": "HTU-LaserOFF",
        "states": {
            "OFF": [
                {
                    "device": "U_DG645_ShotControl",
                    "variable": "Trigger.Source",
                    "value": "Single shot",
                }  # fmt: skip
            ],
            "SINGLESHOT": [
                {
                    "device": "U_DG645_ShotControl",
                    "variable": "Trigger.ExecuteSingleShot",
                    "value": "on",
                }  # fmt: skip
            ],
        },
    }
    folder = repo / "TestExp" / ConfigsRepoResolver.TRIGGER_FOLDER
    (folder / "HTU-LaserOFF.yaml").write_text(yaml.safe_dump(document))
    resolver = ConfigsRepoResolver("TestExp", experiments_root=repo)
    profile = resolver.resolve_trigger_profile("HTU-LaserOFF")
    assert profile.name == "HTU-LaserOFF"
    assert [w.value for w in profile.writes_for("OFF")] == ["Single shot"]
    assert profile.defines_state("SINGLESHOT") and not profile.defines_state("SCAN")
