"""The gate refuses an alias naming no scan axis of its device, at either registry file's save."""

from pathlib import Path

import pytest
from geecs_configurator.validation import problems

EXP = "scanner_configs/experiments/Test"
NATIVE = f"{EXP}/native_devices.yaml"
PANEL_DEVICES = f"{EXP}/panel_devices.yaml"

_NATIVE = "devices:\n  U_Stage: {kind: epics_motor, axes: [m1, m2]}\n"
_PANEL = "devices:\n  U_Stage: {family: motor_record, aliases: {m2: Stage Y}}\n"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / NATIVE).parent.mkdir(parents=True)
    (tmp_path / NATIVE).write_text(_NATIVE)
    (tmp_path / PANEL_DEVICES).write_text(_PANEL)
    return tmp_path


def test_an_alias_on_a_registry_axis_passes(tree: Path) -> None:
    assert problems(tree, [PANEL_DEVICES]) == []


def test_an_alias_on_no_axis_is_refused(tree: Path) -> None:
    (tree / PANEL_DEVICES).write_text(_PANEL.replace("m2:", "m3:"))
    assert problems(tree, [PANEL_DEVICES]) == [
        f"{PANEL_DEVICES}: device 'U_Stage': aliases name no scan axis: ['m3'] (its axes are m1, m2)"
    ]


def test_dropping_an_aliased_axis_is_refused_at_the_registrys_save(tree: Path) -> None:
    (tree / NATIVE).write_text(_NATIVE.replace("[m1, m2]", "[m1]"))
    assert problems(tree, [NATIVE]) == [
        f"{PANEL_DEVICES}: device 'U_Stage': aliases name no scan axis: ['m2'] (its axes are m1)"
    ]


def test_deleting_the_registry_is_refused_while_its_axes_carry_aliases(
    tree: Path,
) -> None:
    (tree / NATIVE).unlink()
    assert problems(tree, [], [NATIVE]) == [
        f"{PANEL_DEVICES}: device 'U_Stage': aliases name no scan axis: ['m2'] (it has no scan axes)"
    ]


def test_an_unrelated_change_is_not_rechecked(tree: Path) -> None:
    (tree / PANEL_DEVICES).write_text(_PANEL.replace("m2:", "m3:"))
    assert problems(tree, []) == []
