"""The gate refuses a camera panel naming a device that is no camera of its experiment, and rechecks panels when the registry changes."""

from pathlib import Path

import pytest
from geecs_configurator.validation import problems

EXP = "scanner_configs/experiments/Test"
PANEL = f"{EXP}/camera_panels/amps.yaml"
NATIVE = f"{EXP}/native_devices.yaml"
PANEL_DEVICES = f"{EXP}/panel_devices.yaml"
OTHER = "scanner_configs/experiments/Other/camera_panels/amps.yaml"

_NATIVE = """\
devices:
  UC_Amp2: {kind: aravis_camera, trigger_source: software}
  UC_Amp4: {kind: aravis_camera, trigger_source: line1}
  U_Stage: {kind: epics_motor, axes: [x]}
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / PANEL).parent.mkdir(parents=True)
    (tmp_path / NATIVE).write_text(_NATIVE)
    (tmp_path / PANEL).write_text(
        "title: Amps\ncameras:\n  - {camera: UC_Amp2, label: Amp 2}\n  - {camera: UC_Amp4}\n"
    )
    return tmp_path


def test_a_panel_of_the_experiments_cameras_passes(tree: Path) -> None:
    assert problems(tree, [PANEL]) == []


@pytest.mark.parametrize("name", ["U_Stage", "UC_Nowhere"])
def test_a_panel_naming_no_camera_is_refused(tree: Path, name: str) -> None:
    (tree / PANEL).write_text(f"title: Amps\ncameras:\n  - {{camera: UC_Amp2}}\n  - {{camera: {name}}}\n")  # fmt: skip
    assert problems(tree, [PANEL]) == [f"{PANEL}: not a camera of this experiment: {name}"]  # fmt: skip


def test_a_registry_change_rechecks_the_panels(tree: Path) -> None:
    """Dropping a camera a panel names, or giving it another family, is refused at the registry's save."""
    (tree / NATIVE).write_text(_NATIVE.replace("  UC_Amp4: {kind: aravis_camera, trigger_source: line1}\n", ""))  # fmt: skip
    assert problems(tree, [NATIVE]) == [f"{PANEL}: not a camera of this experiment: UC_Amp4"]  # fmt: skip
    (tree / NATIVE).write_text(_NATIVE)
    (tree / PANEL_DEVICES).write_text("devices:\n  UC_Amp2: {family: plc_dio}\n")
    assert problems(tree, [PANEL_DEVICES]) == [f"{PANEL}: not a camera of this experiment: UC_Amp2"]  # fmt: skip


def test_a_deleted_registry_rechecks_the_panels(tree: Path) -> None:
    (tree / NATIVE).unlink()
    assert problems(tree, [], [NATIVE]) == [f"{PANEL}: not a camera of this experiment: UC_Amp2, UC_Amp4"]  # fmt: skip


def test_a_bench_camera_the_panel_file_alone_names_is_a_camera(tree: Path) -> None:
    (tree / PANEL_DEVICES).write_text("devices:\n  UC_Bench: {family: ad_camera_chain, prefix: 'BENCH:cam:'}\n")  # fmt: skip
    (tree / PANEL).write_text("title: Amps\ncameras:\n  - {camera: UC_Bench}\n")
    assert problems(tree, [PANEL]) == []


def test_a_registry_that_does_not_load_is_the_panels_problem_unless_it_changed(
    tree: Path,
) -> None:
    """An unchanged registry that no longer loads never lets a panel through; a changed one reports itself, once."""
    (tree / NATIVE).write_text(
        "devices:\n  UC_Amp2: {kind: aravis_camera}\n"
    )  # trigger_source is required
    found = problems(tree, [PANEL])
    assert len(found) == 1 and found[0].startswith(f"{PANEL}: the experiment's device registry does not load")  # fmt: skip
    assert "NativeDevices: devices.UC_Amp2" in found[0]  # the reason, not just a count
    assert not any(p.startswith(PANEL) for p in problems(tree, [NATIVE, PANEL]))
    # a changed registry that loads excuses nothing: the unchanged one that does not still answers
    (tree / NATIVE).write_text(_NATIVE)
    (tree / PANEL_DEVICES).write_text("devices:\n  UC_Amp2: {family: Not-A-Family}\n")
    found = problems(tree, [NATIVE, PANEL])
    assert len(found) == 1 and "PanelDevices" in found[0]


def test_a_panel_outside_the_configs_root_is_refused(
    tree: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("elsewhere") / "amps.yaml"
    outside.write_text((tree / PANEL).read_text())
    (tree / PANEL).unlink()
    (tree / PANEL).symlink_to(outside)
    assert problems(tree, [PANEL]) == [f"{PANEL}: camera panel outside configs root"]


def test_each_experiment_answers_for_its_own_cameras(tree: Path) -> None:
    """A panel is checked against its own experiment's registry, never another's."""
    (tree / OTHER).parent.mkdir(parents=True)
    (tree / OTHER).write_text((tree / PANEL).read_text())
    assert problems(tree, [OTHER]) == [f"{OTHER}: not a camera of this experiment: UC_Amp2, UC_Amp4"]  # fmt: skip


def test_a_malformed_panel_is_the_documents_own_error(tree: Path) -> None:
    """Nine cameras: the document's validation answers, once, not the registry check."""
    cameras = "".join(f"  - {{camera: UC_{i}}}\n" for i in range(9))
    (tree / PANEL).write_text(f"title: Amps\ncameras:\n{cameras}")
    found = problems(tree, [PANEL])
    assert len(found) == 1 and "at most 8" in found[0]
