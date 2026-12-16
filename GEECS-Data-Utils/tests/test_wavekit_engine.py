"""The WaveKit worker command and result: run directly on Windows, behind a launcher elsewhere."""

from __future__ import annotations

import json
import pickle
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from geecs_data_utils.wavekit import engine as wavekit
from geecs_data_utils.wavekit import (
    HasoWaveKit,
    WaveKitError,
    WaveKitSensorMismatch,
)

from geecs_data_utils.testing import process_gone

SENSOR = "WFS_HASO4_LIFT_680_8244_gain_enabled.dat"
HEIGHT, WIDTH = 4, 6


def header() -> bytes:
    blob = b"\x07" * 12
    return b"\x00" + struct.pack("<4I", 2, WIDTH, HEIGHT, len(blob)) + blob


@pytest.fixture
def tree(tmp_path):
    sdk = tmp_path / "wavekit_43"
    (sdk / "wavekit_py").mkdir(parents=True)
    (sdk / "dlls" / "x64").mkdir(parents=True)
    python = tmp_path / "py38" / "python.exe"
    python.parent.mkdir()
    python.write_bytes(b"")
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / SENSOR).write_bytes(b"licence")
    return sdk, python, configs


def engine(tree, **kwargs) -> HasoWaveKit:
    sdk, python, configs = tree
    return HasoWaveKit(sdk, python, configs, header(), **kwargs)


def pixels() -> np.ndarray:
    return np.arange(HEIGHT * WIDTH, dtype=np.uint16).reshape(HEIGHT, WIDTH)


def fake_worker(behaviour):
    """A ``_run_process_group`` stand-in that plays the worker for one call."""
    seen = []

    def run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        workdir = Path(cmd[-1])
        return behaviour(workdir, cmd, kwargs)

    return seen, run


def good_worker(workdir: Path, cmd, kwargs):
    grid = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.savez(
        workdir / "output.npz",
        raw_phase=grid,
        processed_phase=grid * 2,
        intensity=grid * 3,
        slopes_x=grid * 4,
        slopes_y=grid * 5,
        pupil=grid > 2,
    )
    (workdir / "result.json").write_text(
        json.dumps(
            {
                "image_serial": "8244",
                "config_serial": "8244",
                "timings": {"slopes": 6.1},
            }
        )
    )
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="[  5.90 s] slopes")


def test_the_tree_is_checked_at_construction(tree, tmp_path):
    sdk, python, configs = tree
    with pytest.raises(FileNotFoundError, match="wavekit_py"):
        HasoWaveKit(tmp_path / "nowhere", python, configs, header())
    with pytest.raises(FileNotFoundError, match="Windows Python"):
        HasoWaveKit(sdk, tmp_path / "no.exe", configs, header())
    with pytest.raises(FileNotFoundError, match="sensor configurations"):
        HasoWaveKit(sdk, python, tmp_path / "noconfigs", header())
    with pytest.raises(ValueError, match="header"):
        HasoWaveKit(sdk, python, configs, b"")


def test_the_worker_gets_a_rebuilt_himg_and_the_parameters(tree, monkeypatch):
    seen, run = fake_worker(good_worker)
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    captured = {}

    def capture(cmd, **kwargs):
        workdir = Path(cmd[-1])
        captured["himg"] = (workdir / "input.himg").read_bytes()
        captured["params"] = json.loads((workdir / "params.json").read_text())
        return run(cmd, **kwargs)

    monkeypatch.setattr(wavekit, "_run_process_group", capture)
    service = engine(tree)
    result = service.compute(
        pixels(),
        sensor_config=SENSOR,
        mask=(1, 3, 0, 4),
        filters=(True, False, True, False, True, False),
        wavelength_nm=532.0,
        start_subpupil=(3, 2),
        zonal_prefs=(10, 50, 1e-5),
    )
    cmd, kwargs = seen[0]
    assert cmd[0] == str(tree[1]) and cmd[1] == str(wavekit._WORKER_SCRIPT)
    assert kwargs["timeout"] == 300.0
    assert "MKL_NUM_THREADS" not in kwargs["env"]
    assert captured["himg"] == header() + pixels().astype("<u2").tobytes()
    assert captured["params"] == {
        "sdk_path": str(tree[0]),
        "sensor_config": str(tree[2] / SENSOR),
        "lift": True,
        "wavelength_nm": 532.0,
        "start_subpupil": [3, 2],
        "denoising_strength": 0.0,
        "zonal_prefs": [10, 50, 1e-5],
        "mask": [1, 3, 0, 4],
        "filters": [True, False, True, False, True, False],
        "task": "shot",
        "reference_slopes": None,
    }
    grid = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.testing.assert_array_equal(result.processed_phase, grid * 2)
    np.testing.assert_array_equal(result.slopes_y, grid * 5)
    np.testing.assert_array_equal(result.pupil, grid > 2)
    assert result.pupil.dtype == bool and result.raw_phase.dtype == np.float32
    assert (result.image_serial, result.config_serial) == ("8244", "8244")
    assert result.timings == {"slopes": 6.1}
    # The work directory is gone after the call.
    assert not Path(cmd[-1]).exists()


def test_a_launcher_prefixes_the_interpreter_and_shares_cores(tree, monkeypatch):
    seen, run = fake_worker(good_worker)
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    monkeypatch.setattr(wavekit.os, "cpu_count", lambda: 4)
    service = engine(tree, launcher=("env", "WINEPREFIX=/p", "wine"))
    service.share_cores(3)
    service.compute(pixels(), sensor_config=SENSOR)
    cmd, kwargs = seen[0]
    assert cmd[:4] == ["env", "WINEPREFIX=/p", "wine", str(tree[1])]
    assert kwargs["env"]["MKL_NUM_THREADS"] == "1"
    service.share_cores(1)
    assert service.threads == 4


def test_a_serial_mismatch_and_a_crash_are_distinct_errors(tree, monkeypatch):
    def mismatch(workdir, cmd, kwargs):
        (workdir / "result.json").write_text(
            json.dumps({"error": "sensor mismatch: image 7784, config 8244"})
        )
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="")

    seen, run = fake_worker(mismatch)
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    service = engine(tree)
    with pytest.raises(WaveKitSensorMismatch, match="7784"):
        service.compute(pixels(), sensor_config=SENSOR)
    # The mismatch is the run's, not the shot's: no further worker starts.
    with pytest.raises(WaveKitSensorMismatch, match="7784"):
        service.compute(pixels(), sensor_config=SENSOR)
    assert len(seen) == 1
    assert pickle.loads(pickle.dumps(service))._refused == service._refused

    def crash(workdir, cmd, kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    _, run = fake_worker(crash)
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    with pytest.raises(WaveKitError, match="boom"):
        engine(tree).compute(pixels(), sensor_config=SENSOR)

    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(wavekit, "_run_process_group", timeout)
    with pytest.raises(WaveKitError, match="timed out"):
        engine(tree, timeout=7).compute(pixels(), sensor_config=SENSOR)


def test_unknown_sensor_or_wrong_frame_shape_never_starts_the_worker(tree, monkeypatch):
    seen, run = fake_worker(good_worker)
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    service = engine(tree)
    with pytest.raises(FileNotFoundError, match="not found in"):
        service.compute(pixels(), sensor_config="other.dat")
    with pytest.raises(ValueError, match="file name"):
        service.compute(pixels(), sensor_config="../x.dat")
    with pytest.raises(ValueError, match="file name"):
        service.compute(pixels(), sensor_config="..\\x.dat")
    with pytest.raises(Exception, match="does not match the header"):
        service.compute(np.zeros((2, 2), dtype=np.uint16), sensor_config=SENSOR)
    assert seen == []


def test_from_config_reads_the_keys_and_splits_the_launcher(tree, monkeypatch):
    sdk, python, configs = tree
    config = types.SimpleNamespace(
        wavekit_sdk_path=sdk,
        wavekit_python_path=python,
        wavekit_configs_path=configs,
        wavekit_launcher="env WINEDEBUG=-all WINEPREFIX=/var/lib/geecs/wine64 wine",
    )
    import geecs_data_utils

    monkeypatch.setattr(geecs_data_utils, "GeecsPathsConfig", lambda: config)
    service = HasoWaveKit.from_config(header())
    assert service.launcher == (
        "env",
        "WINEDEBUG=-all",
        "WINEPREFIX=/var/lib/geecs/wine64",
        "wine",
    )
    assert (service.sdk_path, service.python_path, service.configs_path) == (
        sdk,
        python,
        configs,
    )
    config.wavekit_launcher = None
    assert HasoWaveKit.from_config(header()).launcher == ()
    config.wavekit_configs_path = None
    with pytest.raises(FileNotFoundError, match="wavekit_configs_path"):
        HasoWaveKit.from_config(header())


def test_the_engine_pickles_for_pool_workers(tree):
    service = engine(tree, launcher=["wine"])
    service.share_cores(2)
    copy = pickle.loads(pickle.dumps(service))
    assert (copy.sdk_path, copy.python_path, copy.configs_path) == tree
    assert copy.header == header() and copy.launcher == ("wine",)
    assert copy.threads == service.threads


def reference_aware_worker(log):
    """Plays both worker tasks, logging each call's params and input pixels."""

    def behaviour(workdir: Path, cmd, kwargs):
        params = json.loads((workdir / "params.json").read_text())
        log.append((params, (workdir / "input.himg").read_bytes()))
        if params["task"] == "reference":
            Path(params["save_slopes"]).write_bytes(b"has")
            (workdir / "result.json").write_text(json.dumps({"image_serial": "8244"}))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return good_worker(workdir, cmd, kwargs)

    return behaviour


def test_a_reference_is_computed_once_and_subtracted_by_every_shot(tree, monkeypatch):
    log = []
    _, run = fake_worker(reference_aware_worker(log))
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    service = engine(tree)
    reference = pixels()[::-1].copy()
    for mask in ((0, 2, 0, 4), (1, 3, 0, 4)):  # the mask acts after the subtraction
        service.compute(pixels(), sensor_config=SENSOR, mask=mask, reference=reference)
    tasks = [params["task"] for params, _ in log]
    assert tasks == ["reference", "shot", "shot"]
    (made, made_himg), *shots = log
    assert made_himg == header() + reference.astype("<u2").tobytes()
    saved = Path(made["save_slopes"])
    assert saved.is_file() and saved.suffix == ".has"
    assert all(params["reference_slopes"] == str(saved) for params, _ in shots)
    assert all(himg == header() + pixels().astype("<u2").tobytes() for _, himg in shots)

    # Another reference, or a setting that shapes slopes, is another .has.
    service.compute(pixels(), sensor_config=SENSOR, reference=reference + 1)
    service.compute(
        pixels(), sensor_config=SENSOR, reference=reference, wavelength_nm=532
    )
    tasks = [params["task"] for params, _ in log]
    assert tasks.count("reference") == 3
    # No reference: nothing is subtracted.
    service.compute(pixels(), sensor_config=SENSOR)
    assert log[-1][0]["reference_slopes"] is None


def test_the_reference_cache_stays_in_its_process(tree, monkeypatch):
    import gc

    log = []
    _, run = fake_worker(reference_aware_worker(log))
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    service = engine(tree)
    service.compute(pixels(), sensor_config=SENSOR, reference=pixels())
    directory = service._reference_dir
    assert directory.is_dir()
    copy = pickle.loads(pickle.dumps(service))
    assert copy._references == {} and copy._reference_dir is None
    copy.compute(pixels(), sensor_config=SENSOR, reference=pixels())
    assert [params["task"] for params, _ in log].count("reference") == 2
    del service
    gc.collect()
    assert not directory.exists()


def test_a_reference_task_that_saves_nothing_is_an_error(tree, monkeypatch):
    def forgetful(workdir, cmd, kwargs):
        (workdir / "result.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    seen, run = fake_worker(forgetful)
    monkeypatch.setattr(wavekit, "_run_process_group", run)
    with pytest.raises(WaveKitError, match="no reference slopes"):
        engine(tree).compute(pixels(), sensor_config=SENSOR, reference=pixels())
    assert len(seen) == 1


def test_the_worker_script_is_python_38(tmp_path):
    """The worker runs in the SDK's Python 3.8: no newer syntax may creep in."""
    import ast

    source = wavekit._WORKER_SCRIPT.read_text()
    ast.parse(source, feature_version=(3, 8))
    assert "from scan_analysis" not in source and "geecs_" not in source


def test_the_engine_names_the_sensor_file_a_recipe_reads(tree):
    read = engine(tree).files_read(types.SimpleNamespace(sensor_config=SENSOR))
    assert read == (tree[2] / SENSOR,)
    with pytest.raises(FileNotFoundError):
        engine(tree).files_read(types.SimpleNamespace(sensor_config="other.dat"))


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_a_timeout_kills_the_launchers_whole_process_tree(tree, tmp_path):
    """Wine 9 starts the interpreter as a child of the launcher (start.exe /exec).

    Killing only the launcher left that grandchild running after every timed-out
    shot (51 orphans on the services box, holding the portal's memory).
    """
    pidfile = tmp_path / "grandchild.pid"
    launcher = (
        "sh",
        "-c",
        f'sleep 300 & echo $! > "{pidfile}"; wait',
        "launcher",  # $0; the interpreter, script and workdir follow as $1..$3
    )
    with pytest.raises(WaveKitError, match="timed out after 1 s"):
        engine(tree, launcher=launcher, timeout=1).compute(
            pixels(), sensor_config=SENSOR
        )
    grandchild = int(pidfile.read_text())
    assert process_gone(grandchild), f"grandchild {grandchild} outlived the timeout"


@pytest.mark.parametrize(
    ("stderr", "says"),
    [("Spot tracker failed, tilts out of range", True), ("cannot open file", False)],
)
def test_a_spot_failure_reports_the_frames_light(tree, monkeypatch, stderr, says):
    def fail(workdir, cmd, kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr)

    monkeypatch.setattr(wavekit, "_run_process_group", fake_worker(fail)[1])
    frame = np.full(pixels().shape, 10, dtype=np.uint16)
    frame[0, :2] = 255, 250  # a background subtracted from a saturated spot
    with pytest.raises(WaveKitError) as caught:
        engine(tree).compute(frame, sensor_config=SENSOR)
    assert stderr in str(caught.value)
    share = f"{100 * 2 / frame.size:.1f} % of the pixels are within 5 %"
    assert (f"255 counts and {share}" in str(caught.value)) is says


def test_another_scans_sensor_is_checked_under_its_own_header(tree, monkeypatch):
    seen, sent = [], {}

    def worker(workdir, cmd, kwargs):
        sent["himg"] = (workdir / "input.himg").read_bytes()
        sent["task"] = json.loads((workdir / "params.json").read_text())["task"]
        if mismatch:
            (workdir / "result.json").write_text(json.dumps({"error": "serial 4980"}))
            return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="")
        return good_worker(workdir, cmd, kwargs)

    seen, fake = fake_worker(worker)
    monkeypatch.setattr(wavekit, "_run_process_group", fake)
    service = engine(tree)
    service.check_sensor(header(), SENSOR, source="Scan014")
    assert not seen, "this engine's own header needs no worker"
    other = header()[:-1] + b"\x7f"
    mismatch = False
    service.check_sensor(other, SENSOR, source="Scan014")
    assert sent["himg"].startswith(other) and sent["task"] == "identify"
    mismatch = True
    with pytest.raises(WaveKitSensorMismatch, match="Scan014: serial 4980"):
        service.check_sensor(other, SENSOR, source="Scan014")
