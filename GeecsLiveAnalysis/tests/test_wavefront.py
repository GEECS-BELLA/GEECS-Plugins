"""The live wavefront: settings, light, grabs and LIFT, on the real worker and a stand-in SDK."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from conftest import COLS, ROWS, ramp
from geecs_data_utils.testing import fake_himg_header

from geecs_live_analysis.analysis import RawFrame
from geecs_live_analysis.ioc import fit_text
from geecs_live_analysis.wavefront.__main__ import Host
from geecs_live_analysis.wavefront.config import load_wavefront_config, sensor_header
from geecs_live_analysis.wavefront.service import (
    Settings,
    Store,
    compute,
    mask_of,
    reason,
)


def raw(data: np.ndarray, uid: int = 1) -> RawFrame:
    return RawFrame(data, uid, 1_700_000_000.0 + uid)


class FakeRecords:
    """What the host tells the records, kept."""

    def __init__(self) -> None:
        self.live, self.lifted, self.grabs = [], [], []
        self.lift_state = self.lift_error = self.setting_error = self
        self.said = []

    def set(self, value) -> None:
        self.said.append(value)

    def post(self, result, received, dropped) -> None:
        self.live.append(result)

    def post_lift(self, result) -> None:
        self.lifted.append(result)

    def show_grab(self, name, grabbing) -> None:
        self.grabs.append((name, grabbing))


@pytest.fixture
def host(wavefront_path):
    config = load_wavefront_config(wavefront_path)
    host = Host(config, Store(config.state_dir))
    host.records = FakeRecords()
    yield host
    host.engine.close()
    host.lift_engine.close()


def test_the_header_is_the_layouts(wavefront_path):
    config = load_wavefront_config(wavefront_path)
    assert sensor_header(config.header_from) == fake_himg_header(ROWS, COLS)
    config.header_from.write_text("<hdf5_layout/>")
    with pytest.raises(ValueError, match="no himg group"):
        sensor_header(config.header_from)


def test_one_pupil_in_mm_covers_the_same_light_on_both_grids(wavefront_path):
    config = load_wavefront_config(wavefront_path)
    s = Settings(pupil_on=True, left=1.0, right=3.0, top=0.5, bottom=2.0)
    live, lift = (mask_of(s, config, on) for on in (False, True))
    assert (live.left, live.right, live.top, live.bottom) == (2, 6, 1, 4)
    assert (lift.left, lift.right, lift.top, lift.bottom) == (4, 12, 2, 8)
    # put the wrong way round, off the sensor, or thinner than a microlens: still a pupil
    odd = mask_of(
        Settings(pupil_on=True, left=99, right=-5, top=2.9, bottom=2.95), config, False
    )
    assert (odd.left, odd.right, odd.top, odd.bottom) == (0, 8, 5, 6)
    assert mask_of(Settings(), config, False) is None


def test_a_frames_maps_and_numbers(host):
    host.store.change(pupil_on=True, left=1.0, right=3.0, top=0.5, bottom=2.0)
    host.live_once(raw(ramp()))
    (result,) = host.records.live
    assert result.error == "" and result.light == 0
    phase = result.maps["processed"]
    assert phase.shape == (ROWS, COLS) and np.isfinite(phase).sum() == 12
    np.testing.assert_array_equal(result.maps["raw_phase"], ramp())
    assert result.pv == np.ptp(ramp()[1:4, 2:6].astype(float))


def test_light_is_reported_and_a_dark_frame_never_reaches_wavekit(host):
    host.live_once(raw(np.full((ROWS, COLS), 5, np.uint8), 1))
    assert host.engine._process is None
    bright = ramp()
    bright[0] = 255
    host.live_once(raw(bright, 2))
    dark, bright = host.records.live
    assert (dark.light, dark.maps) == (2, {}) and "5 counts" in dark.error
    assert bright.light == 1 and bright.maps, "too bright is a warning: WaveKit decides"


def test_a_grab_is_the_mean_of_the_next_frames_and_survives_a_restart(
    host, wavefront_path
):
    host.store.change(grab_frames=2)
    host.grab("background")
    for n, level in enumerate((20, 40), 1):
        host.live_once(raw(np.full((ROWS, COLS), level, np.uint8), n))
    assert host.records.grabs == [("background", True), ("background", False)]
    host.store.change(background_on=True)
    host.live_once(raw(ramp(), 3))
    np.testing.assert_array_equal(
        host.records.live[-1].maps["raw_phase"], ramp().astype(float) - 30
    )
    again = Store(load_wavefront_config(wavefront_path).state_dir)
    assert again.settings.background_on and again.frames["background"][0, 0] == 30
    assert "mean of 2" in again.taken["background"]
    host.clear("background")
    host.live_once(raw(ramp(), 4))
    assert "none was grabbed" in host.records.live[-1].error


def test_a_reference_leaves_the_raw_phase_alone(host):
    host.store.change(grab_frames=1)
    host.grab("reference")
    host.live_once(raw(ramp(100), 1))
    host.store.change(reference_on=True)
    host.live_once(raw(ramp(110), 2))
    result = host.records.live[-1]
    np.testing.assert_array_equal(result.maps["processed"], np.full((ROWS, COLS), 10))
    np.testing.assert_array_equal(result.maps["raw_phase"], ramp(110))


def test_lift_is_the_frame_it_was_asked_about_on_its_own_process(host):
    host.live_once(raw(ramp(100), 1))
    host.ask_lift()
    host.live_once(raw(ramp(120), 2))
    host.lift_once()
    (lifted,) = host.records.lifted
    assert lifted.unique_id == 1 and lifted.maps["processed"].shape == (
        2 * ROWS,
        2 * COLS,
    )
    assert host.lift_engine._process.pid != host.engine._process.pid


def test_follow_asks_again_with_the_newest_frame(host):
    host.follow_lift(True)
    host.live_once(raw(ramp(), 1))
    host.lift_once()
    assert host._asked is None
    host.live_once(raw(ramp(), 2))
    host.lift_once()
    assert [r.unique_id for r in host.records.lifted] == [1, 2]


def test_a_frame_wavekit_refuses_is_that_frames_error(host):
    bad = ramp().astype(np.uint16)
    bad[0, 0] = 666
    host.live_once(raw(bad, 1))
    host.live_once(raw(ramp(), 2))
    failed, good = host.records.live
    assert "Spot tracker failed" in failed.error and not failed.maps
    assert np.isnan(failed.rms) and good.maps


def test_damaged_state_is_the_defaults_not_a_crash_loop(tmp_path):
    (tmp_path / "settings.json").write_text("{")
    (tmp_path / "background.npz").write_bytes(b"nonsense")
    store = Store(tmp_path)
    assert store.settings == Settings() and store.frames == {}


def test_a_setting_the_model_refuses_changes_nothing(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(ValueError):
        store.change(grab_frames=0)
    assert store.settings.grab_frames == 10 and Store(tmp_path).settings == Settings()


def test_a_frame_another_sensor_left_is_not_used(tmp_path):
    """The settings' folder can outlive a sensor: its background must not."""
    Store(tmp_path, "8244").keep_frame("background", ramp().astype(float), "then")
    assert Store(tmp_path, "4980").frames == {}
    assert list(Store(tmp_path, "8244").frames) == ["background"]


def test_a_grab_that_cannot_be_saved_costs_the_grab_alone(host, monkeypatch):
    host.store.change(grab_frames=1)
    host.grab("background")

    def full(*args):
        raise OSError("No space left on device")

    monkeypatch.setattr(host.store, "_replace", full)
    host.live_once(raw(ramp()))
    assert host.records.live[-1].maps and host.store.frames == {}
    assert "No space left" in host.records.said[-1]
    assert host.records.grabs[-1] == ("background", False)


def test_a_clear_while_a_grab_is_saved_wins(host, monkeypatch):
    host.store.change(grab_frames=1)
    host.grab("background")
    saving, cleared = threading.Event(), threading.Event()
    keep = host.store.keep_frame

    def slow(*args):
        saving.set()
        time.sleep(0.2)
        keep(*args)

    monkeypatch.setattr(host.store, "keep_frame", slow)

    def clear() -> None:
        saving.wait(5)
        host.clear("background")
        cleared.set()

    threading.Thread(target=clear).start()
    host.live_once(raw(ramp()))
    assert cleared.wait(5) and host.store.frames == {}


def test_a_lift_asked_for_while_one_is_computed_is_next(host):
    host.live_once(raw(ramp(), 1))
    host.ask_lift()
    post = host.records.post_lift

    def ask_again(result) -> None:
        post(result)
        if len(host.records.lifted) == 1:
            host.live_once(raw(ramp(), 2))
            host.ask_lift()

    host.records.post_lift = ask_again
    host.lift_once()
    host.lift_once()
    assert [r.unique_id for r in host.records.lifted] == [1, 2]


def test_a_grid_that_is_not_the_instances_is_the_frames_error(host):
    grid = host.config.grid.model_copy(update={"columns": ROWS, "rows": COLS})
    config = host.config.model_copy(update={"grid": grid})
    result = compute(raw(ramp()), host.store.held(), config, host.engine, lift=False)
    assert "WaveKit's grid is (6, 8)" in result.error and not result.maps


def test_an_error_keeps_the_sdks_own_words(host):
    bad = ramp().astype(np.uint16)
    bad[0, 0] = 666
    host.live_once(raw(bad))
    shown = fit_text(host.records.live[-1].error)
    assert shown.startswith("RuntimeError: Spot tracker failed")
    assert reason(MemoryError()) == "MemoryError"
    nested = (
        "failed. light\nException: ('io', Exception('IO', b'Error type x.\\\\nWhy.'))"
    )
    assert reason(ValueError(nested)) == "Why. (failed. light)"


def test_a_frame_says_which_settings_made_it(host):
    host.live_once(raw(ramp(), 1))
    held = host.store.held()
    host.store.change(tilt_x=False)
    assert held.settings.tilt_x, "a frame being computed keeps its settings"
    host.live_once(raw(ramp(), 2))
    assert [r.revision for r in host.records.live] == [0, 1]


def test_a_write_cut_short_leaves_nothing_behind(tmp_path):
    (tmp_path / ".background.npz.abc.part").write_bytes(b"half")
    Store(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_an_edge_that_is_no_number_is_refused(tmp_path):
    with pytest.raises(ValueError):
        Store(tmp_path).change(left=float("nan"))


def test_one_fault_is_logged_in_full_once_until_a_good_frame(host, caplog):
    bad = ramp().astype(np.uint16)
    bad[0, 0] = 666
    for n, level in enumerate((1, 2, 0, 3)):  # the light differs, the fault does not
        frame = bad.copy() if level else ramp().astype(np.uint16)
        frame[1, 1 : 1 + level] = 666
        host.live_once(raw(frame, n))
    assert sum(r.exc_info is not None for r in caplog.records) == 2


def test_a_clear_that_fails_is_said(host, monkeypatch):
    host.store.keep_frame("background", ramp().astype(float), "then")

    def refuse(name):
        raise OSError("Read-only file system")

    monkeypatch.setattr(host.store, "drop_frame", refuse)
    host.clear("background")
    assert "background was not cleared: Read-only" in host.records.said[-1]


def test_a_frame_past_every_limit_ends_the_ioc(host):
    """The worker's timeout cannot see a wait in this process: the watch does."""
    ended = threading.Event()
    host._since["live"] = time.monotonic() - 1e4
    assert host.stuck(time.monotonic()) == "live"
    host.run(ended.set)
    assert ended.wait(5)
    host.slot.close()


def test_a_frame_has_the_time_of_two_jobs_and_its_save_is_watched_too(
    host, monkeypatch
):
    now, timeout = time.monotonic(), host.config.wavekit.timeout_s
    host._since["live"] = now - 2 * timeout - 1  # a new reference, then the frame
    assert host.stuck(now) is None
    seen = []
    monkeypatch.setattr(host, "_feed", lambda frame: seen.append(dict(host._since)))
    host.live_once(raw(ramp(), 1))
    assert "live" in seen[0] and not host._since


@pytest.mark.parametrize(
    "last, said",
    [
        (r"E: ('io', E('IO', b'Error type x.\nWhy.\n'))", "Why."),
        ("E: ('io', E('IO', b''))", "E: ('io', E('IO', b''))"),
        ("E: ('slopes.lib', 'dll not found')", "E: ('slopes.lib', 'dll not found')"),
    ],
)
def test_the_sdks_words_are_never_lost(last, said):
    assert reason(ValueError(f"failed.\n{last}")) == f"{said} (failed.)"


def test_a_frame_never_looks_at_the_share_itself(host):
    host.live_once(raw(ramp(), 1))
    (host.config.wavekit.root / "configs" / "WFS_8244.dat").unlink()
    host.live_once(raw(ramp(), 2))
    assert host.records.live[-1].maps
