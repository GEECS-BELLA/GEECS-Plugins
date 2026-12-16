"""The resident WaveKit engine: the real worker script, on a stand-in SDK, kept between frames."""

from __future__ import annotations

import numpy as np
import pytest

from geecs_data_utils.testing import fake_himg_header, fake_wavekit, process_gone
from geecs_data_utils.wavekit import (
    HasoWaveKit,
    ResidentWaveKit,
    WaveKitError,
    WaveKitSensorMismatch,
)

ROWS, COLS = 3, 4
SENSOR = "WFS_8244.dat"


def header(serial: int = 8244) -> bytes:
    return fake_himg_header(ROWS, COLS, serial)


def frame(first: int) -> np.ndarray:
    return np.full((ROWS, COLS), first, dtype=np.uint16)


@pytest.fixture
def make(tmp_path):
    install = fake_wavekit(tmp_path, SENSOR)
    built = []

    def build(kind=ResidentWaveKit, **kwargs):
        built.append(kind(*install, header(), **kwargs))
        return built[-1]

    yield build
    for engine in built:
        getattr(engine, "close", lambda: None)()


def test_the_process_and_its_engine_outlive_the_frame(make):
    engine = make()
    results = [engine.compute(frame(n), sensor_config=SENSOR) for n in (5, 6, 7)]
    assert [r.raw_phase[0, 0] for r in results] == [5, 6, 7]
    assert [r.intensity[0, 0] for r in results] == [1, 2, 3], "one engine, kept"


def test_a_frame_is_the_same_job_fresh_or_resident(make):
    fresh, resident = make(HasoWaveKit), make()
    one = fresh.compute(frame(5), sensor_config=SENSOR, lift=False)
    two = resident.compute(frame(5), sensor_config=SENSOR, lift=False)
    for name in ("raw_phase", "processed_phase", "intensity", "slopes_x", "pupil"):
        np.testing.assert_array_equal(getattr(one, name), getattr(two, name))


def test_other_settings_get_another_engine(make):
    engine = make()
    on = engine.compute(frame(5), sensor_config=SENSOR, lift=True)
    off = engine.compute(frame(5), sensor_config=SENSOR, lift=False)
    assert (on.intensity.shape, off.intensity.shape) == ((6, 8), (3, 4))
    assert (on.intensity[0, 0], off.intensity[0, 0]) == (1, 1)


def test_a_failed_frame_costs_that_frame_and_the_engine_not_the_process(make):
    engine = make()
    engine.compute(frame(5), sensor_config=SENSOR)
    pid = engine._process.pid
    with pytest.raises(WaveKitError, match="Spot tracker failed"):
        engine.compute(frame(666), sensor_config=SENSOR)
    after = engine.compute(frame(6), sensor_config=SENSOR)
    assert after.raw_phase[0, 0] == 6 and after.intensity[0, 0] == 1
    assert engine._process.pid == pid


def test_a_worker_that_dies_is_that_frames_error_and_the_next_frame_starts_another(
    make,
):
    engine = make()
    with pytest.raises(WaveKitError, match="worker ended.*the SDK says something"):
        engine.compute(frame(777), sensor_config=SENSOR)
    assert engine.compute(frame(6), sensor_config=SENSOR).raw_phase[0, 0] == 6


def test_a_frame_that_hangs_is_killed_and_its_late_answer_never_read(make):
    engine = make(timeout=3)
    engine.compute(frame(5), sensor_config=SENSOR)
    pid = engine._process.pid
    with pytest.raises(WaveKitError, match="timed out after 3 s"):
        engine.compute(frame(888), sensor_config=SENSOR)
    assert process_gone(pid)
    assert engine.compute(frame(6), sensor_config=SENSOR).raw_phase[0, 0] == 6


def test_another_sensors_frames_are_refused(make):
    engine = make()
    engine.header = header(4980)
    with pytest.raises(WaveKitSensorMismatch, match="4980"):
        engine.compute(frame(5), sensor_config=SENSOR)


def test_close_ends_the_process(make):
    engine = make()
    engine.compute(frame(5), sensor_config=SENSOR)
    pid = engine._process.pid
    engine.close()
    assert process_gone(pid)


def test_only_the_newest_references_slopes_are_kept(make):
    engine = make()
    for n in (1, 2, 3):
        got = engine.compute(frame(10), sensor_config=SENSOR, reference=frame(n))
        assert got.processed_phase[0, 0] == 10 - n
    assert len(engine._references) == 1
    assert len(list(engine._reference_dir.iterdir())) == 1
