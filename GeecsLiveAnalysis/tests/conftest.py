"""A beam recipe like the facility's camera recipes, and synthetic spot frames."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest
import yaml
from geecs_data_utils.testing import fake_himg_header, fake_wavekit

RECIPE = {
    "schema_version": 3,
    "device": "UC_TestFocus",
    "input": {"kind": "camera", "format": "device_hdf5"},
    "steps": [
        {"step": "background_constant", "level": 10},
        {"step": "clip_below", "level": 0},
    ],
    "measure": {"kind": "beam"},
}


def spot(
    shape: tuple[int, int] = (120, 160),
    centre: tuple[float, float] = (70.0, 50.0),
    sigma: float = 6.0,
    peak: float = 3000.0,
    background: float = 10.0,
) -> np.ndarray:
    """A Gaussian spot on a flat background, as a 12-bit camera's uint16 frame."""
    y, x = np.indices(shape)
    cx, cy = centre
    image = background + peak * np.exp(
        -((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2)
    )
    return np.clip(np.rint(image), 0, 4095).astype(np.uint16)


@pytest.fixture
def recipe_path(tmp_path: Path) -> Path:
    path = tmp_path / "UC_TestFocus.yaml"
    path.write_text(yaml.safe_dump(RECIPE))
    return path


@pytest.fixture
def instance(tmp_path: Path, recipe_path: Path) -> dict:
    return {
        "schema_version": 1,
        "prefix": "test:testfocus_com:",
        "stream": "test:uc_testfocus:PVA:OUTPUT",
        "recipe": recipe_path.name,
        "sample": {"elements": ["x_CoM", "y_CoM", "image_total", "saturated_pixels"]},
        "saturation": 4095,
        "no_beam": {"value": "image_total", "below": 1000.0},
    }


@pytest.fixture
def instance_path(tmp_path: Path, instance: dict) -> Path:
    path = tmp_path / "instance.yaml"
    path.write_text(yaml.safe_dump(instance))
    return path


@pytest.fixture
def live_instance_path(tmp_path: Path, instance: dict) -> Path:
    """The instance, taking steps put while it runs."""
    path = tmp_path / "live-instance.yaml"
    path.write_text(yaml.safe_dump({**instance, "live_steps": True}))
    return path


def frog_trace(delay_fwhm: float = 85.0, wave_fwhm: float = 3.8) -> np.ndarray:
    """A GRENOUILLE's camera frame: a Gaussian SHG trace, *delay_fwhm* fs by *wave_fwhm* nm, as 8 bits."""
    y, x = np.indices((576, 768), dtype=float)
    delay, wave = (y - 280) * 0.85, (x - 390) * 0.085
    image = 3 + 180 * np.exp(
        -4 * np.log(2) * ((delay / delay_fwhm) ** 2 + (wave / wave_fwhm) ** 2)
    )
    return np.rint(image).astype(np.uint8)


@pytest.fixture
def frog_path(tmp_path: Path) -> Path:
    """An instance on a GRENOUILLE's trace camera, whose measure has curves."""
    recipe = {
        "schema_version": 3,
        "device": "U_TestFrog",
        "input": {"kind": "camera", "format": "device_hdf5"},
        "measure": {"kind": "frog_quick"},
    }
    (tmp_path / "U_TestFrog.yaml").write_text(yaml.safe_dump(recipe))
    path = tmp_path / "frog.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "prefix": "test:testfrog_pulse:",
                "stream": "test:uc_testfocus:PVA:OUTPUT",
                "recipe": "U_TestFrog.yaml",
                "sample": {"elements": ["pulse_width_rms", "frog_error"]},
            }
        )
    )
    return path


#: What a GRENOUILLE's instance lets its page change.
LIVE_MEASURE = ["iterations", "starts", "target_error", "max_time", "delt", "dellam", "lam0"]  # fmt: skip


@pytest.fixture
def live_frog_path(frog_path: Path) -> Path:
    """The GRENOUILLE's instance, its retrieval's numbers changed while it runs."""
    path = frog_path.with_name("live-frog.yaml")
    path.write_text(yaml.safe_dump({**yaml.safe_load(frog_path.read_text()), "live_measure": LIVE_MEASURE}))  # fmt: skip
    return path


#: The stand-in HASO: 6 x 8 microlenses.
ROWS, COLS = 6, 8


@pytest.fixture
def wavefront_path(tmp_path):
    """An instance whose WaveKit is the stand-in: a 6 x 8 grid of 0.5 mm, LIFT twice as fine."""
    _, python, _ = fake_wavekit(tmp_path / "kit")
    text = base64.b64encode(fake_himg_header(ROWS, COLS)).decode()
    (tmp_path / "hdf5_layout.xml").write_text(
        '<hdf5_layout><group name="entry"><group name="himg">'
        f'<attribute name="header_base64" source="constant" value="{text}"/>'
        "</group></group></hdf5_layout>"
    )
    path = tmp_path / "wavefront.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "prefix": "test:haso_wavefront:",
                "stream": "test:uc_testfocus:PVA:OUTPUT",
                "header_from": "hdf5_layout.xml",
                "sensor_config": "WFS_8244.dat",
                "grid": {
                    "columns": COLS,
                    "rows": ROWS,
                    "pitch_mm": 0.5,
                    "lift_factor": 2,
                },
                "wavekit": {
                    "root": str(tmp_path / "kit"),
                    "sdk": "sdk",
                    "python": str(python),
                    "launcher": [],
                },
                "state_dir": str(tmp_path / "state"),
            }
        )
    )
    return path


def ramp(offset: int = 100) -> np.ndarray:
    return (np.arange(ROWS * COLS).reshape(ROWS, COLS) + offset).astype(np.uint8)
