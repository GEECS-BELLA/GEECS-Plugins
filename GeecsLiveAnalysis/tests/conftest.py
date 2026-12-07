"""A beam recipe like the facility's camera recipes, and synthetic spot frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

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
