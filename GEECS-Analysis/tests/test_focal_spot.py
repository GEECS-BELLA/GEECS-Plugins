"""The focal_spot measure and the focal_scan summary on synthetic spots."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
from geecs_data_utils.frames import Frame
from geecs_schemas.analysis import FocalScanSummary

from geecs_analysis.algorithms.focal_spot import (
    centred_crop,
    measure_focal_spot,
    second_moments,
)
from geecs_analysis.measurement import Measurement
from geecs_analysis.measures.beam import BeamSpec, beam
from geecs_analysis.measures.focal_spot import FocalSpotSpec, focal_spot
from geecs_analysis.registry import summary_definition, summary_output
from geecs_analysis.render import RenderError
from geecs_analysis.render.specs import FigureSpec
from geecs_analysis.steps.roi import RoiSpec, roi

importlib.import_module("geecs_analysis.summaries")  # registers the kinds

SHAPE = (600, 700)


def spot(
    sigma_x=6.0,
    sigma_y=4.0,
    peak=1000.0,
    *,
    x0=320.3,
    y0=280.6,
    noise=4.0,
    pedestal=0.0,
    halo=0.0,
    seed=1,
):
    """A Gaussian spot, an optional wide halo, a pedestal and Gaussian noise."""
    rows, cols = np.indices(SHAPE, dtype=float)
    dx, dy = cols - x0, rows - y0
    image = peak * np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
    if halo:
        image += halo * np.exp(-0.5 * (dx**2 + dy**2) / 40.0**2)
    rng = np.random.default_rng(seed)
    return image + pedestal + rng.normal(0, noise, SHAPE) if noise else image + pedestal


def test_the_core_widths_are_the_spots_on_a_noisy_frame():
    result = measure_focal_spot(spot(pedestal=0.3))
    widths = result.core.widths()
    # the 4σ cut trims the tails a little; within 10 % of 2σ
    assert widths["x"] == pytest.approx(12.0, rel=0.1)
    assert widths["y"] == pytest.approx(8.0, rel=0.1)
    assert result.x0 == pytest.approx(320.3, abs=0.2)
    assert result.y0 == pytest.approx(280.6, abs=0.2)
    assert result.pedestal == pytest.approx(0.3, abs=0.05)
    assert result.noise == pytest.approx(4.0, rel=0.05)
    assert result.floor_reached
    assert abs(result.ee_beyond) < 0.05
    assert result.ee_r50 < result.ee_r865 <= result.floor_radius


def test_the_full_widths_include_a_halo_the_core_does_not():
    result = measure_focal_spot(spot(halo=8.0))
    core, full = result.core.widths(), result.full.widths()
    assert core["x"] < 16.0
    assert full["x"] > 2 * core["x"]
    assert 0 < result.core_fraction < 1


def test_the_diagonals_and_principal_axes():
    """A spot along the (1, 1) diagonal in (column, row) is wide in x45."""
    image = np.zeros((101, 101))
    for k in range(-20, 21):
        image[50 + k, 50 + k] = 1.0
    rows, cols = np.indices(image.shape, dtype=float)
    moments = second_moments(image, rows, cols)
    widths = moments.widths()
    assert widths["x45"] > 10 * max(widths["y45"], 1e-9) or math.isnan(widths["y45"])
    assert widths["major"] == pytest.approx(widths["x45"])


@pytest.mark.parametrize("angle, pair", [(45, ("x45", "y45")), (-45, ("y45", "x45"))])
def test_the_diagonals_are_the_widths_of_the_image_rotated_45_degrees(angle, pair):
    """x45/y45 equal the x/y widths after ``scipy.ndimage.rotate(image, 45)``."""
    from scipy import ndimage

    rows, cols = np.indices((301, 301), dtype=float)
    u = ((cols - 150) + (rows - 150)) / math.sqrt(2)
    v = ((rows - 150) - (cols - 150)) / math.sqrt(2)
    image = np.exp(-(u**2) / (2 * 20**2) - v**2 / (2 * 6**2))
    widths = second_moments(image, rows, cols).widths()
    rotated = ndimage.rotate(image, angle, reshape=True, order=1)
    r, c = np.indices(rotated.shape, dtype=float)
    turned = second_moments(rotated, r, c).widths()
    assert turned["x"] == pytest.approx(widths[pair[0]], rel=5e-3)
    assert turned["y"] == pytest.approx(widths[pair[1]], rel=5e-3)


def test_a_blank_frame_returns_nan_widths_with_notes():
    result = measure_focal_spot(spot(peak=0.0))
    assert any("no pixel above" in note for note in result.notes)


def test_the_crop_is_centred_and_zero_padded():
    image = np.arange(100.0).reshape(10, 10)
    crop = centred_crop(image, 1.2, 8.8, 3)
    assert crop.shape == (7, 7)
    assert crop[3, 3] == image[9, 1]
    assert (crop[:, :1] == 0).all() and (crop[5:, :] == 0).all()


def test_the_measure_scales_lengths_and_crops_the_frame():
    spec = FocalSpotSpec(pixel_size_um=4.0, crop=20)
    result = focal_spot(Frame.from_array(spot()), spec)
    assert set(result.scalars) == spec.emitted_scalars()
    assert result.scalars["core_2sigma_x"] == pytest.approx(48.0, rel=0.1)
    assert result.scalars["x0"] == pytest.approx(320.3, abs=0.2)  # pixels
    assert result.frame.data.shape == (41, 41)
    assert result.frame.axes[1].unit == "µm"
    assert result.frame.axes[1].values[0] == -80.0


def test_the_centroid_is_the_cameras_whatever_the_roi():
    """An ``roi`` moves neither x0/y0 nor the processed frame's own axes."""
    spec = FocalSpotSpec(crop=20)
    full = Frame.from_array(spot(noise=0))
    cropped = roi(full, RoiSpec(bounds=((100, 450), (150, 500))))
    whole, part = focal_spot(full, spec), focal_spot(cropped, spec)
    centre = beam(cropped, BeamSpec()).scalars
    for key, true, com in (("x0", 320.3, "x_CoM"), ("y0", 280.6, "y_CoM")):
        assert whole.scalars[key] == pytest.approx(true, abs=0.05)
        assert part.scalars[key] == pytest.approx(whole.scalars[key], abs=0.01)
        assert part.scalars[key] == pytest.approx(centre[com], abs=0.05)
    np.testing.assert_allclose(part.frame.data, whole.frame.data, atol=0.01)
    for a, b in zip(part.frame.axes, whole.frame.axes, strict=True):
        np.testing.assert_array_equal(a.values, b.values)


def test_without_an_roi_the_centroid_is_the_pixel_index():
    image = spot()
    scalars = focal_spot(Frame.from_array(image), FocalSpotSpec()).scalars
    result = measure_focal_spot(image)
    assert (scalars["x0"], scalars["y0"]) == (result.x0, result.y0)


# ------------------------------------------------------------- the summary


def focal_shots(positions=np.linspace(15, 45, 13), shots=3, focus=29.0, rayleigh=9.0):
    """Shots whose peak falls off as a Lorentzian about the focus; widths grow."""
    rng = np.random.default_rng(3)
    results, at = [], []
    for z in positions:
        w = math.sqrt(1 + ((z - focus) / rayleigh) ** 2)
        for _ in range(shots):
            peak = 1400 / w**2 * (1 + rng.normal(0, 0.03))
            scalars = {
                "peak_counts": peak,
                "core_2sigma_x": 100 * w,
                "core_2sigma_y": 90 * w,
                "core_2sigma_x45": 95 * w,
                "core_2sigma_y45": 92 * w,
            }
            frame = Frame.from_array(np.full((9, 9), peak))
            results.append(Measurement(scalars, frame))
            at.append(float(z))
    return results, at


def draw(results, at, **options):
    spec = FocalScanSummary(**options)
    layout = summary_definition(spec).function
    return summary_output(layout(results, at, "stage (mm)", spec, FigureSpec()))


def test_the_focus_and_the_half_peak_points_are_found():
    out = draw(*focal_shots())
    assert out.scalars["focus_position"] == pytest.approx(29.0, abs=0.5)
    # a Lorentzian halves at focus ± the Rayleigh range
    assert out.scalars["level_low_position"] == pytest.approx(20.0, abs=1.0)
    assert out.scalars["level_high_position"] == pytest.approx(38.0, abs=1.0)
    assert out.notes == ()
    assert len(out.figure.axes) >= 7


def test_a_scan_too_narrow_shows_its_end_with_a_note():
    out = draw(*focal_shots(positions=np.linspace(24, 45, 8)))
    assert math.isnan(out.scalars["level_low_position"])
    assert any("low side" in note for note in out.notes)
    assert out.scalars["level_high_position"] == pytest.approx(38.0, abs=1.0)


def test_one_position_is_declined():
    results, at = focal_shots(positions=[30.0])
    with pytest.raises(RenderError, match="two positions"):
        draw(results, at)


def test_missing_width_keys_are_noted():
    results, at = focal_shots()
    out = draw(results, at, widths="full_2sigma")
    assert any("full_2sigma_x: in no shot" in note for note in out.notes)


def test_a_peak_no_shot_has_is_declined_not_raised():
    """A typo'd or foreign ``peak`` key is a RenderError (a skipped figure)."""
    results, positions = focal_shots()
    options = FocalScanSummary(kind="focal_scan", peak="no_such_key")
    layout = summary_definition(options).function
    with pytest.raises(RenderError, match="no shot has a finite value"):
        layout(results, positions, "z", options, FigureSpec())


def test_a_flat_integer_background_floors_the_noise():
    """A zero MAD far from the spot uses one count, with a note, not R* = edge."""
    image = np.zeros((201, 201))
    rows, cols = np.indices(image.shape)
    image += np.round(
        200 * np.exp(-((rows - 100) ** 2 + (cols - 100) ** 2) / (2 * 4**2))
    )
    result = measure_focal_spot(image)
    assert any("below 1 count" in note for note in result.notes)
    assert result.floor_radius < 60
