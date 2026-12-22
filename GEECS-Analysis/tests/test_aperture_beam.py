"""The aperture-beam model: the fit recovers a beam, the hole's pixels are never changed."""

import numpy as np
import pytest
from geecs_data_utils.frames import Axis, Frame

from geecs_analysis.algorithms.aperture_beam import Aperture, ApertureModel, BeamFit
from geecs_analysis.measures.aperture_beam import (
    SCALAR_DOCS,
    ApertureBeamSpec,
    aperture_beam,
)
from geecs_analysis.registry import AnalysisImage, measure_definition

SHAPE = (160, 120)
HOLE = Aperture(60.0, 85.0, 30.0, 28.0, 2.0)
TRUTH = BeamFit(800.0, 72.0, 66.0, 14.0, 10.0, 6.0, 1.0)


def model(**kwargs) -> ApertureModel:
    return ApertureModel(SHAPE, HOLE, 1.5, 25.0, binning=4, **kwargs)


def screen(fit=TRUTH, noise=0.0, seed=0) -> np.ndarray:
    image = model().screen(fit)
    return image + noise * np.random.default_rng(seed).normal(size=image.shape)


def spec(**kwargs) -> ApertureBeamSpec:
    return ApertureBeamSpec(
        hole_x=HOLE.x,
        hole_y=HOLE.y,
        hole_rx=HOLE.rx,
        hole_ry=HOLE.ry,
        edge_width=HOLE.edge_width,
        transmission=1.5,
        scatter_sigma=25.0,
        binning=4,
        **kwargs,
    )


def test_the_fit_recovers_a_beam_half_hidden_by_the_aperture():
    fit = model().fit(screen(noise=2.0))
    assert fit.r2 > 0.99
    assert fit.x0 == pytest.approx(TRUTH.x0, abs=0.5)
    assert fit.y0 == pytest.approx(TRUTH.y0, abs=0.5)
    assert fit.sigma_x == pytest.approx(TRUTH.sigma_x, rel=0.03)
    assert fit.sigma_y == pytest.approx(TRUTH.sigma_y, rel=0.03)
    assert fit.amplitude == pytest.approx(TRUTH.amplitude, rel=0.03)


def test_inside_the_hole_is_untouched_and_outside_is_the_beam():
    m = model()
    image = screen(noise=2.0)
    rec, info = m.reconstruct(image, m.fit(image))
    assert np.array_equal(rec[m.inside], image[m.inside])
    far = (m.rho(*np.meshgrid(np.arange(120), np.arange(160))) - 1) * np.sqrt(
        HOLE.rx * HOLE.ry
    ) > 8 * HOLE.edge_width
    expected = m.beam(TRUTH) + TRUTH.background
    assert np.abs(rec[far] - expected[far]).max() < 0.03 * TRUTH.amplitude
    assert 0.9 < info["shape_min"] <= info["shape_max"] < 1.1


def test_the_join_at_the_edge_is_continuous():
    """Just outside the edge the image starts near the measured edge and rises toward the beam."""
    m = model()
    image = screen()
    rec, _ = m.reconstruct(image, m.fit(image))
    yy, xx = np.indices(SHAPE)
    rho = m.rho(xx, yy)
    toward_beam = np.arctan2(TRUTH.y0 - HOLE.y, TRUTH.x0 - HOLE.x)
    sector = np.abs(np.arctan2(yy - HOLE.y, xx - HOLE.x) - toward_beam) < 0.4
    inner = rec[sector & (rho > 0.97) & (rho < 1.0)].mean()
    outer = rec[sector & (rho >= 1.0) & (rho < 1.03)].mean()
    beam = m.beam(TRUTH)[sector & (rho >= 1.0) & (rho < 1.03)].mean() + TRUTH.background
    assert abs(outer - inner) < 0.1 * TRUTH.amplitude
    assert inner < outer < beam


def test_the_measure_returns_the_reconstruction_and_every_scalar():
    image = screen(noise=2.0)
    result = aperture_beam(Frame.from_array(image), spec())
    assert set(result.scalars) == set(SCALAR_DOCS) == spec().emitted_scalars()
    assert result.scalars["beam_x0"] == pytest.approx(TRUTH.x0, abs=0.5)
    assert 0 < result.scalars["inside_fraction"] < 1
    inside = model().inside
    assert np.array_equal(result.frame.data[inside], image[inside])
    ids = {o.id for o in result.overlays}
    assert "beam" in ids and "hole_00" in ids


def test_calibrated_axes_carry_the_centre_into_frame_coordinates():
    image = screen()
    axes = (Axis(np.arange(SHAPE[0]) * 0.5), Axis(np.arange(SHAPE[1]) * 0.5 + 10))
    result = aperture_beam(Frame(image, axes), spec())
    assert result.scalars["beam_x0"] == pytest.approx(10 + TRUTH.x0 * 0.5, abs=0.3)
    assert result.scalars["beam_sigma_x"] == pytest.approx(TRUTH.sigma_x, rel=0.03)


def test_a_weak_shot_is_returned_unchanged_with_nan_scalars():
    image = np.random.default_rng(1).normal(5, 1, SHAPE)
    result = aperture_beam(Frame.from_array(image), spec(min_amplitude=100))
    assert np.array_equal(result.frame.data, image)
    assert result.scalars["beam_trusted"] == 0
    assert all(np.isnan(v) for k, v in result.scalars.items() if k != "beam_trusted")
    assert any("below 100" in note for note in result.notes)


def test_the_measure_declares_its_analysis_image():
    definition = measure_definition(spec())
    assert definition.analysis_images == (AnalysisImage("-recon", "frame"),)


@pytest.mark.parametrize("suffix", ["", ".", "..", "a/b", "a\\b"])
def test_an_analysis_image_suffix_is_part_of_one_folder_name(suffix):
    with pytest.raises(ValueError):
        AnalysisImage(suffix)


# -- the beam's position relative to the aperture -------------------------


def test_the_position_from_the_aperture_is_the_fitted_centre_less_the_hole():
    result = aperture_beam(Frame.from_array(screen(noise=2.0)), spec())
    s = result.scalars
    assert s["beam_dx_from_aperture"] == pytest.approx(TRUTH.x0 - HOLE.x, abs=0.5)
    assert s["beam_dy_from_aperture"] == pytest.approx(TRUTH.y0 - HOLE.y, abs=0.5)
    assert s["beam_trusted"] == 1 and s["beam_outside_hole"] == 0
    # the core centroid inside the hole: near the truth, pulled a little toward the centre
    assert s["core_dx_from_aperture"] == pytest.approx(TRUTH.x0 - HOLE.x, abs=3)
    assert s["core_dy_from_aperture"] == pytest.approx(TRUTH.y0 - HOLE.y, abs=3)
    assert abs(s["core_dy_from_aperture"]) < abs(TRUTH.y0 - HOLE.y)


def test_a_beam_centred_outside_the_hole_keeps_its_position_and_is_flagged():
    """The core centroid is held inside the hole; the fit is not, and says the centre is outside."""
    outside = BeamFit(800.0, HOLE.x, HOLE.y - 40.0, 14.0, 10.0, 6.0, 1.0)
    s = aperture_beam(Frame.from_array(screen(outside, noise=2.0)), spec()).scalars
    assert s["beam_dy_from_aperture"] == pytest.approx(-40.0, abs=1.0)
    assert -32 < s["core_dy_from_aperture"] < -20
    assert s["beam_trusted"] == 1 and s["beam_outside_hole"] == 1


def test_hot_pixels_and_x_ray_hits_do_not_move_the_position():
    clean = screen(noise=2.0)
    hit = clean.copy()
    rng = np.random.default_rng(3)
    for y, x in zip(rng.integers(5, 155, 40), rng.integers(5, 115, 40)):
        hit[y : y + rng.integers(1, 3), x : x + rng.integers(1, 3)] = 60000.0
    a = aperture_beam(Frame.from_array(clean), spec()).scalars
    b = aperture_beam(Frame.from_array(hit), spec()).scalars
    for key in ("beam_dx_from_aperture", "beam_dy_from_aperture"):
        assert b[key] == pytest.approx(a[key], abs=0.3)
    for key in ("core_dx_from_aperture", "core_dy_from_aperture"):
        assert b[key] == pytest.approx(a[key], abs=0.5)


def test_no_beam_returns_the_frame_unchanged_with_no_position():
    """No target: the fit latches onto noise, whatever its amplitude; its r² is what says so."""
    rng = np.random.default_rng(4)
    image = rng.normal(5, 2, SHAPE)
    for y, x in zip(rng.integers(0, 160, 30), rng.integers(0, 120, 30)):
        image[y, x] = 5000.0  # hot pixels, as on the real camera's no-target frames
    result = aperture_beam(Frame.from_array(image), spec())
    s = result.scalars
    assert s["fit_r2"] < 0.3
    assert np.array_equal(result.frame.data, image)
    assert np.isnan(s["beam_dx_from_aperture"]) and np.isnan(s["core_dx_from_aperture"])
    assert np.isnan(s["x_CoM"]) and np.isnan(s["beam_outside_hole"])
    assert s["beam_trusted"] == 0
    assert any("no beam" in note for note in result.notes)


def test_a_poorly_fitted_real_beam_keeps_its_reconstruction_but_not_its_position():
    """Two lobes: a real beam the Gaussian fits badly (r² between the two gates)."""
    lobe = BeamFit(800.0, HOLE.x - 15, HOLE.y, 5.0, 5.0, 6.0, 1.0)
    other = BeamFit(800.0, HOLE.x + 15, HOLE.y, 5.0, 5.0, 0.0, 1.0)
    image = screen(lobe, noise=2.0) + model().screen(other)
    result = aperture_beam(Frame.from_array(image), spec())
    s = result.scalars
    assert 0.3 <= s["fit_r2"] < 0.8
    assert s["beam_trusted"] == 0 and np.isnan(s["beam_dx_from_aperture"])
    assert np.isfinite(s["recon_total"]) and np.isfinite(s["x_CoM"])
    assert any("not trusted" in note for note in result.notes)


def test_a_centre_beyond_the_fit_radius_is_not_trusted():
    s = aperture_beam(
        Frame.from_array(screen(noise=2.0)), spec(fit_radius=1.05)
    ).scalars
    # the true centre sits at 0.79 of the hole's radius: inside 1.05, so trusted ...
    assert s["beam_trusted"] == 1
    far = BeamFit(800.0, HOLE.x, HOLE.y - 75.0, 14.0, 10.0, 6.0, 1.0)
    s = aperture_beam(Frame.from_array(screen(far, noise=2.0)), spec()).scalars
    # ... and one fitted beyond the fit radius (75 px off a 28 px hole) is not
    assert s["beam_trusted"] == 0 and np.isnan(s["beam_dy_from_aperture"])


def test_a_hole_outside_the_frame_does_not_raise():
    """A misconfigured hole (an roi cropped it away): no position, no exception."""
    s = aperture_beam(
        Frame.from_array(screen(noise=2.0)), spec().model_copy(update={"hole_x": 300.0})
    ).scalars
    assert np.isnan(s["core_dx_from_aperture"])


def test_calibrated_axes_carry_the_offset_into_frame_units():
    axes = (Axis(np.arange(SHAPE[0]) * 0.5), Axis(np.arange(SHAPE[1]) * 0.5 + 10))
    s = aperture_beam(Frame(screen(), axes), spec()).scalars
    assert s["beam_dx_from_aperture"] == pytest.approx(
        (TRUTH.x0 - HOLE.x) * 0.5, abs=0.3
    )
    assert s["beam_dy_from_aperture"] == pytest.approx(
        (TRUTH.y0 - HOLE.y) * 0.5, abs=0.3
    )
