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
    assert all(np.isnan(v) for v in result.scalars.values())
    assert any("below 100" in note for note in result.notes)


def test_the_measure_declares_its_analysis_image():
    definition = measure_definition(spec())
    assert definition.analysis_images == (AnalysisImage("-recon", "frame"),)


@pytest.mark.parametrize("suffix", ["", ".", "..", "a/b", "a\\b"])
def test_an_analysis_image_suffix_is_part_of_one_folder_name(suffix):
    with pytest.raises(ValueError):
        AnalysisImage(suffix)
