"""Rule 7: the host's sum against its link."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from geecs_frame_relay.budget import budget
from tests.conftest import make_settings


def test_the_sum_is_scan_writes_plus_viewers_plus_mjpeg() -> None:
    """Viewers count at raw size, whatever compression the settings declare."""
    s = make_settings(
        width=1000,
        height=1000,
        acquisition_hz=5,
        max_display_hz=2,
        stream_cap=3,
        compression_ratio=0.5,
        mjpeg_mbps=7,
    )
    b = budget(s)
    assert b.scan_mbps == pytest.approx(5 * 1000 * 1000 * 16 / 1e6)  # 80
    assert b.viewer_mbps == pytest.approx(3 * 2 * 1000 * 1000 * 16 / 1e6)  # 96
    assert b.mjpeg_mbps == 7
    assert b.total_mbps == pytest.approx(183)
    assert b.fits


def test_an_overview_only_camera_is_sized_at_its_minimum_bin() -> None:
    s = make_settings(
        width=1000, height=1000, forms=["overview"], min_bin=4, stream_cap=1
    )
    assert budget(s).viewer_mbps == pytest.approx(2 * 250 * 250 * 16 / 1e6)


def test_a_host_cap_counts_only_the_largest_streams() -> None:
    s = make_settings(width=1000, height=1000, stream_cap=3)
    s.relay.host_stream_cap = 1
    assert budget(s).viewer_mbps == pytest.approx(2 * 1000 * 1000 * 16 / 1e6)


def test_it_does_not_fit_a_slower_link() -> None:
    s = make_settings(width=1288, height=728, acquisition_hz=5, max_display_hz=2)
    assert budget(s).fits
    assert not budget(s, link_mbps=100).fits
    assert "DOES NOT FIT" in budget(s, link_mbps=100).render()


def test_the_display_default_is_2_hz_or_a_slower_acquisition() -> None:
    from geecs_frame_relay.settings import Camera

    base = make_settings().cameras["CAM"].model_dump(exclude={"max_display_hz"})
    assert Camera.model_validate({**base, "acquisition_hz": 1}).max_display_hz == 1
    assert Camera.model_validate({**base, "acquisition_hz": 5}).max_display_hz == 2


def test_settings_that_break_a_rule_are_refused() -> None:
    with pytest.raises(ValidationError, match="rule 5"):
        make_settings(acquisition_hz=1, max_display_hz=2)
    with pytest.raises(ValidationError, match="ceiling"):
        make_settings(acquisition_hz=30, max_display_hz=10)
    with pytest.raises(ValidationError, match="never binned"):
        make_settings(critical=True, forms=["overview", "full"])
    with pytest.raises(ValidationError, match="forms"):
        make_settings(forms=["thumbnail"])


def test_a_5mp_camera_at_5hz_with_three_full_streams_does_not_fit_1gb() -> None:
    """The case the delivery profile exists for (#1592, "The worst single host")."""
    s = make_settings(width=2592, height=2048, acquisition_hz=5, max_display_hz=2)
    assert not budget(s).fits
    s = make_settings(
        width=2592,
        height=2048,
        acquisition_hz=5,
        max_display_hz=2,
        forms=["overview"],
        min_bin=2,
    )
    assert budget(s).fits
