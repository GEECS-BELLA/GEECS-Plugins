"""Rule 7: the host's sum and burst against its link; rule 2 and the writers."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from geecs_frame_relay.budget import budget
from tests.conftest import make_settings

UNSERVED = {
    "pv": "test:other:PVA:OUTPUT",
    "pva_server": "127.0.0.1:5518",
    "max_width": 1000,
    "max_height": 500,
    "bytes_per_pixel": 2,
    "acquisition_hz": 5,
}


def test_every_term_by_name() -> None:
    s = make_settings(
        width=1000,
        height=1000,
        acquisition_hz=5,
        max_display_hz=2,
        stream_cap=3,
        mjpeg_mbps_per_client=7,
        mjpeg_clients=2,
        relay={
            "other_readers": [{"name": "ca-full-frame", "mbps": 16, "note": "1 Hz"}]
        },
    )
    b = budget(s)
    assert b.scan_mbps == pytest.approx(5 * 1000 * 1000 * 16 / 1e6)  # 80
    assert b.viewer_mbps == pytest.approx(3 * 2 * 1000 * 1000 * 16 / 1e6)  # 96
    assert b.mjpeg_mbps == 14
    assert b.reader_mbps == 16
    assert b.total_mbps == pytest.approx(206)
    assert b.fits
    text = b.render()
    for name in ("writer CAM", "viewers relay", "mjpeg CAM", "reader ca-full-frame"):
        assert name in text
    assert "total" in text and "allowed" in text and "burst" in text


def test_a_writer_not_served_is_reserved_all_the_same() -> None:
    s = make_settings(width=1000, height=1000, writers={"OTHER": UNSERVED})
    assert budget(s).scan_mbps == pytest.approx((80 + 40))


def test_a_uint8_writer_is_reserved_at_one_byte() -> None:
    s = make_settings(width=1000, height=1000, bytes_per_pixel=1)
    assert budget(s).scan_mbps == pytest.approx(40)


def test_viewers_are_counted_uncompressed() -> None:
    with pytest.raises(ValidationError, match="compression_ratio"):
        make_settings(compression_ratio=0.5)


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


def test_the_burst_of_one_trigger_must_fit_its_period() -> None:
    """Five 5 MP uint16 writers at 1 Hz: 1.05 Gbit per trigger."""
    writers = {
        f"W{i}": {
            **UNSERVED,
            "pv": f"test:w{i}:PVA:OUTPUT",
            "max_width": 2592,
            "max_height": 2048,
            "acquisition_hz": 1,
        }
        for i in range(4)
    }
    s = make_settings(
        width=2592,
        height=2048,
        acquisition_hz=1,
        max_display_hz=1,
        forms=["overview"],
        min_bin=8,
        stream_cap=1,
        writers=writers,
        relay={"link_mbps": 10_000, "margin": 0.2},
    )
    b = budget(s)
    assert b.sum_fits
    assert b.burst_s == pytest.approx(5 * 2592 * 2048 * 16 / 10e9)
    assert b.burst_fits
    b = budget(s, link_mbps=1000)
    assert b.burst_s == pytest.approx(5 * 2592 * 2048 * 16 / 1e9)  # 0.42 s
    assert b.burst_fits  # against 0.8 s
    s.writers["W0"].acquisition_hz = 5  # the fastest trigger: 0.16 s
    b = budget(s, link_mbps=1000)
    assert not b.burst_fits and not b.fits
    assert "burst" in b.render() and "DOES NOT FIT" in b.render()


def test_the_display_default_is_2_hz_or_a_slower_acquisition() -> None:
    s = make_settings(acquisition_hz=1, max_display_hz=None)
    assert s.cameras["CAM"].max_display_hz == 1
    s = make_settings(acquisition_hz=5, max_display_hz=None)
    assert s.cameras["CAM"].max_display_hz == 2


def test_settings_that_break_a_rule_are_refused() -> None:
    with pytest.raises(ValidationError, match="rule 5"):
        make_settings(acquisition_hz=1, max_display_hz=2)
    with pytest.raises(ValidationError, match="ceiling"):
        make_settings(acquisition_hz=30, max_display_hz=10)
    with pytest.raises(ValidationError, match="never binned"):
        make_settings(critical=True, forms=["overview", "full"])
    with pytest.raises(ValidationError, match="forms"):
        make_settings(forms=["thumbnail"])


def test_every_served_camera_has_a_writer() -> None:
    with pytest.raises(ValidationError, match="no writer NOPE"):
        make_settings(writer="NOPE")
    with pytest.raises(ValidationError, match="no writer has pv"):
        _camera_by_pv("test:x:PVA:OUTPUT")


def _camera_by_pv(pv: str):
    from geecs_frame_relay.settings import Settings

    return Settings.model_validate(
        {
            "relay": {"lab_nic": "eno1", "link_mbps": 1000},
            "writers": {"W": UNSERVED},
            "cameras": {"CAM": {"pv": pv, "full_scale": 4095}},
        }
    )


def test_a_camera_matches_its_writer_by_pv_and_takes_its_geometry() -> None:
    s = _camera_by_pv(UNSERVED["pv"])
    cam = s.cameras["CAM"]
    assert cam.writer == "W"
    assert (cam.width, cam.height, cam.bytes_per_pixel) == (1000, 500, 2)


def test_two_cameras_never_serve_one_writer() -> None:
    from geecs_frame_relay.settings import Settings

    with pytest.raises(ValidationError, match="serve one writer"):
        Settings.model_validate(
            {
                "relay": {"lab_nic": "eno1", "link_mbps": 1000},
                "writers": {"W": UNSERVED},
                "cameras": {
                    "A": {"writer": "W", "full_scale": 4095},
                    "B": {"pv": UNSERVED["pv"], "full_scale": 4095},
                },
            }
        )


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("pv", "test:cam:Pva1:Image", "rule 2"),
        ("pva_server", "camhost.example:5517", "rule 2"),
        ("pva_server", "224.0.0.1:5517", "rule 2"),
        ("pva_server", "127.0.0.1", "host:port"),
    ],
)
def test_rule_2_a_local_raw_source_only(key: str, value: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        make_settings(**{key: value})


def test_rule_2_is_listed_by_check() -> None:
    text = budget(make_settings(pva_server="192.168.6.10:5517")).render()
    assert "test:cam:PVA:OUTPUT" in text
    assert "this host's" in text
    assert "loopback" in budget(make_settings()).render()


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
