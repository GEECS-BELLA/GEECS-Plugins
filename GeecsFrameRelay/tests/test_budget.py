"""Rule 7: the host's sum against its link, the burst reported; rule 2 and the writers."""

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


def test_a_source_nothing_saves_reserves_no_scan_traffic() -> None:
    """``saved: false`` (a wavefront sensor): its viewers and MJPEG count, its frames do not."""
    sensor = {**UNSERVED, "acquisition_hz": 30, "saved": False}
    s = make_settings(width=1000, height=1000, writers={"SENSOR": sensor})
    b = budget(s)
    assert b.scan_mbps == pytest.approx(80)  # CAM alone
    assert b.burst_bits == 1000 * 1000 * 16
    assert [name for name, _ in b.periods] == ["CAM"]
    assert "writer SENSOR" in b.render() and "not saved" in b.render()
    terms = {
        t["name"]: t["mbps"] for t in b.as_dict()["terms"] if t["kind"] == "writer"
    }
    assert terms == {"CAM": 80.0, "SENSOR": 0.0}
    # served, it is a camera to its viewers: the same viewer term as a saved one
    served = make_settings(width=1000, height=1000, saved=False)
    assert budget(served).scan_mbps == 0
    assert (
        budget(served).viewer_mbps
        == budget(make_settings(width=1000, height=1000)).viewer_mbps
    )
    with_mjpeg = make_settings(saved=False, mjpeg_mbps_per_client=7, mjpeg_clients=2)
    assert budget(with_mjpeg).mjpeg_mbps == 14


def test_a_host_of_sources_nothing_saves_has_a_finite_burst_in_status() -> None:
    """No saved writer: the burst is 0 s, even when the viewers fill the allowed link exactly."""
    import json

    from geecs_frame_relay.settings import Settings

    s = Settings.model_validate(
        {
            "relay": {"lab_nic": "eno1", "link_mbps": 20, "margin": 0.2},
            "writers": {
                "SENSOR": {
                    **UNSERVED,
                    "max_width": 1000,
                    "max_height": 1000,
                    "acquisition_hz": 1,
                    "saved": False,
                }
            },
            "cameras": {
                "SENSOR": {
                    "full_scale": 4095,
                    "max_display_hz": 1,
                    "stream_cap": 1,
                    "forms": ["full"],
                }
            },
        }
    )
    b = budget(s)
    assert b.fits and b.total_mbps == pytest.approx(b.allowed_mbps)  # 16 of 16
    assert b.burst_bits == 0 and b.burst_link_mbps == pytest.approx(0)
    assert b.burst_s == 0.0
    json.dumps(b.as_dict(), allow_nan=False)  # what /status sends must be strict JSON


def test_a_source_nothing_saves_keeps_rule_2_and_rule_5() -> None:
    with pytest.raises(ValidationError, match="rule 2"):
        make_settings(saved=False, pv="test:cam:PVA1:OUTPUT")
    with pytest.raises(ValidationError, match="rule 5"):
        make_settings(saved=False, acquisition_hz=1, max_display_hz=2)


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


def _mixed_rates(**relay):
    """A: 100x100 uint16 at 10 Hz, served; B: 2448x2048 uint16 at 1 Hz, not served."""
    b = {**UNSERVED, "max_width": 2448, "max_height": 2048, "acquisition_hz": 1}
    return make_settings(
        width=100,
        height=100,
        acquisition_hz=10,
        max_display_hz=2,
        forms=["overview"],
        min_bin=2,
        stream_cap=1,
        writers={"B": b},
        relay=relay,
    )


def test_the_burst_is_reported_on_the_link_the_other_terms_leave() -> None:
    s = _mixed_rates(other_readers=[{"name": "big", "mbps": 600}])
    b = budget(s)
    bits = (100 * 100 + 2448 * 2048) * 16
    viewers = 2 * 50 * 50 * 16 / 1e6
    assert b.burst_bits == bits
    assert b.burst_link_mbps == pytest.approx(800 - 600 - viewers)
    assert b.burst_s == pytest.approx(bits / ((800 - 600 - viewers) * 1e6))  # 0.40 s
    assert dict(b.periods) == {"CAM": pytest.approx(0.1), "B": pytest.approx(1.0)}
    text = b.render()
    assert "not admitted" in text
    assert "period of CAM: 100.0 ms" in text and "period of B: 1000.0 ms" in text
    assert b.as_dict()["burst"]["periods_s"] == {"CAM": 0.1, "B": 1.0}


def test_a_burst_longer_than_a_period_does_not_fail_the_check() -> None:
    """The burst (0.40 s) is past A's 0.1 s period; the sum fits, so it fits."""
    b = budget(_mixed_rates(other_readers=[{"name": "big", "mbps": 600}]))
    assert b.burst_s > 0.1
    assert b.fits
    assert "DOES NOT FIT" not in b.render()


def test_no_link_left_is_an_infinite_burst() -> None:
    b = budget(_mixed_rates(other_readers=[{"name": "all", "mbps": 800}]))
    assert b.burst_s == float("inf") and not b.fits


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


def test_a_colour_writer_reserves_its_channels() -> None:
    from geecs_frame_relay.settings import Writer

    w = Writer.model_validate(
        {**UNSERVED, "max_width": 8, "max_height": 6, "channels": 3}
    )
    assert w.max_bytes == 8 * 6 * 3 * 2
    assert w.within([3, 8, 6], 288)  # RGB1
    assert w.within([8, 3, 6], 288)  # RGB2
    assert w.within([8, 6, 3], 288)  # RGB3
    assert w.within([8, 6], 96)  # a mono frame is smaller
    assert not w.within([4, 8, 6], 384)  # a fourth channel
    assert not w.within([4, 8, 6], 288)  # ... even within its bytes
    assert not w.within([3, 9, 6], 288)  # wider
    w = Writer.model_validate({**UNSERVED, "bytes_per_pixel": 4})
    assert w.max_bytes == 1000 * 500 * 4
    with pytest.raises(ValidationError):
        Writer.model_validate({**UNSERVED, "bytes_per_pixel": 3})


@pytest.mark.parametrize("writer", [{"channels": 3}, {"bytes_per_pixel": 4}])
def test_a_served_camera_is_mono_uint8_or_uint16(writer) -> None:
    with pytest.raises(ValidationError, match="mono uint8 or uint16"):
        make_settings(**writer)
