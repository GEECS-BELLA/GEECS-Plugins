"""A frame's forms: exact counts, binning by peak and mean, the refusals."""

from __future__ import annotations

import gzip

import numpy as np
import pytest
from p4p.nt import NTNDArray

from geecs_frame_relay.frames import Form, render, source_from_value
from tests.conftest import frame

DATA = np.array([[0, 1, 33], [4095, 3, 65535], [7, 8, 9]], dtype=np.uint16)


def _pixels(enc):
    return np.frombuffer(enc.raw, "<u2").reshape(enc.height, enc.width)


def test_full_is_every_pixel_and_gzip_decodes_to_it() -> None:
    enc = render(source_from_value(frame(DATA, number=7)), Form("full"))
    np.testing.assert_array_equal(_pixels(enc), DATA)
    assert enc.number == 7 and enc.sensor == (3, 3) and enc.origin == (0, 0)
    if enc.packed is not None:
        assert gzip.decompress(enc.packed) == enc.raw


def test_overview_peak_keeps_a_hot_pixel_and_partial_edge_bins() -> None:
    enc = render(source_from_value(frame(DATA)), Form("overview", 2, "peak"))
    np.testing.assert_array_equal(_pixels(enc), [[4095, 65535], [8, 9]])


def test_overview_mean_divides_by_each_bin_s_own_count() -> None:
    enc = render(source_from_value(frame(DATA)), Form("overview", 2, "mean"))
    np.testing.assert_array_equal(
        _pixels(enc), [[(0 + 1 + 4095 + 3) // 4, (33 + 65535) // 2], [(7 + 8) // 2, 9]]
    )


def test_region_is_full_resolution_and_states_its_origin() -> None:
    enc = render(source_from_value(frame(DATA)), Form("region", region=(1, 1, 5, 5)))
    np.testing.assert_array_equal(_pixels(enc), DATA[1:, 1:])
    assert enc.origin == (1, 1)


def test_eight_bit_frames_are_served_as_uint16() -> None:
    enc = render(source_from_value(frame(DATA.astype(np.uint8))), Form("full"))
    assert _pixels(enc).dtype == np.dtype("<u2")


def test_a_compressed_or_colour_frame_is_refused() -> None:
    value = NTNDArray().wrap(np.zeros((2, 2, 3), dtype=np.uint16))
    with pytest.raises(ValueError, match="mono"):
        source_from_value(value)
    value = frame(DATA)
    value["codec.name"] = "lz4"
    with pytest.raises(ValueError, match="compressed"):
        source_from_value(value)
