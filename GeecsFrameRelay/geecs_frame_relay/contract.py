"""The frame contract's names, as ``FRAME_CONTRACT.md`` states them.

Every tuple here is pinned against a table of that page by
``tests/test_contract.py``: change one, and the test fails until the other
follows.
"""

from __future__ import annotations

#: The contract's version, sent in ``X-Frame-Contract``.
VERSION = "0.1"

#: The forms a camera may allow. ``full`` and ``region`` are never binned.
FORMS = ("full", "region", "overview")

#: How an overview reduces a bin: its peak keeps a single hot pixel.
BIN_MODES = ("peak", "mean")

#: The body's encodings.
ENCODINGS = ("identity", "gzip")

#: The query parameters of ``GET /frame/<camera>``.
QUERY = ("viewer", "form", "bin", "bin_mode", "region", "rate", "who", "since")

#: The headers every 200 carries (``X-Frame-Clamped`` only when something was).
HEADERS = (
    "X-Frame-Contract",
    "X-Frame-Source",
    "X-Frame-Number",
    "X-Frame-Timestamp",
    "X-Frame-Age",
    "X-Frame-Form",
    "X-Frame-Width",
    "X-Frame-Height",
    "X-Frame-Dtype",
    "X-Frame-Full-Scale",
    "X-Frame-Sensor",
    "X-Frame-Origin",
    "X-Frame-Bin",
    "X-Frame-Bin-Mode",
    "X-Frame-Rate",
    "X-Frame-Clamped",
    "X-Frame-Encoding",
    "X-Frame-Token",
    "X-Frame-Streams",
)

#: The answers a frame request can get.
STATUSES = (200, 204, 400, 403, 404, 406, 429, 503)

#: The keys of a 429 refusal's JSON body.
REFUSAL_KEYS = ("refused", "camera", "cap", "holders", "retry_after_s")

#: The keys of each holder in a refusal.
HOLDER_KEYS = ("who", "address", "form", "since")

#: Rule 5's ceiling: no viewer stream of any camera is served faster than
#: this, whatever its settings or its acquisition rate (the maintainer,
#: 2026-12-12).
MAX_RATE_HZ = 5.0

#: The body's only pixel type in 0.1.
DTYPE = "uint16"
