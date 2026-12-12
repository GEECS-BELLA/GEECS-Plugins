# Four-camera wall bench

The Control Room serves the launcher, wall and static assets. Each tile polls
the configured camera host directly, including when several hosts supply one
wall. The host process has no control or acquisition writes. This prototype
covers the raw camera overview slice of GEECS-Plugins #1592.

## Run

1. On each camera host, copy `host.example.json`. Keep only local cameras,
   substitute their actual raw mono NTNDArray PVs and local PVA discovery
   address(es), set the sensor full scales, and set the allowed browser
   origin (scheme, hostname and port). The example uses synthetic PVs.
   Run `uv run host.py host.json --bind <camera-host-interface> --port 8891`.
   The default bind is loopback. PVA automatic discovery is disabled.
2. Copy `wall.example.json` on the Control Room host. Give each tile the
   browser-reachable URL on its owning camera host. The optional name
   links to the registered camera device page. Set
   `GEECS_CONTROL_ROOM_CAMERA_WALL` to this file and restart the Control
   Room. Open **Camera wall** in the home launcher. For an HTTPS Control Room,
   terminate HTTPS on each camera host and use HTTPS tile URLs. CORS admits
   the configured browser origins. Reachability of the read-only HTTP
   endpoint is controlled by the site's network.
3. For a local end-to-end run, install the Control Room normally, then
   `uv run --with playwright python -m playwright install chromium` and
   `uv run bench.py --room-python /path/to/control-room/.venv/bin/python --seconds 15`.
   An installed Chromium can be selected with `--chromium /path/to/executable`.
   `--screenshot wall.png` captures the real page. The bench starts its own
   ephemeral PVA server, HTTP processes and headless browser on loopback.
   It compares all four HTTP pixel arrays against independently computed
   block maxima and checks that stopped acquisition shows held frames.

## Image and resource budget

The browser asks every 500 ms while visible, with one request outstanding per
tile. The host starts one local monitor per watched source and drops it after
five idle seconds (checked every second). Only the latest owning p4p value is
held. Encoding runs at most at the configured rate per camera, with two
encoder slots per process. Concurrent viewers share the cached representation.
Socket writes have a four-second deadline and at most 32 transfers run at once.
A second wall adds unicast egress. While watched, the local PVA leg still
delivers full-rate source arrays; the host needs headroom for that input.

`GET /frame/<registry-name>` gives little-endian mono uint16 counts and JSON
metadata in `X-Frame`. It includes the camera frame ID and source clock,
sensor geometry, configured full scale and reduction factor. A returned
`X-Token` supplied as `?since=` yields 204 for a held frame. A disconnected
source yields 503. Gzip is negotiated as HTTP content encoding when smaller,
so the browser decodes it natively. Output dimensions are capped by `edge`
using square peak bins, including partial edge bins. At step one every
pixel is exact. At larger steps peaks survive, but a bin cannot reconstruct
the spatial profile inside it. The wall uses fixed levels and raw driver
orientation. The existing camera detail link opens its normal Control Room
page with its own image transport.

## Site acceptance

Measure a representative idle and acquiring interval without a wall, then
with one and two walls at the same trigger rate. Record host CPU and RSS,
NIC receive/transmit rates and link speed, IOC dropped arrays, acquisition
rate, and frame age from synchronized source and browser clocks. Check spot
shape, orientation, clipping, stale indications, disconnect/reconnect and
the return to baseline after closing the walls. Compare against each host's
available headroom before increasing rate, overview size or viewer count.
If full-rate local PVA delivery itself competes with acquisition, evaluate
an IOC-side rate-limited overview branch before adding more walls.
