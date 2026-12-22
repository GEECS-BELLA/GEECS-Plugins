# GeecsFrameRelay

The frame relay: one process on each camera host that serves that host's
cameras to viewers on the lab network, each camera by the forms and at the
rate its settings allow. What it serves is `FRAME_CONTRACT.md`; the plan
and its nine rules are GEECS-Plugins #1592.

- It reads only its own cameras' raw `PVA:OUTPUT`, locally, and only while
  a viewer is watching (rule 2).
- At most `stream_cap` streams per camera (default 3), optionally
  `host_stream_cap` per host; one more is refused with the holders named
  (rule 4).
- A display-rate cap per camera, never above its acquisition rate and never
  above 5 Hz for any viewer (default 2 Hz), and newest frame only (rules 5
  and 8).
- The forms each camera allows: `full`, `region`, a binned `overview`
  (rule 6). Compression (gzip level 1) happens here, when the viewer
  accepts it and it is smaller; the measured ratios are telemetry in
  `/status`, never admission.
- One delivery pending per stream: a newer request, a release or a form
  change voids an older one still rendering. A queued render belongs to its
  form and leaves the encoder queue unrendered once no request wants it,
  holding no frame meanwhile (at most one queued render per form a live
  request wants); an encoder slot is held until its thread ends, and the
  newest frame is read when it starts. The rate holds between
  two deliveries whatever the form. At most `max_transfers` frame bodies
  are written at once, each within `write_deadline_s` (defaults 8 and 2 s).
- Before it serves, the host's worst-case load must fit its lab link less a
  margin (rule 7); `geecs-frame-relay check` runs the same sum offline and
  lists every term. It also reports one trigger's burst against each
  writer's period, for acceptance, not admission. A source must be a local
  raw `PVA:OUTPUT` (rule 2).
- While it serves, it checks every writer each `guard_period_s`: a new
  frame beyond its reservation, or a rate (from the frames' own stamps, or
  the guard's wall time less a frame of slack when the stamps are unset)
  more than 10 % above its `acquisition_hz`, puts the whole relay on hold (503 naming the writer)
  until it is back within it or stops. An unreachable writer (a wrong port
  among them) is no hold: `/status` and the log show it. Neither is a source
  nothing saves (`saved: false`), which has no reservation.

## Settings

`deploy/relay.example.yaml` is the shape:

- `writers`: every scan writer on the host, served or not, each with its
  raw `PVA:OUTPUT` (`pv`), its local `pva_server`, its largest permitted
  scan geometry (`max_width`, `max_height`), its `channels` (1 or 3) and
  storage `bytes_per_pixel` (1, 2 or 4), its `acquisition_hz`, and its
  MJPEG allowance (`mjpeg_mbps_per_client` × `mjpeg_clients`, a count the
  IOC does not enforce). These are the scan facts, and they live only here.
  A served camera's writer is mono uint8 or uint16. `saved: false` marks a
  source no scan saves (a wavefront sensor's spot field): served like a
  camera, with no scan reservation and never a hold.
- `cameras`: the served cameras, each naming its writer (`writer:`, or
  `pv:` to match it, or by default the writer of its own name), with its
  display cap, stream cap, forms, minimum bin and `full_scale`.
- `relay`: the link (`lab_nic`, `link_mbps`, `margin`), the caps, the
  transfer bound and write deadline (`max_transfers`, `write_deadline_s`),
  the guard's `guard_period_s`, and `other_readers`: named allowances (`name`,
  `mbps`, `note`) for readers outside the relay.

Rule 7's sum, in Mbit/s: each saved writer at its acquisition rate × its largest
frame, the relay's viewers at their caps, uncompressed (a compression ratio
is not a byte guarantee), each writer's MJPEG allowance, and each other
reader.

## Run

```bash
geecs-frame-relay check relay.yaml          # rule 7, exit 1 when it does not fit
geecs-frame-relay serve relay.yaml          # checks rules 2 and 7 against this host and its real link, then serves
```

`serve` refuses to start when the lab NIC's speed cannot be read;
`--dev-assume-link` (development only) checks against the recorded
`link_mbps` instead. `GET /` is a minimal
viewer page (not an operator surface), `GET /status` what the relay holds
(streams, transfers, encoders busy and queued, peak RSS, each form's
measured gzip ratio),
`GET /frame/<camera>` a frame, `POST /release?viewer=<id>` a release.

**HTTPS** (rule 3): with `tls_cert` and `tls_key` in the settings (PEM, the
chain leaf first), `serve` serves TLS 1.2 or later and refuses to start on a
pair it cannot load, rather than fall back to plain HTTP. Without them it
serves plain HTTP, for development: a page served over HTTPS cannot fetch
from it. A browser page on another origin is served only when its `Origin`
is in `origins`, exactly as the browser sends it (`https://host`, no path or
trailing slash; the settings refuse any other shape); `OPTIONS` preflights
are answered for those origins. The certificate is the host's: the facility
issues it from its internal CA, naming the host as pages address it; it is
read at start, so a renewal restarts the relay.

## Deploy

A container per camera host, under a fixed CPU limit (rule 8). An instance
runs the published image, pinned by digest:
`ghcr.io/geecs-bella/geecs-frame-relay:<version>@sha256:…`, the digest from
the publishing run's summary; the version alone is not a pin (a registry tag
can be moved). The `frame-relay-image` workflow builds the image from this
folder alone and smoke-tests it (`deploy/smoke.sh`: no network, a non-root
user, `check`, and `/status` over HTTP and over HTTPS) on every pull request
that can change it and on every merge to master. It publishes only from a
release tag `geecs-frame-relay-v<version>` naming the version in
`pyproject.toml` and a commit on master, and never overwrites a published
version. So a release is: `poetry version patch|minor`, the CHANGELOG entry,
merge, tag. The instance, its settings and its compose fragment are the
private facility repo's; `deploy/Dockerfile` still builds one by hand.

## Load test

`scripts/load.py` opens N streams per camera against a relay and records
frames, bytes, the worst frame's ratio and the largest body, frame age
(with the failures beside it), every error by status, and refusals; run it
from a lab host other than the camera host under test.
