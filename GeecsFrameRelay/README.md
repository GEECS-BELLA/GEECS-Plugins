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
  change voids an older one still rendering, and the rate holds between
  two deliveries whatever the form. At most `max_transfers` frame bodies
  are written at once, each within `write_deadline_s` (defaults 8 and 2 s).
- Before it serves, the host's worst-case scan writes, viewers and MJPEG
  must fit its lab link less a margin (rule 7); `geecs-frame-relay check`
  runs the same sum offline.

## Run

```bash
geecs-frame-relay check relay.yaml          # rule 7, exit 1 when it does not fit
geecs-frame-relay serve relay.yaml          # checks rule 7 against the real link, then serves
```

The settings file is `deploy/relay.example.yaml`. `GET /` is a minimal
viewer page (not an operator surface), `GET /status` what the relay holds
(streams, transfers, peak RSS, each form's measured gzip ratio),
`GET /frame/<camera>` a frame, `POST /release?viewer=<id>` a release.

## Deploy

A container per camera host, under a fixed CPU limit (rule 8), built on the
host from this folder at a commit (`deploy/Dockerfile` says how). The
instance, its settings and its compose fragment are the private facility
repo's.

## Load test

`scripts/load.py` opens N streams per camera against a relay and records
frames, bytes, the worst frame's ratio and the largest body, frame age
(with the failures beside it), every error by status, and refusals; run it
from a lab host other than the camera host under test.
