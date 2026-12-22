# GeecsFrameRelay: Developer Context for Claude

The frame relay (#1592 piece 3, its MVP): a camera host's watched cameras,
by form and rate, to viewers on the lab network. `FRAME_CONTRACT.md` is
what it serves and is pinned by `tests/test_contract.py`; a change to a
header, a parameter, a status or the refusal changes both in one PR.

## Layout

```
geecs_frame_relay/
  contract.py   # the contract's names: pinned against FRAME_CONTRACT.md
  settings.py   # the settings file: the link, the scan writers, each served camera (rules 2, 4-6)
  budget.py     # rule 7: writers + viewers + MJPEG + other readers against the link; the burst, reported
  frames.py     # NTNDArray -> owned frame -> a form (full, region, overview) -> LE uint16 + gzip
  relay.py      # streams, caps, the monitor while watched, the HTTP routes
  __main__.py   # geecs-frame-relay check | serve
  static/viewer.html  # the test viewer page
deploy/         # Dockerfile (context = this folder), relay.example.yaml
scripts/load.py # the load client of the host measurements
```

## Rules

- **Source.** Only a camera's raw `PVA:OUTPUT` on this host, found through
  `EPICS_PVA_NAME_SERVERS` (the cameras' PVA server ports), never a
  broadcast and never a chain plugin. The relay never sits between a camera
  and an analysis or a loop: they subscribe to the camera themselves.
- **Only while watched.** A camera's monitor opens with its first stream and
  closes with its last; a stream is released when its viewer stops asking
  for `release_after_s`.
- **Newest only.** The relay holds the newest p4p value per watched camera
  and renders a form at most once per display period, for all its viewers.
  A viewer is sent no new frame within one period of its last.
- **One delivery per stream, checked at delivery.** Each request numbers
  its stream (`Stream.pending`); a newer request, a release, a reap or a
  form change advances it, and a request that waited on a render delivers
  only if it is still the newest, its stream still held, and its interval
  (`relay.interval`: the stream's own rate less the slack, never under the
  5 Hz ceiling) still met against the stream's last delivery. A frame
  rendered in an older camera epoch (a disconnect advances it) is never
  served. 204 on a held frame is the viewer's own `since` alone.
- **Unwanted work never encodes.** A request waits for a render, or for
  an encoder slot (`Encoders`), holding no camera value. Its stream's
  `void` resolves when it is superseded (`Stream.supersede`). A queued
  render is its form's: it leaves the queue before taking a slot once every
  request waiting on the form is void (`Output.interest`, `unwanted`), so
  queued renders are at most one per form a live request wants. The value
  is read when the slot is taken, and the slot is released when the
  encoding thread ends, not when its request does.
- **Bounded transfers.** At most `max_transfers` bodies are written at once
  (503 past it), each within `write_deadline_s`; an aborted write frees its
  slot and is not a delivery (`Relay._send`). The tests pause a render
  (`Camera.encode`) or a write on an `asyncio.Event`, never a sleep.
- **Compression is telemetry.** The settings declare no ratio:
  rule 7 admits at 1.0, and the ratio each form measured is in `/status`.
- **The scan reservation is the writers'.** Rule 7 reserves every scan
  writer on the host, served or not, at its largest permitted frame; a
  served camera takes its geometry, rate and bytes per pixel from its
  writer and has none of its own. The guard holds the whole relay while a
  writer writes new frames beyond its reservation or above its rate, never
  on a stopped or unreachable writer. Nothing is counted compressed, and the
  burst is reported, not admitted.
- **A source nothing saves reserves nothing.** A writer with `saved: false`
  (a wavefront sensor's spot field: no scan writes its frames to the share)
  is served under its geometry and rate like a camera, counts its viewers
  and MJPEG, and is at 0 in the scan sum, out of the burst, and never a
  hold: a sensor run at a loop's rate must not take the host's cameras off
  the air. It is still a local raw `PVA:OUTPUT` (rule 2), and rule 5 still
  caps its display at its `acquisition_hz`.
- **No intra-repo imports.** It depends on nothing in the repo, so its image
  builds from this folder alone (the `frame-relay-edges` import contract).
  The shared NTNDArray decoder of #1523 is a later slice.
- **HTTPS, or say why not.** `tls_cert` and `tls_key` (both or neither)
  serve TLS; a pair that does not load stops `serve`, never a silent fall
  back to HTTP. Plain HTTP is development only. Origins are exact
  (`scheme://host[:port]`, validated at load), and every route answers an
  `OPTIONS` preflight for them (`tests/test_tls.py`).
- **No facility values.** Hosts, PVs, ports and link speeds are in each
  host's settings file in the private facility repo.
