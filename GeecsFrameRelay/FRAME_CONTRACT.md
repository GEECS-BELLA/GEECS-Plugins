# The frame contract, version 0.2

What a camera host's frame relay serves to a viewer: one frame of one
camera, over HTTP, in the form and at the rate the camera's settings allow.
This page is the contract; `tests/test_contract.py` pins every table below
against the code (`geecs_frame_relay.contract`), so a change to one fails
until the other follows. Version 0 is the Control Room's `frame.raw`
(`GeecsControlRoom/CLAUDE.md`, "The raw frame"), which this does not change.

The plan and its rules are GEECS-Plugins #1592 ("Rules"). What 0.2
changed from 0.1 is at the end of this page. Not in 0.2: processed frames
(an analysis as a source), websocket push, overlays, values or display
levels (never carried).

## Requesting a frame

`GET /frame/<camera>?viewer=<id>&form=<form>[&bin=<n>][&region=<x>,<y>,<w>,<h>][&rate=<hz>][&who=<name>][&since=<token>]`

- `<camera>` is the camera's registry (GEECS device) name, as the relay's
  settings file names it.
- `viewer` is an opaque id the viewer chooses, one per open view. One
  viewer receiving one form of one camera is one **stream**. A viewer that
  changes form keeps its stream, and its rate: changing form gets no frame
  sooner. One client may open several streams under several ids; the caps
  count streams, whoever holds them. A stream has at most one request
  pending: a newer request under the same `viewer` supersedes an older one
  still waiting, which is answered 204 with no frame ("One delivery per
  stream").
- `who` is a free-text label (an operator's name, a page), shown in a
  refusal to whoever is refused. It is not authentication, and the origin
  allow-list is not access control (a request without an `Origin` header
  is served): who can reach the relay is the lab network's.
- `since` is the token of the last frame the viewer holds. When the
  current frame's token is `since`, the answer is 204 with no body. The
  relay does not remember what it sent: a viewer that sends no `since` (or
  an older one, after a body it lost) is sent the current frame again, at
  most once per period of its rate. A viewer that wants each frame once
  sends `since`.
- The relay clamps a request to the camera's settings: a rate above the
  camera's display cap is served at the cap, a bin below the camera's
  minimum at the minimum, and a bin above what the frame allows (its longer
  side; 256 for `mean`) at that; the frame's headers say what was served and
  `X-Frame-Clamped` names each clamp. A form the camera does not allow is
  refused (403).

<!-- pinned:query -->
| Parameter | Values | Default |
|---|---|---|
| `viewer` | 1-64 characters of `[A-Za-z0-9_.-]` | required |
| `form` | `full`, `region`, `overview` | `overview` |
| `bin` | integer, from the camera's `min_bin` to the frame's longer side (256 for `mean`) | the camera's `min_bin` |
| `bin_mode` | `peak`, `mean` | the camera's `bin_mode` |
| `region` | `x,y,w,h` in sensor pixels | required when `form=region` |
| `rate` | hertz, above 0; served at most at the camera's cap ("Rate and newest frame") | the camera's `max_display_hz` |
| `who` | up to 64 printable characters | empty |
| `since` | a frame token | none |
<!-- /pinned:query -->

## The frame

0.2 is served over HTTPS when the host's settings name a certificate
(`tls_cert`, `tls_key`), as a Control Room page served over HTTPS needs
(rule 3): the host issues it from the facility's internal CA. Without one
it is plain HTTP, for development. Either way the paths, headers and
statuses are the ones on this page.

A browser page on another origin is served when its `Origin` is one the
host allows, exactly as the browser sends it (`https://host`, no path or
trailing slash); another origin is 403. The contract's requests need no
CORS preflight (a plain `GET`, a bodyless `POST`, no custom headers), but
an `OPTIONS` preflight is answered 204 for an allowed origin, allowing the
route's method and no further request headers, without credentials.

A 200 answer's body is the frame's pixels, row-major, little-endian
unsigned 16-bit, `width × height` of them, the camera's orientation as the
driver delivers it (no transform applied: the page applies the camera's
`transform` role). Over HTTP the encoding is `Content-Encoding`, and
`X-Frame-Encoding` says the same for a client that decodes itself. A frame
is served gzip when the viewer accepts gzip and gzip is smaller, or when the
viewer accepts gzip and refuses `identity`; otherwise `identity`. Accepted
is RFC 9110's `Accept-Encoding`: a coding named with a q-value above 0, or,
when not named, covered by `*` with a q-value above 0 (`gzip;q=0` refuses
gzip; `identity` is accepted unless it, or a `*` that does not name it, has
`q=0`). With no `Accept-Encoding` the relay sends `identity`. A camera's
compression never admits a stream: rule 7 counts every stream at raw size,
and the ratios the relay measures are telemetry in `/status`.

<!-- pinned:headers -->
| Header | Meaning |
|---|---|
| `X-Frame-Contract` | this contract's version, `0.2` |
| `X-Frame-Source` | the camera's registry name |
| `X-Frame-Number` | the camera's frame number (`uniqueId`), which pairs this frame with the scan's and an analysis's |
| `X-Frame-Timestamp` | the frame's exposure stamp, seconds since the Unix epoch |
| `X-Frame-Age` | seconds from the stamp to the relay's send, by the camera host's clock |
| `X-Frame-Form` | `full`, `region` or `overview` |
| `X-Frame-Width` | the body's width in pixels |
| `X-Frame-Height` | the body's height in pixels |
| `X-Frame-Dtype` | `uint16` |
| `X-Frame-Full-Scale` | the camera's full scale in counts |
| `X-Frame-Sensor` | the source frame's `width,height` |
| `X-Frame-Origin` | the body's top-left in source pixels, `x,y` |
| `X-Frame-Bin` | source pixels per body pixel along each axis (1 when not binned) |
| `X-Frame-Bin-Mode` | `peak`, `mean`, or `none` when not binned |
| `X-Frame-Rate` | the rate granted, hertz |
| `X-Frame-Clamped` | what the relay changed from the request (`rate`, `bin`, either way), comma-separated; absent when nothing |
| `X-Frame-Encoding` | `identity` or `gzip` |
| `X-Frame-Token` | this frame's token, for `since` |
| `X-Frame-Streams` | streams held on this camera and its cap, `held/cap` |
<!-- /pinned:headers -->

## Answers

<!-- pinned:statuses -->
| Status | When |
|---|---|
| 200 | a frame |
| 204 | no frame for this request: the current frame is `since`, the stream's rate allows none yet, or a newer request on the same viewer superseded it (or its stream was released) while it waited |
| 400 | a malformed request |
| 403 | a form the camera does not allow, or an origin not allowed |
| 404 | no such camera on this relay |
| 429 | the camera's (or the host's) stream cap is full: the refusal below |
| 503 | no frame yet, the camera disconnected (before or during the render), settings that do not fit, the relay busy at its bound on frames being sent, or the relay on hold (the body says which) |
<!-- /pinned:statuses -->

### The refusal

A request that would open one stream more than a cap allows is refused with
429 and a JSON body naming who holds the streams, so the refused viewer can
ask them. A stream is released when its viewer stops asking for
`release_after_s` seconds (a hidden or closed page stops asking), or at once
by `POST /release?viewer=<id>`.

<!-- pinned:refusal -->
| Key | Meaning |
|---|---|
| `refused` | `camera stream cap` or `host stream cap` |
| `camera` | the camera asked for |
| `cap` | the cap that is full |
| `holders` | one object per stream held: `who`, `address`, `form`, `since` (seconds held) |
| `retry_after_s` | when the oldest idle stream would be released, at the latest |
<!-- /pinned:refusal -->

`GET /status` exposes each served camera’s allowed frame forms as
`cameras[<source>].forms`, an array of form names. Reading status opens no stream.

## Rate and newest frame

A camera's display rate is capped by its settings (default 2 Hz, or the
acquisition rate when slower), never above its acquisition rate, and never
above <!-- pinned:ceiling -->5<!-- /pinned:ceiling --> Hz for any viewer of
any camera: settings that ask for more are refused at start. The relay encodes each form at most once per
period for all its viewers, keeps only the newest frame, and sends a stream
no frame within one period of its last delivery: a viewer that polls faster
gets 204. The period is the stream's granted rate's, less a 5% slack for
poll jitter, and never shorter than one period of the ceiling: two frames on
one stream, whatever their forms, are never less than 1/5 s apart.

### One delivery per stream

The rate is enforced when the frame is delivered, not only when it is asked
for: a request that waited on a render is checked again, against its
stream's own last delivery, before its body is sent. A request that is
superseded by a newer one on the same viewer, or whose stream is released
(`POST /release`, or idle for `release_after_s`) or changes form while it
waits, is answered 204 and is sent no frame. A render no request still
wants leaves the encoder queue and is never rendered; a superseded request
is answered 204 once it stops waiting (at once, unless another viewer
still wants the render it queued). A render encodes the camera's newest
frame when an encoder takes it up. A render that was in flight
when the camera disconnected is never served: it is answered 503 with the
reason.

### Bounded transfers

The relay writes at most the host's `max_transfers` frame bodies at once
(default 8); a request that would be one more is answered 503 (`relay
busy`). A body not written within `write_deadline_s` (default 2 s) aborts
its connection, frees its slot and is not a delivery: the stream's last
delivery stays what it was, so the viewer's next request may be sent a
frame at once.

## The settings it serves under

The relay's settings file (`deploy/relay.example.yaml`) holds every **scan
writer** on the host, served or not: its raw `PVA:OUTPUT` and its local PVA
server (rule 2), its largest permitted scan geometry, its colour channels
(1 or 3) and storage bytes per element (1, 2 or 4), its acquisition rate,
and its MJPEG allowance (a per-client load × a client count the IOC does
not enforce). Each served camera names its writer, which must be mono uint8
or uint16, and serves under the writer's geometry, rate and bytes per pixel;
per camera it holds the display cap, the stream cap, the allowed forms and
the minimum bin and its mode. A camera listed with no `forms` gets a binned
overview only. The relay refuses to start on settings that break a rule (a
display cap above the acquisition rate, a source that is not a local raw
`PVA:OUTPUT`), whose host sum does not fit the link (rule 7,
`geecs-frame-relay check`), or when the lab link's speed cannot be read.
A writer with `saved: false` is a **source nothing saves** (a wavefront
sensor's spot field): it is named and served like any other writer, under
its geometry and its rate, but rule 7 reserves no scan traffic for it, it is
in neither the burst nor its periods, and it never holds the relay. Its
viewers and its MJPEG allowance count as a camera's.
The burst (one trigger's frames from every saved writer, on the link the viewers,
MJPEG and other readers leave, beside each writer's own period) is reported
by `check` and in `/status`'s `budget` for acceptance, not admitted. It serves 503 for a camera whose real frame is larger than its
writer's reservation, or wider per pixel.

### The hold

Rule 7 reserves each writer's largest scan frame at its acquisition rate,
so the relay checks both: every `guard_period_s` it reads every writer at
once, its `dimension`, `uncompressedSize`, `uniqueId` and `timeStamp`
(never the pixels). A writer puts the whole relay **on hold** when, since
the previous check, it wrote a new frame (its `uniqueId` moved) beyond its
reservation, or it wrote faster than its `acquisition_hz` by more than 10 %.
The rate is the frames' own, and exact: the `uniqueId` change over the
change in the two frames' `timeStamp`. When the stamps are unset (0) or do
not move, it falls back to the wall time between the guard's two reads,
less one frame of slack for where the reads fell in the train: (change − 1)
/ wall time, none under two frames; the fallback is logged once per writer.
`/status` shows each writer's `rate_source`, `stamps` or `wall` (null for a
source nothing saves: no rate is measured). A first
check, a counter that went back (a restart), and a writer back from
unreachable hold nothing and measure no rate; a frame with no dimension (an
IOC with no frame yet) is no frame. An unset `uncompressedSize` (0) is taken
as the frame's dimensions × the writer's bytes per element. On hold, every frame request is
answered 503 with a body naming the writer, what it wrote and rule 7, and
no stream is opened. `GET /status` shows the hold (`hold`, and each writer
under `writers`). The hold clears at the first check that finds the writer
within its reservation, or stopped (its `uniqueId` unchanged, whatever its
last frame). A writer that cannot be reached writes nothing the relay can
see and is no hold (a held writer that becomes unreachable clears);
`/status` shows it as unreachable. A writer whose `pva_server` names the
wrong port is therefore never guarded: it stays unreachable in `/status`
(and in the log) for as long as the relay runs. Each change into or out of
a hold, and into or out of unreachable, is logged at warning level.

A source nothing saves (`saved: false`) has no reservation to exceed: the
guard reads it (so `/status` shows it reachable or not, with `saved: false`;
its `reservation` there is the geometry its camera serves under)
and it holds nothing, at any size or rate. A frame larger than its geometry
is refused for its own camera alone (503, as for any camera).

Per host the file also holds the stream cap, the transfer bound
(`max_transfers`), the write deadline (`write_deadline_s`), the guard's
period (`guard_period_s`) and the readers outside the relay
(`other_readers`).

## Changes from 0.1

- One delivery per stream: a superseded request, or one whose stream is
  released, reaped or changes form while it waits, gets 204 and no frame;
  the rate and the 5 Hz ceiling hold between two deliveries, whatever form.
- 204 on a held frame depends on the viewer's own `since` alone: the relay
  no longer withholds a frame it believes it sent.
- 406 is gone, with the declared compression ratio: no camera is gzip only.
- `Accept-Encoding` is read with q-values and `*` (RFC 9110).
- A bin above what the frame allows is clamped and said in `X-Frame-Clamped`.
- 503 also for a render the camera's disconnect overtook, and for a relay at
  its bound on frames being sent; a write past its deadline is aborted.
- 503 also while the relay is on hold: a scan writer's frame beyond its
  reservation holds every camera ("The hold"). The settings name every scan
  writer on the host, and a served camera serves under its writer's
  geometry and bytes per pixel; no settings field declares a compression
  ratio. The burst is reported in `/status`'s `budget`, not admitted.
