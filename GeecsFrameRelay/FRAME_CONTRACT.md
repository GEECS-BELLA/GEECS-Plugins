# The frame contract, version 0.1

What a camera host's frame relay serves to a viewer: one frame of one
camera, over HTTP, in the form and at the rate the camera's settings allow.
This page is the contract; `tests/test_contract.py` pins every table below
against the code (`geecs_frame_relay.contract`), so a change to one fails
until the other follows. Version 0 is the Control Room's `frame.raw`
(`GeecsControlRoom/CLAUDE.md`, "The raw frame"), which this does not change.

The plan and its rules are GEECS-Plugins #1592 ("Rules"). Not in 0.1:
processed frames (an analysis as a source), websocket push, overlays,
values or display levels (never carried).

## Requesting a frame

`GET /frame/<camera>?viewer=<id>&form=<form>[&bin=<n>][&region=<x>,<y>,<w>,<h>][&rate=<hz>][&who=<name>][&since=<token>]`

- `<camera>` is the camera's registry (GEECS device) name, as the relay's
  settings file names it.
- `viewer` is an opaque id the viewer chooses, one per open view. One
  viewer receiving one form of one camera is one **stream**. A viewer that
  changes form keeps its stream, and its rate: changing form gets no frame
  sooner. One client may open several streams under several ids; the caps
  count streams, whoever holds them.
- `who` is a free-text label (an operator's name, a page), shown in a
  refusal to whoever is refused. It is not authentication, and the origin
  allow-list is not access control (a request without an `Origin` header
  is served): who can reach the relay is the lab network's.
- `since` is the token of the last frame the viewer holds. When no newer
  frame is due, the answer is 204 with no body.
- The relay clamps a request to the camera's settings: a rate above the
  camera's display cap, or a bin below its minimum, is served at the cap,
  and the frame's headers say what was served. A form the camera does not
  allow is refused (403).

<!-- pinned:query -->
| Parameter | Values | Default |
|---|---|---|
| `viewer` | 1-64 characters of `[A-Za-z0-9_.-]` | required |
| `form` | `full`, `region`, `overview` | `overview` |
| `bin` | integer, at least the camera's `min_bin` | the camera's `min_bin` |
| `bin_mode` | `peak`, `mean` | the camera's `bin_mode` |
| `region` | `x,y,w,h` in sensor pixels | required when `form=region` |
| `rate` | hertz, above 0; served at most at the camera's cap ("Rate and newest frame") | the camera's `max_display_hz` |
| `who` | up to 64 printable characters | empty |
| `since` | a frame token | none |
<!-- /pinned:query -->

## The frame

0.1 is plain HTTP on the lab network. HTTPS, which a Control Room page
served over HTTPS needs (rule 3), is the host side's, in a later slice.

A 200 answer's body is the frame's pixels, row-major, little-endian
unsigned 16-bit, `width × height` of them, the camera's orientation as the
driver delivers it (no transform applied: the page applies the camera's
`transform` role). Over HTTP the encoding is `Content-Encoding`, and
`X-Frame-Encoding` says the same for a client that decodes itself. A camera
whose settings declare a compression ratio below 1.0 is served gzip only
(rule 7 counted its streams at that ratio), and a viewer that does not
accept gzip gets 406; any other camera is served gzip when the viewer
accepts it and it is smaller.

<!-- pinned:headers -->
| Header | Meaning |
|---|---|
| `X-Frame-Contract` | this contract's version, `0.1` |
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
| `X-Frame-Clamped` | what the relay changed from the request (`rate`, `bin`), comma-separated; absent when nothing |
| `X-Frame-Encoding` | `identity` or `gzip` |
| `X-Frame-Token` | this frame's token, for `since` |
| `X-Frame-Streams` | streams held on this camera and its cap, `held/cap` |
<!-- /pinned:headers -->

## Answers

<!-- pinned:statuses -->
| Status | When |
|---|---|
| 200 | a frame |
| 204 | no newer frame is due for this viewer (`since`, or the rate) |
| 400 | a malformed request |
| 403 | a form the camera does not allow, or an origin not allowed |
| 404 | no such camera on this relay |
| 406 | the camera is served gzip only and the viewer does not accept it |
| 429 | the camera's (or the host's) stream cap is full: the refusal below |
| 503 | no frame yet, the camera disconnected, or settings that do not fit (the body says which) |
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

## Rate and newest frame

A camera's display rate is capped by its settings (default 2 Hz, or the
acquisition rate when slower), never above its acquisition rate, and never
above <!-- pinned:ceiling -->5<!-- /pinned:ceiling --> Hz for any viewer of
any camera: settings that ask for more are refused at start. The relay encodes each form at most once per
period for all its viewers, keeps only the newest frame, and sends a viewer
no new frame within one period of its last: a viewer that polls faster gets
204.

## The settings it serves under

The relay's settings file (`deploy/relay.example.yaml`) holds, per camera:
the PV and its local PVA server, the frame's size, the acquisition rate, the
display cap, the stream cap, the allowed forms, the minimum bin and its
mode, the declared compression ratio and the MJPEG load. A camera listed
with no `forms` gets a binned overview only. The relay refuses to start on
settings that break a rule (a display cap above the acquisition rate) or
whose host sum does not fit the link (rule 7, `geecs-frame-relay check`),
and serves 503 for a camera whose real frame is larger than its settings
declare.
