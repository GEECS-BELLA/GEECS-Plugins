# Four-camera alignment panel

Set `GEECS_CONTROL_ROOM_CAMERA_WALL` to a JSON layout like `wall.example.json`.
Each URL is the camera host’s GeecsFrameRelay v0.2 frame endpoint. Use the registry name for metadata,
and set the relay's allowed origin to the operator page's origin. Lab HTTP pages can use HTTP
relays. Operator HTTPS pages require a browser-trusted HTTPS URL on each relay.

The panel requests peak overviews at 1 Hz with the configured bin (default 2, subject to
the host's minimum). Inspecting a tile switches its stream ID to full at 2 Hz and releases the
other tiles. The browser applies the color map, transform, and first crosshair locally.
The status line reports a held exposure, refusal, or host-side error for each camera.
Use the panel link or browser Back to resume the overview after a full-form refusal.

For the loopback Chromium bench, install the relay and Control Room environments, then run
`uv run bench.py --room-python /path/to/room/python --relay-python /path/to/relay/python`.
Pass `--chromium /path/to/chromium` for a locally installed browser. The bench starts four
synthetic PVA cameras and the actual relay and Control Room on separate origins. Registry and
Hare scalar metadata are simulated.

To reserve a position for an offline camera, use a layout entry such as
`{"label":"Amp 2 depletion","name":"UC_Amp2DeplSouth","offline":true}`.
Omit the URL. The tile displays “Offline” and opens no subscription.
When the camera is ready, replace `offline` with its relay `url` and reload the page.
