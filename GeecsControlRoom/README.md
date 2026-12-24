# GeecsControlRoom

The facility's front page and the operator surfaces over
[Canopy](https://github.com/slaclab/canopy) and the GEECS device module
(`GeecsCanopy`): the home, the presets, the setups, the camera panels, the
device pages, and the YAML screens renderer. New control screens are written for GeecsScreens (Canopy Screen
IR), the preferred route; the YAML screens here (the control center, the
steering magnets) are expected to move there, and the home opens both.

A FastAPI service on the kit (`GeecsWebTheme`), plain JavaScript, no build
step. Live values come from Hare's WebSocket with a read key; every write
goes through the module's put route. `CLAUDE.md` holds the rules.

    GEECS_EXPERIMENT=… GEECS_CONFIGS_ROOT=… \
    GEECS_CONTROL_ROOM_CANOPY_URL=http://127.0.0.1:8600 \
    GEECS_CONTROL_ROOM_READ_KEY=… poetry run geecs-control-room

## The home file

The home is the same page at every facility; one file says what it shows.
Copy `examples/home-site.yaml` to the services host, fill it in, name it in
`site.env` (`GEECS_CONTROL_ROOM_HOME_FILE`) and restart. Without one the home
shows this Control Room's experiment alone; with one that does not validate it
does the same and says why at the top.

- **experiments**: a tab each. This Control Room's own is the entry whose id is
  its GEECS name in lower case (`Test Stand` is `test-stand`); its devices,
  scanner, links and screens need nothing here. Another experiment names its
  scanner and the Control Room that serves its devices, or leaves them out.
- **rooms**: where each device is; one in no room is listed as such.
- **dormant**: what is off on purpose, with why and when to look again.
- **services**: links every experiment shares, with a health route to show
  whether each is up (green for `{"ok": true}` or a `status` of `ok`, `healthy`
  or `up`; `{"ok": false}` or a bad `status` is a problem; any other 200 page
  only "answers").

## The Systems page

Set `server_ioc_status_file` in the home file to show every IOC host and
whether what should run there does. The tab reads that JSON file and nothing
else: a facility's own check writes it, every minute or so, on the services
box (BELLA's is the IOC status script in its private facility repo).

| Field | What |
|---|---|
| `checked` | when, ISO 8601 with a time zone; over 5 minutes old, the page says so and calls nothing well |
| `wanted_at` | when the list of what should run was last fetched, or null when the check does not know; over an hour old, the page says so |
| `hosts[].host`, `.ok`, `.error` | its name; whether it was read; if not, why |
| `hosts[].services[].name` | the container or IOC; a stopped one named after a dormant device (`U_Old_Box`: `u-old-box`) is not a fault |
| `.state` | `running`, `restarting`, `stopped` (listed, not running), `bench`, `unlisted` (running, not from its host file); any other word is not known, and never well |
| `.since` | since when, ISO 8601, or null |
| `.behind` | true when it has changes waiting for a deploy; null when not known |
| `.restarts` | optional: how often Docker restarted it; not drawn, passed on in `/api/state` for Troubleshoot |

Other fields are ignored.

With `GEECS_CONTROL_ROOM_TROUBLESHOOT_URL` set, each service that runs has a
**Restart** link to Troubleshoot's page for it, and so has a native device's
page, where one host runs its IOC (the registry's `ioc`, else the service named
after the device). This page restarts nothing and does not know which services
are IOCs: that page asks the host, which refuses the others.

## Running it off the box

A local copy pointed at the services box's Canopy (to preview a page before a
PR, say) needs what the box's own unit has by being there:

- **Canopy through the front door.** Set `GEECS_CONTROL_ROOM_CANOPY_URL` to
  Canopy as the front door serves it (`https://<front door>/canopy`), not the
  loopback address in the example above, and leave
  `GEECS_CONTROL_ROOM_CANOPY_BROWSER_URL` unset (it falls back to the same).
  That address is TLS signed by the site's internal CA
  ([Site Profile § A front door](../docs/platform/site_profile.md#a-front-door)),
  and Python reads no system keychain: set `SSL_CERT_FILE` to a bundle of
  `certifi`'s roots and that CA's certificate.
- **A read key of your own.** The maintainer makes it (read only, named for
  you, revoked alone if it leaks). Read it at a hidden prompt rather than
  writing it on the command line as the example above does
  (`read -rs GEECS_CONTROL_ROOM_READ_KEY; export GEECS_CONTROL_ROOM_READ_KEY`),
  and never put it in a file in a checkout or in a chat with an agent.
- **Channel Access to the lab.** On the lab's network or VPN, set
  `EPICS_CA_AUTO_ADDR_LIST=NO` and `EPICS_CA_ADDR_LIST` to the box's own list
  (`grep '^EPICS_CA_' /etc/geecs/site.env` there). That file is the list's
  only complete copy: geecs-epics records how it is built
  (`geecs-epics/docs/runbooks/ioc-host.md`, "Several IOCs on one host"), not
  the list, and `deploy/site.env.example` is an example. The page still gets scalar device values through Canopy.
  Configure CA for arrays, traces and live-analysis samples.
- **Camera images.** For a mapped camera, the browser reads its host relay
  directly. Configure `GEECS_CONTROL_ROOM_FRAME_RELAYS` with the site's
  camera-to-relay map if the relay allows your local origin and the browser
  trusts its HTTPS CA. Python's `SSL_CERT_FILE` applies to the server's HTTP
  client. An unmapped camera shows “image unavailable”; a relay refusal
  appears in the image pane.

Commit none of
these values. A write from the local page moves the real device: clear it
with the operators first, and leave the Operator name empty while only
looking.

## Deploy

On the services host, beside Canopy (`GeecsCanopy/DEPLOYMENT.md`), from its
own clone `<GEECS_CHECKOUT_ROOT>/control-room-checkout` (`deploy/bootstrap_host.sh`
clones it, installs the env and renders the unit). The `GEECS_CONTROL_ROOM_*`
keys are in `site.env` (`deploy/site.env.example`); on a host without a front
door, `GEECS_CONTROL_ROOM_BIND=0.0.0.0` and `GEECS_CONTROL_ROOM_CANOPY_BROWSER_URL=http://<host>:<Canopy's port>`
(the browser opens Hare's WebSocket there; a path like `/canopy` would be this
page's own origin). The secret is
the display's read key, the `read@*` entry of Canopy's `CANOPY_API_KEYS`, never one
that carries write:

    sudo install -d -m 0755 /etc/geecs/control-room
    sudo install -m 0600 -o <service account> /dev/null /etc/geecs/control-room/secrets.env
    # then, as root: GEECS_CONTROL_ROOM_READ_KEY=<the display key>
    sudo install -m 0644 <staging>/geecs-control-room.service /etc/systemd/system/
    sudo systemctl daemon-reload && sudo systemctl enable --now geecs-control-room

For the camera page's overview and Raw modes and loop displays, set
`GEECS_CONTROL_ROOM_FRAME_RELAYS` to a JSON file mapping exact camera registry
names to their frame endpoint, e.g. `{"Cam1":"https://relay.example/frame/Cam1"}`.
Restart the Control Room after editing it. Check an enabled page's browser
network requests for the configured relay URL. An omitted or misspelled
camera name displays “image unavailable”.

Camera panels (`/camera-panels`) show up to eight cameras from the same
`GEECS_CONTROL_ROOM_FRAME_RELAYS` map, saved per experiment in the configs
repository.

CA addressing is `site.env`'s `EPICS_CA_*`.

### Deployment notes

- The services box still reads trace waveforms over Channel Access. Leave
  `EPICS_CA_AUTO_ARRAY_BYTES` unset or set to `YES` for automatic buffer sizing.
  If a site disables it, set `EPICS_CA_MAX_ARRAY_BYTES` above the largest
  waveform payload the unit reads, accounting for channel count, sample count
  and element width. Check the IOC-side limit separately.
- For `/api/devices/{name}/trace`, the front door must pass the gzip body
  and its `Content-Encoding: gzip` header through together. Exclude
  `application/octet-stream` from proxy recompression so the browser decodes
  the float32 payload once.

- **A family change rebuilds Canopy's image at deploy**: the module's
  roles come from the image's copy of GEECS-Schemas, the page's drawn
  controls from the Control Room's own, so `dc build` and a `geecs-canopy`
  restart (`GeecsCanopy/DEPLOYMENT.md`) come before the Control Room's
  restart. Until then a role the page draws is one the module does not
  name. For example, a supply’s setpoint, drawn with `tolerance_by: current_tol`, has no
  tolerance and marks no `differs` (no `current_tol` role).
- **A screen schema change deploys in order**: the Control Room's env,
  then Canopy's image, then the first screen file that uses it in the
  configs repo. An older Canopy refuses a widget kind its copy of
  GEECS-Schemas lacks (`kind: group` in a preset's screen scope, #1306).
- **A HASO's two rows deploy last** (`template: haso_camera` on the camera's
  native entry, a `live_wavefront` panel row naming it as `camera`): every
  reader of either file is first rebuilt on a GEECS-Schemas with both
  families, since an older one refuses the whole file. A sensor without LIFT
  omits every `lift_` role in its panel row. The raw spots need the camera in
  `GEECS_CONTROL_ROOM_FRAME_RELAYS`, the maps this unit's `EPICS_CA_ADDR_LIST`
  to reach the wavefront's IOC.
- **A GRENOUILLE's row deploys last too** (`live_frog`, with `camera` and
  `beam_camera`), for the same reason: the configurator, Canopy, the archiver and
  the worker are first on a GEECS-Schemas with the family, the readers of analysis
  recipes on a GEECS-Analysis with `frog_quick`, and the live analysis runs an image
  built with it. Its instance's `sample.elements` hold `pulse_width_rms`,
  `main_peak_fwhm` and `spectral_fwhm`, the last shots' values, and it sets
  `saturation` (255 on an 8-bit camera) for the page's warning. Both cameras need their
  lines in `GEECS_CONTROL_ROOM_FRAME_RELAYS`, the curves this unit's
  `EPICS_CA_ADDR_LIST` to reach the analysis's IOC.
- **A loop row's `camera` and `analysis` deploy last**: every reader of
  `panel_devices.yaml` (Canopy, the archiver, the scan worker, the
  configurator, this server) is rebuilt on a GEECS-Schemas that knows the
  keys before the first row names one. An older reader refuses the whole
  file, not the row.

Check: `GET /healthz` → `{"status": "ok"}`. The home and the screens read the
configs share per request; Canopy's containers do not (restart `geecs-canopy`).
