# Preview an operator screen

The chicane example is an editable Canopy Screen IR 1.0 document. Its sibling
fixture file supplies numeric samples in memory. Run from `GeecsScreens/` with
Node 24 or later and pnpm 11.1.1:

```sh
pnpm install --frozen-lockfile
pnpm preview examples/chicane.screen.json
```

Open the printed loopback URL. Choose **High jaw advanced** to move the upper
jaw. Choose **Inner current changed** to change the supply readback while both
jaw edges stay in place. The viewport scrolls when the authored
canvas is wider than the window. Initial dependency installation needs network
access. The preview itself uses local files.

## Edit the example

Edit the JSON directly. A widget's `geometry` gives its position and dimensions
in pixels. Change a label's position, save the document, and the preview reloads.
The chicane targets a 1440 × 1100 viewport. Its 1384 × 916 canvas leaves
room for the fixture picker and command outcome. The layout uses 16 px
panel gutters, 12–14 px captions, 18–29 px readbacks and a 52 px primary value.

Each screen `name.screen.json` has a sibling `name.fixtures.json`. A fixture document can be a flat list or a shared `channels` object with
a `targets` list and named `cases`. Each case replaces the samples it lists
and can override the available targets. Its keys are the addresses used in readouts
and formula bindings. Rename a read binding in the screen, base channels and case overrides.
Rename a write binding in the screen and target catalog, including overrides.
Flat fixture lists declare available targets per case. Drawings without controls
need only their channels.
For example:

```json
"geecs://InnerSupply/current": {"value": 1.25, "units": "A", "precision": 2}
```

Use synthetic device identities in public examples. Real screen content belongs
in the private configs repository. Specify units and precision in the fixture,
as the device view will supply them for an operator screen.

The preview and the configs gate use the same [pilot widget profile](../GEECS-Schemas/geecs_schemas/screen_ir/pilot.schema.json).

A geometry rule targets `x`, `y`, `width`, or `height` and references a named
scalar formula. Use the formula to translate a physical readback into pixels.
The chicane scales the current into a beam deflection and each referenced edge estimate into a jaw location. Each scaled-path vertex is a triple of x, y and pixels per readback unit.
The downstream segment uses a separate transmission indicator. Selecting
**High jaw advanced** supplies a step count, an estimated edge and an intercepted
beam. **Drawing unknown** replaces the driven geometry with hatching.

A numeric set uses a target and a readback. Presets fill its draft. Enter
or Set submits it. A command button sends its explicit numeric value once
per activation. Choose **Command refused**, **Dispatched** or **Response
lost**, then activate a control to see its outcome. **Target unavailable**
disables controls. Stale and unknown samples carry their state at the
readout. Command replies are simulated in memory. Selecting a fixture
changes the readbacks and clears the previous fixture's commands and drafts.
A dispatched numeric submission clears its draft. A request in flight or
a lost response locks that target. After an acknowledged dispatch, a new
deliberate command can still Stop a device that shares its Start target. A separate Stop target remains
available after an uncertain move. An explicit-value command can omit a
readback when the command is independent of that reading, as with Stop when
the step count is unknown. Target availability still applies. The preview never retries a command.

## Authoring when a backend signal is missing

For each value in a mockup, identify its source, units and reference. In the
chicane example, the motion backend reports counted steps per jaw. Relative moves use steps. Placing
a jaw edge on the schematic requires a physical reference and a position
estimate in µm. A counter reading of zero does not establish that reference.

The chicane models the proposed signals with synthetic `estimatedEdge` and
`referenced` bindings for each jaw. Its path maps the illustrative edge
coordinate to pixels only while that jaw is referenced. Choose **Unreferenced
jaws**: the counters and relative move controls remain usable, each jaw is
labelled **Unreferenced**, and hatching marks the region of uncertain geometry.
Use `knownWhen` to require a valid position for a path and `visibleWhen`
when an absent path is meaningful, as with an intercepted beam. The transmission
indicator has its own fixture signal independent of the jaw estimates.

Use fixtures to demonstrate both the intended display and what the operator
can use before a signal exists. Track the missing signal with the backend
owner. Reference entry, calibration and validity across restarts belong in
that work. The example's estimated edges are fixture data.

## Verify a change

```sh
pnpm check examples/chicane.screen.json
pnpm exec playwright install chromium
pnpm test
```

The browser test opens the example using the pinned renderer, selects the
fixtures and checks the readback text, jaw geometry and request destinations.
Opening an invalid screen reports the validation error.

The local check uses the sibling fixture file to resolve reads and commands.
In a configs checkout, validate a screen against its experiment's native and
panel device files with the existing configs validator:

```sh
python -m geecs_configurator.validation --root . scanner_configs/experiments/Example/screens/power.screen.json
```

The gate rechecks an experiment's IR screens when either registry changes.
It rejects an unknown role on a registered device, a wrong axis, and a
command targeting a read-only role. Devices outside both registries are
reported for resolution against the module's live DB roster. This includes
misspelled names and devices removed from a registry. Passing the offline
gate with pending bindings leaves those bindings unverified. A fixture is
never consulted by this gate.

## Upstream source

`vendor/` carries the runtime and widget build inputs and the license from
[slaclab/canopy-screen-runtime at fe317d2](https://github.com/slaclab/canopy-screen-runtime/tree/fe317d2b0806e7f2cb56362f45cb129921d3a9b8).
The runtime's irMap.ts passes unrecognized geecs-prefixed types to the widget
registry. This is the only vendor patch. The offline widgets live in src/ScreenWidgets.jsx. Their build configs resolve the
shared TypeScript config two levels above each package. Keep that layout when
updating the pin and reapply the registry pass-through before running the browser tests. The package lock pins the published client, React bindings
and Screen IR packages. Include `vendor/LICENSE.md` with any distribution.

## Live simulator

After installing the preview dependencies and Playwright Chromium, run
`./sim/run.sh` from GeecsScreens with local Docker and Python 3 available.
The script builds the live bundle and the pinned Canopy image, creates a
synthetic experiment, and exercises Chromium through the existing `/canopy/` front-door prefix. CA uses loopback inside an isolated
network. The command driver checks the experiment and synthetic prefix before
issuing its test commands.

The dense screen has four PVs per device. The load test opens one screen,
ten identical screens, reloads them together and opens ten screens whose 20-device sets partially
overlap. After measuring native Chromium delivery, it intercepts and drops
all ten Hare sockets to check automatic recovery. It checks broker subscriptions and backend
monitors, counts module requests, and reports the age of an IOC timestamp when
Chromium updates the corresponding readout. An extra read key and a lab
configs checkout are unnecessary.

The live entry point is `/canopy/screens/operator.html?screen=<name>`. The bundle
directory contains a runtime `config.json` with `base` (Canopy's browser
path), `experiment`, and `readKey` (a display key with read access). The display key is accessible wherever this bundle is served. Build with `pnpm build`; package a
separate config for each environment. An operator enters their name to
enable resolved targets. Relative jaw moves remain unavailable on the sim:
the motor family provides separate tweak-size and direction commands. Stop
and the counted-step readbacks use the motor roles.

## Compose an offline transport overview

Run `pnpm preview examples/transport.overview.json`. The overview file lists
elements in beam order. Elements with a `screen` select the sibling screen
and fixture files by basename. Other elements show their position on the
beamline. The `initial` field selects the opening panel. A selection opens its panel or group below the rail. Group members keep their
drafts when the selected station changes. Leaving the group clears its drafts. Reloading
the same overview preserves the selected panel and fixture for editing. Use
`pnpm check examples/transport.overview.json` to validate the manifest and
its child screens.

S2 through S4 are independently editable copies of the S1 layout. Each
copy uses its own synthetic horizontal and vertical device bindings and
fixture samples. The chicane is the same document used by its standalone
preview.

The live bundle also serves `transport.html`. It reads the site's adjacent `transport.overview.json` for
screen names and fetches the corresponding IR documents from the configured
experiment. Give elements the same optional `group` name to display their
panels together in beam order. Selecting another member highlights its card.

### Moving illustrations

The gas-jet example positions packaged illustrations with ordinary geometry rules.
The Y/Z stage translates a group containing the nozzle, plume and blade. Blade travel adds a local displacement inside that group. X is along the line of sight. Each illustration
selects a bundled asset by name. Its optional numeric intensity readback scales
opacity from zero to `fullScale`; a gate uses explicit numeric on and off values.
A missing or unexpected gating value displays an unknown state.

An offline fixture can declare an `echo` mapping from a command target to a numeric
readback to model an immediate response. Only an accepted preview command updates
that local value. Switching fixtures resets the simulation. Other fixtures retain
their supplied readbacks, including after a command.

The laser path marks a fixed reference. The beam overlay requires an explicit
presence readback at the interaction point. Energy mode is separate; a known
mode can coexist with unknown presence. Both signals in the gas-jet example are
synthetic placeholders for backend composites. The mode's mJ and J labels name
nominal settings. Pulse-resolved energy would require its own measurement.

At a blade reading of −18 mm the projected tip is centered on the 3 mm nozzle face. At −16.5 mm it reaches the right edge. Travel along the face is linear between these landmarks. The nominal jet geometry uses 12 pixels per millimeter before travel compression. The blade underside and nozzle opening are parallel at 22° to the laser, with a nominal perpendicular clearance of approximately 1 mm.
