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
gate with pending bindings leaves those bindings unverified until Canopy checks its current roster on the live state poll.
The viewer lists absent names in the footer. A known device can still report unknown readings. A fixture is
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

Run `pnpm preview examples/example.overview.json`. The overview file lists
elements in beam order. Elements with a `screen` select the sibling screen
and fixture files by basename. Other elements show their position on the
beamline. The `initial` field selects the opening panel. A selection opens its panel or group below the rail. Group members keep their
drafts when the selected station changes. Leaving the group clears its drafts. Reloading
the same overview preserves the selected panel and fixture for editing. Use
`pnpm check examples/example.overview.json` to validate the manifest and
its child screens.

The example opens the same chicane and steering documents used by their standalone previews.

The live bundle also serves `transport.html`. It reads the site's adjacent `transport.overview.json` for
screen names and fetches the corresponding IR documents from the configured
experiment. Give elements the same optional `group` name to display their
panels together in beam order. Selecting another member highlights its card.

### Compose an assembly

An overview element may use `"assembly": "diagnostic-station"` in place of
`"screen"`. Use the assembly basename as the selection ID, including in `initial`.
The sibling file `diagnostic-station.assembly.json` lists its child screens in display order.

```json
{"title": "Diagnostic station", "components": ["position", "signal"]}
```

For offline preview, place each child's ordinary `.screen.json` and `.fixtures.json` beside the overview.
In offline fixtures, use unique lowercase, hyphen-separated child names. Other
assemblies can reference the same child. Each child renders its own fixture picker
and keeps its own simulated state. Reload restores the last selected child's fixture.
Run `pnpm check` and `pnpm preview` on the overview as usual.

In the live viewer the site supplies the assembly manifest beside
`transport.overview.json`. Its child names resolve through the configured
experiment's Canopy documents route, just like standalone panels. Use the exact
experiment screen names, including any uppercase letters or underscores. Each child
loads independently. If one document fails to load, its error names the child
and Retry reloads that child. Other panels keep their readings, drafts and
operator. Assembly manifests contain names only and use no display key.

### Moving illustrations

The [moving-drawing test document](tests/data/moving-drawing.screen.json) and its [fixtures](tests/data/moving-drawing.fixtures.json) show the syntax for rules, gates and simulated command echo.

A parent canvas can carry a moving assembly while a child rule adds local movement. Each illustration
selects a bundled asset by name. Its optional numeric intensity readback scales
opacity from zero to `fullScale`; a gate uses explicit numeric on and off values.
A missing or unexpected gating value displays an unknown state.

An offline fixture can declare an `echo` mapping from a command target to a numeric
readback to model an immediate response. Only an accepted preview command updates
that local value. Switching fixtures resets the simulation. Other fixtures retain
their supplied readbacks, including after a command.

### Categorical alarm readouts

A `geecs-readout` can give specific integer values a label under EPICS MAJOR
severity using `"majorLabels": {"3": "Position conflict"}`. Only a connected,
current sample can supply that label. Unmapped MAJOR values, INVALID and
disconnection show Unknown. Drawings and controls still treat the input as
unavailable. For an offline MAJOR case, use an unknown fixture channel with
`"majorValue": 3`; omit that field for missing feedback.

### Selectable regions

Place a `geecs-select` widget directly on the root canvas. Give it a descriptive
`label` and a `shows` array of top-level detail widget IDs. The first selector
starts active. Selecting another reveals its details, including any commands;
selection itself only changes the view. Selectors use fixed geometry.

Click empty canvas or press Escape to clear the selection. Escape returns keyboard focus to the selector. Clearing a selection unmounts its details and discards any unsent draft. A selector may set `actionGroup` to the device name. Its fixed-value buttons then use compact full-width slots, include the device in their accessible names, and share one latest-action reply.

For offline feedback that differs from the command value, a fixture case can
supply `responses` keyed by command target, then by canonical numeric value.
For example, `{"geecs://Slide/cmd":{"0":{"geecs://Slide/position":2}}}`
maps an accepted simulated command of 0 to position 2. Live feedback always
comes from the configured readback.

## When to make a component

Start with ordinary screen widgets. A stage with one position readback and one setpoint can use those widgets directly. Extract a component when several instances share behavior that future edits need to keep consistent. For example, every shutter card handles blade motion, selection, Insert/Retract commands, and feedback the same way. Each shutter declaration in the private site config supplies its orientation, placement, and device bindings. The reusable component is an authoring-time generator that emits ordinary Screen IR. See the [shutter generator](authoring/shutters.py) and its [regression test](tests/shutter-authoring.spec.mjs).

## Composing shutter cards

For a schematic with pneumatic shutters, run `python3 authoring/shutters.py SOURCE OUTPUT` from GeecsScreens. The two generated documents use the same preview, validation and live renderer as hand-authored IR. Add `--check` to compare the checked-in files byte for byte.

Edit a shutter by symbol in SOURCE/shutters.json. Each declaration supplies a title and caption, a card origin, the inserted blade origin, a beam orientation (horizontal-path or vertical-path), a glyph (blade or aperture), initial fixture values, and explicit command, state, expected, busy, timeout and mismatch bindings. For example, to add a second shutter along a horizontal beam, copy a horizontal-path declaration, assign a unique symbol and its six bindings, place the blade on the beam and place the card beside it. Reference its position as `@symbol.state` in the route formula. The component draws the blade and card, places Insert and Retract, and emits the diagnostic row. The generator sets `actionGroup` from the shutter title. In `shutter-layout.json`, set `buttonWidth`, `buttonGap`, and `bladeTravel` in pixels for the button width, space between buttons, and blade retraction distance.

The source schematic supplies ordinary screen widgets, formulas, the colDevice diagnostic header and a beamPaths list naming the full beam rectangles. Base fixtures supply cases and non-shutter channels. Cases with a responses map simulate shutter movement. Try both buttons in preview, inspect their feedback, then click empty canvas to deselect. Check the card and feedback against every beam in both shutter positions.

After building the preview runtime, run `node authoring/check-shutters.mjs SOURCE OUTPUT/name.screen.json EVIDENCE_DIR` with Chrome installed. This opens the offline preview, exercises both actions for each shutter, measures button spacing and beam clearance, and saves screenshots.

### Camera images

Place a `geecs-frame-viewer` with `camera` set to the registry name.
Set `orientation` to `geecs://<camera>/transform` to follow its live display
rotation and mirroring. A missing or unknown transform shows the sensor view.
The widget reads an overview directly from the host relay. An unknown name
or unavailable feed has a per-widget unavailable state. The offline preview
uses synthetic frames; a string orientation fixture such as `Rot90` exercises
rotation. Each widget has its own palette, intensity scale and black/white levels.
Wheel over a feature to zoom around the pointer, drag to pan, or double-click
to fit. Wheel over the toolbar or the surrounding panel to scroll the page.
The cursor reports oriented image coordinates and the overview bin’s
peak intensity. The Fit and zoom buttons also work from the keyboard.

During bundle staging, populate `frameRelays` in its runtime `config.json`
from the Control Room's configured registry map. On the host with site.env
loaded and the staged viewer config in the current directory, run:

```sh
jq --slurpfile map "$GEECS_CONTROL_ROOM_FRAME_RELAYS" '.frameRelays = $map[0]' \
  config.json > config.json.new && mv config.json.new config.json
```

Regenerate the staged config when the site changes the map. A bundle without
image widgets can omit this key.

### Optional overview camera

Set an overview element's `camera` to its camera device name. Selecting that
element follows its camera. The operator can pin a camera while navigating,
close the viewer, or reopen it. Omit the field on ordinary tuning panels.
Set `"camera": false` on a panel with its own viewers to hide the extra viewer
and remember the pin for the next panel. An overview with no cameras keeps
its original layout. Live cameras resolve through the staged relay map. The
viewer displays raw sensor orientation. With a viewer open, panels fit their
declared canvas widths, leaving the remaining space for the frame. Narrow
windows stack the controls and image vertically.
