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
jaws retain their reference positions. The viewport scrolls when the authored
canvas is wider than the window. Initial dependency installation needs network
access. The preview itself uses local files.

## Edit the example

Edit the JSON directly. A widget's `geometry` gives its position and dimensions
in pixels. Change a label's position, save the document, and the preview reloads.
This first example is a compact 872 × 392 drawing. It makes no assumption about
the size of an operator's display.

Each screen `name.screen.json` has a sibling `name.fixtures.json`. Each fixture
has a name and a `channels` object. Its keys are the addresses used in readouts
and formula bindings. Rename a binding in the screen and in **each** fixture.
For example:

```json
"geecs://InnerSupply/current": {"value": 1.25, "units": "A", "precision": 2}
```

Use synthetic device identities in public examples. Real screen content belongs
in the private configs repository. Specify units and precision in the fixture,
as the device view will supply them for an operator screen.

The initial preview supports these types and props:

| IR type | Props |
|---|---|
| `absolute-canvas` | `backgroundColor` |
| `text-label` | `text`, `fontSize`, `foregroundColor` |
| `rectangle` | `fill`, `fillColor`, `lineColor`, `lineWidth`, `cornerRadius` |
| `pv-label` | `pv`, `fontSize` |

A geometry rule targets `x`, `y`, `width`, or `height` and references a named
scalar formula. Use the formula to translate a physical readback into pixels.
The chicane example binds each jaw to its own position. The horizontal line
marks the beamline axis. This drawing does not predict beam transmission.

## Verify a change

```sh
pnpm exec playwright install chromium
pnpm test
```

The browser test opens the example using the pinned renderer, selects the
fixtures and checks the readback text, jaw geometry and request destinations.
Opening an invalid screen reports the validation error.

## Upstream source

`vendor/` carries the runtime and widget build inputs and the license from
[slaclab/canopy-screen-runtime at fe317d2](https://github.com/slaclab/canopy-screen-runtime/tree/fe317d2b0806e7f2cb56362f45cb129921d3a9b8).
The preview uses those packages unchanged. Their build configs resolve the
shared TypeScript config two levels above each package. Keep that layout when
updating the pin. The package lock pins the published client, React bindings
and Screen IR packages. Include `vendor/LICENSE.md` with any distribution.
