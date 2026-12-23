# GeecsWebTheme — Developer Context for Claude

The shared look of every GEECS web surface. Two layers: `theme.css` settles
**colour**, `kit.css` settles **everything else** — shell, containers,
status, controls, tables, pane states, overlays.

**Read this before building a new web surface.** The whole point of the
package is that the next surface inherits these answers instead of inventing
a fourth set; a surface that hand-rolls its own rail, chip or modal has
already lost the thing this package exists to protect.

**First question: an application or a control view?**

- **An application** — a workflow over records, files or queues (scans,
  the logbook, configs, interlock reports): a FastAPI service on this kit.
- **A control view** — live PVs with controls in a designed layout: a
  GeecsScreens screen (Canopy Screen IR) on Canopy, not a new FastAPI
  surface (`GeecsScreens/CLAUDE.md`). The one exception is the Control
  Room's device pages, one page per data shape drawn from the family files
  (`GeecsControlRoom/CLAUDE.md` § "The device pages"). A GeecsScreens screen borrows only
  `theme.css`'s tokens.

## Why the kit exists (do not re-litigate)

Before it, the Data Portal and the GeecsLogbook each answered the layout
questions separately, and disagreed on all of them: two rails (`17rem`
fixed vs `228px` sticky), **zero** lines of shared layout, **fifteen**
status class names for about five states, three overlay mechanisms — none a
real `<dialog>`, so the portal's modal had no focus trap and ignored `Esc`.
The forcing function was the third surface: the scanner (the web console) is
the one with the hardest requirements (live values, write actions, hazards,
keyboard), so it sets the vocabulary rather than inheriting a compromise.

## The rules

- **Surfaces style through tokens, never with a literal colour.** Enforced
  by `tests/test_no_literal_colours.py`, which walks *every* surface in the
  repo — not just this package. Adding a web surface means adding it to
  `_SURFACES` there.
- **`theme.css` is the single token authority.** `kit.css` consumes tokens
  and overrides them (the density blocks, `--shell-max`); it never
  introduces one. Pinned by `test_kit_defines_no_token_the_theme_does_not`.
- **Every kit rule is scoped to `.kit` on `<body>`.** Both adoption targets
  already use several of these class names, one load-bearingly — the
  portal's run page is `.pane{display:none}` / `.pane.on{display:block}`,
  its tab mechanism, which ties on specificity with an ungated `.pane`.
  Scoping also lets a surface convert one template at a time. Pinned by
  `test_kit_rules_are_scoped_to_the_kit_class`.
- **Vocabularies are constants, not strings you type.** `THEMES`,
  `DENSITIES`, `STATES`, `PANE_STATES` are exported from `__init__.py` and
  pinned to the CSS. A hand-typed `data-state="no_data"` matches no rule and
  still renders a plausible neutral chip — it survives review *and* the
  browser, which is why the pin runs both directions.
- **`kit.js` is optional.** Every rule works with scripts off; the script
  adds only the drawer, the dialog helper, the density control, the
  drawer picker and the toast. Do not make a *styled* component depend on it.
- **One drawer picker.** `GeecsKit.picker(opts)` is every "Add …" drawer
  that adds several things to a list — the scanner's devices and scan-log
  variables, the logbook's lookup columns: search, click to toggle,
  shift-click for a range, Select all shown / Clear, one Add for the lot,
  Enter adding the picks (or the one pickable row left), an optional
  `room()` it never selects past, `refresh()` that keeps the picks when the
  rows arrive late. A surface supplies the rows (`{name, sub, pickable}`)
  and what Add does — never its own selection code (three copies existed
  for a day; #1128). Pinned in `tests/test_kit_picker.py`, which runs the
  real `kit.js` under node; specimen on `kit.html`.
- **One one-line picker.** `.combo` (a button showing the pick) and
  `.combo-pop` (its `[popover]`: a filter box marked
  `data-combo-filter` over a list) are every single-pick list that
  would otherwise be a tall list box in a rail. The platform's popover
  opens and closes it (`popovertarget`, Esc, a click outside) with
  kit.js absent; kit.js places it under its button and opens it when the
  button is typed into. Specimen on `kit.html`; first surface, the
  portal's Plot pages (2026-11-03).
- **`theme-boot.js` is the one definition** of which themes and densities
  exist and what the defaults are. It loads in `<head>`, NOT deferred, so
  the palette and density are stamped before first paint. `theme.js` reads
  `window.GEECS_THEME` rather than carrying a copy, and the Python
  constants are pinned to it by test.
- **One operator name.** `theme-boot.js` also defines
  `window.GeecsOperator` (`get()` → the name or `""`, `set(name)`): the
  operator's name remembered in this browser under one key, so a name typed
  on one surface fills every other on the origin (behind the front door
  they are one origin; on their own ports each is still its own). It lives
  in the boot script, not `kit.js`, because that runs before every page
  script, deferred or inline. Every surface reads and writes the name only
  through it; what a write sends, and whether a name is required, stay the
  surface's own. Its `OLD_OPERATOR_KEYS` read-through copies a name from the
  per-surface keys it replaced while the shared key is unset. Pinned in
  `tests/test_operator_name.py`: the helper under node, no surface's
  `localStorage` call naming the shared or an old key, and every page that uses it loading the boot script undeferred.

- **One page switcher.** `{{ surface_menu() }}` (a global every
  `make_templates` environment carries) goes right after the brand in
  every top bar: a small chevron opening the list of GEECS pages from
  `GEECS_SURFACES` (`Label=URL;…`, a facility value in `site.env`). Every
  entry opens in a **new tab or window, never in place** (the owner's
  ruling, 2026-12-21: operators keep several pages open at once). The
  markup is the server's; `kit.js` only places the list and marks the
  page already open (`aria-current`). Unset renders nothing; an experiment
  instance sets its own list or none, and the logbook's share snapshot
  draws none. Pinned in `tests/test_surface_menu.py`, which also walks
  every surface's templates for a top bar without the call.

## Line plots are Plotly (the maintainer's ruling, 2026-11-05)

Every line plot on every GEECS surface (a trace, a lineout, a histogram, a
scalar plot) is **Plotly, drawn through `plot.js`**, the one template this
package derives from its tokens. Camera and MagSpec images use the canvas renderer in `frame-viewer.js`. Its
`PALETTES` is every camera viewer's one colour-map list (order, labels, and
`DEFAULT_PALETTE`, grey): a viewer fills its picker with `paletteOptions`
and keeps no list of its own. A new map goes in `MAPS` (or `STEPPED`, never
blended) and the Data Portal must offer it under the same name
(the Data Portal's `tests/test_viewer_palettes.py` holds the two together;
docs/web_services/camera_viewers.md is the reference).
Pass it decoded pixels. The caller owns relay leases, frame identity and freshness,
and supplies any overlays. Positive or signed floating-point samples use an
explicit intensity interval on the raster API. The histogram and automatic
levels helpers accept unsigned camera counts. Sensor overlays use the crop origin, orientation
and unbinned dimensions. Display levels and zoom stay in the browser.
Adoption: the Control Room's trace page draws through it (2026-11-05), and
the settables page's trends (2026-11-18); the
camera page's lineouts and histogram are still its own canvas drawing (owed:
onto `plot.js`, `decimate` moving here from `trace_rules.js` if the camera
needs it); the portal's figures are below.
The first **heatmap** through the template is the Control Room's wavefront
sensor page (its Wavefront and Intensity maps): the layout,
config and the colour bar's faces are the template's. **A map's colour
scale is `plot.js`'s** (`mapColours()` reads the tokens, `colourscale(diverging,
colours)` makes the stops: two hues about a neutral for a signed quantity,
the neutral up to a third for one from zero), for that heatmap and for the
HASO page's maps alike, never a copy. Those are drawn by `frame-viewer.js`
(a 680 × 504 map: about 14 ms to raster and draw, against 210 to 260 ms as
a Plotly heatmap), the scale painted into its table; their line plots are
Plotly's, as every line plot.

- **One vendored bundle**, `static/plotly-cartesian-<version>.min.js`
  (MIT, the version in the file name): the official `cartesian` dist bundle
  (scatter, bar, histogram, heatmap, box, contour; no WebGL, so no
  `scattergl`: a page decimates a long trace to two points per pixel column
  instead, as the trace page does). Lab hosts have no internet: never a CDN,
  never fetched at build or run time. Upgrading it renames the file and
  every template reference in one commit;
  `tests/test_plot_js.py::test_every_page_names_the_bundle_the_theme_vendors`
  fails on a page left behind. A static file, so the package's "no Python
  runtime dependency" stays true.
- **`plot.js`** (`window.GeecsPlot`): `layout(over)` and `config(over)` are
  the template with a page's keys merged over it; `watch(host)` repaints a
  drawn plot on the `geecs:theme` event `theme.js` dispatches
  (`Plotly.relayout` of the colour and face leaves only, so a repaint never
  undoes the viewer's zoom); `axisFormat(units)` is the SI-prefix rule
  below as one function. Trace *i* takes `--trace-((i mod n)+1)`
  through the layout's `colorway`, so a page sets no line colour; the
  modebar is PNG export, zoom, pan, zoom in/out, autoscale, reset; a
  double-click resets, a legend click toggles a trace, no Plotly logo, the
  kit's faces. Pinned in `tests/test_plot_js.py` under node: every colour
  and face in the template a token (a sentinel reader), the trace mapping,
  every token it reads defined in every palette, the repaint.
- **A page owns its data and axes only**: titles with the unit as the
  family names it, `yaxis.type`, `uirevision` to keep the viewer's zoom
  across live updates. SI prefixes on ticks belong on base SI units only
  (`exponentformat: "SI"` for s, V, A, Hz, m, W); every other unit is
  plain (a wavelength axis of 1200 nm never reads "1.2k"): take it from
  `GeecsPlot.axisFormat(units)`, never a copy.
- The Data Portal's figures are server-authored (plotly.py, `$tok:`
  sentinels resolved in the page) and load this bundle from its `/theme`
  mount; moving them onto `plot.js` is the portal's own change, not done.

## Forms drawn from a schema: `form.js`

Every editor of a GEECS-Schemas document draws with **`form.js`**
(`window.GeecsForm`), the one copy, as `plot.js` is for plots: a JSON
Schema with the `tier` annotations in, kit controls out (`.field`,
`details.fold`, a `.panel` per list or map item, folded to its header and a
gist until opened, its body drawn only then), the edited document and its diff
back. `mount(host, {schema, value, readOnly, onChange, help, suggest})`; `diff(before,
after, schema)` gives every change at a field's path (a reordered list
included) with the strictest tier on that path, and the strictest overall,
which decides what a save does. The kit styles its two marks, `.tier` and
`[data-changed="true"]`. A host never re-implements the rules; a service
that diffs on its side (the configurator, whose diff a save trusts) holds
its diff to this one by test. Pinned in
`tests/test_form_js.py` under node.

A field's description is drawn under it unless the host passes **`help`**,
an element of its own that shows the focused or clicked one's instead: a
page with a column beside the form gives a `.panel`'s `.form-help` body, a
drawer a `.form-help.foot` at its foot. Every description stays tied to its
control (`aria-describedby`); errors, marks and anything short and live stay
at the field. A read-only form keeps every description under its field and
hides `help`, and a fixed (`const`) field keeps its own: a disabled control
takes no focus.

A list of more than ten folded items has a **Find** box over their names and
gists. It hides items, never one that is edited, invalid or in error, and
changes nothing in the document.

How a document is laid out is read from **`x-` hints in the schema**, never
from a per-kind renderer: `x-sections` (closed folds with a one-line gist),
`x-ndim-from` and each variant's `x-ndim` (only the variants that fit the
document's frames are offered), `x-docs` and `x-scalars` (a variant's
reference link and its scalars' meanings), `x-axes` (one named row per
axis), `x-suggest` (a datalist), `x-form-note` (why the form is plainer).
What a page knows and no schema can say (the devices of an experiment) it
gives through `suggest(path, doc)`: a field's offered words and a hint
line, which follow the other fields; `form.js` itself knows no device.
`form.js`'s docstring is their contract. A kind's layout is whoever serves
its schema: the analysis core stamps the registry's (`x-ndim`, `x-docs`,
`x-scalars`, `x-axes`), the configurator its pages' (`form_hints.py`).
The old analysis config editor (ScanAnalysis' `editor.js`, deleted by
#1339) was a second form engine with the recipe's layout hard-coded; its
affordances live here now, as hints any kind can use.

## Adoption status (owner rulings 2026-09-13; table current 2026-12-13)

Theme = paint (tokens, palettes, picker); kit = furniture (shell,
containers, status words, controls, overlay ladder). A surface can be on
the theme without being on the kit.

| Surface | Theme | Kit | Glue (`geecs_web_theme.web`) |
|---|---|---|---|
| GeecsLogbook | yes | yes | yes (0.10.0) |
| GeecsScanner (web console, its branch) | yes | yes | yes |
| GEECS-DataPortal | yes | yes (2026-10-28, every page at once; its own rules in `static/portal.css`) | yes (the middleware copy and its `root` processor removed in the same change) |
| GeecsControlRoom | yes | yes | yes |
| GeecsConfigurator | yes | yes | yes |
| GEECS-Interlocks (its page) | yes | yes | yes |
| GeecsScreens | the preview shell only (a relative CSS import) | no | n/a (served by Canopy) |

**The portal went onto the kit on 2026-10-28**, ahead of the owner's
ruling that it go LAST, once HTU is quiet, as the kit's acceptance test:
the author overrode it to fold GeecsPlotter into the portal (deleted
2026-10-29, its pages now the portal's `/plot`; the overrides are listed
in the portal's `CLAUDE.md` for the maintainer to confirm at the
promotion to `master`). The adoption still grew the kit as that ruling
intended: `.tabs` and `.toast` (`GeecsKit.toast`) came from the portal's
run page, each with a specimen on `kit.html`. The run page's embedded
configurator drawer draws on the page's own kit.

## The FastAPI glue and the template guards

`geecs_web_theme.web` (the `web` extra) is the one copy of what every
FastAPI surface needs around the theme: `ForwardedPrefixMiddleware`,
`clean_prefix`, `root_of`, `mount_theme`, `make_templates`, and
`RevalidatingStaticFiles` (every `/static` and `/theme` answer says
`Cache-Control: no-cache` — the ETag makes an unchanged file a 304; without
it a browser kept an old stylesheet after a deploy and ran the new script
against it). The portal,
the logbook, the scanner and the analysis config editor each carried a
copy and drifted (three mechanisms for `root`, one surface with none). **A new surface imports these; it does not copy
them.** `geecs_web_theme.testing` is the same for the template guards —
`bare_url_for_calls`, `unknown_data_states`, `inline_scripts` +
`javascript_syntax_error` — so a surface's `tests/test_page.py` is three
one-line tests over its templates. Both modules are exercised by
`tests/test_web.py` and `tests/test_testing.py`.

## The overlay ladder

The rule for what happens when someone clicks a thing. **Take the lowest
rung that fits.** The decider: *can the user lose work by pressing Esc?* If
yes it is a route, whatever it looks like.

| Rung | Component | Use it when |
|---|---|---|
| 0 | `details.disc` | The detail belongs to one row and the reader is still scanning. Native `<details>` — keyboard, no-JS and find-in-page all work. Tracking open state in JS means you are on the wrong rung. |
| 1 | `.inspector` | The user steps through many items and compares them. The selection belongs in the URL; if the link cannot carry it, it is not finished. |
| 2 | `.drawer` | A focused sub-task on the object already on screen. Never opens another drawer, never holds a destructive confirm, must survive `Esc` without losing typing. |
| 3 | `<dialog>` | A question that must be answered before anything else proceeds. Real `showModal()` — that is where the focus trap, `Esc` and the inert background come from. One question, at most two buttons, no scrolling, no form — except that a confirmation may hold the one input it confirms (the scanner's scan title before Start). Focus never lands on the destructive button. |
| 4 | a route | Long enough that someone will link to it, reload it, or return tomorrow. Needs no CSS, which is the point. |

## Containers, by role

Border, fill, radius and shadow each say *separate object*; spending all
four on every block is why dense screens go flat.

- `.panel` — a thing with an identity and its own state (a device, a scan, a
  queue): border, header, shadow. Its header's eyebrow is the **title**,
  one step up from the eyebrows inside (the UI face, heavier, ink), so the
  card and a section in it never wear the same label.
- `.group` — controls belonging to the panel around them. **No edges.**
  `details.fold` is a group that closes: the eyebrow is its `<summary>`,
  open in the markup, no script tracking the state.
- `.well` — recessed fill, no border: output the reader did not write (a log
  tail, YAML, a repro snippet).

## `.picklist`

A vertical list of selectable things — the rail's navigation, the
inspector's item list, the drawer picker's rows (`.sub` is a row's quiet
right-aligned note: "in the table", "in 6 of 7 scans"). It is a
**named component, not a location**: the first cut styled `.rail nav`,
which left the inspector on the reference page rendering native browser
buttons and guaranteed a third use would need a third rule. Mark the
current item with `aria-current="page"` (navigation) or
`aria-pressed="true"` (selection); the state is the accessibility
attribute, never a class.

## Status and pane states

`queued · running · paused · ok · degraded · failed · unknown`, plus `agent` — not a
severity but *who wrote this*, because the logbook already separates what an
analyzer wrote from what a person wrote and the scanner will want the same
for agent-submitted actions. Colour is never the only carrier: every chip is
a dot **and** a word. One accepted dense variant, the Control Room camera
page's compact rail (GeecsControlRoom/CLAUDE.md): no dot, the word kept for a
screen reader, and a value's label struck through while it is not live, the
words in its tooltip. The strike carries the state without colour, so the rule
holds; a second surface wanting it should make it a kit class first.

Every pane owes five states: `loading · empty · error · stale · denied`.
`stale` is the one that matters for hardware — a live number that silently
stops updating is worse than no number, so any live value carries its own
age and the surface says so past a threshold rather than continuing to look
confident. `.live` is that doctrine as a component (0.3.0): label, value,
age, and `data-age="stale"` set by the surface — the attribute's one value;
a fresh reading carries none. `paused` joined the status words with the
scanner — a run holding between steps is neither running nor degraded (the
Qt console had an amber pill for it; the kit had no word); it takes the warn
wash and does not pulse. `denied` has a rule of
its own, a dashed edge on the recessed ground: not an alarm, a door someone
else is holding.

## Live controls

What a surface that writes and watches needs, found by building the
scanner's mock and written in the kit's own idiom: `.meter` (determinate,
two-ended label, `data-state` colours the fill by state), `.field`
validation (`aria-invalid="true"` on the control colours it and shows the
`.err` slot that follows it — the accessibility attribute is the state, as
with `.picklist`; the `.hint` stays because it carries the unit; `.req` marks
required; disabled inputs are styled), `.chip.lg`
for the one state a room watches, `.tscroll.sticky` for a live table, and
`dialog.ack` — rung 3 widened exactly once, to admit a list of tickable
preflight questions under one decision. Anything further is its own small
PR against `kit.html`, not an inline style in a surface.

## The reference page

`kit.html` is a static file beside the stylesheets, so any host mounting
`static_dir()` already serves it (`/theme/kit.html` on the portal). Every
component in the real theme, at whichever palette and density. **Look there
before adding a component**, and change it in the same commit when you add
one — `test_kit_reference_page_assets_all_exist` pins its assets, and it is
the page people will copy from.

## The guards read CSS through a parser

`tests/test_no_literal_colours.py` and the CSS helpers in
`geecs_web_theme.testing` (`colour_literals`, `referenced_tokens`,
`defined_tokens`, `styled_classes`, `attribute_selector_values`,
`rule_selectors`, `html_style_sources`, `js_colour_literals`,
`classes_used`) read stylesheets through **tinycss2** and HTML through the
standard library's parser. Comments, `@media` blocks, nested braces and
quoted strings are structure by the time a check looks at them, so a check
reads like the rule it enforces. **Never add a regex CSS scanner** — six of
them had silent holes across three review rounds, and each hole passed
green. If a new check needs to see CSS, add a helper on `css_rules()` and
prove it bites by breaking a real file first.

What is pinned: no literal colours; every referenced token defined and
every palette complete; the kit introduces no token; the four vocabularies
agree across Python, `theme-boot.js` and the CSS; every kit rule scoped to
`.kit`; the reference page shows only what the kit styles. Deleted on
purpose: the `[hidden]` ordering check and the per-component specimen list.

Remaining edges:

- The `web` and `testing` extras are separate on purpose: a consumer's
  test suite takes `testing` (tinycss2) only if it uses a CSS helper. A
  package that already takes the theme at runtime with `web` re-declares
  the same path dependency in its dev group with `extras = ["testing"]`
  (the logbook does; Poetry merges the groups and installs tinycss2 for
  dev only). The HTML guards need nothing; the version floor has one
  owner, this extra.
- Adding a spacing token means adding it to `_DENSITY_TOKENS` in the test,
  or the density block that forgot it will not fail.
- `js_colour_literals` judges string literals only: a colour built by
  concatenation is not seen. Scripts read colours through
  `getPropertyValue("--x")`, which is what the token check looks for.

A fold may use `data-hue="1"` through `"5"` for wayfinding. Group hues carry no status or plot-series meaning. The kit owns the tint, edge and heading colours.
