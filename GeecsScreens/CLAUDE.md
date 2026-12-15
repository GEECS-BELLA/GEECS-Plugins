# GeecsScreens — Developer Context for Claude

GeecsScreens is the **preferred route for new operator interfaces**: PV and
control views with designed layouts, written as Canopy Screen IR 1.0
documents and drawn by Canopy's pinned screen runtime with GEECS widgets.
It does not replace the applications (scanner, portal, logbook,
configurator, interlocks): they stay FastAPI on GeecsWebTheme. The
Control Room's YAML screens (the control center, the steering magnets)
are expected to move here; until each is rewritten, the Control Room
draws it, and its home's launcher opens both formats (a YAML stem wins
over an IR stem of the same name). Operator view: the docs page
[`docs/web_services/screens.md`](../docs/web_services/screens.md); the
authoring commands: [AUTHORING.md](AUTHORING.md).

A Node/pnpm package (Node 24+, pnpm 11), not a Poetry one; nothing imports
it. Screen files live in the configs repo,
`<experiment>/screens/<name>.screen.json`, validated by GEECS-Schemas'
`screen_ir/pilot.schema.json` in both the preview's `pnpm check` and the
configs gate. The transport rail's manifests (`transport.overview.json`,
`<name>.assembly.json`) are not configs-repo files: they are installed beside
the served bundle (`transport.html`, `config.json`) and checked by `pnpm check`
alone (`overview.mjs`), never by the gate.

## Layout

```
preview.mjs, index.html, src/Preview.jsx   the offline preview: a screen or overview
                                           with in-memory fixtures beside it
operator.html, src/operator.jsx, src/live-*  the live viewer: config.json beside the
                                           bundle, the IR from the module's
                                           /geecs/v1/screens/{experiment}/documents/{name}
transport.html, src/transport.jsx          the live transport rail (overview + assemblies)
src/ScreenWidgets.jsx                      the GEECS widgets, shared by preview and live
check.mjs                                  `pnpm check`: the schema and widget profile
build-live.mjs                             `pnpm build`: the bundle Canopy serves at /screens
authoring/                                 the shutter-card generator and its check
sim/                                       the loopback simulator (sim/run.sh)
vendor/                                    the pinned runtime build inputs, one patch
tests/                                     Playwright (`pnpm test`)
```

## Rules

- **Live control reads come from Canopy** — Hare and the Formula Engine through the
  SDK clients, with one batch of the module's verdicts per refresh
  (`/geecs/v1/screens/{experiment}/state`). The bundle carries a display
  **read** key only.
- **One dispatch path**: `src/live-commands.mjs`, to the module's put
  route. A screen declares a logical target and an explicit command value
  or numeric draft; physical models, control decisions and device logic
  belong outside the drawing.
- **Public examples are synthetic**: logical device addresses and
  in-memory fixtures, never site device names.
- IR canvas widgets use their own colour properties; the preview shell
  uses GeecsWebTheme's tokens (a relative CSS import, no literal colours).
- `pnpm test` runs in CI (`operator-screens.yml`) and in `scripts/check.sh`;
  `sim/run.sh` is the loopback acceptance test of the built viewer.

Image widgets consume browser relay frames through GeecsWebTheme. Resolve their camera names with the site registry map in `config.json` (AUTHORING.md, “Camera images”).
