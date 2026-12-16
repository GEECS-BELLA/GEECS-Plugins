# Operator screens (GeecsScreens)

A control screen with a designed layout (a beamline schematic with its
magnets and slits, a gas-jet panel, a transport rail) is a **Screen IR**
document drawn in Canopy's screen viewer. GeecsScreens is the package
that draws them: Canopy's pinned screen runtime plus the GEECS widgets,
an offline preview, and the live bundle Canopy serves.

**GeecsScreens is the preferred route for a new operator interface that
watches and sets devices.** Workflows over records, files and queues (run
a scan, browse data, write the log, edit configs) stay applications; see
[Operator surfaces](index.md).

## What a screen is

A screen is one JSON file, `<experiment>/screens/<name>.screen.json`, in
the experiment's folder of the configs repository. It follows Canopy
Screen IR 1.0, narrowed by GEECS-Schemas' pilot profile
([`screen_ir/pilot.schema.json`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-Schemas/geecs_schemas/screen_ir/pilot.schema.json)):
widgets placed by pixel geometry, each reading or writing a device role by
a logical address (`geecs://<device>/<role>`), and named formulas that
can move a drawing with a readback. A screen holds no device logic: it
binds, draws and sends an explicit command; Canopy's GEECS module judges
and gates everything.

The transport rail adds two manifests, installed beside the served bundle
(`transport.html`, `config.json`), not in the configs repo:
`transport.overview.json` (the beamline's elements in beam order, each
opening its panel) and `<name>.assembly.json` files that group several
screens into one panel. `pnpm check` validates them; the configs gate does
not see them.

An element with a `camera` name opens its screen camera alongside the controls.
Use **Pin camera** to watch it while tuning another element. **Close** clears
the pin and dismisses the viewer until you reopen it. A panel with
`"camera": false` shows its own images and suspends the companion viewer.

## How it fits with Canopy and the Control Room

- **Canopy** ([GeecsCanopy](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/CLAUDE.md))
  serves each screen's validated document and a batch of device verdicts
  per refresh (`/geecs/v1/screens/<experiment>/…`), and live values from
  Hare. Every write a screen sends goes through the module's gated put
  route, the same one the Control Room uses: policy, allow list, hazard
  confirm, run lock, limits, journal. The viewer holds a read key only.
- Where the deployment mounts the built viewer (`GEECS_CANOPY_SCREENS_DIR`, not yet in the deploy recipe: `GeecsCanopy/DEPLOYMENT.md`), it is Canopy's `/screens/`; behind the front
  door that is `/canopy/screens/operator.html?screen=<name>`, and the
  rail is `/canopy/screens/transport.html`.
- The [Control Room](control_room.md) home launches both kinds of screen.
  A launcher stem with a `.screen.json` file opens in Canopy's viewer; a
  stem with a `.yaml` file opens the Control Room's own renderer. When
  both exist, the YAML file wins, so give a new IR screen a distinct
  stem. `links: [transport]` in `home.yaml` adds the rail.
- The Control Room's YAML screens (the control center, the steering
  magnets) are expected to move to Screen IR. The home, the launcher and
  the device pages stay in the Control Room.

## Authoring and preview

GeecsScreens is a Node package (Node 24+, pnpm), not a Poetry one. From
`GeecsScreens/`:

```sh
pnpm install --frozen-lockfile
pnpm preview examples/chicane.screen.json      # opens a loopback URL
pnpm check examples/chicane.screen.json        # validate against the profile
```

Each `name.screen.json` has a sibling `name.fixtures.json` that supplies
readbacks and command outcomes in memory, so a screen can be designed and
reviewed before the backend signal exists. Point `pnpm preview` at a
screen in your configs checkout for site work. Public examples use
synthetic device names; real screens live in the private configs repo.

`./sim/run.sh` builds the live bundle and the pinned Canopy image, creates
a synthetic experiment and drives the viewer in Chromium through the same
`/canopy/` prefix as a deployment, with Docker and no lab access.

The full guide (fixtures, transport overviews, assemblies, moving
drawings, the shutter generator) is
[`GeecsScreens/AUTHORING.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsScreens/AUTHORING.md);
deploying the bundle is
[`GeecsCanopy/DEPLOYMENT.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsCanopy/DEPLOYMENT.md)
("Optional operator-screen bundle", "Rehearse mixed-format launcher
changes").

## Putting a screen in front of operators

1. Write the screen and its fixtures; check and preview them.
2. Validate it against the experiment's device registries:
   `python -m geecs_configurator.validation --root . <path>.screen.json`
   in a configs checkout.
3. Commit it to the configs repo. The configs gate rechecks every IR
   screen of an experiment when `native_devices.yaml` or
   `panel_devices.yaml` changes: an unknown role, a wrong axis or a
   command on a read-only role is refused. A device in neither registry
   (a GEECS DB device) is not checked there: the module resolves it live,
   so a misspelt device name shows only in the viewer.
4. Open `/canopy/screens/operator.html?screen=<name>` directly and check
   the readbacks, then add the stem to `home.yaml`.

## What the Configurator does with them today

The [Configurator](configurator.md) edits the YAML screens and
`home.yaml` as forms. It does **not** edit Screen IR files: it gates them
(the registry checks above) but lists them in no form. Edit them as files
and preview them with GeecsScreens.

## Where to next

- [Authoring screens and policy](../geecs_canopy/authoring.md): the
  launcher, setups, the write policy and the YAML screen format.
- [Control Room](control_room.md): the home, device pages and writing.
- [`GeecsScreens/CLAUDE.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsScreens/CLAUDE.md)
  for developers.
