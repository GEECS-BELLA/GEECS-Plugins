# GeecsCanopy

SLAC's [Canopy](https://github.com/slaclab/canopy) as the GEECS display
backend, run unpatched in an image pinned by digest: live PVs over
WebSocket (Hare), snapshots (Squirrel), trend history (Vole), formulas
(Formula Engine), archiver reads (Mole) and a PV directory (Raccoon). This
package is the GEECS-shaped part around it:

- **The deploy recipe** (`deploy/`): the derived image, the compose
  template, the `geecs-canopy` unit.
- **The directory adapter** (`directory.py`, `native.py`, and the
  transitional `gateway.py` for LabVIEW devices from the GEECS DB).
- **The GEECS device module at `/geecs`** (`module.py`, `routes.py`): the
  one write path for every operator surface (policy, allow list, hazard
  confirm, run lock, bounds, journal), setups, presets over Squirrel, and
  the Screen IR document and state routes.
- **The operator-screen bundle**, optionally served at `/screens`: the
  GeecsScreens viewer.

New control screens: [GeecsScreens](../GeecsScreens/README.md). The Control
Room's YAML screens and device pages: [Authoring screens and
policy](../docs/geecs_canopy/authoring.md). `DEPLOYMENT.md` is the runbook
and the module's route table; `CLAUDE.md` holds the layout and the rules.
