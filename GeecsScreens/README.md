# GeecsScreens

Operator control screens for GEECS, written as Canopy Screen IR documents
and drawn by Canopy's screen runtime. This is the preferred route for a new
operator interface over PVs; the applications (scanner, portal, logbook)
stay FastAPI services. Canopy serves the built viewer at
`/canopy/screens/` once the bundle is mounted (the deploy recipe does not
mount it yet: `../GeecsCanopy/DEPLOYMENT.md`), and the Control Room's launcher
opens it there. Screen files
live in the configs repo, `<experiment>/screens/<name>.screen.json`.

Operator view: [`docs/web_services/screens.md`](../docs/web_services/screens.md).
Rules and layout: [CLAUDE.md](CLAUDE.md). Authoring, validation, fixtures and
the simulator: [AUTHORING.md](AUTHORING.md). Serving the bundle:
[GeecsCanopy/DEPLOYMENT.md](../GeecsCanopy/DEPLOYMENT.md) § "Optional
operator-screen bundle".

## Preview offline

From this directory (Node 24+, pnpm 11; `pnpm install --frozen-lockfile`):

- `pnpm preview examples/steering-s1.screen.json` opens a two-axis readout. Change the fixture to make one current stale or unknown.
- `pnpm preview examples/chicane.screen.json` opens the worked example for commands, moving geometry and missing position feedback.
- `pnpm preview examples/example.overview.json` lets you select either panel.

For site work, pass the path to the experiment's screen or overview in the
configs checkout; its offline fixture lives beside it.
