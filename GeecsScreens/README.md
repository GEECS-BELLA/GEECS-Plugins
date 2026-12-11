# GEECS operator screens

Run these commands from this directory to preview public examples with synthetic data.

- `pnpm preview examples/steering-s1.screen.json` opens a two-axis readout. Change the fixture to make one current stale or unknown.
- `pnpm preview examples/chicane.screen.json` opens the worked example for commands, moving geometry and missing position feedback.
- `pnpm preview examples/example.overview.json` lets you select either panel.

For site work, pass the path to the experiment's screen or overview in the configs checkout. Offline screen fixtures live beside their corresponding screen. See the [authoring guide](AUTHORING.md) for validation, fixture conventions and simulator checks.
