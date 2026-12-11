# GEECS operator screens

Build and preview a Canopy Screen IR document locally using fixture data.
Follow the [authoring guide](AUTHORING.md) to open and edit the chicane example.

To preview the selected S1 steering pair, run
`pnpm preview examples/steering-s1.screen.json` from this directory.
Switch the fixture to see one current go stale or unknown while the other
stays live. The panel uses two synthetic read-only current bindings.

![S1 design reference and offline screen side by side](examples/steering-s1-comparison.png)
