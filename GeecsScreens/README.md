# GEECS operator screens

Build and preview a Canopy Screen IR document locally using fixture data.
Follow the [authoring guide](AUTHORING.md) to open and edit the chicane example.

To preview the selected S1 steering pair, run
`pnpm preview examples/steering-s1.screen.json` from this directory.
Switch the fixture to see one current go stale or unknown while the other
stays live. The panel uses two synthetic read-only current bindings.

![S1 design reference and offline screen side by side](examples/steering-s1-comparison.png)

## Dense motor setpoints

Run `pnpm preview examples/transport-motors.screen.json` for the ten axes
in the Control Center's **148 TRA Motors** section. The blank input is a
draft. **Now** is the fixture's position and **Last set** is its setpoint.
With **Command refused** selected, enter a draft on any axis and press
**Set** to see its local outcome. The offline preview keeps the draft
and leaves both readings unchanged.

![Original 148 TRA Motors section and offline panel at the same scale](examples/transport-motors-comparison.png)
