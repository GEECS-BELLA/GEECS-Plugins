# Configure and run analysis

A **recipe** says how to analyze one device's data: which files to read, an
ordered list of processing steps, one measure that turns each processed frame
into scalars, and the summary figures to draw for the scan. This page walks
the usual loop in the Data Portal: open a recorded shot, build or edit a
recipe while previewing it, then run it on the whole scan. Every step has a
Python equivalent; the
[analysis without the portal](../analysis/examples/analysis_without_the_portal.ipynb)
notebook does the same loop on a real scan.

The portal needs its `analysis` extra, a configured configs repository, and
readable scan data. Analysis reads scans; it never creates a scan folder.

For what each step, measure, summary and scalar means, with worked figures,
see the [recipe reference](../sites/analysis_recipes/index.html).
Recipes run on the [analysis core](../analysis/core.md) (GEECS-Analysis); the
same file can also run live, on every frame of a device's stream.

## 1. Open a recorded shot

In the portal, pick a day and a scan and open the camera or trace you want to
analyze. On the Analysis tab a recipe's **edit** opens it in the configurator's editor, with that shot as its
preview input. See the [Data Portal guide](../web_services/data_portal.md) for
finding your way around, and [Getting started](getting_started.md) for the
path settings.

## 2. Build the recipe while previewing it

Recipes live under `scan_analysis_configs/analyzers/` in the configs
repository, one YAML file per recipe. A camera recipe looks like this:

```yaml
schema_version: 3
device: UC_ALineEBeam3          # the data folder under scans/ScanNNN/
input:
  kind: camera                  # or line, for traces
  format: device_hdf5           # the camera writes one HDF5 stack per scan
steps:                          # run in order; each sees the previous output
- step: background_constant
  level: 100
- step: roi
  bounds: [[0, 950], [20, 1000]]  # (y, x), half-open pixel indices
- step: zero_below
  level: 0
measure:
  kind: beam                    # 18 scalars: centroids, widths, peaks
summaries:
- kind: image_grid              # one panel per bin
- kind: average
```

The editor builds this form for you from the analysis core's own vocabulary (every step and measure, each parameter with its help); what each one means, with worked figures, is in the
[recipe reference](../sites/analysis_recipes/index.html). Change a field, pick the shot, then **Preview**
to draw the **unsaved** recipe on it, as a run draws it, and each summary over the first shots; preview writes nothing.
Type your name and **Save**: the portal checks the recipe first (it must bind to the analysis core, its file name unique in the analyzers tree), then the configurator commits it under your name.
A refusal is drawn at the field and nothing is saved. A conflict on
save means someone else changed the file; reload and reconcile.

Things to check in the preview:

- **Is the measure describing the beam?** A saturated spot at the frame edge
  or a bright background can dominate a projection. `x_peak_location` at the
  frame edge, or a width close to the frame size, are the usual signs. Crop
  with `roi` and raise the background level until the overlays sit on the
  beam.
- **Is the input format right?** Cameras that save a stack per scan need
  `input.format: device_hdf5`; without it the run looks for per-shot files and
  reports "No file found for shot N".
- **Does the camera's crop move?** With `input.sensor_offset: true` (stacks
  only) each scan's frames are placed where the camera's crop put them on the
  sensor, as the stack records it: write the `roi` in `units: axis`, sensor
  pixels, and one recipe stays right whatever crop a scan was taken with.
  Only the steps that keep sensor coordinates are allowed with it (levels,
  clips, `gaussian`, `median`, `object_filter`, and `roi` and
  `circular_mask` in `units: axis`) and only the measures that read the
  frame's coordinates (`magspec_columns`, `none`); a view that cannot read
  the scan's stack refuses it. Keep the crop's edges clear of the region you
  measure: a filter near the edge sees the edge, as on any crop.
- **Does the trace need joining?** A spectrometer split across cameras uses
  `input.siblings` to join them into one trace before the steps run, and
  `input.stitch_at` (one cut per sibling, in the files' own x before `x_scale`, the segments listed from low x
  to high) to keep one camera where two overlap instead of interleaving both.
- **Is the input an earlier analysis's output?** Per-shot images or lineouts
  another analysis wrote under `analysis/ScanNNN/<folder>/` (for example
  `Scan075_py-magspec-interpSpec_005.txt`) are read by setting
  `input.folder: analysis:<folder>`, or `analysis:<folder>/<series>` when the
  folder holds several series. In the new-recipe form, type that name in the
  device box. The device stays a plain name of your own: it names the
  columns and the folder the run writes. A shot that analysis did not write
  is skipped, so run (or rerun) the recipe after that analysis has finished
  writing its files. Such an input can be joined too: every `input.siblings`
  entry is then an `analysis:` name as well. The FROG and spectrometer
  recipes write such tables: a `frog_spectral_phase` recipe reads
  `analysis:<output>-spectrum`.

## 3. Run it on the scan

Save the recipe, return to the scan's **Analysis** tab, pick the recipe, and
run it. The run uses the saved file. It writes figures and per-shot products
under the day's `analysis/ScanNNN/` folder and adds the scalars to the
analysis s-file as columns prefixed with the recipe's `output_name` (the
device name unless you set one). `scalar_suffix` tags the scalar columns
only. Raw data is never modified. A rerun rewrites those columns on every
shot it analyzed, so a shot whose analysis now fails shows an empty cell
rather than the old value.

The `scan` section controls how the run goes over the scan:

- `average_frames_first: false` (default) measures every shot, then averages
  the scalars per bin. `true` averages each bin's raw frames first and
  measures once per bin. For a nonlinear quantity, such as a width on a noisy
  image, the two give different answers; pick the one that matches what you
  want to know.
- `save: false` skips the figures and products; the s-file columns are still
  written.
- `priority` orders recipes within a group; `workers` reads and measures in
  parallel.

The same run from Python:

```python
from scan_analysis.config import create_scan_analyzer, load_diagnostic

recipe = load_diagnostic("UC_ALineEBeam3")  # by file stem
create_scan_analyzer(recipe).run_analysis(scan_tag)  # writes outputs
```

## Groups: several recipes at once

A group document under `scan_analysis_configs/groups/` names recipes by file
stem, for running a standard set from Python or the MCP tools:

```yaml
name: example_baseline
analyzers:
  - camera_beam
  - {ref: spectrum_line, priority: 5}
  - {ref: spare_camera, enabled: false}
```

```python
from scan_analysis.config import create_scan_analyzer, load_analysis_group

group = load_analysis_group("example_baseline", config_dir=config_dir)
for resolved in group.analyzers:
    analyzer = create_scan_analyzer(
        resolved.diagnostic, id=resolved.id, priority=resolved.priority
    )
    display_files = analyzer.run_analysis(scan_tag)
```

The [Scan Analysis overview](../scan_analysis/overview.md) explains the
factory, output contract, and custom analyzers.

## Retired features

LiveWatch and Google Docs uploads are removed. A group's legacy
`upload_to_scanlog` field is still accepted and has no effect. Analysis runs only when someone asks for it: a scan
from the portal's Analysis tab or Python, or a day (and a watch for its new
scans) through the portal's day page and the analysis worker.
