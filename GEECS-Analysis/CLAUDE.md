# GEECS-Analysis

The analysis core: every per-shot recipe (steps, measure, figure, summaries)
runs through it; the legacy ImageAnalysis package and the scan-analyzer
wrappers around it were deleted 2026-10-16 (tag `legacy-analysis-final`).
One recipe, several runners: ScanAnalysis' scan runs (and through them
GeecsAnalysisWorker's day jobs), the Data Portal's preview and
unsaved-document rendering, GeecsLiveAnalysis (`analyze_compiled` per live
frame, served as PVs) and GeecsBluesky's optimizer (camera recipes compiled
once) all compile and run v3 recipes through it. The user-facing page is
`docs/analysis/core.md`.

## Boundaries

- Steps are pure `Frame -> Frame`; Frame/Axis/ShotMeta live in
  `geecs_data_utils.frames`. Axes follow numpy order: `(y, x)` or `(x,)`.
  Input-bound steps additionally receive one already-loaded immutable Frame.
  Declare the spec's binding-key field with `@step(input_field=...)`; execution
  preflights and snapshots required inputs before processing. Never read paths
  from inside a step. Backgrounds default to exact coordinates/units; explicit
  sample alignment supports metadata-free legacy backgrounds, with equal shapes.
- No readers, paths, config lookup, filesystem I/O or pyplot in steps, measures,
  algorithms or ephemeral execution. Data-utils resolves input and dependencies;
  explicit sinks will own output writes. Analysis never creates scan folders.
- `geecs_analysis.specs` must import without numpy/scipy/matplotlib or the
  data-utils package. Step specs sit beside their pure function; numerical
  imports belong inside the function and Frame annotations under TYPE_CHECKING.
- A measure that needs something the core may not do itself (start a
  program, read config) names a **service** at registration:
  `@measure(spec, ndim=..., service="frog")`. The host binds the
  collaborator in `inputs` under that name (`bind_inputs(..., measure=)`
  keeps it; `apply_measure` hands it over as the third argument); the core
  calls it and never builds, configures or inspects it. It must pickle —
  a pooled run sends it to each worker once. ScanAnalysis builds services
  (`core_services`), a notebook passes one by hand. Two service measures:
  `frog` (Kane's FROG.dll via ScanAnalysis' `scan_analysis.services.frog_dll_retrieval.FrogDllRetrieval`) and `haso`
  (Imagine Optic's WaveKit via GEECS-Data-Utils' `geecs_data_utils.wavekit.HasoWaveKit`; the measure
  rounds and clips the processed frame to the sensor's uint16 pixels and
  packages the processed phase as the frame, raw phase / intensity /
  slopes / pupil as extras, two pupil scalars).
  `frog_quick` is the trace's other measure and no service: a numpy retrieval
  (`algorithms/shg_frog.py`) for a live host, 0.1-0.4 s a frame at N = 64. `frog`
  stays the record. Its width is the rms one: on a pulse with a second peak
  near half height a FWHM jumps between the main peak's and the whole's.
  `emitted_curves()` (a `MeasureSpec`'s, none by default) declares the extras a live
  host serves beside the scalars, with their shapes, before any frame.
  A measure's named auxiliary frames go in `Measurement.extras` (neither
  drawn nor averaged); its registered `sidecar` names the per-shot table a
  scan host writes from 1D extras beside the shot, its `shot_store` the
  per-scan HDF5 a scan host writes every single-shot frame and extras to
  under the analysis tree (2D extras: the wavefront products).
- A measure that compares against a frame names a **frame input** at
  registration: `@measure(..., input_field="reference")`, an
  `Optional[str]` field of its spec holding a binding key the recipe
  declares in `inputs` (a `from_scan` mean, a file). `bind_inputs(...,
  measure=)` binds it, both evaluators (`run.analyze`, `analyze_compiled`) fold
  it through the recipe's own steps (`process_measure_input` — a step
  sharing the key still sees the loaded frame), and `apply_measure`
  hands it over as the last argument, `None` when the field is unset.
  One such measure: `haso`'s `reference` (the plasma imprint).
- A measure that reads a **table** (a calibration survey the core may not
  read from disk) names the spec fields holding its binding keys at
  registration: `@measure(..., tables=("camera_table", ...))`, each an
  `Optional[str]` field. The recipe declares each key in `inputs` as
  `{table: <path>}` (relative to the analysis-configs root); the host reads
  it into a `geecs_data_utils.tables.Table` (`io.tables.read_table`) and
  binds it; `bind_inputs` refuses anything else; `apply_measure` hands them
  over as keyword arguments named by the field, `None` when unset
  (`pipeline.measure_tables`). A summary kind reads a table the same way:
  `@summary(..., tables=("spectrum",))` names its option fields, the
  recipe's compiled `tables` include their keys (an input only a summary
  uses is not "unused"), and the host passes each to the layout as a
  keyword (`pipeline.summary_tables`; ScanAnalysis' `draw_summary`).
  A measure that reads a **recorded scalar
  per shot** (the live dipole field) names the spec fields holding the
  column name with `shot_scalars=(...)`: the host binds that column's
  value on each shot's `ShotMeta.scalars` (`pipeline.shot_scalar_columns`
  lists the columns a recipe needs; a NaN cell is left out, so the
  measure's fallback applies to that shot) and the measure reads
  `frame.shot.scalars`, falling back to its own parameter when the shot
  lacks it — no shared state between shots. Such a column cannot be read
  on averaged frames: `compile_recipe` refuses it with
  `scan.average_frames_first` (the legacy per-bin override used the bin's
  mean field). Two measures do
  both: `magspec` and `magspec_columns`. A measure whose host writes per-shot files beside the raw
  folder declares them: `sibling_outputs=(SiblingOutput(suffix, source,
  "png16"|"tsv", scale), ...)` (magspec's `-interp` frame × 1000 and
  `-interpSpec` spectrum; ScanAnalysis' `core_sink` writes them). A measure
  whose host writes per-shot images under the scan's **analysis** folder
  declares `analysis_images=(AnalysisImage(suffix, source), ...)`: written to
  `analysis/ScanNNN/<output name><suffix>/` in the raw data's format — a
  16-bit PNG per shot (`Scan{NNN}_<folder>_<shot>.png`, the analysis-output
  naming) for per-shot files, one capture stack with the source frames'
  stamps for a stack (not yet read by `analysis_outputs`) — only when the recipe saves and never for averaged
  bins (`aperture_beam`'s `-recon`). Per-shot tables go the same road:
  `analysis_tables=(AnalysisTable(suffix, columns, undefined_below=...),
  ...)`, one `Scan{NNN}_<folder>_<shot>.txt` per shot (a header, the
  columns' shared axis, then the 1D extras; a phase written NaN where its
  intensity is below a fraction of its peak), which the portal draws as a
  trace row and a line recipe reads as `analysis:<folder>` — `frog_ptycho`'s
  `-spectrum` and `-temporal` (TW/J), and their `-corrected` twins, which
  are `optional` (written only for a measurement carrying their columns). A measure
  whose coordinates may move from shot to shot declares `per_shot_axes=True`
  (magspec: the field moves the clipped energy grid): `RunningAverage` then
  folds differing camera axes index-wise — the legacy average's `nanmean`
  over each shot's axis — where every other measure's are refused; while
  none has moved the first result's axes are kept.
- A frame dimensionality's **default measure** is declared at
  registration (`@measure(..., default=True)`: `beam` for images, `line`
  for traces; a second default for an ndim is refused at import), and
  `registry.default_measure(ndim)` is the one lookup. A new recipe starts
  from it (`recipe.blank_recipe(input_kind, name=...)`: its input, no
  steps, that measure, validated and compiled; the input kinds and their
  ndim are the schema's, `recipe.input_kinds()`), so an editor never lists
  a measure by hand. Pinned for every input kind by `tests/test_recipe.py`.
- Register each builtin in `steps/__init__.py`; the registry constructs the
  discriminated spec union. Adding a builtin must not require a dispatcher edit.
  Runtime/plugin registration after spec construction is not supported yet.
- Preserve operation order and duplicates. New coordinate-changing operations
  must transform axes together with samples. Filtering acts on sample indices,
  even when coordinates are nonuniform; it does not resample.
- Preserve legacy scientific algorithms when migrating. Parity tests pin
  committed expected values generated from the legacy oracle (ImageAnalysis,
  retired; tag `legacy-analysis-final`).
  Never equate NaNs to claim numerical parity; expose undefined measurements.

## Tests

Runs in the root Poetry environment and root CI leg:
`poetry run pytest GEECS-Analysis/tests -q`. It also runs standalone from the
package dir (`poetry install --with dev && poetry run pytest -q`): the `dev`
group carries no other analysis package. Pure invariants plus parity tests
protect this layer: the parity tests compare against committed expected
values in `tests/data/expected/` (the `expected` fixture in
`tests/conftest.py`), generated from the legacy oracle at tag
`legacy-analysis-final`; `GEECS_UPDATE_GOLDENS=1` regenerates them from the
core. Test schema imports in a fresh interpreter to detect eager imports.
Archived data acceptance is a separate integration gate, not simulated by unit
fixtures. Run `scripts/check.sh --all` before a PR, as required by root policy.

## Measurement compatibility

`run.analyze` processes a Frame and returns a Measurement; no file/scan state.
`specs.Analysis` adds a measure to Pipeline. `emitted_scalars()` is numpy-free
and must match the actual result keys and the existing optimizer contract.

The algorithms are intentionally ported with their numerical conventions:
the line centroid is calculated in index space and interpolated to
coordinates, integrated intensity is the sample sum after the RMS helper
clips negatives, and on an evenly spaced axis (every step within
`EVEN_SPACING_RTOL` of the median step, `is_evenly_spaced` — wide enough
for single precision, measured against the step so an offset cannot hide
a gap) widths are the index-space widths times local dx (even its sign on
descending axes), bit for bit. On any other axis — a stitched trace, a
nonlinear calibration — `rms` is the Δx-weighted (trapezoid) moment over
the x coordinates, an integral over x that does not depend on the
sampling density, and `fwhm` the half-maximum crossings interpolated in x
(#1029, the one validated scientific change so far); one spacing is not a
conversion there. The core must not silently
redefine these quantities. Beam diagonal metrics and slopes stay in local
sample-index coordinates, as before.

LineBasicStats owns scratch because its RMS helper mutates samples. Measures
never mutate the processed Frame; the old float64 LineAnalyzer result could
alias that scratch, while its float32 result did not. The runtime (`analyze_compiled`) must
explicitly handle any output-array compatibility needed by float64 recipes;
this core preserves the input Frame and scalar math. Do not silently use a
mutable Frame to reproduce the old accidental aliasing.

Nonfinite scalars remain visible with notes. Never replace them with zero or
use matching NaNs as evidence of scientific parity. Overlays have stable ids
and three families, each carrying data (`measurement.py`): `Projection` (a
lineout along an image edge), `Marker` (a point) and `Segment` (a line
between two points in frame coordinates); centroid markers and shock
segments are omitted when their coordinates are nonfinite (shock
segments also on a nonuniform axis, where a line on the sample grid is
not a line), and a bin average folds markers and segments endpoint-wise.

## The recipe (format 3)

`geecs_schemas.analysis.AnalysisRecipe` is this core's native document.
The schema types its frame (naming, `input`, `inputs`, `scan`, `figure`,
the summary kinds); its `steps` and `measure` are registry references
(`StepRef` / `MeasureRef`: the registered name plus parameters as written)
that `recipe.compile_recipe` binds here — unknown names or parameters,
undeclared or unused frame bindings, and a step or measure that does not
process the input's frames raise `RecipeError`. Never duplicate step or
measure specs into the schema package; the registry is the vocabulary and
the editor lists it from here — `recipe.recipe_schema()` is the recipe's
JSON Schema with `steps`/`measure` replaced by the registry's discriminated
unions, every step/measure/summary variant tagged `x-ndim` and `x-docs`
(its card in the published reference, `RECIPE_REFERENCE_URL`), every
measure variant `x-scalars`, and a per-dimension pair list `x-axes` (the
`roi` step's `bounds`: one named row per axis in the form; the theme's
`form.js` docstring is the hints' contract); give every spec field a `description=`, the
form shows it as help (pinned), and every scalar a measure can emit a
one-line `scalar_docs` meaning (pinned both ways by `test_scalar_docs`).
A new step, measure or summary also needs
`docs/sites/analysis_recipes/make_examples.py` rerun (pinned by
`test_recipe_reference_page`). A recipe
compiles to the one in-memory
recipe (`CompiledRecipe`) and runs through `analyze_compiled`; consumers
call `compile_document` / `figure_of` / `summaries_of` / `is_line`. A
recipe has no inactive sections: coordinates start where the first crop
starts. (The v2 `AnalysisDiagnostic` and its compile bridge were deleted
in #1039; the runtime module `compat` became `engine` then.)

## The runtime and the ported measures

`engine.compiled` is the runtime: `CompiledRecipe`, the request types and
`analyze_compiled`, which takes loaded native-dtype arrays; retaining native
trace precision until axis scaling is deliberate.
`allow_file_backgrounds=True` declares camera file requests without reading
them; only a source host that can bind those requests should opt in. Default
compilation still refuses them, including for the live optimizer. The source
adapter in `scan_analysis.core_inputs` loads via data-utils and applies the
constant fallback on reader/conversion failure. `analyze_compiled(inputs=...)` never
loads a file or chooses fallback. Scan backgrounds (a recipe's `from_scan`
input) compile the same way to `ScanBackground` requests on the compiled
recipe — the host computes the frame (ScanAnalysis `core_backgrounds`) and
binds it for `background_frame`; the core never reads a scan.
The `ict` measure (`algorithms.ict`, ported bit for bit
from the retired ImageAnalysis). Its charge filters the stored trace at float64
where legacy filtered the float32 array in float32 (~1e-7 relative, up to
~1e-5 on sub-pC charges), and a
trace the algorithm cannot analyze is NaN with a note, not legacy's 0 pC.
A stitched line (`input.siblings`) runs the `line` measure: joining the sibling
devices' segments is the scan host's source (ScanAnalysis `core_source`),
so the core sees one trace. The `hi_res_mag_cam` measure (`algorithms.bowtie_fit`, ported bit for bit): the beam
statistics, then the fit on the frame floored at 10 counts as the legacy
analyzer did; `emittance_proxy` keeps its `1e6` sentinel for the optimizer,
the fit parameters (`bowtie_x0` in sensor pixels, `w0`, `theta`, `r²`) are
NaN with a note on a rejected fit. The `frog_spectral_phase` measure
(`algorithms.polynomial_fit`, ported bit for bit): sign canonicalisation,
phi0 removal and the fixed-length fit resample as before. Its spectral
intensity is a **channel**: a line measure registered with
`channels=("weights",)` reads the input loading's named
`auxiliary_columns` of those names (`CompiledRecipe.channels`; the source appends
them to the trace as columns 2, 3, …), cut by the recipe's `roi` steps
only, as the legacy preprocessing cut its auxiliary columns, and handed
to the function as a `{name: Frame}` mapping after every other argument.
Columns no measure reads are not loaded; `interpolate` (and, in v3, a
stitched input) with a channel is refused. A raw-bin unit averages the
channel with its trace (the legacy per-bin path dropped the weights).
The `downramp_phase` measure
(`algorithms.downramp_shock`, ported bit for bit): the legacy inversion,
median subtraction and binarised Gaussian mask, the laser-axis rotation
(`scipy.ndimage.rotate` on a reshaped canvas), the row-wise shock angle,
the column-sum gradient and the plateau window; the five legacy scalar
names (spaces and all) plus the four beam slopes the legacy merged in;
the frame is the legacy 16-bit phase product (`(2¹⁶−1)/2π` counts per
radian, truncated) as float64. Its per-shot PDF is dropped: the shock
line, its column and the plateau bounds are `Segment` overlays carried
back from the rotated canvas onto the frame (`unrotate`, scipy's own
rotation geometry inverted; on a nonuniform axis they are omitted with
a note), the two projections beside them; a map with
no signal after masking, or no steepest window, is NaN with a note where
the legacy class raised. The spec's four parameters are the legacy
constants.
The `magspec` measure (`algorithms.magspec_calibration`,
ported bit for bit: the 1-based `X Start`/`X End` slice, `argsort` +
`CubicSpline(extrapolate=False)` over screen position (only the
camera's screen rows converted — a survey may leave the other screen's
cells blank), the `1.98/146`
lanex factors, `np.gradient` + row-wise `np.interp` onto a grid clipped to
the calibration's reach — the two per-shot clip warnings are gone, not
the clip; `energy_range` is a request). A `dnn_axis` calibration's three
files are table inputs (`CompiledRecipe.tables`, paths under
`calibrations/<namespace>/` in the configs root), and the legacy per-shot
teslameter override — a column name hardcoded in the analyzer, which
wrote the live value into the shared calibration so later shots without
a reading used it — is the recipe's `magnetic_field_column`, read per
shot from `ShotMeta.scalars` with the spec's `magnetic_field_t` as the
fallback. The `array` calibration is inline `values` only. The resampled image replaces the processed frame (rows as
they were, `Energy` in MeV across; `fC/MeV` with a lanex table) and the
`spectrum` extra is the legacy `-interpSpec` column (pC/MeV).

The `magspec_columns` measure (`algorithms.magspec_columns`) is the
native-camera spectrometer: energy per column of the frame a camera row was
fitted in, never resampled. Two table inputs: a camera table (one row per
camera: screen, the frame it was fitted in, `k`, `sign`, `c_ref`, `r_ref`,
`s_ref`, `theta`, the sensor settings, the fiducials it came from and a
`note`) and
the trajectory table (screen position to `p/B`, tracked at 1 T). Each shot's
field is a recorded column (`field_column` × `field_scale`); `energy_scale`
is recorded on its own and never folded into the camera's scale or the
field. `p/B` per column is computed apart from the multiply by the field,
so a live host can supply the field as a second input. The frame is kept;
the energy, `p/B`, the column sums and the spectrum per MeV are 1D extras
on the frame's own sensor columns (its `energy_per_column` sidecar). A row
fitted in another frame than the recipe's (`raw_ad`, `labview_stored`) is
refused: a LabVIEW image is mirrored and cropped against the raw sensor's.
`raw_ad_row` rewrites a `labview_stored` row for the raw frame from a
measured map (`StoredToRaw`: flips and the stored image's origin on the
sensor), pixel for pixel at equal binning only; the new row's `note` names
the map, what it was measured from and its parent.
A row holds only at its own binning, sensor offset and reversal, which a
frame read in its own pixels cannot state: a frame taken at another offset
is mapped shifted. A recipe whose input reads with `sensor_offset` gets the
frame in sensor coordinates (the capture stack's recorded crop offset,
carried as `CompiledRecipe.frame_origin`; a binned or reversed stack is
refused), so a row fitted on the whole sensor holds for every crop of rows:
its `roi` is then in `units: axis`, sensor rows, and a crop that loses
`r_ref` is refused. Such a recipe compiles with no origin (`frame_origin`
None), which no frame runs with until a host that reads the scan's stack
sets it: a live host or a per-shot render refuses it instead of reading
the frame's own pixels. Under the option the compile allows only the
steps that keep sensor coordinates (`recipe._SENSOR_PLACED_STEPS`, `roi`
and `circular_mask` in `units: axis`; a new step is refused until added
there) and only the measures that read the frame's coordinates
(`_SENSOR_PLACED_MEASURES`: `magspec_columns`, `none`). A filter within
its reach of the crop's edge sees the edge, as on any crop. The legacy skip
of a wholly-outside `roi` does not apply (the step refuses an empty
selection).
`whole_width` (default true) refuses a frame whose columns are not the
row's whole `0..width-1`: a crop of another width is another origin on the
sensor; a recipe that cuts columns sets it false, which also accepts a
narrower frame, mapped as if its column 0 were the row's.
The scan-median field check is not the measure's (it sees one shot): it
emits `field_T` and `field_recorded` on every shot.
`incidence_weight: cos` multiplies each column sum by the cosine of the
electrons' angle to the screen's normal (the trajectory table's angle
column for that screen), undoing the longer path, and so the extra light, of
an oblique crossing; MATLAB's DNN chain (`fDnnImg`) does the same. It is
per column, so the frame stays as it is; `counts` and `counts_cam` stay
unweighted, and the spectrum, peak and mean use the weighted sums.

Legacy camera ROI empty selections keep the full image, and beam coordinates
use the configured origin once even when ROI is inactive/repeated. Legacy
float64 line result values reflect RMS negative clipping; float32 results do
not. Preserve these values at the runtime boundary with private copies. Do not
propagate these quirks into pure steps or general Frame semantics.

The `frog_ptycho` measure (`algorithms.frog_ptycho`, a port of the BELLA
compressor study's pure-Python SHG-FROG, bit for bit on its synthetic and
real traces): ptychographic retrieval (each delay in random order, the best
iterate of the second half of the sweeps kept, since the error wanders on
real data rather than converging), on the square grid the `frog_grid` step
makes from a GRENOUILLE camera frame (median background, centroid-centred
delay, the SH wavelength per sensor column `sh_nm_at_pixel0 +
px·sh_nm_per_pixel` — the frame's `px` axis, so a `roi` first keeps the
calibration — interpolated onto `n` points of `bin_delay` rows; axes
`delay` fs and `SH angular frequency` rad/fs, which the measure checks). A
camera frame with no trace on it (the step's `min_peak`, `frog_quick`'s own
test, run on the raw counts before the peak normalisation) becomes an
all-zero grid, and the measure then gives every scalar NaN with a note and no
lineouts, so that shot writes no sidecar and no tables. An
optional fundamental spectrum (a table input, `wavelength_nm` /
`intensity`) is imposed once per sweep. Scalars: duration, spectral width,
G error, the best sweep, TW/J, centre wavelength, the delay asymmetry (a
floor no single pulse fits below: a per-delay gain or a tilt) and the edge
fraction (energy in the outer tenth of the window: above ~1 % the pulse
wraps and the G error cannot tell). Every one is blind to the time-direction
ambiguity (`E(t)` and `conj(E(-t))` give the same trace; every order of the
spectral phase flips). The lineouts (`retrieved_lineouts` sidecar, and the
`-spectrum` / `-temporal` analysis tables: spectrum and phase against
wavelength, power in TW/J and phase against time) are put on the branch
whose spectral phase correlates positively with a **reference**
(`frog_ptycho.phase_overlap`, over the contiguous run at ≥ 5 % of the
spectral peak that holds the most energy, constant and linear parts removed): `reference_gdd/tod/fod`, drifting with
a recorded `stage_column` at `gdd_fs2_per_mm` / `tod_fs3_per_mm` from
`stage0_mm` — the numbers a compressor scan's `frog_compressor` summary
reports. That is the BELLA study's rule; on its 2025-04-14 Scan009 it put
all 170 shots on the joint fit's branch (GDD a line through stage0, where
the free retrievals zig-zagged), the linear drift agreeing with the exact
grating model shot for shot. With no reference the branch is positive GDD:
consistent from shot to shot, not a measurement. `direction_overlap` (0–1)
says how decisive the choice was; within a few µm of stage0, where the
reference is nearly flat, it falls toward 0 and the direction is a guess.
A `frog_spectral_phase` recipe over a referenced sidecar wants
`sign_reference_order: null`: its default canonicalisation (fitted GDD
positive) is a second branch rule and would undo the reference.
`direction_referenced` (0/1) puts in the s-file whether a reference
picked the branch: 0 means every phase order's sign is the convention.
It is 1 for any nonzero reference field or a stage column, so
`reference_gdd_fs2: 1` (the convention's own value) still counts as a
reference: write a compressor scan's numbers, never a bare sign.
The spectral phase is in the grating model's convention (`+omega·path/c`:
glass positive GDD, a grating pair negative), while the FFT synthesises
time with `exp(+i omega t)`, so the temporal outputs are the field run
backwards (`frog_ptycho.physical_time`: positive TOD puts its satellites
after the main peak). After the branch, two corrections may act on the spectrum: a
window between the pulse and the FROG is removed (`window_material`,
`window_thickness_mm`; `algorithms.dispersion`'s Sellmeier fits, the
window's constant and linear phase dropped, since its group delay alone
would wrap the grid), and a **transfer table** (a `transfer` table input:
`wavelength_nm`, `phase_rad`, optional `amplitude_ratio` with
`transfer_spectrum`) adds the static difference to another FROG's pulse
— a leakage FROG's shots read as the in-vacuum pulse. A correction never
replaces the retrieved pulse: the plain scalars, lineouts, sidecar
columns and `-spectrum` / `-temporal` tables are always the pulse as
retrieved, so a column keeps its meaning when a correction is switched
on, and a correcting recipe (`FrogPtychoSpec.corrects`) adds the
corrected pulse beside them — the `CORRECTED` scalars and every lineout
with a `_corrected` suffix, the `-spectrum-corrected` /
`-temporal-corrected` tables (`AnalysisTable(optional=True)`: skipped by
the host when the measurement has none of their columns), and dashed
blue curves over the retrieved ones in the figure. The figure's
retrieved trace is the `retrieved_trace` extra (2D, so never in the
sidecar or the tables): the trace of the field as retrieved, before any
correction, so it still checks the retrieval against the measured trace.
`algorithms.frog_transfer.transfer` makes it from shots both FROGs
recorded (wanted − measured, each shot's constant and linear parts
removed, the measured FROG's branch per shot the one agreeing with the
median difference, the count reported); the wanted FROG's branch is
taken as right, so the table inherits its time direction. ScanAnalysis'
`tools/frog_transfer.py` is the file edge: the wanted FROG's
`-spectrum-corrected` tables when written (its window removed), the
measured FROG's `-spectrum` ones (as retrieved, so an older table it
applies never leaves a residual; the table holds that FROG's own
optics, so the spec refuses a window with a transfer table; corrected tables that are older than, or for other
shots than, the retrieved ones are refused as an earlier run's
leftovers); it refuses an existing `--out`
unless told `--replace`. A window's phase is 0 wherever the Sellmeier
index is not real (the FROG grid reaches the mid-infrared pole).
No service and no vendor library: it runs anywhere, ~8 s a shot at
n = 512 and 300 sweeps, so a scan wants `scan.workers`. The loop works in
the FFT's own sample order (the shifts and the gate's roll are
permutations, the rest element-wise), so it equals the centred
formulation bit for bit — `test_the_fast_loop_equals_the_centred_formulation_bit_for_bit`
keeps that formulation as its oracle; a speed-up that changes the
arithmetic (fewer sweeps among them) is a numeric change and needs its
own argument.

The `frog_compressor` summary (`algorithms.grating_compressor`) fits a
compressor scan's bin panels together: the measured spectrum (its table)
with one shared input phase (orders 3..`max_order`) plus the exact Treacy
grating-pair phase at each stage reading, `dL/dstage = cos(alpha −
beta_offset)` held, `stage0` and the input phase free — the study's joint
fit, which reproduces its Scan009 numbers at its 810 nm carrier. The pair
geometry is the recipe's (no facility defaults in code), and the phase is
evaluated about the trace grid's own carrier (the study used the design
wavelength while its grid was centred on 807.5 nm; 1.6 µm of stage0). It
reports `gdd_fs2_per_mm` / `tod_fs3_per_mm` (`ScanModel.stage_rates`,
the pair's phase change per mm of reading about the grid's carrier) for
`frog_ptycho`'s direction reference. It
declines (a `RenderError`, so a skipped figure with a note) a noscan, a scan
of another variable, too few positions or traces off a FROG grid, so a
recipe can carry it whatever it runs on; the per-position GDD from
`stage0` in its notes is the time direction a single trace cannot give.

The `spectral_interferometry` measure (`algorithms.spectral_interferometry`,
new, not a port): τ0 and ΔGDD of two pulses from one spectral
interferogram (FFT → sideband → inverse FFT → unwrapped phase → weighted
quadratic fit), with seven reliability flags. Undetermined values are
`None`/NaN, never 0. The figure is `render.spectral_interferometry`, and
its file edge is ScanAnalysis' `tools/spectral_interferometry.py`. The
sign convention (τ0 ≥ 0 is the later pulse; the arms are
indistinguishable from one spectrum) is in the module and in
`docs/analysis/spectral_interferometry.md`. Numpy only.

The `aperture_beam` measure (`algorithms.aperture_beam`, new): a beam
on a screen behind a scattering aperture. Model: a Gaussian through an
elliptical hole with an erf edge, plus the part hitting the aperture times
a transmission, blurred by a Gaussian kernel; hole, transmission, blur and
edge width are hardware constants in the spec (pixel indices of the
processed frame), the beam and a constant background are fitted per shot
on a binned, median-filtered copy. The frame becomes the reconstruction:
the frame's own pixels inside the hole bit for bit (they are ground truth),
the fitted unscattered beam outside, shape-matched per direction on a ring
just inside the edge and joined continuously by a term that decays over
a few edge widths. Below `min_amplitude` the frame is returned unchanged
with NaN scalars, and so is a shot whose fit r² is below `beam_min_r2`
(0.3): no target or no charge, where the fit latches onto noise and hot
pixels with an amplitude that can match a real beam's but an r² that
cannot. The beam's position relative to the aperture is the **fitted**
centre less the spec's hole centre (`beam_dx/dy_from_aperture`): the only
estimate that stays unbiased when the hole clips the beam (the core
centroid inside the hole, kept as the model-free
`core_dx/dy_from_aperture`, is pulled toward the centre). The hole is
fixed hardware and is never measured per shot: a small focused beam
lights too little of its edge to place it. The position is trusted
(`beam_trusted` 1) when the fit r² is at least `position_min_r2` (0.8)
and the centre lies within the fit radius; otherwise the offsets are NaN
but the reconstruction is still made (a real, structured beam fits
poorly). `beam_outside_hole` marks a trusted centre outside the hole,
placed from the clipped edge and the halo. Both are 0/1 scalars, never a
bitfield, so a bin's mean is the fraction of its shots.

The `discharge_delay` measure (`algorithms.discharge_delay`, new; the
LabVIEW "open scope trace file and calc delay" VI without its
cable-charging thresholds): a scope's discharge-current channel as the
trace and the laser photodiode as the `photodiode` **channel**
(`tek_scope_hdf5` reads another trace index as an auxiliary column).
Each trace's time axis is shifted by its channel's offset, the current is
volts × `amps_per_volt`, no baseline is subtracted; start and arrival are
the last rising crossings of a fraction of each trace's peak before it,
interpolated. No photodiode, or a photodiode peak below
`photodiode_min_v` (a shot without the laser), → the laser scalars are
NaN, with a note.

The `slit_edges` measure (`algorithms.slit_edges`, new): a chicane slit's
two jaw edges from a camera image. The steps are static only (a wide `roi`
over the jaws' whole travel, never following the slit; a `rotate`; an
optional `gaussian`); the measure averages a band of `rows` into one column
profile, finds the gap anywhere in it (`bright_gap`: light through the gap;
`dark_gap`: lit jaw faces), detrends with a line through two windows placed
a fixed distance outside the gap found — never at fixed columns — and reads
the outermost crossings of fractions of the gap's signal (a `dark_gap`
level is a fraction of each side's own face level). Left in the image is
the high-energy edge. The measure flags nothing: it reports `gap_mm`,
and a user applies their own cut (below ~0.8 mm the two edges blur
together and follow each other); a profile that falls back below a level
between the edges (two horns at a very wide gap) keeps its positions with
a note. Under laser light (`bright_gap`) the high-energy edge is
approximate, about ±0.15 mm (the stripe's side is a ramp with a shoulder;
its steps read ~15 % short of the flashlight's), which the figure marks;
the low-energy edge holds 0.02–0.03 mm under either light. No correction
is applied. Its per-shot figure is the
`slit_edges.<polarity>` layout. The jaw steps are pinned against the 26_1202 study on
committed frames (`tests/data/chicane_slit/`).

The `focal_spot` measure (`algorithms.focal_spot`, new): a small laser
focus on a large, noisy camera, on a dark-subtracted frame (a recipe's
`background_frame` from a `from_scan` mean). The residual pedestal and the
noise (1.4826 × MAD) come from pixels beyond `pedestal_radius` of the
smoothed peak; the noise-floor radius R* is where the windowed azimuthal
mean falls below `floor_sigmas` standard errors, so the integration area
follows the spot's size with no hand-set ROI. Encircled energy is reported
relative to R* (`ee_r50`, `ee_r865`) with `ee_beyond`, the growth from R*
to `ee_check` × R*: the flatness check, a few percent when the background
is right. Two second moments, both 2σ along x, y, the diagonals and the
principal axes: `core_2sigma_*` over the median-filtered pixels above
`core_sigmas` × the noise within R* — the focus-sensitive width, which
agrees with the GEECS camera's own `2ndmomW0` on the HPD focal scans —
and `full_2sigma_*` over every pixel within R*, the halo-inclusive width
(on HPD data about twice the core); `core_fraction` is the core's share
of the energy. `x45`/`y45` are the x/y widths of the image rotated +45°
(`scipy.ndimage.rotate(image, 45)`, counterclockwise as displayed),
pinned by a test; the `beam` measure's ported `x_45`/`y_45` (diagonal-index
projections, in their own units) name the perpendicular directions, so
the two are never compared column for column. The noise is never taken
below `hot_pixels.NOISE_FLOOR` (one count; a zero MAD on an undarkened
integer frame would put R* at the frame's edge).
A whole-frame second moment, or ISO 11146's iteration,
measures the background or does not converge with a halo present: neither
is offered. The processed frame is a square of 2·`crop` + 1 pixels on the
spot (axes as offsets in µm with `pixel_size_um`), so a scan keeps every
shot's frame cheaply.

The `focal_scan` summary (`shots`): the peak against the position with
every shot, bin means ± std and a `fit_curve` (super-Gaussian default)
whose centre is the focus; the bin-averaged spot at the focus and where
the fitted curve falls to `level` on each side (the scan's end with a note
when it does not reach); the `widths` prefix's x/y and x45/y45 against the
position beside the peak. It returns `focus_position(_stderr)`,
`focus_peak` and `level_{low,high}_position` as scan scalars, and declines
a scan of one position.

## Array-level numerics for viewers (curve fits, image clean-ups)

Two things here are called on plain arrays by the Data Portal's plot
pages, outside any recipe; they register nothing.

`algorithms.curve_fit.fit_curve(x, y, model, order=)` → `CurveFit`: the
plotter's Fit menu as one pure call over the finite `(x, y)` pairs,
unweighted by default, standard errors from the residual-scaled covariance. Models:
`gaussian` (σ; derived `fwhm`), `supergaussian`
(`A·exp(-(|x−x0|/w)^p)+C`, `p` fitted within `POWER_BOUNDS`; derived
`fwhm = 2w·(ln 2)^(1/p)`), each with a `_no_offset` kind, and
`polynomial` (`c0 … cN`, ascending powers, `numpy.polyfit`). A fit that
cannot be made is a `CurveFit` with `error` set, never an exception;
`evaluate(x)` / `curve(points)` redraw it. scipy is imported inside the
call. Given `sigma` (each point's known error) the fit is weighted and
its covariance absolute, not residual-scaled, so errors exist for an
exact fit and `chi2` tests the model; `covariance`, `gradient(x)` (the
curve's derivative in each parameter) and `initial` (a start instead of
the data's guess) are there for callers that design the next point —
GeecsBluesky's `peak_centre` generator. Another model of LabVIEW's menu (Lorentzian, Boltzmann, Exp Growth,
Extreme, Lorentzian w slope) is added here. It is not the summaries'
`fit_line` (a line and its zero crossing over bins) nor
`algorithms.polynomial_fit` (the FROG phase fit, weighted, ported bit
for bit): neither is folded into it.

`image_prep.ImagePrep(hits=, centre=).apply(image)`: one camera image's
clean-ups before it is drawn or averaged, composed of what is already
here. Hits out first (`remove_hits`): `median3` / `median5` are the
`median` step; `hot` is `algorithms.hot_pixels.remove_hot_pixels`, which
replaces only a pixel far above neighbours that sit at the background,
so a sharp focal spot survives. Its noise is the robust deviation of the
image less its 3×3 median and never less than `noise_floor` (default
`NOISE_FLOOR`, one count): the median deviation is zero on a dark frame
with more than half its pixels on one value, and without the floor every
lone count there is a hit. Then `algorithms.beam_centre.beam_centre`
(the centre of mass above a threshold — counts at 1 or more, else a
fraction of the peak — through `compute_center_of_mass` on the two
projections) and `centre_on` (whole-pixel shift, the median shifted in).
A background comes off with the `background_frame` step
(`alignment="samples"`); there is no second subtraction. When these
become recipe steps, `image_prep` goes.

## Rendering

`render.single` / `render.waterfall` return matplotlib Figure objects; no
pyplot and no file writes. Sources/runners own grouping, interpolation and
averaging. Waterfall requires matching trace grids and units; positions are
explicit coordinates, not inferred indices. Uniform images use imshow,
nonuniform rectilinear images use pcolormesh with midpoint cell edges;
an image whose two axes have different units is drawn at `aspect: auto`
unless the figure says otherwise (an equal aspect between fs and rad/fs
draws a FROG trace as a line);
nonmonotonic/duplicate image axes are refused. Both retain original samples.
A measurement that names a `layout` (`Measurement.layout`, data, kept
by the bin and noscan averages and through pickling) is drawn by that
layout instead (`render.layouts.LAYOUTS`: name → `module:function`, taking
the measurement and the recipe's `FigureSpec`), so every caller of `single`
gets it with no change of its own; a layout draws only what the
measurement carries. Two so far: `slit_edges.bright_gap` / `.dark_gap` (two panels and a text box; the name carries the polarity, which a noscan average keeps and its dropped overlays would not) and `frog_ptycho` (measured and retrieved traces and the two lineouts with their phases; a bin average, whose extras are dropped, draws the measured trace alone).
`render.specs.FigureSpec` remains numpy-free. Matplotlib kwargs are intentionally
open-ended and validated by preview rendering, with RenderError at the layout
boundary. Deep-copy kwargs before passing to matplotlib; normalization objects
can be mutated by rendering. Preserve geometry rather than accepting arbitrary
extent overrides. New overlay families must carry data, never render callbacks.
Recipes never name arbitrary matplotlib calls or carry Python: the fixed
kwarg groups (`imshow`, `plot`, `colorbar`, ...) and the named overlay kinds are
the vocabulary, so the editor can list and the preview can validate them.

`render.image_grid` draws image measurements with per-panel coordinates and a
single palette/colorbar. It accepts titles and a positive column count. Palette
keys in imshow/pcolormesh apply to both artist types; conflicting keys fail.
Missing limits autoscale over finite samples across all panels, and degenerate
limits expand before per-panel copies so colorbar mutation cannot desynchronize
them. Signal units must agree. The caller still owns aggregation and saving.

`render.specs.FigureSpec` is the schema's `FigureStyle` made immutable: the
recipe's `figure:` block, the per-frame draw every product and every summary
panel reuses. Keep the field list in the schema; add behaviour here.

`summaries/` holds the frozen summary kinds, one file each, registered with
`registry.summary(spec, consumes=..., filename=...)`: the schema option model,
the layout function `(results, positions, label, options, figure)` returning a
`Figure` or a `registry.SummaryOutput` (the figure plus scan-level `scalars`
and `notes`, e.g. `scalar_fit`'s zero crossings; the ScanAnalysis sink writes
them as a `<stem>.json` sidecar beside the PNG, nonfinite as null) —
consumers normalise either through `registry.summary_output`, never isinstance,
what it consumes (`registry.CONSUMES`: the ordered `panels`, the noscan
`average`, or every one of the `shots` at its bin's position, `None` for
all of an unbinned run's), and the file
marker the sink appends to the device name (the portal's filename parser and
MCP's display-file contract read those markers — never change one). The
frame dimensionality a kind draws is the option model's `frame_ndim`, checked
by the document; adding a kind that draws an existing product is one file here
plus its option model in GEECS-Schemas, no sink or dispatcher edit (a new
product is a new `CONSUMES` value and its ScanAnalysis planning). The `band`
kind (`shots`) groups the shots by position and draws, per sample over the
shots whose sample is not NaN, mean ± `sigma` sample standard deviations
(ddof 1) or the median between two `percentiles`; it reads traces through
`display_trace`, so above `MAX_COLUMNS` its band is the spread of block
means. The waterfall kind deliberately
keeps legacy geometry (index-wise stack on the first trace's x grid, midpoint
cell edges, a sort key implying even row spacing unless overridden) rather
than weakening the general renderer's same-grid rule. It draws a trace
longer than `MAX_COLUMNS` (4096) from `display_trace` — block means of
coordinates and samples — because the figure cannot show more and a
scope recording per row would hold the whole scan; the equal-length
check runs on the recordings first. Shorter traces are drawn as recorded.
The summary is a picture; never reduce a measurement or a saved average.

## Mask and interpolation conventions

`circular_mask` defaults to local sample indices, with center in numpy `(y, x)`
order. `units="axis"` uses the existing Frame coordinates (the legacy
`(x, y)` centers were reversed once when the corpus was converted).
Masking retains axes and provenance.

`interpolate` replaces the trace axis with a uniform grid and uses the legacy
`numpy.interp` convention with zero padding. It does not sort, deduplicate or
reverse source coordinates; do not silently change old numerical behavior
while migrating. Axis units/labels and signal units/provenance survive.

## The expected beam: the object filter and the verdict

Two pieces tell the expected beam from a stray reflection, a second spot or
a spot of the wrong brightness, and both call one algorithm,
`algorithms.objects.find_objects`: the pixels at or above a level
(`image >= level`; NaN never is) labelled as 8-connected objects, those of
fewer than `min_area` pixels dropped, each kept one with its area, its
equivalent diameter `2*sqrt(area/pi)` and whether its bounding box reaches
the frame's first or last row or column. Never a second labelling elsewhere.

The step `object_filter` is frame in, frame out, like background and ROI:
every pixel outside an accepted object becomes 0, kept pixels keep their
values, axes are unchanged, and a frame with no accepted object is all
zeros (never an exception). Its level is `threshold` (counts after the
earlier steps); with `fraction`, each object found there is cut to its
pixels at or above that fraction of its own peak and the objects are found
again, so sizes are at (say) half maximum and one object's brightness
never decides another's (a hot pixel touching the spot is part of it: the
`median` step's to remove first); an object is accepted when its diameter is within
`diameter`; `keep` is `all` of the accepted objects or the `largest`.

The verdict is the `beam` measure's, because steps return frames and
measures emit scalars: a step never emits a scalar. `expect` on `BeamSpec`
adds `object_count`, `object_edge` and `beam_ok` (1 when the final
processed frame holds `count` objects, its `image_total` is within
`total`, and no object touches the edge unless `allow_edge`), whatever
`enabled_stats` says, each always finite. It judges the frame the beam
was measured on, after every step, so a recipe usually filters and then
expects. The measure reports only: no other scalar changes, and nothing
is blanked or flagged. Without `expect` the measure's output is what it
was (`hi_res_mag_cam` runs `BeamSpec()`). The verdict's parameters live in
the recipe, so a live analysis and the scan's analysis give one answer for
one frame; a host that must act on it (a loop) reads the scalar.

## Camera fiducials and rotation

`crosshair_mask` uses local integer `(y, x)` sample centers. Preserve the old
integer half-dimension bars, clipped-before-rotation geometry, OpenCV linear
warp and strict >0.5 mask threshold. Multiplicative masking deliberately retains
legacy nonfinite propagation. Numerical imports, including cv2, stay lazy.
`rotate` moves samples on a fixed output grid: SciPy cubic interpolation with
prefilter=False, reshape=False. It preserves axes, shape and metadata; its angle
is in sample-index space, not a transformation of world coordinates.

`vignette` is the legacy radial-polynomial map bit for bit (`1.0 / model`,
then multiply), evaluated on the frame's `px` axis values plus the sensor
offsets, so it is the same correction before or after `roi`. The legacy map
was built on the cropped shape instead.

## Execution units

`engine.stream` is the streaming recipe orchestration boundary. The host supplies
explicit groups and a loader; no path/config discovery or output writes belong
here. Raw native arrays must be averaged before axis scaling and processing,
using mean rather than nanmean — and folded into a running sum as each
member loads (`_Sum`, in the intermediate dtype `np.mean` would use), so a
raw-bin unit holds one native frame and one accumulator however many shots
the bin has (#1025: a 5000-shot noscan is one bin; collecting its frames
first wedged the portal). For a bin of one dtype and frames of more than
one element the quotient equals the stacked `np.mean` bit for bit
(`test_raw_bin_fold_equals_the_stacked_mean_bit_for_bit`; a stack of 1×1
frames sums pairwise and can differ in the last bit); a member whose dtype
would promote the accumulator is refused, since no fold reproduces the
stack's promoted sum. `test_a_long_raw_bin_average_keeps_at_most_two_raw_frames_alive`
pins the memory shape. Preserve both full bin membership (legacy
scalar propagation) and actual loaded contributors. Failures are explicit
outcomes, and raw buffers are released before yielding. Load in declared order
for reproducible sums; sources can reuse buffers, so snapshot each returned
array. This runner does not replace scan grouping, scalar/output sinks or the
factory by itself. Pure analyze/analyze_compiled remain loaded-input-only APIs.

`run_units(..., workers=N)` is the one pool (#1003). `workers <= 1` is the
serial loop, no pool built. Above that, a `spawn` `ProcessPoolExecutor`
(the hosts are threaded service processes — never fork them) receives the
recipe, the bound inputs and the loader **once per worker** through its
initializer, each worker reads and analyzes its own groups, and outcomes
are yielded **in declared group order** through a window of `2 × workers`
in flight — so whatever the host accumulates sees the serial sequence and
every number is the serial run's; that is the acceptance rule, not a
tolerance. Worker log records reach the parent's loggers through a
`QueueHandler`/`QueueListener` pair (at the parent's root level or above;
an algorithm's `logger.warning` must never vanish in a worker). Closing
the iterator shuts the pool down (in-flight groups finish so workers exit
through their `atexit` handlers; queued ones are dropped). A host killed
without reaching that `finally` still leaves no orphan: every worker exits
when its parent's sentinel fires (`_exit_with_parent`). A loader that is
also a context manager is entered once per run and once per worker — the
protocol a source uses to keep one stack handle. Two rules this imposes on
step and measure authors: **every step/measure/summary registers at import
time** (a spawned worker rebuilds the registry by importing
`geecs_analysis.steps` / `.measures`; unpickling a spec imports only its
own module), and **no step keeps cross-shot state**. Host concerns —
`cpu_count`, config, the small-run floor — live in ScanAnalysis
(`core_workers`), never here. The loader must pickle; a plain callable
works (a dict's `__getitem__`), a host source implements
`__getstate__`. Under pytest's importlib mode a test loader class must
live in a real module on `sys.path` (`tests/test_engine_pool.py` writes one).

`Measurement`, `Frame` and `Axis` pickle for exactly this (the scalar view
travels as a dict and is restored read-only; unpickled arrays are re-frozen
in data-utils); keep `__getstate__`/`__setstate__` in step with the fields.

`engine.average.average_results` owns the post-analysis summary conventions:
noscan uses ordinary means and omits shot overlays; bin summaries use nanmean
and average projections. Never re-analyze the averaged processed frame to
produce mean scalars. Trace samples AND coordinates reduce at the recipe's
storage dtype, preserving float32 accumulation and the legacy index-wise axis
average. This is deliberately not a general alignment/resampling operation. Mismatched shapes skip the averaged figure; unit/rank and camera-axis
mismatches raise. Aggregate frames have no individual shot identity.

`RunningAverage` is that fold one measurement at a time, and
`average_results` is built on it — one definition. Camera frames,
projections and markers accumulate as a float64 sum (plus a per-element
count in bin mode, the `nanmean` shape), so memory is one frame however
many are folded; the sequential fold is numpy's own order for reducing a
stack along its first axis, so the quotient equals `np.mean`/`np.nanmean`
over the stack **bit for bit** for frames of more than one element (a stack
of 1×1 frames reduces along a contiguous axis, pairwise) — pinned against
the stack and by `test_saved_averages_match_old_results_without_reanalysis`
(expected values generated at `legacy-analysis-final`).
Traces fold the same way, coordinates and samples together, in an
accumulator of the recipe's storage dtype (the dtype the stacked reduction
used, so float32 accumulation is preserved) — bit for bit, pinned by
`test_trace_fold_equals_the_stacked_reduction_bit_for_bit`. A bin-mode sum
builds its per-element count only at the first NaN (a NaN-free count is the
number folded), so a NaN-free accumulator is one array. Scalars are a
few floats per unit and are kept and reduced at the end, because numpy's
pairwise 1-D sum is *not* a running sum. A mixed shape marks the average
and `result()` is `None`; later results still fold for their scalars.
