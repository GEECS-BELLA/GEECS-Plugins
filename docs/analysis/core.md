# The analysis core (GEECS-Analysis)

GEECS-Analysis is the one analysis core. Every per-shot number in the
suite (a beam's centroid and size, a FROG retrieval, a magnetic
spectrometer's spectrum, a HASO wavefront, a trace's integral) comes from
it, whichever program asks. The design of record is
[`GEECS-Analysis/CLAUDE.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GEECS-Analysis/CLAUDE.md).

## One recipe

A **recipe** is a YAML document (`geecs_schemas.analysis.AnalysisRecipe`,
format 3) describing how to analyse one device's frames:

- its **input** (which device, which file kind, image or trace);
- an ordered list of **steps**, each a pure frame → frame operation:
  background, masks, ROI, filters, rotation, thresholds;
- one **measure**, which turns the processed frame into named scalars
  (and, for some, auxiliary frames);
- the per-frame **figure** and the scan **summaries** (averages, binned
  plots) a scan run draws.

The core compiles a recipe once against its registry of steps and
measures (unknown names or parameters are refused at compile time) and
then measures each frame. Steps read no files and write nothing; the
program running the recipe loads the frames and stores the results. So
the same file means the same thing everywhere.

Every step, measure and summary, with its parameters, worked figures and
the meaning of each scalar, is in the
**[recipe reference](../sites/analysis_recipes/index.html)**.

## Its runners

| Runner | When | Where the results go |
|---|---|---|
| **ScanAnalysis** (`CoreScanAnalyzer`) | After a scan, on request: a scan at a time from the Data Portal's Analysis tab, or from Python | The scan's s-file and `analysis/ScanNNN/` tree: scalars, averages, bins, figures |
| **The analysis worker** (GeecsAnalysisWorker, `scan-analysis-worker`) | A day at a time: an analysis group over a day's scans, or a watch an operator starts from the portal's day page | The same, through ScanAnalysis' task queue |
| **The Data Portal's preview** | While editing a recipe, on one shot or the scan's first shots | The browser only; a preview writes nothing |
| **GeecsLiveAnalysis** | Live, on every frame of one device's raw PVA stream | PVs served by its own soft IOC, beside the device's IOC |
| **The optimizer** (GeecsBluesky's `optimize`) | During an optimization scan, on timestamp-matched live frames | The objective the optimizer is told, and the run's `optimization` stream |

A new analysis is therefore always a GEECS-Analysis step or measure,
never code in a runner: the live analysis computes nothing of its own
beyond two raw-frame values (peak and saturated pixels), and the
optimizer compiles the same recipe the post-scan run uses.

The live analysis serves its results under the PV names in
[`GeecsLiveAnalysis/PV_CONTRACT.md`](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsLiveAnalysis/PV_CONTRACT.md);
the Control Room's
[live-analysis page](../web_services/control_room.md#the-live-analysis-page)
draws them. It reads the device's raw frames only (never a frame after an
ROI or transform plugin), so its numbers match an offline run on the
saved frames.

## Writing and running a recipe

- Edit a recipe in the [Configurator](../web_services/configurator.md),
  opened from the portal's Analysis tab; preview it on a shot there.
- Run it over a scan from the [Data Portal](../web_services/data_portal.md),
  or over a day through the analysis worker.
- From Python: the
  [analysis without the portal](examples/analysis_without_the_portal.ipynb)
  notebook, or the [Scan Analysis overview](../scan_analysis/overview.md).

The end-to-end walkthrough is the [Analysis tutorial](../tutorials/analysis.md).

## Where to next

- [Scan Analysis](../scan_analysis/overview.md): the post-scan runner,
  task queue and outputs.
- [HASO wavefront](haso.md) and
  [Spectral interferometry](spectral_interferometry.md): two measures that
  need a vendor program or a reference.
- [Data Utils](../geecs_data_utils/overview.md): how frames and scans are
  found and read.
