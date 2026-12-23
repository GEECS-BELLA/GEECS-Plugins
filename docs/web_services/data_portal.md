# Data Portal

The Data Portal shows what a scan recorded, in any browser on the lab
network: pick a day, pick a scan, then look at its metadata, plot its
scalars, map a 2D scan, page through camera images and traces, and run a
saved analysis. It never changes recorded data, with one exception: the
`.himg` compaction, which deletes files only after you type the scan's
number. It writes analysis output when you press **run**, your settings
set as you click, and, through the configurator and the logbook, the
shared sets you save, the plots you send and a scan type's plots you post.

It runs on the services box on port **8200** (`/portal` behind the
site's front door), beside the [scanner](scanner.md) (8300) and the
[logbook](logbook.md) (8400); where each runs is the
[fleet map](../platform/fleet_map.md).

## Open a day

The front page lists days. Open one to get that day's scans in a table:
scan number, time, mode (no-scan, 1D, grid), what was scanned, description, shot
count and status. The shot count is the shots the scan recorded. When that
differs from the plan, the plan follows it (`7 / 10`). While a scan is still
recording, the plan shows alone, marked "planned". The **filter** box narrows
the table by any of those words.
The arrows either side of the date step to the previous and next day.

Click a scan to open its run page.

## Analyze a whole day

Where the site runs the analysis worker, the day page has **Analyze
this day…**. It opens a drawer:

- Pick an **analysis group**, untick any analyzer to leave out, and
  optionally narrow the **scans** (`5-12, 20`; empty is all). Scans
  already analyzed are skipped unless you tick **redo**. Press **Run**.
- **Watch for new scans** has the worker look at the day every few
  seconds and analyze each new scan once it has settled (the scanner has
  closed it and its files have sat still). Nothing is redone. One watch
  at a time: starting one replaces the last.
- **Jobs** lists the worker's runs and their progress.

The worker is its own service: a job or a watch keeps going when the page
or the portal closes, until you stop it or the worker restarts. Each
scan's results are recorded in its `analysis_status/` folder, which is how
a later run knows what is done. The drawer and the Analysis tab below run
the same recipes.

## Find your way around a scan

The left rail of the run page says where you are (experiment, day, scan
number, mode, shot count, status, start time) and how to move:

- **‹ day / day ›** go to the same scan number on the neighbouring day
  (or its latest scan); the date itself goes back to the day list.
- **‹ scan / scan ›** and the scan dropdown step through the day.
- **latest** opens the day's newest scan, as the share lists it when you
  click (a scan taken since the page opened included). The Plot and
  Images pages have the same **Latest** button under their day and scan
  boxes.
- **log ↗** opens this scan's entry in the [logbook](logbook.md), when
  the portal knows where the logbook is.
The open tab is in the page's URL, so a link you copy opens the same tab.
The Plot and Images tabs keep your choices in your settings set instead:
a small file on the portal's own host (its service state directory), not
on the data share, saved as you click. To keep a set for others, or for
yourself on another portal, use **Save as** in the Settings drawer: it is
committed to the configs repo under your name (as a scanner preset is) and
opens as `shared/<name>` on every portal of the experiment. The drawer's
set picker searches as you type, every word in any order, so a long list
of shared sets stays easy to find. Changing a shared set copies it into
your own set; the shared one changes only by another Save as onto its name,
which asks first.

## The tabs

- **Overview** — the scan's metadata and settings as recorded.
- **Plot** — its own page, GEECSplotter's: up to three scalars against
  the shot number or another scalar, per shot or **binned**, with shot
  filters, fits and display settings, all kept in your named settings
  set. The page gives the notebook cell that reproduces the figure from
  Python, and its toolbar can copy the plot or **send** it into this
  scan's logbook entry. A sent plot takes its settings with it: the
  entry's "Plot settings as sent" line links a copy of your settings set
  as it was at that moment, which later changes to the set do not touch.
  The send drawer's **description** box takes your own words about the
  plot: they go into the entry as text, in its "Notes on the plots" list
  above the pictures, named by the plot.
  Scans from another experiment than the portal's
  own have no Plot tab.

  Its **2-D map** view (the switch above the plot) maps any scalar over
  two scan variables: each cell shows the scalar's average (mean or
  median) and, beside it, its error (standard error of the mean, or
  others), chosen separately. X starts as the scan variable; pick the
  Y axis in the rail. Click a cell for its readbacks, sample count and
  member shots, or open that cell's images on the Images tab.
- **Images** — its own page beside Plot, reading the same settings set:
  one camera's strip of tiles, one per bin (its shots' average) or one
  per shot, with the colour map, levels and region of interest you
  chose. Click a tile to see it full size underneath, and step with
  ‹ ›. On a single shot, the **processing** choice runs a saved recipe's
  processing as a preview, without writing anything. A spectrometer or
  scope has no strip: it shows one shot's trace at a time, as an
  interactive plot. A 2-D map cell's **View this cell's images** opens
  this page on that cell's bin. The Plot page's shot filters apply here
  too: a bin averages only the shots they keep.

  **Bins** (the ⚙ bins drawer, on the Plot page's toolbar and in the
  Images rail) are shared by both pages. By default a bin is the
  scanner's `Bin #`. To bin a no-scan, or any scan, by something you
  measured, pick **bin by: X axis** (whichever X the Plot page shows; it
  follows when you change X, and with X the shot number, as on a no-scan,
  it splits the shots into runs of shot numbers) or **column** (one you name), and how the
  bins are made: each value, a width, *this many, equal width* over the
  values' range, or *this many, equal shots* (quantiles); a width or a
  count that would make more than 5000 bins is refused. The Images
  strip then shows one tile per bin, its shots' average, captioned with
  the bin's centre and its shot count; the Plot page's binned view draws
  the same bins. Only the shots the filters keep set the range. Switch
  back to **Bin #** to bin as the scanner did.

  **What a column means.** Hover over a column in any pick list to read
  its description; the picked X and Y show theirs under the picker, and
  columns marked outdated or not used are greyed. **What every column
  means** (under the Y picker) lists every column of the open scan with
  its alias and description, with a filter and a switch for the ones
  nobody has described yet. The descriptions come from the experiment's
  `column_descriptions.yaml` in the configs repo, which you edit in the
  configurator (a key is the column's device name or its alias). A
  column an analysis recipe writes needs no entry: its description comes
  from the recipe's measure, and an entry in the file replaces it.
- **Analysis** — shown when the portal has an analysis configuration.
  See below.

## Run an analysis on a scan

The Analysis tab lists every saved analysis recipe that applies to this
scan (its device has data in the scan); the rest are folded away.

1. Press **run** on a recipe. The badge goes *queued* → *running* →
   *done* (or *failed*, with the error and the run's log). Only one run
   per scan at a time. Under the badge, a finished run says how many of
   its shots (or bins) succeeded, and counts what went wrong along the
   way: units that failed, shots whose file would not load, figures or
   scalar columns not written, and NaN values. A run that finished with
   any of those failures shows *done · degraded* rather than
   green; a run where every shot failed is *failed*, and one where no shot
   had a data file is *no_data*. NaN values are counted but do not by
   themselves make a run degraded; neither does a small scan drawing no
   summary figure.
2. The results appear in the tab: summary figures inline, per-bin
   figures behind a stepper, other files as links. The tab lists every
   file in the recipe's output folder, so it says *files may predate this
   run*: a figure an earlier run wrote and this one did not is still
   there. After a portal restart there is no run record, and it says
   *freshness unknown*. They are saved under
   the day's `analysis/ScanNNN/` folder, and the scalars the recipe
   computes are added to the scan's `analysis/sNNN.txt`, so they show up
   as new columns on the Plot page.
3. Re-running replaces those outputs; the raw data is never touched. Each
   of the recipe's scalar columns is rewritten on every shot the run
   analyzed: a shot whose analysis failed gets an empty cell, never the
   previous run's value. Shots the run did not reach (no file, or a file
   that would not load) keep what they had.

A missing scan folder is reported, never created.

Where the experiment configures them, the tab also lists the HASO `.himg`
data-management jobs: convert to a stack, compact, and restore. Compaction
deletes the `.himg` sources once every frame is checked against the stack
(restore rebuilds them byte for byte); its row says
*deletes files*, and it starts only after you type the scan's number
([HASO](../analysis/haso.md)).

## Post a scan type's plots to the logbook

A **scan type** says what kind of scan this was and which analyses show
it: a file in the configs repo (`scan_types/<name>.yaml`, edited in the
[configurator](configurator.md)) that lists recipes and **plot sets**:
shared settings sets of the Plot and Images pages (`shared/<name>`), each
with the page that draws it (`plot`: the XY plot or 2-D map, as the set's
own view says; `images`: the image grid). The Analysis tab's
**Post to the logbook** panel (shown when the portal has types and can
reach the logbook) posts them:

1. Pick the scan type, type your name, press **post plots**. The scan must
   have finished recording.
2. The type's analyses run where their summary figures are missing
   (tick **run again** to run them all). Then every summary figure goes
   into **one note** on the scan's logbook card, signed by you, under the
   type's name. Per-bin figures are not posted. After them come the plot sets,
   each drawn on this scan exactly as its page would draw it and send it,
   with the set's settings saved beside the picture and any fit's numbers
   written as text, as a plot you send by hand. Drawing a set saves nothing
   into it.
3. The note is an ordinary note in your name: edit it or delete it in the
   logbook. Posting again rewrites the same note. Once anyone (you
   included) has edited it, it is never rewritten; the next post makes a
   new note, which links the edited one.

A recipe that is not loadable here, fails, or draws no summary, and a plot
set its page cannot draw (a 2-D map with no axes, a camera this scan does
not have), is listed in the note under *Not posted*, and the rest still
go. An analysis that
deletes data files is never run from a scan type.

## Edit a recipe

Each recipe on the Analysis tab has an **edit** button. It opens the
configurator's editor in a drawer over the page, with this scan's data as
the preview input; the tab's **configurator ↗** link opens the
configurator itself, where the groups are too.

- Change the steps (background, crop, filters, masks) and the measure,
  pick the shot, then press **Preview** to see the result on that shot,
  drawn as a run draws it, and each of the recipe's summaries over the
  scan's first shots (the first four, so a summary there is a small
  sample, not the whole scan's). Press **live**, joined to the button, and the
  preview redraws after each edit; the choice is remembered in your browser.
  Preview saves nothing.
- Type your name and press **Save**. The portal checks the recipe first
  (it must bind to the analysis core); a refusal is drawn at the field and
  nothing is saved. Then the configurator commits it to the configs
  repository under your name. If someone else saved it since you opened
  it, it says so rather than overwriting their change.

What each step and measure does, what every scalar it writes means, and
worked examples are in the
[analysis recipe reference](../sites/analysis_recipes/index.html). The
[analysis tutorial](../tutorials/analysis.md) walks the whole path from
a recorded shot to s-file columns, including how to do the same from
Python without the portal.

## When something is wrong

- **No Analysis tab** — the portal was started without an analysis
  configuration, or its analysis extra is not installed. That is a
  deployment question; see the [fleet map](../platform/fleet_map.md).
- **An image says "no frame" for a shot** — that device did not record
  that shot. The portal never shows a neighbouring shot in its place.
- **A run fails** — the tab shows the error and the run's captured log.
  Fix the recipe with **edit**, preview it on a shot, and run again.
