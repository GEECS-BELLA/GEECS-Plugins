# GeecsLiveAnalysis PV contract

What one live analysis instance serves over Channel Access, under its
own prefix `<experiment>:<analysis>:`. A panel, a loop or the archiver is
written against this page. `geecs_live_analysis/ioc.py` builds it, and
`tests/test_ioc.py` reads it back end to end.

Every per-frame record carries **the frame's own stamp**: the NTNDArray's
`timeStamp`, the driver's time for that frame. Its time is never the
moment the analysis finished. Each one posts a monitor on every analysed
frame, an unchanged value included, so a monitor sees every frame's stamp.

A frame is analysed once. The camera's held frame, delivered again when
the stream reconnects, is not a new frame and posts nothing. The first
sample after the analysis starts may be a frame taken before the start
(the camera's held frame): judge it by its stamp.

Every fixed record below carries a one-line `DESC` of what it is (39
characters at most, `RECORD_DESC` in `ioc.py`), so a client that shows
descriptions (Phoebus, the archiver, the assistant's channel finder) has
it; a recipe's scalars and `Measure:<name>` records carry none.

A compressed stream (a codec plugin upstream), or a frame whose pixel
count disagrees with its dimensions, is refused frame by frame: nothing
is posted for it, and `StreamStatus_RBV` says why.

## Per frame

| Record | Type | What |
|---|---|---|
| `<scalar>_RBV` | ai | each scalar the recipe's measure declares (`emitted_scalars()`), named as the recipe names it (`x_CoM_RBV`, `image_total_RBV`), each character a record name cannot hold (a space: the `ict` measure's `ICT Signal Peak_us` is `ICT_Signal_Peak_us_RBV`) written `_`; two scalars that would share a record are refused at start. NaN when the frame's analysis failed |
| `RawMax_RBV` | ai | the raw frame's largest pixel, before any recipe step (a scope: the measured channel's largest sample, in volts; NaN when the capture was refused) |
| `SaturatedPixels_RBV` | longin | raw pixels at or above the instance's `saturation` level (0 when no level is set). A scope: the measured channel's samples at or above the level, in volts; one-sided, so a negative pulse clipped at the range's bottom is not counted |
| `UniqueId_RBV` | longin | the frame's id (the NTNDArray's `uniqueId`, areaDetector's `UniqueId`) |
| `Flags_RBV` | longin | the frame's flags, the same word as the sample's element 1 |
| `Note_RBV` | long string | what the measure says of the last frame (`frog_quick`: why there is no pulse, or why not to trust it); empty when nothing. It carries no shot: the next frame's may follow at once |
| `AnalysisTime_RBV` | ai, ms | the analysis's own time for the frame: the recipe and the host values. It excludes the wait for the frame and the post |
| `Sample_RBV` | waveform DOUBLE | **what a loop reads**: one frame's values, posted after the records above (see below) |

## The sample

`Sample_RBV` is posted once per analysed frame.

| Element | What |
|---|---|
| 0 | `UniqueId` |
| 1 | `Flags` |
| 2… | the instance's `sample.elements`, in order: recipe scalars or host values (`raw_max`, `saturated_pixels`) |

`SampleLayout_RBV` serves the names of these elements, comma-joined.

The layout is **append-only**. A client reads by index and ignores a longer
array. An element is added only at the end, and is never removed or
reordered while a loop reads it.

### Flags

The analysis judges no result. A flag reports a condition, and the client
decides what it means: a loop does this through its instance's no-beam and
invalid masks.

| Bit | Value | Name | When |
|---|---|---|---|
| 0 | 1 | `NoResult` | the analysis raised: every recipe scalar is NaN. A NaN in one value (a width on a weak spot) does not set it, so appending an element never changes the flags; a client checks the finiteness of the elements it uses |
| 1 | 2 | `NoBeam` | on a frame the analysis ran on, the instance's `no_beam` rule holds: its value is below its level, or not finite. Never set with `NoResult` |
| 2 | 4 | `Saturated` | a raw pixel is at or above the instance's `saturation` level |
| 3 | 8 | `Edited` | the frame was analysed with steps put while the analysis ran that differ from the recipe file's ("Settings" below): its numbers are not the file's recipe's |

**A wrong beam carries no flag bit.** A recipe whose `beam` measure says
what it expects serves `beam_ok` as a scalar (1 or 0 on every frame the
analysis ran on; NaN with `NoResult`, like every recipe scalar), and
as a sample element where the instance lists it: an element like any
other. A loop that must hold on a wrong beam checks that element (its
Invalid hold) and holds unless it is 1. No beam stays the instance's `no_beam` rule.

**A loop on a live analysis sets its no-beam mask to 2 and puts bit 0 in
its invalid mask** (`invalid_mask` 5, or 1 on a camera whose spot is
meant to saturate). The bit values match the wavefront sensor's
(`FitFailed` 1, `LowPower` 2, `Saturated` 4), but its masks do not
apply here: a no-beam mask of 3, the WFS's and the loop engine's
default, would read a failed analysis as no beam.

## The curves

Only on a recipe whose measure has any (`frog_quick`: a pulse, its spectrum and the
two traces).

| Record | Type | What |
|---|---|---|
| `Curves_RBV` | waveform DOUBLE | **one frame's curves in one array**, so no reader puts one frame's phase on another's intensity. Posted before the sample, with the frame's stamp |
| `CurvesLayout_RBV` | long string | JSON, fixed from the start: `[{"name", "unit", "shape", "axes": [[label, unit], …]}, …]` |

Element 0 of `Curves_RBV` is the frame's `UniqueId`, element 1 the `Analysed_RBV` it
was posted with: an id alone can come again (a camera restarted), the two together
name one frame, so a reader that holds an array knows whether it is the newest. Then each curve of the layout in
order: its values (a trace row by row), then the points of each of its axes, one per
element of `shape`. NaN is no value: a phase where there is no light, a whole curve on
a frame with no result, the end of a line shorter than its shape.

## Counters and identity

| Record | Type | What |
|---|---|---|
| `Received_RBV` | longin | frames the stream delivered since start |
| `Dropped_RBV` | longin | frames dropped by the analysis: replaced by a newer one before they were analysed, or analysed with steps that changed before the result could be posted (below, "Settings"). The analysis takes the newest frame, so a rising count means the recipe is slower than the camera. Frames the PVA monitor's own queue squashed are not counted; the gap between consecutive `UniqueId`s is the camera's full count |
| `Analysed_RBV` | longin | frames analysed since start |
| `Recipe_RBV` | long string | `<recipe file>@<first 12 hex of its sha256>`: the recipe every result came from |
| `Core_RBV` | long string | `geecs-analysis <version> @<commit>`: the analysis core that computed every result, and the commit its image was built from (no commit outside the image). The same recipe gives the scan's numbers only under the same core |
| `SampleLayout_RBV` | long string | the sample's element names, comma-joined |
| `Stream_RBV` | long string | the PV the frames come from |
| `Connected_RBV` | bi | `Connected` while good frames arrive; `Disconnected` after a disconnect or a refused frame, until the next good frame. A loop puts it in its checks: the per-frame records keep their last values while it is `Disconnected` |
| `StreamStatus_RBV` | long string | the stream's last event, in words (empty while it has had none) |
| `LastError_RBV` | long string | the last failed frame's error |

## Settings: the recipe's steps, changed while it runs

An instance that says `live_steps: true` takes the recipe's **steps** (its
ROI, background, masks, filters) while it runs. The recipe file stays what
the analysis starts on: an edit is not written to it and does not survive a
restart. The input, the measure's kind, and so the scalars and the sample's
layout are the file's and cannot be put.

An instance whose `live_measure` names some of its **measure's numbers** (a
FROG's calibration, iterations, longest time) takes those while it runs, by the
same rules: each is a record of its own, and everything below about an edit (its
revision, its flag, a refusal, a revert, the longest a frame may take) is true of
one. An edit is every client's: one analysis runs, and every reader of its
records gets the edited numbers.

| Record | Type | What |
|---|---|---|
| `Steps` | long string (4096) | **put**: the steps as a JSON list, the recipe's own `steps` (`[{"step": "roi", "bounds": [[200, 300], [200, 400]]}, …]`). Validated as the file's recipe is, with these steps in place of the file's; taken between frames, so a frame is analysed and flagged with one recipe. It holds the text as last put and taken (the file's steps at start and after a revert): display `Steps_RBV` |
| `Steps_RBV` | long string (4096) | the steps running, in one spelling: JSON with sorted keys and no spaces, each step its name and the parameters that differ from the step's defaults, as validated (`"10"`, `10` and `10.0` are one level) |
| `Measure:<name>` | ao or longout | **put**: a number of the measure, for each name in `live_measure`, as the recipe names it and in its units (`Measure:delt`). A whole number of the recipe's is a longout. Refused: what the measure's own limits refuse, and a value that would change which values or curves are served |
| `Measure:<name>_RBV` | ai or longin | the number running |
| `MeasureEdits_RBV` | long string | JSON: the measure's numbers that differ from the file's as read at the start (`{"delt":0.9666}`); empty when none. The file may have changed since: a client that saves into it compares every `Measure:<name>_RBV` |
| `Revert` | bo | put 1: the recipe file's steps and measure again, as read at the start |
| `Edited_RBV` | bi | `File`, or `Edited` while the steps or the measure running differ from the file's, compared as validated |
| `Revision_RBV` | longin | counts every change of the steps or the measure taken since the start, a revert included; 0 is the file as started. Posted before the sample of the first frame computed with it, and no sample computed with an older revision is posted after it: a frame in analysis when the steps change is dropped, counted in `Dropped_RBV`. **A loop that must not act across a change of its measurement puts this in its snapshot** (it trips `Changed`), and sees an edit lost to a restart the same way |
| `Applied_RBV` | long string | what computes a frame now: `Recipe_RBV`'s identity, then `+<first 12 hex of the sha256 of Steps_RBV>` while edited; when `MeasureEdits_RBV` is not empty, of `Steps_RBV`, a newline and `MeasureEdits_RBV`. The same edit in two spellings is one identity |
| `Refused_RBV` | longin | puts of steps or of a number refused since the start, and reverts the analysis made itself (below) |
| `SettingsError_RBV` | long string | why the last put was refused; empty after one that was taken |

**A put completes once it is settled.** `Steps`, `Measure:<name>` and `Revert` are blocking:
when a put with callback returns, the steps are taken and every record
above shows it, or the put was refused. A refused put changes nothing and
completes **without a Channel Access error**: the record keeps its value,
`Refused_RBV` counts it and `SettingsError_RBV` says why. So after its put
completes a client reads `Steps_RBV`: the steps it put, in the one
spelling, or what ran before. (Counters are shared between clients: which
of `Revision_RBV` and `Refused_RBV` moved says what happened, not whose
put it was. Steps that already run move neither.) Refused: an instance
without `live_steps` (every put), text that is not a JSON list, steps
whose one spelling is 4096 bytes or longer, and whatever the file's own
recipe would be refused for at start. Nothing a client can put raises in
the IOC.

Every frame analysed while `Edited` carries flag bit 3 (8), in
`Flags_RBV` and the sample: a scan or a loop can tell a live number that
is not the committed recipe's.

**An edit can cost more than the file's recipe** (a filter over the whole
frame, twenty starts). With an edit put, a frame that takes longer than the instance's
`live_steps_timeout_s` (10 s unless it says otherwise) sends the analysis
back to the file's recipe, counted in `Refused_RBV` and worded in
`SettingsError_RBV`. The frame in flight still runs to its end on the
steps it started with, and until it ends the per-frame records do not
move. What is timed, and reverted, is the steps that frame started with:
steps put while it is still in flight stay, and run from the next frame.
The file's own steps are never timed: their cost is the file's.

Any client whose Channel Access reaches the IOC can put: an instance says
`live_steps` only where that is meant. A recipe file whose steps are 4096
bytes or longer as text is refused at start by an instance with
`live_steps`; without it the instance runs and `Steps_RBV` is cut.

## Not yet

- Named recipe variants; keeping an edit by committing it to the recipe.
- Access security on the settings (who may put).
- Calibration inputs and their versions.
- Inputs from other devices.

Until those land, an instance runs only a recipe that needs nothing but
the frame, and refuses any other at start.
