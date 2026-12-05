# GeecsLiveAnalysis PV contract

What one live analysis instance serves over Channel Access, under its
own prefix `<experiment>:<analysis>:`. A panel, a loop or the archiver is
written against this page. `geecs_live_analysis/ioc.py` builds it, and
`tests/test_ioc.py` reads it back end to end.

Every per-frame record carries **the frame's own stamp**: the NTNDArray's
`timeStamp`, the driver's time for that frame. Its time is never the
moment the analysis finished.

## Per frame

| Record | Type | What |
|---|---|---|
| `<scalar>_RBV` | ai | each scalar the recipe's measure declares (`emitted_scalars()`), named as the recipe names it (`x_CoM_RBV`, `image_total_RBV`). NaN when the frame's analysis failed |
| `RawMax_RBV` | ai | the raw frame's largest pixel, before any recipe step |
| `SaturatedPixels_RBV` | longin | raw pixels at or above the instance's `saturation` level (0 when no level is set) |
| `UniqueId_RBV` | longin | the frame's id (the NTNDArray's `uniqueId`, areaDetector's `UniqueId`) |
| `Flags_RBV` | longin | the frame's flags, the same word as the sample's element 1 |
| `AnalysisTime_RBV` | ai, ms | the time from taking the frame to its result |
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

**A loop on a live analysis sets its no-beam mask to 2 and puts bit 0 in
its invalid mask** (`invalid_mask` 5, or 1 on a camera whose spot is
meant to saturate). The bit values match the wavefront sensor's
(`FitFailed` 1, `LowPower` 2, `Saturated` 4), but its masks do not
apply here: a no-beam mask of 3, the WFS's and the loop engine's
default, would read a failed analysis as no beam.

## Counters and identity

| Record | Type | What |
|---|---|---|
| `Received_RBV` | longin | frames the stream delivered since start |
| `Dropped_RBV` | longin | frames replaced by a newer one before they were analysed. The analysis takes the newest frame, so a rising count means the recipe is slower than the camera |
| `Analysed_RBV` | longin | frames analysed since start |
| `Recipe_RBV` | long string | `<recipe file>@<first 12 hex of its sha256>`: the recipe every result came from |
| `SampleLayout_RBV` | long string | the sample's element names, comma-joined |
| `Stream_RBV` | long string | the PV the frames come from |
| `StreamStatus_RBV` | long string | the stream's last connection event (empty while it has had none) |
| `LastError_RBV` | long string | the last failed frame's error |

## Not yet

- Settings that can be changed live (named recipe variants, tunable fields).
- Calibration inputs and their versions.
- Inputs from other devices.

Until those land, an instance runs only a recipe that needs nothing but
the frame, and refuses any other at start.
