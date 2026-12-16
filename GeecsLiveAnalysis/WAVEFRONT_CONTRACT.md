# Live wavefront PV contract

What `geecs-live-wavefront` serves over Channel Access under its own prefix,
`<experiment>:<analysis>:`: the wavefront of a HASO's raw stream, computed by
Imagine Optic's WaveKit. `geecs_live_analysis/wavefront/ioc.py` builds it and
`tests/test_ioc.py` reads it back. A page or a screen is written against this.

**One frame, one wavefront.** Every per-frame record carries the frame's own
stamp. A frame with no wavefront (dark, refused by WaveKit) posts NaN in every
map and number, never the last one again, and says why in `LastError_RBV`. Such a
NaN raises no alarm: it is the answer, not a record in trouble. The
newest frame wins: one that arrives while another is computed replaces the one
waiting, counted in `Dropped_RBV`. A frame that takes longer than every
limit (a hung data share) ends the IOC, which its container restarts: the
records never hold an old wavefront as if it were new.

**The same numbers as a scan's analysis.** The engine is the `haso` measure with
`lift: false` (the live records) or `true` (`Lift:`). A recipe with the same
filters, mask, background and reference gives the same values. Nothing here is
read from a recipe, and no put here changes one.

## The live wavefront, without LIFT

| Record | Type | What |
|---|---|---|
| `PhaseMap_RBV` | waveform FLOAT, um | the processed phase: after the reference, the pupil and what is removed. One value per microlens, row 0 first, `MapY_RBV` rows of `MapX_RBV`; NaN outside the pupil |
| `RawPhaseMap_RBV` | waveform FLOAT, um | the frame's own phase, before all three |
| `IntensityMap_RBV` | waveform FLOAT, counts | each microlens's light |
| `SlopesXMap_RBV`, `SlopesYMap_RBV` | waveform FLOAT, mrad | the processed slopes |
| `PhaseRms_RBV`, `PhasePv_RBV` | ai, um | of the processed phase in the pupil |
| `Valid_RBV` | bi: None / Valid | whether this frame has a wavefront |
| `UniqueId_RBV` | longin | the frame's id, posted last: the frame's other records are there |
| `AnalysisTime_RBV` | ai, ms | |
| `Revision_RBV` | longin | the settings' revision it was computed with: a frame already being computed when a put completes still has the old one |
| `LastError_RBV` | long string | why this frame has no wavefront; empty when it has |
| `MapX_RBV`, `MapY_RBV` | longin | the grid |
| `Width_RBV`, `Height_RBV` | ai, mm | the sensor: the maps cover it |

## The frame's light

| Record | Type | What |
|---|---|---|
| `Light_RBV` | mbbi: OK / Too bright / Dark | *Too bright*: at least the instance's `bright_percent` of the pixels at full scale. A warning: WaveKit may still answer. *Dark*: the brightest pixel under `dark_counts`; WaveKit is not asked |
| `RawMax_RBV` | longin | the brightest pixel |
| `Saturated_RBV` | ai, % | pixels at full scale |

## LIFT, on request

Only on an instance whose sensor has it (`lift_factor` over 1). It has a WaveKit
process of its own, so the live records go on.

| Record | Type | What |
|---|---|---|
| `Lift:Compute` | bo | put 1: LIFT on the newest frame. While one is computing, the last frame asked about is next |
| `Lift:Follow` | bo: Off / On | on: each time LIFT ends, it goes on to the newest frame. Off after a restart |
| `Lift:State_RBV` | mbbi: Idle / Computing / Failed | |
| `Lift:PhaseMap_RBV` ... `Lift:MapY_RBV` | | the live records' names and meanings, on LIFT's grid, for the frame `Lift:UniqueId_RBV` |

## Settings: shared, kept over a restart

| Record | Type | What |
|---|---|---|
| `Pupil:Enable` | bo | off: the sensor's own pupil |
| `Pupil:Left`, `Right`, `Top`, `Bottom` | ao, mm | from the sensor's top left corner, clamped to it. A microlens is in when its centre is, so one pupil holds with LIFT on or off |
| `Remove:TiltX`, `TiltY`, `Curvature`, `Astigmatism0`, `Astigmatism45` | bo | what WaveKit removes before the processed phase |
| `GrabFrames` | longout, 1 to 100 | the frames a grab averages |
| `Background:Grab`, `Reference:Grab` | bo | put 1: the mean of the next `GrabFrames` frames |
| `Background:Clear`, `Reference:Clear` | bo | forget it |
| `Background:Enable`, `Reference:Enable` | bo | subtract it: the background from the pixels, the reference's slopes from the frame's. On with nothing held, a frame has no wavefront, and says so |
| `Background:State_RBV`, `Reference:State_RBV` | mbbi: None / Grabbing / Held | |
| `Background:Taken_RBV`, `Reference:Taken_RBV` | long string | when, and of how many frames |
| `SettingsRevision_RBV` | longin | counts every change of a setting, a background or a reference since the start |
| `SettingsError_RBV` | long string | why the last put was not taken, or a grab not kept. The setting then reads what runs, not what was put, and a monitor sees neither: a client that puts watches this record, or reads the setting back |

A put completes once it is taken: the next frame started runs with it. A
background or reference is kept with its sensor, and one another sensor left
behind is not used.

## Counters and identity

`Received_RBV`, `Dropped_RBV`, `Analysed_RBV`, `Connected_RBV`, `StreamStatus_RBV`,
`Stream_RBV` and `Core_RBV` mean what they do in [PV_CONTRACT.md](PV_CONTRACT.md);
`SensorConfig_RBV` is the WaveKit configuration's file name.

No write is behind access security yet, as for a live analysis.
