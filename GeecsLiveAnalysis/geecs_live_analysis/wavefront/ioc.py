"""The records of ``WAVEFRONT_CONTRACT.md``, and the puts that change the settings.

Every put is blocking: it completes once it is taken, so the next frame
started after it runs with it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from geecs_live_analysis.ioc import FRAME, TEXT, core_identity, fit_text
from geecs_live_analysis.wavefront.config import WavefrontConfig
from geecs_live_analysis.wavefront.service import (
    LIGHT,
    MAPS,
    Store,
    Wavefront,
    reason,
)

log = logging.getLogger(__name__)

#: A per-frame number that is NaN on a frame with no wavefront. EPICS calls an
#: ``ai`` of NaN undefined, an INVALID alarm: here it is the answer, so no alarm.
#: Otherwise a dark sensor, or a LIFT nobody asked for, reads as a device in trouble.
NUMBER = {**FRAME, "UDFS": "NO_ALARM"}

#: Each map's record, under the live prefix and under ``Lift:``.
MAP_RECORDS = {
    "processed": ("PhaseMap_RBV", "um"),
    "raw_phase": ("RawPhaseMap_RBV", "um"),
    "intensity": ("IntensityMap_RBV", "counts"),
    "slopes_x": ("SlopesXMap_RBV", "mrad"),
    "slopes_y": ("SlopesYMap_RBV", "mrad"),
}
#: A setting's record: its field, and its units for a number.
SWITCHES = {
    "Pupil:Enable": "pupil_on",
    "Remove:TiltX": "tilt_x",
    "Remove:TiltY": "tilt_y",
    "Remove:Curvature": "curvature",
    "Remove:Astigmatism0": "astigmatism_0",
    "Remove:Astigmatism45": "astigmatism_45",
    "Background:Enable": "background_on",
    "Reference:Enable": "reference_on",
}
NUMBERS = {
    "Pupil:Left": "left",
    "Pupil:Right": "right",
    "Pupil:Top": "top",
    "Pupil:Bottom": "bottom",
}


@dataclass
class Group:
    """One wavefront's records: the live one's, or LIFT's."""

    prefix: str
    columns: int
    rows: int

    def build(self, builder) -> None:
        """Create the records (before ``iocInit``)."""
        p = self.prefix
        self.rms = builder.aIn(
            f"{p}PhaseRms_RBV", initial_value=math.nan, EGU="um", PREC=4, **NUMBER
        )
        self.pv = builder.aIn(
            f"{p}PhasePv_RBV", initial_value=math.nan, EGU="um", PREC=4, **NUMBER
        )
        self.unique_id = builder.longIn(f"{p}UniqueId_RBV", initial_value=0, **FRAME)
        self.valid = builder.boolIn(
            f"{p}Valid_RBV", "None", "Valid", initial_value=0, TSE=-2
        )
        self.time = builder.aIn(
            f"{p}AnalysisTime_RBV", initial_value=math.nan, EGU="ms", PREC=0, **NUMBER
        )
        self.revision = builder.longIn(f"{p}Revision_RBV", initial_value=0, **FRAME)
        self.error = builder.longStringIn(
            f"{p}LastError_RBV", initial_value="", length=TEXT, TSE=-2
        )
        self.x = builder.longIn(f"{p}MapX_RBV", initial_value=self.columns)
        self.y = builder.longIn(f"{p}MapY_RBV", initial_value=self.rows)
        size = self.columns * self.rows
        self.maps = {
            name: builder.WaveformIn(
                f"{p}{record}",
                initial_value=np.full(size, np.nan, np.float32),
                FTVL="FLOAT",
                EGU=units,
                TSE=-2,
            )
            for name, (record, units) in MAP_RECORDS.items()
        }
        self.empty = np.full(size, np.nan, np.float32)

    def post(self, result: Wavefront) -> None:
        """One frame's wavefront; with none, NaN everywhere, never the last one again."""
        stamp = result.timestamp
        good = bool(result.maps)
        for name, record in self.maps.items():
            values = result.maps[name].ravel() if good else self.empty
            record.set(values, timestamp=stamp)
        self.rms.set(result.rms, timestamp=stamp)
        self.pv.set(result.pv, timestamp=stamp)
        self.time.set(result.elapsed_ms, timestamp=stamp)
        self.valid.set(int(good), timestamp=stamp)
        self.revision.set(result.revision, timestamp=stamp)
        self.error.set(fit_text(result.error), timestamp=stamp)
        # Last: a client that sees the id finds the frame's other records posted.
        self.unique_id.set(result.unique_id, timestamp=stamp)


class WavefrontRecords:
    """Builds every record and takes every put; ``host`` runs what a put asks for."""

    def __init__(self, config: WavefrontConfig, store: Store, host) -> None:
        from softioc import builder

        self.config, self.store, self.host = config, store, host
        builder.SetDeviceName(config.prefix.rstrip(":"))
        grid = config.grid
        self.live = Group("", grid.columns, grid.rows)
        self.live.build(builder)
        self.light = builder.mbbIn("Light_RBV", *LIGHT, initial_value=0, TSE=-2)
        self.raw_max = builder.longIn("RawMax_RBV", initial_value=0, **FRAME)
        self.saturated = builder.aIn(
            "Saturated_RBV", initial_value=0.0, EGU="%", PREC=2, **FRAME
        )
        self.received = builder.longIn("Received_RBV", initial_value=0)
        self.dropped = builder.longIn("Dropped_RBV", initial_value=0)
        self.analysed = builder.longIn("Analysed_RBV", initial_value=0)
        self.connected = builder.boolIn(
            "Connected_RBV", "Disconnected", "Connected", initial_value=0
        )
        self.status = self._text(builder, "StreamStatus_RBV")
        self._text(builder, "Stream_RBV", config.stream)
        self._text(builder, "SensorConfig_RBV", config.sensor_config)
        self._text(builder, "Core_RBV", core_identity())
        builder.aIn("Width_RBV", initial_value=grid.width_mm, EGU="mm", PREC=2)
        builder.aIn("Height_RBV", initial_value=grid.height_mm, EGU="mm", PREC=2)
        self._settings(builder)
        self._grabs(builder)
        self.lift = None
        if grid.lift_factor > 1:
            self._lift(builder)
        self._count = 0

    @staticmethod
    def _text(builder, name: str, value: str = ""):
        return builder.longStringIn(name, initial_value=fit_text(value), length=TEXT)

    # ------------------------------------------------------------------ settings
    def _settings(self, builder) -> None:
        grid = self.config.grid
        self.limits = {"left": grid.width_mm, "right": grid.width_mm}
        self.limits.update(top=grid.height_mm, bottom=grid.height_mm)
        self.settings = {}
        self.settings_revision = builder.longIn("SettingsRevision_RBV", initial_value=0)
        self.setting_error = self._text(builder, "SettingsError_RBV")
        for record, name in SWITCHES.items():
            self.settings[name] = builder.boolOut(
                record,
                "Off",
                "On",
                initial_value=self._shown(name),
                on_update=self._put(name, bool),
                always_update=True,
                blocking=True,
            )
        for record, name in NUMBERS.items():
            high = self.limits[name]
            self.settings[name] = builder.aOut(
                record,
                initial_value=self._shown(name),
                EGU="mm",
                PREC=2,
                DRVL=0.0,
                DRVH=high,
                LOPR=0.0,
                HOPR=high,
                on_update=self._put(name, float),
                always_update=True,
                blocking=True,
            )
        self.settings["grab_frames"] = builder.longOut(
            "GrabFrames",
            initial_value=self._shown("grab_frames"),
            DRVL=1,
            DRVH=100,
            on_update=self._put("grab_frames", int),
            always_update=True,
            blocking=True,
        )

    def _put(self, name: str, kind):
        def take(value) -> None:
            try:
                self.store.change(**{name: kind(value)})
            except Exception as exc:  # never out of a record's handler
                log.exception("a put of %s was not taken", name)
                self.setting_error.set(fit_text(f"{name}: {reason(exc)}"))
                # The record shows what runs, not what was asked for.
                self.settings[name].set(self._shown(name), process=False)
            else:
                self.setting_error.set("")
            self._show_revision()

        return take

    def _show_revision(self) -> None:
        with self.store.lock:  # two threads change it: never the older number last
            self.settings_revision.set(self.store.revision)

    def _shown(self, name: str):
        """A setting as its record holds it: a pupil's edge clamped to the sensor."""
        value = getattr(self.store.settings, name)
        if name in self.limits:
            return min(max(value, 0.0), self.limits[name])
        return int(value)

    def _grabs(self, builder) -> None:
        self.grab = {}
        for label, name in (("Background", "background"), ("Reference", "reference")):
            builder.Action(
                f"{label}:Grab",
                on_update=lambda v, n=name: v and self.host.grab(n),
                blocking=True,
            )
            builder.Action(
                f"{label}:Clear",
                on_update=lambda v, n=name: v and self.host.clear(n),
                blocking=True,
            )
            self.grab[name] = (
                builder.mbbIn(
                    f"{label}:State_RBV", "None", "Grabbing", "Held", initial_value=0
                ),
                self._text(builder, f"{label}:Taken_RBV"),
            )
            self.show_grab(name, False)

    def show_grab(self, name: str, grabbing: bool) -> None:
        """Whether a background or reference is held or being grabbed, and from when."""
        state, taken = self.grab[name]
        held = name in self.store.frames
        state.set(1 if grabbing else 2 if held else 0)
        taken.set(fit_text(self.store.taken.get(name, "")))
        self._show_revision()

    # ---------------------------------------------------------------------- LIFT
    def _lift(self, builder) -> None:
        grid = self.config.grid
        factor = grid.lift_factor
        self.lift = Group("Lift:", grid.columns * factor, grid.rows * factor)
        self.lift.build(builder)
        builder.Action(
            "Lift:Compute",
            on_update=lambda v: v and self.host.ask_lift(),
            blocking=True,
        )
        builder.boolOut(
            "Lift:Follow",
            "Off",
            "On",
            initial_value=0,
            on_update=lambda v: self.host.follow_lift(bool(v)),
            always_update=True,
            blocking=True,
        )
        self.lift_state = builder.mbbIn(
            "Lift:State_RBV", "Idle", "Computing", "Failed", initial_value=0
        )
        self.lift_error = self.lift.error

    def post_lift(self, result: Wavefront) -> None:
        """The answer for the frame LIFT was asked about."""
        self.lift_state.set(0 if result.maps else 2)
        self.lift.post(result)

    # ---------------------------------------------------------------------- live
    def post(self, result: Wavefront, received: int, dropped: int) -> None:
        """One live frame, its light whether or not it has a wavefront."""
        stamp = result.timestamp
        self.light.set(result.light, timestamp=stamp)
        self.raw_max.set(result.raw_max, timestamp=stamp)
        self.saturated.set(result.saturated_percent, timestamp=stamp)
        self.received.set(received)
        self.dropped.set(dropped)
        self._count += 1
        self.analysed.set(self._count)
        self.live.post(result)

    def stream_status_changed(self, message: str, connected: bool) -> None:
        """The stream's last event, and whether good frames flow."""
        self.connected.set(int(connected))
        self.status.set(fit_text(message))


assert set(MAP_RECORDS) == set(MAPS)
