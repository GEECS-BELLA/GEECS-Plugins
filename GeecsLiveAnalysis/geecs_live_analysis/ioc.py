"""The records: what one live analysis serves over Channel Access.

``PV_CONTRACT.md`` beside this package is the contract; this module builds
it. Every per-frame record takes the frame's stamp (``TSE=-2``), so a
client pairs a value with its frame by time as well as by ``UniqueId``,
and the sample is the one record a loop reads.
"""

from __future__ import annotations

import math
import os
import threading
from importlib.metadata import version

from geecs_live_analysis.analysis import (
    STEPS_BYTES,
    Analyzer,
    LiveRecipeError,
    Result,
)
from geecs_live_analysis.source import LatestSlot

#: A per-frame record takes the stamp it is set with, and posts a monitor
#: on every frame, an unchanged value included (MDEL -1), so a monitor
#: client sees each frame's stamp.
FRAME = dict(TSE=-2, MDEL=-1)
TEXT = 256
#: The image's build commit, set by its Dockerfile; unset outside the image.
BUILD_COMMIT_VAR = "GEECS_BUILD_COMMIT"


def core_identity() -> str:
    """The analysis core that computes every number: its version, and the image's commit."""
    identity = f"geecs-analysis {version('geecs-analysis')}"
    commit = os.environ.get(BUILD_COMMIT_VAR, "")
    return f"{identity} @{commit[:12]}" if commit else identity


def fit_text(text: str, nelm: int = TEXT) -> str:
    """*text* cut to what a long-string record of *nelm* holds: UTF-8 bytes, NUL included.

    softioc refuses a value whose encoding (plus its NUL) is longer than
    the record, and counts bytes, not characters: an en-dash is three.
    """
    return text.encode("utf-8")[: nelm - 1].decode("utf-8", errors="ignore")


def record_name(scalar: str) -> str:
    """A recipe scalar's record: its name as the recipe declares it, then ``_RBV``."""
    return f"{scalar}_RBV"


class Records:
    """Builds the records (before ``iocInit``) and posts results to them."""

    def __init__(self, analyzer: Analyzer, slot: LatestSlot) -> None:
        from softioc import builder

        self.analyzer = analyzer
        self.slot = slot
        self.analysed = 0
        self._lock = threading.Lock()
        config = analyzer.config
        builder.SetDeviceName(config.prefix.rstrip(":"))
        self.scalars = {
            key: builder.aIn(
                record_name(key), initial_value=math.nan, PREC=config.prec, **FRAME
            )
            for key in analyzer.keys
        }
        self.host = {
            "raw_max": builder.aIn(
                "RawMax_RBV", initial_value=math.nan, PREC=0, **FRAME
            ),
            "saturated_pixels": builder.longIn(
                "SaturatedPixels_RBV", initial_value=0, **FRAME
            ),
        }
        names = analyzer.sample_names
        self.sample = builder.WaveformIn(
            "Sample_RBV",
            initial_value=[math.nan] * len(names),
            FTVL="DOUBLE",
            TSE=-2,
        )
        self.unique_id = builder.longIn("UniqueId_RBV", initial_value=0, **FRAME)
        self.flags = builder.longIn("Flags_RBV", initial_value=0, **FRAME)
        self.analysis_time = builder.aIn(
            "AnalysisTime_RBV", initial_value=math.nan, EGU="ms", PREC=1, **FRAME
        )
        self.received = builder.longIn("Received_RBV", initial_value=0)
        self.dropped = builder.longIn("Dropped_RBV", initial_value=0)
        self.analysed_rec = builder.longIn("Analysed_RBV", initial_value=0)
        builder.longStringIn(
            "SampleLayout_RBV", initial_value=",".join(names), length=TEXT
        )
        builder.longStringIn(
            "Recipe_RBV", initial_value=analyzer.recipe_file.identity, length=TEXT
        )
        builder.longStringIn("Core_RBV", initial_value=core_identity(), length=TEXT)
        builder.longStringIn("Stream_RBV", initial_value=config.stream, length=TEXT)
        self.connected = builder.boolIn(
            "Connected_RBV", "Disconnected", "Connected", initial_value=0
        )
        self.last_error = builder.longStringIn(
            "LastError_RBV", initial_value="", length=TEXT
        )
        self.stream_status = builder.longStringIn(
            "StreamStatus_RBV", initial_value="", length=TEXT
        )
        # The recipe's steps, changed while it runs (PV_CONTRACT.md, "Settings").
        self.steps = builder.longStringOut(
            "Steps",
            initial_value=analyzer.steps,
            length=STEPS_BYTES,
            validate=self._steps_valid,
            on_update=self._steps_put,
            always_update=True,
        )
        self.steps_rbv = builder.longStringIn(
            "Steps_RBV", initial_value=analyzer.steps, length=STEPS_BYTES
        )
        self.revert = builder.Action("Revert", on_update=self._revert_put)
        self.edited = builder.boolIn("Edited_RBV", "File", "Edited", initial_value=0)
        self.revision = builder.longIn("Revision_RBV", initial_value=0)
        self.applied = builder.longStringIn(
            "Applied_RBV", initial_value=analyzer.applied, length=TEXT
        )
        self.settings_error = builder.longStringIn(
            "SettingsError_RBV", initial_value="", length=TEXT
        )
        # A refused put completes without an error over CA (the record keeps
        # its value): a client tells its put's fate by which of Revision_RBV
        # and Refused_RBV moved.
        self.refused = builder.longIn("Refused_RBV", initial_value=0)
        self._refused = 0

    # ------------------------------------------------------------------ settings
    def _steps_valid(self, record, text: str) -> bool:
        """Whether a put of steps is taken: a refusal keeps the record's value and says why."""
        try:
            self.analyzer.check_steps(text)
        except LiveRecipeError as exc:
            self._refuse(str(exc))
            return False
        return True

    def _refuse(self, why: str) -> None:
        self._refused += 1
        self.settings_error.set(fit_text(why))
        self.refused.set(self._refused)

    def _steps_put(self, text: str) -> None:
        """A put that validated: the steps run from the next frame on."""
        try:
            self.analyzer.apply_steps(text)
        except LiveRecipeError as exc:  # refused between the check and here
            self._refuse(str(exc))
        else:
            self.settings_error.set("")
        self._show_settings()

    def _revert_put(self, value) -> None:
        if value:
            self.analyzer.revert()
            self.settings_error.set("")
            self._show_settings()

    def _show_settings(self) -> None:
        analyzer = self.analyzer
        self.steps_rbv.set(analyzer.steps)
        # the setting shows what runs: the text as the analysis keeps it
        if self.steps.get() != analyzer.steps:
            self.steps.set(analyzer.steps, process=False)
        self.edited.set(int(analyzer.edited))
        self.revision.set(analyzer.revision)
        self.applied.set(fit_text(analyzer.applied))

    def post(self, result: Result) -> None:
        """Post one frame's result, every value with the frame's stamp."""
        stamp = result.timestamp
        with self._lock:
            self.analysed += 1
            for key, record in self.scalars.items():
                record.set(result.scalars[key], timestamp=stamp)
            self.host["raw_max"].set(result.host["raw_max"], timestamp=stamp)
            self.host["saturated_pixels"].set(
                int(result.host["saturated_pixels"]), timestamp=stamp
            )
            self.unique_id.set(result.unique_id, timestamp=stamp)
            self.flags.set(result.flags, timestamp=stamp)
            self.analysis_time.set(result.elapsed_ms, timestamp=stamp)
            # Last of the per-frame records: a client that monitors the
            # sample sees the frame's other records already posted.
            self.sample.set(list(result.sample), timestamp=stamp)
            self.received.set(self.slot.received)
            self.dropped.set(self.slot.dropped)
            self.analysed_rec.set(self.analysed)
            if result.error:
                self.last_error.set(fit_text(result.error))

    def stream_status_changed(self, message: str, connected: bool) -> None:
        """Show the stream's last event, and whether good frames flow."""
        self.connected.set(int(connected))
        self.stream_status.set(fit_text(message))
