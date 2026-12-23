"""The records: what one live analysis serves over Channel Access.

``PV_CONTRACT.md`` beside this package is the contract; this module builds
it. Every per-frame record takes the frame's stamp (``TSE=-2``), so a
client pairs a value with its frame by time as well as by ``UniqueId``,
and the sample is the one record a loop reads.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from functools import partial
from importlib.metadata import version

from geecs_live_analysis import curves
from geecs_live_analysis.analysis import (
    STEPS_BYTES,
    Analyzer,
    LiveRecipeError,
    Result,
)
from geecs_live_analysis.source import LatestSlot

log = logging.getLogger(__name__)

#: A per-frame record takes the stamp it is set with, and posts a monitor
#: on every frame, an unchanged value included (MDEL -1), so a monitor
#: client sees each frame's stamp.
FRAME = dict(TSE=-2, MDEL=-1)
TEXT = 256
#: The digits a measure's number shows: a calibration step is 0.0788 nm a pixel.
MEASURE_PREC = 4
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


#: The characters an EPICS record name may hold (Application Developer's
#: Guide, "Record Names"); any other is written ``_`` in a scalar's record.
RECORD_NAME_CHARACTERS = re.compile(r"[^A-Za-z0-9_\-+:\[\]<>;]")


def record_name(scalar: str) -> str:
    """A recipe scalar's record: its name as the recipe declares it, then ``_RBV``.

    A character a record name cannot hold is written ``_``: the ``ict``
    measure's ``ICT Signal Peak_us`` is served as ``ICT_Signal_Peak_us_RBV``
    (its name in the sample layout and the scan's s-file stays the recipe's).
    """
    return f"{RECORD_NAME_CHARACTERS.sub('_', scalar)}_RBV"


#: Each fixed record's description (its DESC: 39 characters at most, as a CA
#: put of DESC carries 40 bytes with the terminator). What a record IS, the
#: same on every instance; a recipe's scalars and measure numbers carry none.
RECORD_DESC: dict[str, str] = {
    "Connected_RBV": "Good frames arriving from the stream",
    "StreamStatus_RBV": "Stream's last event, in words",
    "Received_RBV": "Frames received since start",
    "Analysed_RBV": "Frames analysed since start",
    "Dropped_RBV": "Frames dropped since start",
    "AnalysisTime_RBV": "Analysis time of the last frame",
    "Flags_RBV": "Last analysed frame's flag bits",
    "LastError_RBV": "Last failed frame's error",
    "Recipe_RBV": "Recipe file and its hash",
    "Core_RBV": "Analysis core version and commit",
    "Applied_RBV": "Identity of the recipe and edits in use",
    "Stream_RBV": "PV the frames come from",
    "SampleLayout_RBV": "Names of the sample elements, in order",
    "Sample_RBV": "One frame's values: id, flags, results",
    "Steps_RBV": "Recipe steps running, as JSON",
    "Edited_RBV": "Settings from the file or edited live",
    "Revision_RBV": "Count of settings changes since start",
    "Refused_RBV": "Settings puts refused or reverted",
    "SettingsError_RBV": "Why settings were last refused/reverted",
    "RawMax_RBV": "Largest raw value, before any step",
    "SaturatedPixels_RBV": "Raw values at or above saturation",
    "UniqueId_RBV": "Frame id of the last result",
    "Note_RBV": "What the measure says of the last frame",
    "Curves_RBV": "One frame's curves, in one array",
    "CurvesLayout_RBV": "Layout of Curves_RBV, as JSON",
    "Steps": "Recipe steps to run, as JSON",
    "Revert": "Back to the file's steps and measure",
    "MeasureEdits_RBV": "Measure numbers edited from the file",
}


def record_names(scalars: tuple[str, ...]) -> dict[str, str]:
    """Each scalar's record; two scalars that would share one are refused at start."""
    names: dict[str, str] = {}
    for scalar in scalars:
        name = record_name(scalar)
        twin = next((k for k, v in names.items() if v == name), None)
        if twin is not None:
            raise LiveRecipeError(
                f"the recipe's scalars {twin!r} and {scalar!r} would both be "
                f"served as {name}"
            )
        names[scalar] = name
    return names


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
            key: builder.aIn(name, initial_value=math.nan, PREC=config.prec, **FRAME)
            for key, name in record_names(analyzer.keys).items()
        }
        self.host = {
            "raw_max": builder.aIn(
                "RawMax_RBV",
                DESC=RECORD_DESC["RawMax_RBV"],
                initial_value=math.nan,
                PREC=0,
                **FRAME,
            ),
            "saturated_pixels": builder.longIn(
                "SaturatedPixels_RBV",
                DESC=RECORD_DESC["SaturatedPixels_RBV"],
                initial_value=0,
                **FRAME,
            ),
        }
        names = analyzer.sample_names
        self.sample = builder.WaveformIn(
            "Sample_RBV",
            DESC=RECORD_DESC["Sample_RBV"],
            initial_value=[math.nan] * len(names),
            FTVL="DOUBLE",
            TSE=-2,
        )
        self.curves = None
        if analyzer.curves:  # a measure with no curves has no such records
            self.curves = builder.WaveformIn(
                "Curves_RBV",
                DESC=RECORD_DESC["Curves_RBV"],
                initial_value=curves.pack(analyzer.curves, 0, {}),
                FTVL="DOUBLE",
                TSE=-2,
            )
            builder.longStringIn(
                "CurvesLayout_RBV",
                DESC=RECORD_DESC["CurvesLayout_RBV"],
                initial_value=curves.layout(analyzer.curves),
                length=STEPS_BYTES,
            )
        self.note = builder.longStringIn(
            "Note_RBV", DESC=RECORD_DESC["Note_RBV"], initial_value="", length=TEXT
        )
        self.unique_id = builder.longIn(
            "UniqueId_RBV", DESC=RECORD_DESC["UniqueId_RBV"], initial_value=0, **FRAME
        )
        self.flags = builder.longIn(
            "Flags_RBV", DESC=RECORD_DESC["Flags_RBV"], initial_value=0, **FRAME
        )
        self.analysis_time = builder.aIn(
            "AnalysisTime_RBV",
            DESC=RECORD_DESC["AnalysisTime_RBV"],
            initial_value=math.nan,
            EGU="ms",
            PREC=1,
            **FRAME,
        )
        self.received = builder.longIn(
            "Received_RBV", DESC=RECORD_DESC["Received_RBV"], initial_value=0
        )
        self.dropped = builder.longIn(
            "Dropped_RBV", DESC=RECORD_DESC["Dropped_RBV"], initial_value=0
        )
        self.analysed_rec = builder.longIn(
            "Analysed_RBV", DESC=RECORD_DESC["Analysed_RBV"], initial_value=0
        )
        builder.longStringIn(
            "SampleLayout_RBV",
            DESC=RECORD_DESC["SampleLayout_RBV"],
            initial_value=",".join(names),
            length=TEXT,
        )
        builder.longStringIn(
            "Recipe_RBV",
            DESC=RECORD_DESC["Recipe_RBV"],
            initial_value=analyzer.recipe_file.identity,
            length=TEXT,
        )
        builder.longStringIn(
            "Core_RBV",
            DESC=RECORD_DESC["Core_RBV"],
            initial_value=core_identity(),
            length=TEXT,
        )
        builder.longStringIn(
            "Stream_RBV",
            DESC=RECORD_DESC["Stream_RBV"],
            initial_value=config.stream,
            length=TEXT,
        )
        self.connected = builder.boolIn(
            "Connected_RBV",
            "Disconnected",
            "Connected",
            DESC=RECORD_DESC["Connected_RBV"],
            initial_value=0,
        )
        self.last_error = builder.longStringIn(
            "LastError_RBV",
            DESC=RECORD_DESC["LastError_RBV"],
            initial_value="",
            length=TEXT,
        )
        self.stream_status = builder.longStringIn(
            "StreamStatus_RBV",
            DESC=RECORD_DESC["StreamStatus_RBV"],
            initial_value="",
            length=TEXT,
        )
        # The recipe's steps, changed while it runs (PV_CONTRACT.md, "Settings").
        # Blocking: a put completes once the steps are taken (or refused) and
        # the records below show it, and one put is judged whole before the next.
        shown = fit_text(
            analyzer.steps, STEPS_BYTES
        )  # cut only where live_steps is off
        self.steps = builder.longStringOut(
            "Steps",
            DESC=RECORD_DESC["Steps"],
            initial_value=shown,
            length=STEPS_BYTES,
            validate=self._steps_valid,
            on_update=self._steps_put,
            always_update=True,
            blocking=True,
        )
        self.steps_rbv = builder.longStringIn(
            "Steps_RBV",
            DESC=RECORD_DESC["Steps_RBV"],
            initial_value=shown,
            length=STEPS_BYTES,
        )
        self.revert = builder.Action(
            "Revert",
            DESC=RECORD_DESC["Revert"],
            on_update=self._revert_put,
            blocking=True,
        )
        self._measure_records(builder)
        self.edited = builder.boolIn(
            "Edited_RBV",
            "File",
            "Edited",
            DESC=RECORD_DESC["Edited_RBV"],
            initial_value=0,
        )
        self.revision = builder.longIn(
            "Revision_RBV", DESC=RECORD_DESC["Revision_RBV"], initial_value=0
        )
        self.applied = builder.longStringIn(
            "Applied_RBV",
            DESC=RECORD_DESC["Applied_RBV"],
            initial_value=analyzer.applied,
            length=TEXT,
        )
        self.settings_error = builder.longStringIn(
            "SettingsError_RBV",
            DESC=RECORD_DESC["SettingsError_RBV"],
            initial_value="",
            length=TEXT,
        )
        # A refused put completes without an error over CA (the record keeps
        # its value): it is counted here and worded in SettingsError_RBV.
        self.refused = builder.longIn(
            "Refused_RBV", DESC=RECORD_DESC["Refused_RBV"], initial_value=0
        )
        self._refused = 0
        #: Frames analysed with steps that changed before the result was posted.
        self.superseded = 0
        self._checked = (
            None  # (text as put, canonical text, compiled): validate's answer
        )
        self._own: str | None = None  # the IOC's own write to Steps, to be let through
        self._shown = (
            0,
            analyzer.applied,
        )  # the revision and identity the records show

    def _measure_records(self, builder) -> None:
        """The measure's numbers the instance lets a client change, each served as the steps are."""
        self.measure = {}
        self.measure_rbv = {}
        for name, value in self.analyzer.measure.items():
            whole = isinstance(value, int)
            out, back = (builder.longOut, builder.longIn) if whole else (builder.aOut, builder.aIn)  # fmt: skip
            digits = {} if whole else {"PREC": MEASURE_PREC}
            self.measure[name] = out(
                f"Measure:{name}",
                initial_value=value,
                validate=partial(self._measure_valid, name),
                on_update=partial(self._measure_put, name),
                always_update=True,
                blocking=True,
                **digits,
            )
            self.measure_rbv[name] = back(
                f"Measure:{name}_RBV", initial_value=value, **digits
            )
        self.measure_edits = builder.longStringIn(
            "MeasureEdits_RBV",
            DESC=RECORD_DESC["MeasureEdits_RBV"],
            initial_value="",
            length=STEPS_BYTES,
        )
        #: The IOC's own writes of a setting (a revert), each let through by its value.
        self._own_measure: dict[str, int | float] = {}

    # ------------------------------------------------------------------ settings
    def _steps_valid(self, record, text: str) -> bool:
        """Whether a put of steps is taken: a refusal keeps the record's value and says why.

        Nothing raises out of here: softioc would let the put through, and
        the record would show steps that are not running.
        """
        if self._own is not None and text == self._own:
            return True  # the IOC showing the steps running (a revert)
        try:
            canonical, compiled = self.analyzer.check_steps(text)
        except LiveRecipeError as exc:
            self._refuse(str(exc))
            return False
        except Exception as exc:  # anything else from the check is a refusal too
            log.exception("a put of steps was refused for an exception of the check's")
            self._refuse(f"steps: refused ({type(exc).__name__}: {exc})")
            return False
        self._checked = (text, canonical, compiled)
        return True

    def _refuse(self, why: str) -> None:
        with self._lock:  # counted from the CA, dispatcher and watchdog threads
            self._refused += 1
            self.settings_error.set(fit_text(why))
            self.refused.set(self._refused)

    def _steps_put(self, text: str) -> None:
        """A put that validated: the steps run from the next frame on."""
        if self._own is not None and text == self._own:
            self._own = None
            return
        checked, self._checked = self._checked, None
        try:
            if checked is not None and checked[0] == text:
                self.analyzer.take(checked[1], checked[2])  # compiled once, in validate
            else:
                self.analyzer.apply_steps(text)
        except Exception as exc:  # never out of a record's handler
            log.exception("steps that validated were not taken")
            self._refuse(f"steps: refused ({type(exc).__name__}: {exc})")
        else:
            self.settings_error.set("")
        self._show_settings()

    def _measure_valid(self, name: str, record, value) -> bool:
        """Whether a put of a measure's number is taken; as :meth:`_steps_valid`, it never raises."""
        if value in (self._own_measure.get(name), self.analyzer.measure[name]):
            return True
        try:
            self.analyzer.check_measure(name, value)
        except LiveRecipeError as exc:
            self._refuse(str(exc))
            return False
        except Exception as exc:  # anything else from the check is a refusal too
            log.exception("a put of %s was refused for an exception of the check's", name)  # fmt: skip
            self._refuse(f"{name}: refused ({type(exc).__name__}: {exc})")
            return False
        return True

    def _measure_put(self, name: str, value) -> None:
        """A number that validated: it is used from the next frame on.

        Checked again here, with whatever was taken since: two numbers put
        at once are both taken.
        """
        if self._own_measure.get(name) == value:
            del self._own_measure[name]
            self._rewrite_measure(name)  # a client's put may have been taken since
            return
        if self.measure[name].get() == value:
            # this put came over the IOC's own write, which is never processed now
            self._own_measure.pop(name, None)
        before = self.analyzer.revision
        refused = False
        try:
            self.analyzer.apply_measure(name, value)
        except Exception as exc:  # never out of a record's handler
            log.exception("%s validated and was not taken", name)
            self._refuse(f"{name}: refused ({type(exc).__name__}: {exc})")
            refused = True
        else:
            if (
                self.analyzer.revision != before
            ):  # what already ran explains no refusal away
                self.settings_error.set("")
        self._show_settings(rewrite=refused)

    def _rewrite_measure(self, name: str) -> None:
        """Show the number running in its setting, after the IOC itself changed it."""
        value = self.analyzer.measure[name]
        if self.measure[name].get() != value:
            self._own_measure[name] = value
            self.measure[name].set(value)

    def _revert_put(self, value) -> None:
        if value:
            self.analyzer.revert()
            self.settings_error.set("")
            self._show_settings(rewrite=True)

    def timed_out(self, limit: float, revision: int) -> bool:
        """A frame took too long with the steps of *revision*: the file's again, and why.

        Nothing happens (False) if steps were put since: those are not the
        ones that were slow.
        """
        if not self.analyzer.revert_if(revision):
            return False
        self._refuse(
            f"reverted to the file's recipe: one frame took longer than {limit:g} s "
            "with the edit put"
        )
        self._show_settings(rewrite=True)
        return True

    def _show_settings(self, rewrite: bool = False) -> None:
        analyzer = self.analyzer
        with self._lock:  # one look at the analyzer, shown whole
            self._show(analyzer.revision, analyzer.applied)
            self.steps_rbv.set(fit_text(analyzer.steps, STEPS_BYTES))
            self.measure_edits.set(analyzer.measure_edits)
            measure = dict(analyzer.measure)
            for name, value in measure.items():
                self.measure_rbv[name].set(value)
        if rewrite:
            for name in measure:
                self._rewrite_measure(name)
        # After a revert the setting shows the file's steps again, posted to
        # its monitors: the record is processed with the IOC's own text,
        # which the handlers above let through. (After a put it keeps the
        # text as put; Steps_RBV is the steps running, in one spelling.)
        # (An instance without live_steps never changes its steps, and its
        # file's may be longer than the record: nothing to rewrite.)
        if (
            rewrite
            and analyzer.config.live_steps
            and self.steps.get() != analyzer.steps
        ):
            self._own = analyzer.steps
            self.steps.set(analyzer.steps)

    def _show(self, revision: int, applied: str) -> None:
        """Revision, edited and identity, never moved backwards (the lock is held)."""
        if revision < self._shown[0] or (revision, applied) == self._shown:
            return
        self._shown = (revision, applied)
        self.revision.set(revision)
        self.edited.set(int(applied != self.analyzer.recipe_file.identity))
        self.applied.set(fit_text(applied))

    def post(self, result: Result) -> None:
        """Post one frame's result, every value with the frame's stamp."""
        stamp = result.timestamp
        with self._lock:
            # Under the lock a put's records are shown with: either this
            # sample is posted before the new revision is, or it is not posted.
            if self.analyzer.superseded(result):
                self.superseded += 1
                self.received.set(self.slot.received)
                self.dropped.set(self.slot.dropped + self.superseded)
                return
            self.analysed += 1
            for key, record in self.scalars.items():
                record.set(result.scalars[key], timestamp=stamp)
            self.host["raw_max"].set(result.host["raw_max"], timestamp=stamp)
            self.host["saturated_pixels"].set(
                int(result.host["saturated_pixels"]), timestamp=stamp
            )
            if self.curves is not None:
                # An id may come again (a camera restarted), and a reader may hold an
                # older array: the count says which frame of that id this is.
                result.curves[1] = self.analysed
                self.curves.set(result.curves, timestamp=stamp)
            # the steps' revision before the sample: a sample is never ahead of it
            self._show(result.revision, result.applied)
            self.unique_id.set(result.unique_id, timestamp=stamp)
            self.flags.set(result.flags, timestamp=stamp)
            self.note.set(fit_text(result.note))
            self.analysis_time.set(result.elapsed_ms, timestamp=stamp)
            # Last of the per-frame records: a client that monitors the
            # sample sees the frame's other records already posted.
            self.sample.set(list(result.sample), timestamp=stamp)
            self.received.set(self.slot.received)
            self.dropped.set(self.slot.dropped + self.superseded)
            self.analysed_rec.set(self.analysed)
            if result.error:
                self.last_error.set(fit_text(result.error))

    def stream_status_changed(self, message: str, connected: bool) -> None:
        """Show the stream's last event, and whether good frames flow."""
        self.connected.set(int(connected))
        self.stream_status.set(fit_text(message))
