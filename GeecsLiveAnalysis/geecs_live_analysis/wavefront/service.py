"""The wavefront of a frame under the settings of the moment; no records here.

Every number is the ``haso`` measure's (GEECS-Analysis) on the resident
WaveKit engine, the pair a scan's analysis runs, so the live wavefront and a
scan's with the same settings are the same. This module keeps the settings,
the background and the reference, and turns millimetres into the grid's
indices.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from geecs_analysis.measures.haso import HasoFilters, HasoMask, HasoSpec, haso
from geecs_data_utils.frames import Frame
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from geecs_live_analysis.analysis import RawFrame
from geecs_live_analysis.wavefront.config import WavefrontConfig

log = logging.getLogger(__name__)

#: What a frame's light says, by index (``Light_RBV``'s choices).
LIGHT = ("OK", "Too bright", "Dark")
#: The maps of one wavefront, in the measure's names.
MAPS = ("processed", "raw_phase", "intensity", "slopes_x", "slopes_y")


class Settings(BaseModel):
    """What an operator chooses: shared by every viewer, kept over a restart.

    The pupil is in millimetres from the sensor's top left corner, so one
    pupil holds for both grids.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    pupil_on: bool = False
    left: float = Field(0.0, allow_inf_nan=False)
    right: float = Field(1e3, allow_inf_nan=False)
    top: float = Field(0.0, allow_inf_nan=False)
    bottom: float = Field(1e3, allow_inf_nan=False)
    tilt_x: bool = True
    tilt_y: bool = True
    curvature: bool = True
    astigmatism_0: bool = True
    astigmatism_45: bool = True
    background_on: bool = False
    reference_on: bool = False
    grab_frames: int = Field(10, ge=1, le=100)


@dataclass(frozen=True)
class Wavefront:
    """One frame's wavefront, or why there is none (``error``)."""

    unique_id: int
    timestamp: float
    light: int
    raw_max: int
    saturated_percent: float
    rms: float = math.nan
    pv: float = math.nan
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    elapsed_ms: float = math.nan
    error: str = ""
    #: The settings' revision it was computed with (:attr:`Held.revision`).
    revision: int = 0


@dataclass(frozen=True)
class Held:
    """What a frame is computed with: one look at the store, never changed under it."""

    settings: Settings
    frames: dict[str, np.ndarray]
    revision: int


def mask_of(
    settings: Settings, config: WavefrontConfig, lift: bool
) -> Optional[HasoMask]:
    """The pupil as the grid's slice bounds, clipped to the sensor, at least one cell.

    A cell is in when its centre is: the two grids then keep the same light to
    half a microlens.
    """
    if not settings.pupil_on:
        return None
    factor = config.grid.lift_factor if lift else 1
    pitch = config.grid.pitch_mm / factor

    def bounds(low: float, high: float, cells: int) -> tuple[int, int]:
        low, high = sorted((low, high))
        first = min(max(math.ceil(low / pitch - 0.5), 0), cells - 1)
        last = min(max(math.ceil(high / pitch - 0.5), first + 1), cells)
        return first, last

    top, bottom = bounds(settings.top, settings.bottom, config.grid.rows * factor)
    left, right = bounds(settings.left, settings.right, config.grid.columns * factor)
    return HasoMask(top=top, bottom=bottom, left=left, right=right)


def spec_of(settings: Settings, config: WavefrontConfig, lift: bool) -> HasoSpec:
    """The measure a scan's recipe would name for these settings."""
    return HasoSpec(
        sensor_config=config.sensor_config,
        lift=lift,
        mask=mask_of(settings, config, lift),
        filters=HasoFilters(
            tilt_x=settings.tilt_x,
            tilt_y=settings.tilt_y,
            curvature=settings.curvature,
            astigmatism_0=settings.astigmatism_0,
            astigmatism_45=settings.astigmatism_45,
            others=False,
        ),
        wavelength_nm=config.wavelength_nm,
        start_subpupil=config.start_subpupil,
        reference="reference" if settings.reference_on else None,
    )


class Store:
    """The settings and the two grabbed frames, on disk; every write whole or not at all.

    A grabbed frame is kept with its sensor (*sensor*, a digest of its header):
    one of another sensor is not used, whatever instance left it here.
    """

    def __init__(self, folder: Path, sensor: str = "") -> None:
        self.folder, self.sensor = Path(folder), sensor
        self.folder.mkdir(parents=True, exist_ok=True)
        for left in self.folder.glob(".*.part"):  # a write a stop cut short
            left.unlink(missing_ok=True)
        #: Held for every change; a reader that must show one state holds it too.
        self.lock = threading.RLock()
        #: Counts every change of the settings or of a held frame since the start.
        self.revision = 0
        self.settings = self._read_settings()
        self.frames: dict[str, np.ndarray] = {}
        self.taken: dict[str, str] = {}
        for name in ("background", "reference"):
            self._read_frame(name)

    def _read_settings(self) -> Settings:
        path = self.folder / "settings.json"
        try:
            return Settings.model_validate_json(path.read_text())
        except FileNotFoundError:
            return Settings()
        except (OSError, ValueError) as exc:
            log.warning("%s is not usable, the defaults run: %s", path, exc)
            return Settings()

    def _read_frame(self, name: str) -> None:
        path = self.folder / f"{name}.npz"
        try:
            with np.load(path) as data:
                if str(data["sensor"]) != self.sensor:
                    log.warning("%s is another sensor's: not used", path)
                    return
                frame, taken = data["frame"], str(data["taken"])
        except FileNotFoundError:
            return
        except Exception:  # a damaged file is no background, never a crash loop
            log.exception("%s is not usable", path)
            return
        self.frames[name], self.taken[name] = frame, taken

    def _replace(self, path: Path, write) -> None:
        handle, name = tempfile.mkstemp(
            dir=self.folder, prefix=f".{path.name}.", suffix=".part"
        )
        try:
            with os.fdopen(handle, "wb") as out:
                write(out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(name, path)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise

    def change(self, **values) -> Settings:
        """Take and keep new settings; a value the model refuses changes nothing."""
        with self.lock:
            new = Settings.model_validate({**self.settings.model_dump(), **values})
            text = json.dumps(new.model_dump(), indent=1).encode()
            self._replace(self.folder / "settings.json", lambda out: out.write(text))
            self.settings = new
            self.revision += 1
            return new

    def held(self) -> Held:
        """The settings and the frames of now, together."""
        with self.lock:
            return Held(self.settings, self.frames, self.revision)

    def keep_frame(self, name: str, frame: np.ndarray, taken: str) -> None:
        """Keep a grabbed background or reference."""
        path = self.folder / f"{name}.npz"
        frame = frame.astype(np.float32)
        kept = {"frame": frame, "taken": taken, "sensor": self.sensor}
        self._replace(path, lambda out: np.savez(out, **kept))
        with self.lock:
            self.frames = {**self.frames, name: frame}
            self.taken = {**self.taken, name: taken}
            self.revision += 1

    def drop_frame(self, name: str) -> None:
        """Forget a background or reference."""
        (self.folder / f"{name}.npz").unlink(missing_ok=True)
        with self.lock:
            self.frames = {k: v for k, v in self.frames.items() if k != name}
            self.taken = {k: v for k, v in self.taken.items() if k != name}
            self.revision += 1


class Grab:
    """The mean of the next frames, asked for as a background or a reference."""

    def __init__(self, name: str, count: int) -> None:
        self.name, self.count = name, count
        self.seen = 0
        self._sum: Optional[np.ndarray] = None

    def add(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """One more frame; the mean once there are enough."""
        if self._sum is None or self._sum.shape != frame.shape:
            self._sum, self.seen = np.zeros(frame.shape), 0
        self._sum += frame
        self.seen += 1
        return self._sum / self.seen if self.seen >= self.count else None


def light_of(frame: np.ndarray, config: WavefrontConfig) -> tuple[int, int, float]:
    """``(index into LIGHT, brightest pixel, percent of pixels at full scale)``."""
    top = int(frame.max()) if frame.size else 0
    percent = 100.0 * np.count_nonzero(frame >= config.full_scale) / max(frame.size, 1)
    light = (
        1 if percent >= config.bright_percent else 2 if top < config.dark_counts else 0
    )
    return light, top, percent


def reason(exc: Exception) -> str:
    """An exception in a line a record holds: the SDK's own words before ours.

    They are the last line of a worker's traceback; what is cut off at the
    record's end is then the least of it.
    """
    if isinstance(exc, ValidationError):
        return "; ".join(error["msg"] for error in exc.errors())
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    if not lines:
        return type(exc).__name__
    if len(lines) == 1:
        return f"{type(exc).__name__}: {lines[0]}"
    return f"{_sdk_words(lines[-1])} ({lines[0]})"


def _sdk_words(line: str) -> str:
    """The last sentence quoted in WaveKit's nested exceptions, else the line as it is."""
    said = re.findall(r"""\bb['"](.*?)['"]\)""", line)
    parts = [p.strip() for p in said[-1].split("\\n") if p.strip()] if said else []
    return parts[-1] if parts else line


def compute(
    frame: RawFrame, held: Held, config: WavefrontConfig, engine, *, lift: bool
) -> Wavefront:
    """One frame's wavefront; a failure is in the result, never raised.

    A dark frame is not handed to WaveKit: it would refuse it and drop its
    engine. A bright one is, since the level where it fails is not sharp.
    """
    start = time.perf_counter()
    light, top, percent = light_of(frame.data, config)
    head = (frame.unique_id, frame.timestamp, light, top, percent)
    if light == 2:
        error = f"dark: the brightest pixel is {top} counts"
        return Wavefront(*head, error=error, revision=held.revision)
    try:
        settings = held.settings
        background = _bound(held, "background", settings.background_on)
        reference = _bound(held, "reference", settings.reference_on)

        def prepared(pixels: np.ndarray) -> Frame:
            data = pixels.astype(np.float64)
            return Frame.from_array(data if background is None else data - background)

        measured = haso(
            prepared(frame.data),
            spec_of(settings, config, lift),
            engine,
            None if reference is None else prepared(reference),
        )
        factor = config.grid.lift_factor if lift else 1
        grid = (config.grid.rows * factor, config.grid.columns * factor)
        if measured.frame.data.shape != grid:
            raise ValueError(
                f"WaveKit's grid is {measured.frame.data.shape} (rows, columns), "
                f"the instance file's {grid}"
            )
    except Exception as exc:  # one bad frame must not stop the IOC
        error = reason(exc)
        # In full once, until another fault or a good frame: the light's numbers,
        # in brackets, differ from frame to frame.
        fault = error.split(" (")[0]
        if fault != _logged.get(lift):
            log.exception("frame %d%s", frame.unique_id, ", LIFT" if lift else "")
            _logged[lift] = fault
        return Wavefront(*head, error=error, revision=held.revision)
    _logged.pop(lift, None)
    maps = {"processed": measured.frame.data}
    maps.update({name: measured.extras[name].data for name in MAPS[1:]})
    return Wavefront(
        *head,
        rms=measured.scalars["phase_rms"],
        pv=measured.scalars["phase_pv"],
        maps={k: np.asarray(v, dtype=np.float32) for k, v in maps.items()},
        elapsed_ms=(time.perf_counter() - start) * 1e3,
        revision=held.revision,
    )


#: The fault last logged in full, live and LIFT apart.
_logged: dict[bool, str] = {}


def _bound(held: Held, name: str, on: bool) -> Optional[np.ndarray]:
    if not on:
        return None
    frame = held.frames.get(name)
    if frame is None:
        raise LookupError(f"the {name} is on and none was grabbed")
    return frame
