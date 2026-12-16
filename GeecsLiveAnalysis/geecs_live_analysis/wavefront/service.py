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
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from geecs_analysis.measures.haso import HasoFilters, HasoMask, HasoSpec, haso
from geecs_data_utils.frames import Frame
from pydantic import BaseModel, ConfigDict, Field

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
    left: float = 0.0
    right: float = 1e3
    top: float = 0.0
    bottom: float = 1e3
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
    """The settings and the two grabbed frames, on disk; every write whole or not at all."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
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
                self.frames[name] = data["frame"]
                self.taken[name] = str(data["taken"])
        except FileNotFoundError:
            pass
        except Exception as exc:  # noqa: BLE001 - a damaged file is no background
            log.warning("%s is not usable: %s", path, exc)

    def _replace(self, path: Path, write) -> None:
        handle, name = tempfile.mkstemp(dir=self.folder, prefix=f".{path.name}.")
        try:
            with os.fdopen(handle, "wb") as out:
                write(out)
            os.replace(name, path)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise

    def change(self, **values) -> Settings:
        """Take and keep new settings; a value the model refuses changes nothing."""
        with self._lock:
            new = Settings.model_validate({**self.settings.model_dump(), **values})
            text = json.dumps(new.model_dump(), indent=1).encode()
            self._replace(self.folder / "settings.json", lambda out: out.write(text))
            self.settings = new
            return new

    def keep_frame(self, name: str, frame: np.ndarray, taken: str) -> None:
        """Keep a grabbed background or reference."""
        path = self.folder / f"{name}.npz"
        self._replace(path, lambda out: np.savez(out, frame=frame, taken=taken))
        self.frames = {**self.frames, name: frame}
        self.taken = {**self.taken, name: taken}

    def drop_frame(self, name: str) -> None:
        """Forget a background or reference."""
        (self.folder / f"{name}.npz").unlink(missing_ok=True)
        self.frames = {k: v for k, v in self.frames.items() if k != name}
        self.taken = {k: v for k, v in self.taken.items() if k != name}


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


def compute(
    frame: RawFrame,
    settings: Settings,
    store: Store,
    config: WavefrontConfig,
    engine,
    *,
    lift,
) -> Wavefront:
    """One frame's wavefront; a failure is in the result, never raised.

    A dark frame is not handed to WaveKit: it would refuse it and drop its
    engine. A bright one is, since the level where it fails is not sharp.
    """
    start = time.perf_counter()
    light, top, percent = light_of(frame.data, config)
    head = (frame.unique_id, frame.timestamp, light, top, percent)
    if light == 2:
        return Wavefront(*head, error=f"dark: the brightest pixel is {top} counts")
    try:
        spec = spec_of(settings, config, lift)
        background = _bound(store, "background", settings.background_on)
        reference = _bound(store, "reference", settings.reference_on)

        def prepared(pixels: np.ndarray) -> Frame:
            data = pixels.astype(np.float64)
            return Frame.from_array(data if background is None else data - background)

        measured = haso(
            prepared(frame.data),
            spec,
            engine,
            None if reference is None else prepared(reference),
        )
    except Exception as exc:  # noqa: BLE001 - one bad frame must not stop the IOC
        return Wavefront(
            *head, error=f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        )
    maps = {"processed": measured.frame.data}
    maps.update({name: measured.extras[name].data for name in MAPS[1:]})
    return Wavefront(
        *head,
        rms=measured.scalars["phase_rms"],
        pv=measured.scalars["phase_pv"],
        maps={k: np.asarray(v, dtype=np.float32) for k, v in maps.items()},
        elapsed_ms=(time.perf_counter() - start) * 1e3,
    )


def _bound(store: Store, name: str, on: bool) -> Optional[np.ndarray]:
    if not on:
        return None
    frame = store.frames.get(name)
    if frame is None:
        raise LookupError(f"the {name} is on and none was grabbed")
    return frame
