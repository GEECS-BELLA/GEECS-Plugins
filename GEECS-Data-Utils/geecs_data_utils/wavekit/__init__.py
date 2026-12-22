"""Imagine Optic's WaveKit SDK as an engine: pixels in, a HASO's wavefront out.

:class:`HasoWaveKit` starts the SDK afresh for every shot (a scan's analysis);
:class:`ResidentWaveKit` keeps it running between frames (a live one). Both
run one worker, so they compute one thing. Here, below both hosts, because
neither may import the other.
"""

from geecs_data_utils.wavekit.engine import (
    CONFIG_KEYS,
    HasoWaveKit,
    HasoWaveKitResult,
    WaveKitError,
    WaveKitSensorMismatch,
)
from geecs_data_utils.wavekit.resident import ResidentWaveKit

__all__ = [
    "CONFIG_KEYS",
    "HasoWaveKit",
    "HasoWaveKitResult",
    "ResidentWaveKit",
    "WaveKitError",
    "WaveKitSensorMismatch",
]
