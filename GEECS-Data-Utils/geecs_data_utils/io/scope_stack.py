"""A native EPICS scope's capture stack, read one channel at a time.

A scope served by its own IOC (geecs-epics' scope contract) records a scan
as a camera does: its NDFileHDF5 plugin writes one stack per device per
scan, ``<device>/<device>.h5``, one capture per frame, stamped by the EPICS
timestamp pair, so :mod:`geecs_data_utils.io.scan_stack` finds it, says
whether it is finalized and joins it to the shot rows with no scope code.
What differs is the frame:

- ``/entry/data/data`` is ``(N, samples, channels)`` volts (Float32), the
  channel axis fastest; column *k* is channel letter ``A + k``, every
  channel the model has.  A disabled channel's column is ``NaN`` (or, from
  a writer that leaves it out, absent).  A one-channel writer's
  ``(N, samples)`` reads as channel A.
- per capture, under ``/entry/instrument/NDAttributes``: ``SampleInterval``
  (s), ``PreTriggerSamples``, ``ResolutionBits`` and per channel
  ``Range<CH>`` (± V), ``Offset<CH>`` (V) and ``Enabled<CH>``.  The
  simulator writes them as Float64 and the PicoScope driver as Int32 where
  they are integral; both read the same.
- the time axis is ``t_i = (i - PreTriggerSamples) * SampleInterval``
  seconds from the trigger, rebuilt from the capture's own attributes (the
  frames dataset carries the first capture's as a fallback).

The kind is detected from those attributes
(:func:`~geecs_data_utils.io.scan_stack.stack_content_kind` → ``"scope"``),
never from the device name.  :func:`read_scope_capture` reads one capture
with its enabled channels only; :func:`scope_trace` one channel as the
:class:`~geecs_data_utils.io.array1d.Data1DResult` every 1-D consumer
takes, which is what ``read_1d_data(ShotRef(stack, i),
Data1DConfig(data_type="pva_stack", trace_index=k))`` returns.
Both build the capture with :func:`scope_capture` from the frame and its
attributes, as a live client of the scope's PVA stream does with the
NTNDArray's, so a trace taken live and read back from the stack are the
same array.  Values are
volts as stored: nothing is trimmed (a scope records a fixed length, so
there is no padding to remove) and nothing is resampled.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Union

import h5py
import numpy as np

from geecs_data_utils.io.array1d import Data1DResult
from geecs_data_utils.io.scan_stack import (
    ATTRIBUTES_GROUP,
    FRAMES_DATASET,
    SCOPE_PRE_TRIGGER_SAMPLES,
    SCOPE_SAMPLE_INTERVAL,
    EPICS_TS_NSEC,
    EPICS_TS_SEC,
    epics_timestamp_to_unix,
    open_stack,
    stack_content_kind,
    timestamps_dataset,
)

#: The per-channel NDAttribute prefixes; the channel letter follows
#: (``EnabledA``, ``RangeB``).
ENABLED_PREFIX = "Enabled"
RANGE_PREFIX = "Range"
OFFSET_PREFIX = "Offset"
#: The capture's ADC resolution, in bits.
RESOLUTION_BITS = "ResolutionBits"

#: More channels than letters is a frame read the wrong way round (the
#: samples axis taken for the channels), never a scope.
_MAX_CHANNELS = 26

_Stack = Union[str, Path, h5py.File]


def channel_name(column: int) -> str:
    """The contract's letter for frame column *column*: 0 → ``"A"``."""
    if not 0 <= column < _MAX_CHANNELS:
        raise ValueError(f"no channel letter for column {column}")
    return chr(ord("A") + column)


def channel_column(name: str) -> int:
    """The frame column of channel letter *name*: ``"A"`` → 0."""
    if len(name) != 1 or not "A" <= name <= "Z":
        raise ValueError(f"{name!r} is not a channel letter")
    return ord(name) - ord("A")


def scope_time_axis(
    samples: int, sample_interval: float, pre_trigger_samples: int
) -> np.ndarray:
    """Seconds from the trigger of each of *samples*: ``(i - pre) * interval``."""
    return (np.arange(samples, dtype=np.float64) - float(pre_trigger_samples)) * float(
        sample_interval
    )


@dataclass(frozen=True)
class ScopeChannel:
    """One enabled channel of one capture, in volts as stored."""

    #: The contract's letter (``"A"``).
    name: str
    #: The frame column it was read from (A = 0).
    column: int
    volts: np.ndarray
    #: ± full scale in V, ``NaN`` when the file does not say.
    range_v: float
    #: The analogue offset in V, ``NaN`` when the file does not say.
    offset_v: float


@dataclass(frozen=True)
class ScopeCapture:
    """One capture of a scope stack: its time axis and its enabled channels."""

    #: The frame index in the stack.
    index: int
    #: Seconds from the trigger, one per sample.
    time: np.ndarray
    #: The enabled channels, in column order; disabled ones are not here.
    channels: tuple[ScopeChannel, ...]
    sample_interval: float
    pre_trigger_samples: int
    #: ``NaN`` when the file does not say.
    resolution_bits: float
    #: The capture's frame stamp in Unix seconds (``scan_stack.frame_stamps``'
    #: rule: a GEECS stamp, else the EPICS pair), ``None`` without one.
    stamp: Optional[float]
    #: Channels this capture declares on whose trace holds no value: the
    #: frame and its attributes disagree, so they are refused when asked
    #: for, without refusing the capture's healthy channels.
    disagreeing: tuple[str, ...] = ()

    def channel(self, name: str) -> ScopeChannel:
        """The enabled channel *name*.

        Raises
        ------
        ValueError
            The capture declares *name* on but its trace holds no value.
        KeyError
            *name* is off or absent.
        """
        if name in self.disagreeing:
            raise ValueError(
                f"capture {self.index} declares channel {name} enabled but its "
                "trace holds no value — the frame and its attributes disagree"
            )
        for one in self.channels:
            if one.name == name:
                return one
        raise KeyError(
            f"channel {name} is not enabled in capture {self.index} "
            f"(enabled: {', '.join(c.name for c in self.channels) or 'none'})"
        )

    def trace(self, name: str) -> Data1DResult:
        """Channel *name* as ``[time, volts]``."""
        return _as_trace(self.time, self.channel(name))


def _as_trace(time: np.ndarray, channel: ScopeChannel) -> Data1DResult:
    return Data1DResult(
        data=np.column_stack((time, np.asarray(channel.volts, dtype=np.float64))),
        x_units="s",
        y_units="V",
        x_label="Time",
        y_label=f"Channel {channel.name}",
    )


def _attribute(group: Optional[h5py.Group], name: str, index: int) -> float:
    """The capture's value of NDAttribute *name*, ``NaN`` when it has none."""
    if group is None or name not in group:
        return float("nan")
    dataset = group[name]
    if not isinstance(dataset, h5py.Dataset) or not np.issubdtype(
        dataset.dtype, np.number
    ):
        return float("nan")
    if dataset.ndim == 0:
        return float(dataset[()])
    if not 0 <= index < dataset.shape[0]:
        return float("nan")
    return float(dataset[index])


def _axis_value(f: h5py.File, name: str, index: int) -> float:
    """The capture's *name*, else the frames dataset's (the first capture's)."""
    value = _attribute(f.get(ATTRIBUTES_GROUP), name, index)
    if np.isfinite(value):
        return value
    raw = f[FRAMES_DATASET].attrs.get(name)
    try:
        return float(np.asarray(raw).reshape(-1)[0]) if raw is not None else value
    except (TypeError, ValueError, IndexError):
        return value


def _frames(f: h5py.File) -> h5py.Dataset:
    kind = stack_content_kind(f)
    if kind != "scope":
        raise ValueError(f"{f.filename}: a {kind} stack, not a scope's")
    return f[FRAMES_DATASET]


def _channel_count(f: h5py.File, frames: h5py.Dataset) -> int:
    """The channel axis' length, checked against the per-channel attributes.

    The writer gives every channel the model has an ``Enabled<CH>`` and a
    column, so when the letters are there the last one must be the last
    column: anything else means the frame is not ``(samples, channels)``
    (an ``(N, channels, samples)`` frame read the wrong way round has far
    more "channels" than letters) — refused rather than read sideways.
    """
    count = 1 if frames.ndim == 2 else int(frames.shape[2])
    if count > _MAX_CHANNELS:
        raise ValueError(
            f"{f.filename}: {count} channels per capture; frames of shape "
            f"{frames.shape[1:]} are not (samples, channels)"
        )
    group = f.get(ATTRIBUTES_GROUP)
    columns = [
        channel_column(key[len(ENABLED_PREFIX) :])
        for key in (group if group is not None else ())
        if key.startswith(ENABLED_PREFIX)
        and len(key) == len(ENABLED_PREFIX) + 1
        and key[-1].isupper()
    ]
    if columns and max(columns) + 1 != count:
        raise ValueError(
            f"{f.filename}: Enabled attributes for {max(columns) + 1} channel(s) "
            f"but frames of shape {frames.shape[1:]}; not (samples, channels)"
        )
    return count


def _column(frame: np.ndarray, column: int) -> np.ndarray:
    return frame if frame.ndim == 1 else frame[:, column]


def _number(value: object) -> float:
    """An attribute's value as a float; absent or not a number reads ``NaN``."""
    if isinstance(value, (bool, int, float, np.number)):
        return float(value)
    return float("nan")


def _enabled(
    attributes: Mapping[str, object], name: str, volts: np.ndarray
) -> Optional[bool]:
    """Whether channel *name* is on in this capture; ``None`` if it cannot say.

    The capture's ``Enabled<CH>`` when it has one; otherwise whether the
    column holds a value.  A channel declared on whose column is all
    ``NaN`` is a frame and a declaration that disagree: ``None``, and the
    channel is refused when asked for (:attr:`ScopeCapture.disagreeing`).
    """
    declared = _number(attributes.get(f"{ENABLED_PREFIX}{name}"))
    has_values = bool(np.isfinite(volts).any())
    if not np.isfinite(declared):
        return has_values
    if declared != 0 and not has_values:
        return None
    return declared != 0


def _stamp(f: h5py.File, index: int) -> Optional[float]:
    """Capture *index*'s stamp by :func:`frame_stamps`' rule, one value read."""
    dataset = timestamps_dataset(f)
    if dataset is not None:
        values = f[dataset]
    else:
        group = f.get(ATTRIBUTES_GROUP)
        if group is None or EPICS_TS_SEC not in group or EPICS_TS_NSEC not in group:
            return None
        sec, nsec = group[EPICS_TS_SEC], group[EPICS_TS_NSEC]
        if not (sec.ndim == nsec.ndim == 1 and index < min(len(sec), len(nsec))):
            return None
        return float(epics_timestamp_to_unix(sec[index], nsec[index]))
    if values.ndim != 1 or index >= len(values):
        return None
    return float(values[index])


def _axis(
    attributes: Mapping[str, object], index: int, source: str
) -> tuple[float, int]:
    interval = _number(attributes.get(SCOPE_SAMPLE_INTERVAL))
    pre = _number(attributes.get(SCOPE_PRE_TRIGGER_SAMPLES))
    if not (np.isfinite(interval) and interval > 0):
        raise ValueError(
            f"{source}: capture {index} has no usable {SCOPE_SAMPLE_INTERVAL} "
            f"({interval!r})"
        )
    if not (np.isfinite(pre) and pre >= 0 and abs(pre - round(pre)) < 1e-6):
        raise ValueError(
            f"{source}: capture {index} has no usable "
            f"{SCOPE_PRE_TRIGGER_SAMPLES} ({pre!r}): a whole number of samples"
        )
    return interval, int(round(pre))


def _capture(f: h5py.File, index: int) -> ScopeCapture:
    frames = _frames(f)
    if not 0 <= index < frames.shape[0]:
        raise IndexError(
            f"shot_index {index} outside stack of {frames.shape[0]} frames: "
            f"{f.filename}"
        )
    count = _channel_count(f, frames)
    group = f.get(ATTRIBUTES_GROUP)
    attributes: dict[str, float] = {
        name: _axis_value(f, name, index)
        for name in (SCOPE_SAMPLE_INTERVAL, SCOPE_PRE_TRIGGER_SAMPLES)
    }
    attributes[RESOLUTION_BITS] = _attribute(group, RESOLUTION_BITS, index)
    for column in range(count):
        for prefix in (ENABLED_PREFIX, RANGE_PREFIX, OFFSET_PREFIX):
            key = f"{prefix}{channel_name(column)}"
            attributes[key] = _attribute(group, key, index)
    return scope_capture(
        np.asarray(frames[index]),
        attributes,
        index=index,
        stamp=_stamp(f, index),
        source=str(f.filename),
    )


def scope_capture(
    frame: np.ndarray,
    attributes: Mapping[str, object],
    *,
    index: int = 0,
    stamp: Optional[float] = None,
    source: str = "capture",
) -> ScopeCapture:
    """One capture from its frame and its NDAttributes: the one builder.

    The stack reader (:func:`read_scope_capture`, and so ``read_1d_data``'s
    ``pva_stack``) and a live client of the scope's PVA stream (a live
    analysis) both build a capture here, so a trace taken live and the same
    capture read back from the scan's stack are the same array.

    Parameters
    ----------
    frame : np.ndarray
        ``(samples, channels)`` volts, the channel axis fastest (the stack's
        frame, and the stream's NTNDArray with its dimensions reversed);
        ``(samples,)`` is channel A alone.
    attributes : Mapping[str, object]
        NDAttribute name to value. ``SampleInterval`` and
        ``PreTriggerSamples`` are required; ``Enabled<CH>``, ``Range<CH>``,
        ``Offset<CH>`` and ``ResolutionBits`` are read when present. An
        absent or non-numeric value reads as absent.
    index : int
        The capture's frame index (named in errors and kept on the capture).
    stamp : float, optional
        The capture's stamp in Unix seconds.
    source : str
        What the capture came from, named in an error.

    Raises
    ------
    ValueError
        Not ``(samples, channels)``, or no usable time axis.
    """
    frame = np.asarray(frame)
    if frame.ndim not in (1, 2) or (frame.ndim == 2 and frame.shape[1] > _MAX_CHANNELS):
        raise ValueError(
            f"{source}: a capture of shape {frame.shape} is not (samples, channels)"
        )
    count = 1 if frame.ndim == 1 else int(frame.shape[1])
    declared = [
        channel_column(key[len(ENABLED_PREFIX) :])
        for key in attributes
        if key.startswith(ENABLED_PREFIX)
        and len(key) == len(ENABLED_PREFIX) + 1
        and key[-1].isupper()
    ]
    if declared and max(declared) + 1 != count:
        raise ValueError(
            f"{source}: Enabled attributes for {max(declared) + 1} channel(s) "
            f"but a capture of shape {frame.shape}; not (samples, channels)"
        )
    interval, pre = _axis(attributes, index, source)
    channels = []
    disagreeing = []
    for column in range(count):
        volts = _column(frame, column)
        name = channel_name(column)
        enabled = _enabled(attributes, name, volts)
        if enabled is None:
            disagreeing.append(name)
            continue
        if not enabled:
            continue
        channels.append(
            ScopeChannel(
                name=name,
                column=column,
                volts=volts,
                range_v=_number(attributes.get(f"{RANGE_PREFIX}{name}")),
                offset_v=_number(attributes.get(f"{OFFSET_PREFIX}{name}")),
            )
        )
    return ScopeCapture(
        index=index,
        time=scope_time_axis(frame.shape[0], interval, pre),
        channels=tuple(channels),
        sample_interval=interval,
        pre_trigger_samples=pre,
        resolution_bits=_number(attributes.get(RESOLUTION_BITS)),
        stamp=stamp,
        disagreeing=tuple(disagreeing),
    )


def read_scope_capture(stack: _Stack, shot_index: Optional[int] = None) -> ScopeCapture:
    """One capture of a scope stack, its disabled channels dropped.

    Parameters
    ----------
    stack : str, Path, ShotRef or h5py.File
        The stack (opened lock-free here), or one already open — a run
        reading every capture keeps one handle (the SMB rule).
    shot_index : int, optional
        The frame index; taken from a ``ShotRef`` when omitted.

    Raises
    ------
    ValueError
        Not a scope stack; frames not ``(samples, channels)``; no usable
        time axis.  (A channel declared enabled with no value is refused
        only when asked for: :meth:`ScopeCapture.channel`.)
    IndexError
        *shot_index* outside the stack.
    """
    if shot_index is None:
        shot_index = getattr(stack, "shot_index", None)
        if shot_index is None:
            raise TypeError("read_scope_capture needs a ShotRef or a shot_index")
    if isinstance(stack, h5py.File):
        return _capture(stack, int(shot_index))
    with open_stack(stack) as f:
        return _capture(f, int(shot_index))


def scope_trace(f: h5py.File, shot_index: int, column: int) -> Data1DResult:
    """Channel *column* (A = 0) of one capture, as ``[time, volts]``.

    The scope branch of ``read_1d_data``'s ``pva_stack`` reader. Reads
    only that capture; a channel that capture has off or does not hold is
    refused.
    """
    capture = _capture(f, shot_index)
    try:
        name = channel_name(column)
    except ValueError as err:
        raise ValueError(f"{f.filename}: {err}") from err
    try:
        return capture.trace(name)
    except (KeyError, ValueError) as err:
        raise ValueError(f"{f.filename}: {err.args[0]}") from err


def scope_channel_names(stack: _Stack) -> tuple[str, ...]:
    """The letters of the stack's channels that hold traces, in column order.

    A channel counts when any capture's ``Enabled<CH>`` says on; one
    without that attribute counts when the first capture's column holds a
    value (one frame read, not the whole stack — the run lock keeps the
    channel set for a run; the one place the set is judged per run, not
    per capture). What a gallery offers as the device's channels.
    """
    if isinstance(stack, h5py.File):
        return _channel_names(stack)
    with open_stack(stack) as f:
        return _channel_names(f)


def _channel_names(f: h5py.File) -> tuple[str, ...]:
    frames = _frames(f)
    count = _channel_count(f, frames)
    group = f.get(ATTRIBUTES_GROUP)
    first: Optional[np.ndarray] = None
    names = []
    for column in range(count):
        name = channel_name(column)
        key = f"{ENABLED_PREFIX}{name}"
        if group is not None and key in group:
            values = np.asarray(group[key][()], dtype=float).reshape(-1)
            declared = values[np.isfinite(values)]
            if declared.size:
                if (declared != 0).any():
                    names.append(name)
                continue
        if frames.shape[0] == 0:
            continue
        if first is None:
            first = np.asarray(frames[0])
        if np.isfinite(_column(first, column)).any():
            names.append(name)
    return tuple(names)


__all__ = [
    "ENABLED_PREFIX",
    "OFFSET_PREFIX",
    "RANGE_PREFIX",
    "RESOLUTION_BITS",
    "ScopeCapture",
    "ScopeChannel",
    "channel_column",
    "channel_name",
    "read_scope_capture",
    "scope_capture",
    "scope_channel_names",
    "scope_time_axis",
    "scope_trace",
]
