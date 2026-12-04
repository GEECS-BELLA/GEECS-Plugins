"""Utility functions for reading 1D data from various file formats.

This module provides a unified interface for reading 1D data (x vs y) from different
file formats, similar to how `read_imaq_image` handles 2D image data. The data type
is specified via a configuration dataclass rather than relying solely on file extensions.

One of those formats is not a per-shot file: ``pva_stack`` reads one shot
out of a per-device capture stack (:mod:`geecs_data_utils.io.scan_stack`):
the PVA gateway's array stacks, and a native EPICS scope's
(:mod:`geecs_data_utils.io.scope_stack`, one channel by ``trace_index``),
so a Bluesky scan's scope traces and spectra reach the same 1-D analyzers
that read a native scope file — the path handed in is a
:class:`~geecs_data_utils.io.scan_stack.ShotRef` and nothing above this
module changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import numpy as np
from pydantic import BaseModel, Field, model_validator

from geecs_data_utils.io.arrays import WAVEFORM_ATTRIBUTE_SUFFIXES


class Data1DType(str, Enum):
    """Supported 1D file formats."""

    TEK_SCOPE_HDF5 = "tek_scope_hdf5"
    TDMS_SCOPE = "tdms_scope"
    CSV = "csv"
    TSV = "tsv"
    NPY = "npy"
    PVA_STACK = "pva_stack"
    THORLABS_FTS = "thorlabs_fts"


class Data1DConfig(BaseModel):
    r"""Configuration for reading 1D array-like data files."""

    data_type: Data1DType
    trace_index: int = Field(
        default=0, ge=0, description="Trace/channel index for y values"
    )
    x_trace_index: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Trace/channel index for x values. If None, x-axis is derived "
            "from waveform properties where available."
        ),
    )
    delimiter: Optional[str] = Field(
        default=None, description="Delimiter for CSV/TSV files"
    )
    x_column: int = Field(default=0, ge=0, description="Column index for x values")
    y_column: int = Field(default=1, ge=0, description="Column index for y values")
    auxiliary_columns: dict[str, int] = Field(
        default_factory=dict,
        description="Named auxiliary column indices for derived analyzers",
    )

    @model_validator(mode="after")
    def validate_auxiliary_columns(self) -> "Data1DConfig":
        """Validate named auxiliary column definitions."""
        seen_indices: set[int] = set()
        # A scope file's auxiliary "columns" are trace indices, so they must
        # differ from the measured trace, not from the text columns.
        taken = (
            {self.trace_index}
            if self.data_type == Data1DType.TEK_SCOPE_HDF5
            else {self.x_column, self.y_column}
        )
        for name, column in self.auxiliary_columns.items():
            if not name.strip():
                raise ValueError("auxiliary column names must be non-empty")
            if column < 0:
                raise ValueError("auxiliary column indices must be non-negative")
            if column in taken:
                raise ValueError(
                    "auxiliary column indices must differ from the measured "
                    "trace (trace_index for scope files, else x_column and y_column)"
                )
            if column in seen_indices:
                raise ValueError("auxiliary column indices must be unique")
            seen_indices.add(column)
        return self


@dataclass
class Data1DResult:
    """Result from reading 1D data with metadata.

    This dataclass encapsulates both the numerical data and associated metadata
    such as units and labels, making it easier to create properly labeled plots
    and understand the physical meaning of the data.

    Attributes
    ----------
    data : np.ndarray
        Nx2 array where column 0 is x values and column 1 is y values
    x_units : Optional[str]
        Units for x-axis (e.g., 's', 'nm', 'eV', 'Hz')
    y_units : Optional[str]
        Units for y-axis (e.g., 'V', 'a.u.', 'counts', 'W')
    x_label : Optional[str]
        Descriptive label for x-axis (e.g., 'Time', 'Wavelength', 'Energy')
    y_label : Optional[str]
        Descriptive label for y-axis (e.g., 'Voltage', 'Intensity', 'Power')
    auxiliary_column_data : dict[str, np.ndarray]
        Named auxiliary dependent-variable columns loaded alongside the
        primary ``x``/``y`` data. Arrays are row-aligned with ``data``.
    """

    data: np.ndarray
    x_units: Optional[str] = None
    y_units: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    auxiliary_column_data: dict[str, np.ndarray] = field(default_factory=dict)


def read_1d_data(file_path: Union[Path, str], config: Data1DConfig) -> Data1DResult:
    """Read 1D data from various file formats.

    This function provides a unified interface for reading 1D data (x vs y) from
    different file formats. The data type is specified via the config parameter
    rather than relying solely on file extensions.

    Parameters
    ----------
    file_path : Union[Path, str]
        Path to the data file — for ``pva_stack``, a
        :class:`~geecs_data_utils.io.scan_stack.ShotRef` naming the stack
        and the frame inside it.
    config : Data1DConfig
        Configuration specifying how to parse the file

    Returns
    -------
    Data1DResult
        Result object containing:
        - data: Nx2 array where column 0 is x values and column 1 is y values
        - x_units, y_units: Units for axes (may be None)
        - x_label, y_label: Labels for axes (may be None)

    Raises
    ------
    ValueError
        If the data type is not supported or configuration is invalid
    FileNotFoundError
        If the specified file does not exist
    ImportError
        If required dependencies for the data type are not installed

    """
    # Never re-wrap: a ShotRef IS a Path, and Path(ref) would drop the
    # frame index the pva_stack reader travels on.
    file_path = file_path if isinstance(file_path, Path) else Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Dispatch to appropriate reader based on data type
    if config.data_type == Data1DType.TEK_SCOPE_HDF5:
        data, metadata, auxiliary_column_data = _read_tek_scope_hdf5(file_path, config)
    elif config.data_type == Data1DType.TDMS_SCOPE:
        data, metadata, auxiliary_column_data = _read_tdms_scope(file_path, config)
    elif config.data_type == Data1DType.CSV:
        data, metadata, auxiliary_column_data = _read_csv(file_path, config)
    elif config.data_type == Data1DType.TSV:
        data, metadata, auxiliary_column_data = _read_tsv(file_path, config)
    elif config.data_type == Data1DType.NPY:
        data, metadata, auxiliary_column_data = _read_npy(file_path, config)
    elif config.data_type == Data1DType.PVA_STACK:
        data, metadata, auxiliary_column_data = _read_pva_stack(file_path, config)
    elif config.data_type == Data1DType.THORLABS_FTS:
        data, metadata, auxiliary_column_data = _read_thorlabs_fts(file_path, config)
    else:
        raise ValueError(f"Unsupported data type: {config.data_type}")

    return Data1DResult(
        data=data,
        auxiliary_column_data=auxiliary_column_data,
        **metadata,
    )


def _parse_column_header(header: str) -> tuple[str, Optional[str]]:
    """Parse column header to extract label and units from patterns like 'Label (unit)' or 'Label [unit]'."""
    # Try to match patterns like "Label (unit)" or "Label [unit]"
    match = re.match(r"([^(\[]+)[\(\[]([^\)\]]+)[\)\]]", header.strip())
    if match:
        label = match.group(1).strip()
        units = match.group(2).strip()
        return label, units
    # No units found, return header as label
    return header.strip(), None


def _read_tek_scope_hdf5(
    file_path: Path, config: Data1DConfig
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Read a LabVIEW-waveform HDF5 scope file (Tektronix, LeCroy): ``[time, volts]``.

    ``/wfm_group0/axes`` holds one (time, value) axis pair per channel.
    ``auxiliary_columns`` names further channels by trace index; each is
    returned in volts, row-aligned with the measured trace, and a channel
    whose time axis differs from the measured one (start, step or length)
    is refused rather than resampled.
    """
    try:
        import h5py
    except ImportError as err:
        raise ImportError(
            "h5py package is required to read HDF5 files. "
            "Install it with: pip install h5py"
        ) from err

    with h5py.File(file_path, "r") as f:
        axes = f["/wfm_group0/axes"]
        n_traces = len(axes) // 2  # one (time, value) pair per channel

        def channel(index: int) -> tuple[float, float, np.ndarray]:
            if index >= n_traces:
                raise ValueError(
                    f"Requested trace index {index} but file only "
                    f"contains {n_traces} traces (indices 0-{n_traces - 1})"
                )
            time_axis = axes[f"axis{2 * index}"]
            value_axis = axes[f"axis{2 * index + 1}"]
            raw = value_axis["data_vector/data"][:]
            coeffs = value_axis["scale_coef"][:]
            return (
                float(time_axis.attrs.get("start", 0.0)),
                float(time_axis.attrs.get("increment")),
                raw * coeffs[1] + coeffs[0],
            )

        t0, dt, volts = channel(config.trace_index)
        auxiliary: dict[str, np.ndarray] = {}
        for name, index in config.auxiliary_columns.items():
            a0, adt, avolts = channel(index)
            if (a0, adt, avolts.shape) != (t0, dt, volts.shape):
                raise ValueError(
                    f"{file_path}: trace {index} ({name!r}) is not sampled like "
                    f"trace {config.trace_index}; auxiliary channels must share "
                    "the measured trace's time axis"
                )
            auxiliary[name] = avolts

    time = t0 + np.arange(volts.shape[0]) * dt
    metadata = {
        "x_units": "s",
        "y_units": "V",
        "x_label": "Time",
        "y_label": "Voltage",
    }
    return np.column_stack((time, volts)), metadata, auxiliary


def _read_tdms_scope(  # noqa: C901, PLR0912
    file_path: Path, config: Data1DConfig
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Read TDMS oscilloscope file, extracting x and y data from channels or waveform properties.

    The x-axis data is determined in the following priority order:
    1. If x_trace_index is specified, use that channel's data directly as x values
    2. If waveform properties (wf_start_offset, wf_increment) exist, construct time axis
    3. Fall back to DataFrame index or sample index

    Parameters
    ----------
    file_path : Path
        Path to the TDMS file
    config : Data1DConfig
        Configuration specifying trace_index (for y data) and optionally x_trace_index (for x data)

    Returns
    -------
    tuple[np.ndarray, dict]
        Nx2 array of [x, y] data and metadata dictionary
    """
    _raise_if_auxiliary_columns_requested(config, "tdms_scope")
    try:
        from nptdms import TdmsFile
    except ImportError as err:
        raise ImportError(
            "nptdms package is required to read TDMS files. "
            "Install it with: pip install npTDMS"
        ) from err

    # Read TDMS file
    tdms_file = TdmsFile.read(file_path)

    # Get all groups and channels
    groups = tdms_file.groups()
    if len(groups) == 0:
        raise ValueError("TDMS file contains no groups")

    # Get all channels from all groups (flattened list)
    all_channels = []
    for group in groups:
        all_channels.extend(group.channels())

    if len(all_channels) == 0:
        raise ValueError("TDMS file contains no channels")

    # Check if trace_index (y data) is valid
    if config.trace_index >= len(all_channels):
        raise ValueError(
            f"Requested trace_index {config.trace_index} but file only "
            f"contains {len(all_channels)} channels (indices 0-{len(all_channels) - 1})"
        )

    # Get the y-data channel at the specified index
    y_channel = all_channels[config.trace_index]
    y_channel_name = y_channel.name
    y_data = y_channel[:]

    # Determine x-axis data based on configuration
    if config.x_trace_index is not None:
        # Use explicit x channel
        if config.x_trace_index >= len(all_channels):
            raise ValueError(
                f"Requested x_trace_index {config.x_trace_index} but file only "
                f"contains {len(all_channels)} channels (indices 0-{len(all_channels) - 1})"
            )
        x_channel = all_channels[config.x_trace_index]
        x_channel_name = x_channel.name
        x_data = x_channel[:]

        # Verify x and y data have compatible lengths
        if len(x_data) != len(y_data):
            raise ValueError(
                f"x_trace_index channel has {len(x_data)} samples but "
                f"trace_index channel has {len(y_data)} samples. Lengths must match."
            )

        # Metadata when using explicit x channel
        metadata = {
            "x_units": None,  # Unknown when using explicit channel
            "y_units": None,  # Unknown when using explicit channel
            "x_label": x_channel_name,
            "y_label": y_channel_name,
        }
    else:
        # Try to construct time axis from channel properties
        # Look for waveform properties: wf_start_offset, wf_increment
        props = y_channel.properties

        if "wf_start_offset" in props and "wf_increment" in props:
            # Use waveform properties to construct time axis
            t0 = props["wf_start_offset"]
            dt = props["wf_increment"]
            x_data = t0 + np.arange(len(y_data)) * dt
        else:
            # Fall back to using DataFrame index if waveform properties not available
            df = tdms_file.as_dataframe()
            if y_channel.path in df.columns:
                x_data = df.index.to_numpy()
            else:
                # Last resort: create index-based time axis
                x_data = np.arange(len(y_data))

        # Metadata for time-based x axis
        metadata = {
            "x_units": "s",  # Default for scope data
            "y_units": "V",  # Default for scope data
            "x_label": "Time",
            "y_label": y_channel_name,
        }

    # Create data array
    data = np.column_stack([x_data, y_data])

    return data, metadata, {}


def _read_csv(
    file_path: Path, config: Data1DConfig
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Read CSV file, parsing header for metadata and returning Nx2 array [x, y]."""
    delimiter = config.delimiter if config.delimiter is not None else ","

    # Try to read header for metadata
    metadata = {"x_units": None, "y_units": None, "x_label": None, "y_label": None}
    skip_header = 0

    try:
        with open(file_path, "r") as f:
            first_line = f.readline().strip()
            # Check if it looks like a header (not starting with a number)
            if first_line and not first_line[0].isdigit() and first_line[0] != "-":
                skip_header = 1
                headers = first_line.split(delimiter)
                if len(headers) > max(config.x_column, config.y_column):
                    # Parse x column header
                    x_label, x_units = _parse_column_header(headers[config.x_column])
                    metadata["x_label"] = x_label
                    metadata["x_units"] = x_units

                    # Parse y column header
                    y_label, y_units = _parse_column_header(headers[config.y_column])
                    metadata["y_label"] = y_label
                    metadata["y_units"] = y_units
    except Exception:  # noqa: BLE001 — header parse is optional
        # If header parsing fails, just continue with None metadata
        pass

    try:
        data = np.genfromtxt(
            file_path,
            delimiter=delimiter,
            skip_header=skip_header,
        )

    except Exception as e:
        raise RuntimeError(f"Failed to load CSV file {file_path}: {e}") from e

    # Handle 1D vs 2D data
    if data.ndim == 1:
        if config.auxiliary_columns:
            raise ValueError("auxiliary_columns require a 2D columnar data file")
        # Single column, create index-based x-axis
        x_data = np.arange(len(data))
        y_data = data
        auxiliary_column_data = {}
        if metadata["x_label"] is None:
            metadata["x_label"] = "Index"
    else:
        # Extract specified columns
        requested_columns = [
            config.x_column,
            config.y_column,
            *config.auxiliary_columns.values(),
        ]
        if data.shape[1] <= max(requested_columns):
            raise ValueError(
                f"File has {data.shape[1]} columns, but requested columns "
                f"{requested_columns}"
            )
        x_data = data[:, config.x_column]
        y_data = data[:, config.y_column]
        auxiliary_column_data = {
            name: data[:, column].copy()
            for name, column in config.auxiliary_columns.items()
        }

    return np.column_stack([x_data, y_data]), metadata, auxiliary_column_data


#: The first line of a Thorlabs FTS (CCT spectrometer) export.
THORLABS_FTS_MAGIC = "#Thorlabs FTS"

#: The FTS export's axis-unit words, as a label and a unit.
_FTS_UNITS = {
    "nm_air": ("Wavelength (air)", "nm"),
    "nm_vac": ("Wavelength (vacuum)", "nm"),
    "nm": ("Wavelength", "nm"),
}


def is_thorlabs_fts(path: Path) -> bool:
    """Whether *path* is a Thorlabs FTS export (its first line says so)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.readline().strip() == THORLABS_FTS_MAGIC
    except OSError:
        return False


def _read_thorlabs_fts(
    file_path: Path, config: Data1DConfig
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Read a Thorlabs FTS export: ``#Key;Value`` header, then ``[Data]`` rows.

    The rows are ``x;y`` (semicolon-separated) up to ``[EndOfFile]``;
    ``#XAxisUnit`` / ``#YAxisUnit`` name the axes (``nm_air`` is a
    wavelength in air, in nm). A file with no ``[Data]`` rows is refused.
    """
    header: dict[str, str] = {}
    rows: list[list[float]] = []
    in_data = False
    with open(file_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("["):
                in_data = line == "[Data]"
                continue
            if not in_data:
                if line.startswith("#") and ";" in line:
                    key, _, value = line[1:].partition(";")
                    header.setdefault(key.strip(), value.strip())
                continue
            try:
                rows.append([float(v) for v in line.split(";")])
            except ValueError as exc:
                raise ValueError(f"{file_path}: bad data row {line!r}") from exc
    if not rows:
        raise ValueError(f"{file_path}: no [Data] rows")
    width = min(len(r) for r in rows)
    requested = [config.x_column, config.y_column, *config.auxiliary_columns.values()]
    if width <= max(requested):
        raise ValueError(
            f"{file_path}: {width} columns, but requested columns {requested}"
        )
    table = np.array([r[:width] for r in rows], dtype=float)
    x_unit = header.get("XAxisUnit", "")
    x_label, x_units = _FTS_UNITS.get(x_unit, (x_unit or None, None))
    metadata = {
        "x_label": x_label,
        "x_units": x_units,
        "y_label": header.get("YAxisUnit") or None,
        "y_units": None,
    }
    data = np.column_stack([table[:, config.x_column], table[:, config.y_column]])
    auxiliary = {
        name: table[:, column].copy()
        for name, column in config.auxiliary_columns.items()
    }
    return data, metadata, auxiliary


def _read_tsv(
    file_path: Path, config: Data1DConfig
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Read TSV (tab-separated) file, delegating to CSV reader with tab delimiter."""
    # Use tab as default delimiter for TSV
    delimiter = config.delimiter if config.delimiter is not None else "\t"

    # Create a modified config with the delimiter
    tsv_config = Data1DConfig(
        data_type=config.data_type,
        delimiter=delimiter,
        x_column=config.x_column,
        y_column=config.y_column,
        auxiliary_columns=config.auxiliary_columns,
    )

    # Reuse CSV reader with tab delimiter
    return _read_csv(file_path, tsv_config)


def _read_npy(
    file_path: Path, config: Data1DConfig
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Read NumPy .npy file, converting to Nx2 array (creates index-based x-axis if 1D)."""
    data = np.load(file_path)

    if data.ndim == 1:
        if config.auxiliary_columns:
            raise ValueError("auxiliary_columns require a 2D columnar array")
        # Create index-based x-axis
        x_data = np.arange(len(data))
        y_data = data
        result_data = np.column_stack([x_data, y_data])
        auxiliary_column_data = {}
    elif data.ndim == 2:
        if data.shape[1] == 2:
            if config.auxiliary_columns:
                raise ValueError(
                    "auxiliary_columns require an array with additional columns"
                )
            # Already in correct format
            result_data = data
            auxiliary_column_data = {}
        else:
            # Extract specified columns
            requested_columns = [
                config.x_column,
                config.y_column,
                *config.auxiliary_columns.values(),
            ]
            if data.shape[1] <= max(requested_columns):
                raise ValueError(
                    f"Array has {data.shape[1]} columns, but requested columns "
                    f"{requested_columns}"
                )
            x_data = data[:, config.x_column]
            y_data = data[:, config.y_column]
            result_data = np.column_stack([x_data, y_data])
            auxiliary_column_data = {
                name: data[:, column].copy()
                for name, column in config.auxiliary_columns.items()
            }
    else:
        raise ValueError(
            f"Expected 1D or 2D array, got {data.ndim}D array with shape {data.shape}"
        )

    # NPY files don't have metadata
    metadata = {"x_units": None, "y_units": None, "x_label": None, "y_label": None}

    return result_data, metadata, auxiliary_column_data


def _trim_padding(frame: np.ndarray, source: str) -> np.ndarray:
    """*frame* with trailing NaN pad rows removed.

    Stacks recorded by GeecsPvaGateway 0.12.0-0.13.x (2026-09-19 to
    2026-09-24) carry the MagSpec lineouts NaN-padded to a per-devicetype
    ceiling so one run had one shape; the gateway serves arrays at native
    length since 0.14.0, where this is a no-op.  Handing a consumer a
    padded frame is worse than useless: a padded set is same-shape, so a
    shape guard that would otherwise refuse to average traces of
    different lengths passes, and column 1 is averaged index-wise across
    axes that do not line up — a plausible spectrum that is wrong.

    Raises
    ------
    ValueError
        The frame is entirely padding, or a pad row sits between real
        ones (a frame written wrong — never silently shortened).
    """
    rows = frame.reshape(len(frame), -1)
    real = ~np.all(np.isnan(rows), axis=1)
    kept = int(np.count_nonzero(real))
    if kept == 0:
        raise ValueError(f"{source}: frame is entirely padding (no values)")
    if not real[:kept].all():
        raise ValueError(
            f"{source}: padding between values ({kept} of {len(frame)} rows "
            "are values, but they are not the leading ones)"
        )
    return frame[:kept]


def _read_pva_stack(  # noqa: C901, PLR0912
    file_path: Path, config: Data1DConfig
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Read one shot of a PVA capture stack as x-vs-y, at its true length.

    *file_path* must be a
    :class:`~geecs_data_utils.io.scan_stack.ShotRef` — the stack holds
    every shot of the scan, so the frame index travels with the path.

    A native **scope** stack (``(samples, channels)`` captures) gives
    channel ``trace_index`` (A = 0) against its time axis, through
    :func:`~geecs_data_utils.io.scope_stack.scope_trace`; a channel the
    capture has off is refused.  Otherwise, two stack shapes, one result.  A **lineout** stack (``(n, 2)`` frames:
    the MagSpec spectra) carries its own axis in column 0.  A
    **waveform** stack (``(n,)`` frames: the scope traces) carries values
    only, and its axis is rebuilt from the per-frame ``wave_x0`` /
    ``wave_dx`` the gateway writes beside it — uniformly sampled, so two
    numbers describe it and storing a time per sample would store
    ``x0 + i * dx`` over and over.  A waveform stack without a finite
    ``wave_dx`` (an array shape that declared no axis) falls back to the
    sample index, unlabelled rather than wrong.
    """
    _raise_if_auxiliary_columns_requested(config, "pva_stack")
    from geecs_data_utils.io.scan_stack import (
        ATTRIBUTES_GROUP,
        FRAMES_DATASET,
        open_stack,
        parse_attribute_name,
        stack_content_kind,
    )

    shot_index = getattr(file_path, "shot_index", None)
    if shot_index is None:
        raise ValueError(
            "pva_stack: a stack holds every shot of the scan, so the frame "
            "index must travel with the path — pass a ShotRef "
            "(geecs_data_utils.io.scan_stack.ShotRef), not a plain Path"
        )

    with open_stack(file_path) as f:
        kind = stack_content_kind(f)
        if kind == "image":
            raise ValueError(
                f"{file_path}: an image stack is pixels, not x-vs-y data; "
                "read it with read_shot / read_imaq_image"
            )
        frames = f[FRAMES_DATASET]
        if not 0 <= shot_index < frames.shape[0]:
            raise IndexError(
                f"shot_index {shot_index} outside stack of {frames.shape[0]} "
                f"frames: {file_path}"
            )
        if kind == "scope":
            from geecs_data_utils.io.scope_stack import scope_trace

            result = scope_trace(f, shot_index, config.trace_index)
            metadata = {
                "x_units": result.x_units,
                "y_units": result.y_units,
                "x_label": result.x_label,
                "y_label": result.y_label,
            }
            return result.data, metadata, {}
        frame = np.asarray(frames[shot_index], dtype=np.float64)
        group = f[ATTRIBUTES_GROUP]
        axis: dict[str, float] = {}
        variable: Optional[str] = None
        for key in group:
            parsed = parse_attribute_name(key)
            if parsed is None or parsed[2] not in WAVEFORM_ATTRIBUTE_SUFFIXES:
                continue
            variable = parsed[1]
            axis[parsed[2]] = float(group[key][shot_index])

    metadata = {
        "x_units": None,
        "y_units": None,
        "x_label": None,
        "y_label": variable,
    }

    if kind == "lineout":
        # No declared row count for a lineout (wave_samples is the
        # waveform's), so its true length is where the pad begins.
        frame = _trim_padding(frame, str(file_path))
        columns = frame.shape[1]
        if max(config.x_column, config.y_column) >= columns:
            raise ValueError(
                f"lineout frame has {columns} columns, but columns "
                f"{config.x_column} / {config.y_column} were requested"
            )
        data = np.column_stack([frame[:, config.x_column], frame[:, config.y_column]])
        return data, metadata, {}

    # A waveform DECLARES its record length, so the declaration is the
    # rule and sniffing the pad is only the fallback: a record length
    # inferred from where the NaNs start is a guess where an exact number
    # is on file.
    samples = axis.get("wave_samples", float("nan"))
    if np.isfinite(samples):
        if not 1 <= samples <= len(frame):
            raise ValueError(
                f"{file_path}: wave_samples says {samples:g} but the frame "
                f"holds {len(frame)} values"
            )
        frame = frame[: int(samples)]
        if np.isnan(frame).any():
            raise ValueError(
                f"{file_path}: the {int(samples)}-sample record wave_samples "
                "declares contains padding — the frame and its axis disagree"
            )
    else:
        frame = _trim_padding(frame, str(file_path))
    x0, dx = axis.get("wave_x0", float("nan")), axis.get("wave_dx", float("nan"))
    if np.isfinite(x0) and np.isfinite(dx):
        x_data = x0 + dx * np.arange(len(frame), dtype=np.float64)
        # Seconds is the wire format's own definition of relativeInitialX /
        # xIncrement, not a per-experiment fact — every other unit on this
        # path rides in the analyzer config.
        metadata["x_units"], metadata["x_label"] = "s", "Time"
    else:
        x_data = np.arange(len(frame), dtype=np.float64)
    return np.column_stack([x_data, frame]), metadata, {}


def _raise_if_auxiliary_columns_requested(config: Data1DConfig, data_type: str) -> None:
    """Raise when named column extraction is requested for non-columnar formats."""
    if config.auxiliary_columns:
        raise ValueError(f"auxiliary_columns are not supported for {data_type}")
