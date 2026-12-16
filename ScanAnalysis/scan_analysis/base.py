"""Base classes and utilities for scan analyzers.

This module provides shared infrastructure for scan-level analyses. The core
entry point is :class:`ScanAnalyzer`, which handles locating scan folders,
parsing the `.ini` metadata, loading auxiliary data (the s-file), and exposing a
uniform `run_analysis()` flow that concrete analyzers implement via
`_run_analysis_core()`.

All analyzers must inherit from :class:`ScanAnalyzer` and implement
`_run_analysis_core()`.
"""

# %% imports
from __future__ import annotations
from typing import TYPE_CHECKING, Callable, Iterable, Optional, Union, NamedTuple

if TYPE_CHECKING:
    from geecs_data_utils import ScanTag
    from geecs_schemas.analysis import AnalysisDocument
from pathlib import Path
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pydantic import BaseModel, ConfigDict
from geecs_data_utils import ScanData, ScanPaths
from geecs_data_utils.scan_info import is_noscan
from geecs_data_utils.scalar_files import (
    merge_sfile,
    prepare_updates,
    write_scalar_sidecar,
)

from scan_analysis.recipe_record import RECORD_SUFFIX, write_recipe_record

logger = logging.getLogger(__name__)

SCALAR_SIDECAR_EXTENSION = ".txt"


# error classes
class DataLengthError(ValueError):
    """Raised when data arrays have inconsistent lengths."""

    pass


class DataUnavailableWarning(Exception):
    """Raised when a device's data directory is missing or empty for a scan.

    This is an expected condition when an analyzer is configured for a device
    that was not active during a particular scan.  It is caught separately from
    unexpected errors so that a clean warning is logged without a traceback,
    and the task queue records the state as ``no_data`` rather than ``failed``.
    """


#: Outcome counts that make a finished run degraded: a failure the run
#: continued past. NaN values are shown, never judged; the small-scan figure
#: gate, waterfall sort exclusions and a summary's notes are never counted.
DEGRADING_COUNTS = (
    "units_failed",
    "shots_load_failed",
    "product_write_failures",
    "scalar_write_failures",
)


class RunVerdict(NamedTuple):
    """A returned run's state word (the task queue's), degraded flag and reason."""

    state: str
    degraded: bool
    message: Optional[str]


class RunOutcome(BaseModel):
    """What one analysis run did, counted, beside the display files it returns.

    Set by an analyzer that runs units (``CoreScanAnalyzer``) at the start
    of its run and filled as the run goes. A host reads it after
    ``run_analysis`` returns to tell a clean run from a degraded one
    (:meth:`verdict`); the return value itself is unchanged.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    #: Execution units (shots, or bins) the run analyzed or tried to.
    units_attempted: int = 0
    units_succeeded: int = 0
    #: Units with no measurement: a failed analysis, or nothing loadable.
    units_failed: int = 0
    #: Shots whose input file would not load (their s-file cells are kept).
    shots_load_failed: int = 0
    #: Nonfinite scalar values the successful units produced.
    nan_values: int = 0
    #: Products not written: a figure that did not render, a per-shot table,
    #: sibling output, shot store or recipe record whose write failed.
    product_write_failures: int = 0
    #: Scalar writes that did not land: the sidecar or the s-file merge.
    scalar_write_failures: int = 0
    #: Results the products could not fold (the run raises after its scalars).
    fold_errors: int = 0

    def verdict(self) -> RunVerdict:
        """The state of a run that returned: ``no_data``, ``failed`` or ``done``.

        No unit attempted is ``no_data`` (no shot mapped to a data file);
        units that ran with none succeeding is ``failed``; otherwise
        ``done``, degraded when any of :data:`DEGRADING_COUNTS` is nonzero.
        A run that raised is a host's ``failed`` whatever the counts: the
        outcome never softens it.
        """
        if self.units_attempted == 0:
            return RunVerdict(
                "no_data", False, "no shot of this scan mapped to a data file"
            )
        if self.units_succeeded == 0:
            n = self.units_attempted
            return RunVerdict(
                "failed", False, f"every unit failed ({n} of {n}; see log)"
            )
        return RunVerdict("done", any(getattr(self, k) for k in DEGRADING_COUNTS), None)

    def report(self) -> dict:
        """What a host that does not import this package records: the counts and the verdict.

        ``{"counts": {field: int}, "state", "degraded", "message"}`` — plain
        JSON values, so a host reads a verdict instead of re-deriving it.
        """
        verdict = self.verdict()
        return {"counts": self.model_dump(), **verdict._asdict()}


class ScanParameter(NamedTuple):
    """Lightweight wrapper for scan parameter string with common renderings."""

    raw_string: str

    def with_colon(self):
        """Return the raw parameter as-is (including colons)."""
        return f"{self.raw_string}"

    def with_space(self):
        """Return parameter with colons replaced by spaces."""
        return f"{self.raw_string.replace(':', ' ')}"

    def __str__(self):
        """Return default string form (same as `with_colon()` or `with_space()` usage)."""
        # default, used for example in f"{scan_parameter}"
        return self.with_colon()


class ScanAnalyzer:
    """Base class for performing analysis on scan data.

    Responsibilities
    ----------------
    - Resolve scan paths from a :class:`geecs_data_utils.ScanTag`.
    - Read the scan `.ini` file and extract the "Scan Parameter".
    - Load auxiliary s-file data (tab-delimited) into a DataFrame.
    - Provide convenience helpers (e.g., label generation, s-file append).
    - Define the `run_analysis()` entry point that calls a subclass-provided
      :meth:`_run_analysis_core`.

    Attributes
    ----------
    scan_directory : Path | None
        Path to the scan directory containing data.
    auxiliary_file_path : Path | None
        Path to the auxiliary s-file (`s<scan_number>.txt`).
    ini_file_path : Path | None
        Path to the `.ini` file containing scan parameters.
    scan_parameter : str | None
        The cleaned scan parameter label (spaces or colons depending on configuration).
    bins : numpy.ndarray | None
        Bin numbers from the auxiliary file.
    auxiliary_data : pandas.DataFrame | None
        Loaded auxiliary data (s-file) used by downstream analyses.
    """

    def __init__(
        self,
        skip_plt_show: bool = True,
        device_name: Optional[str] = None,
        **kwargs,
    ):
        """Initialize the analyzer and default state.

        Parameters
        ----------
        skip_plt_show : bool, default=True
            If ``False``, figures are shown via `plt.show()`; otherwise all figures
            are closed automatically (batch/non-interactive use).
        device_name : str, optional
            Logical device name the analyzer is associated with. Purely informational
            here; concrete analyzers may use it to locate files.
        **kwargs
            Additional analyzer-specific options (ignored by the base class).
        """
        self.scan_tag: Optional[ScanTag] = None
        #: the data root to resolve scans under; ``None`` is the configured one
        self.base_directory: Optional[Path] = None
        self.scan_data: Optional[ScanData] = None
        self.scan_directory: Optional[Path] = None
        self.experiment_dir: Optional[str] = None
        self.ini_file_path: Optional[Path] = None
        self.scan_path: Optional[Path] = None
        self.auxiliary_file_path: Optional[Path] = None
        self.scan_parameter: Optional[str] = None  # the one you’ll *use*

        self.noscan = False
        self.device_name = device_name
        self.skip_plt_show = skip_plt_show

        self.bins = None
        self.auxiliary_data: Optional[pd.DataFrame] = None
        self.binned_param_values = None

        self.display_contents = []

        #: A host's progress sink, ``(done, total, phase)`` — set by a caller
        #: that shows a status while the run lasts (the data portal's run
        #: record); ``None`` when nobody listens.  Analyzers that can say
        #: how far along they are call :meth:`report_progress`.
        self.progress: Optional[Callable[[int, int, str], None]] = None

        #: The last run's :class:`RunOutcome`, or ``None`` when the analyzer
        #: does not count its units. Reset at the start of every run, so an
        #: early return never leaves the previous run's behind.
        self.outcome: Optional[RunOutcome] = None

    def report_progress(self, done: int, total: int, phase: str) -> None:
        """Tell the host how far the run is (frames done of total, in *phase*), if it listens."""
        if self.progress is not None:
            self.progress(done, total, phase)

    def run_analysis(self, scan_tag: ScanTag) -> Optional[list[Union[Path, str]]]:
        """Load inputs and dispatch to the subclass core analysis.

        Parameters
        ----------
        scan_tag : geecs_data_utils.ScanTag
            Tag identifying the scan to analyze.

        Returns
        -------
        list[Path | str] or None
            Optional list of notable artifact paths/labels produced by analysis
            (for experiment logs). Returns ``None`` if inputs are missing.
        """
        self.outcome = None
        self._handle_scan_tag(scan_tag)  # or inline the logic here
        if self.auxiliary_data is None:
            return None
        return self._run_analysis_core()

    def cleanup(self) -> None:
        """Release per-scan memory after analysis completes.

        Must be implemented by all subclasses. Called by the task runner
        after each analyzer finishes so that loaded data and results do not
        accumulate across scans. Failing to implement this will raise
        NotImplementedError and halt the runner — intentionally, to prevent
        unbounded memory growth.
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement cleanup()")

    def _run_analysis_core(self) -> Optional[list[Union[Path, str]]]:
        """Core analysis routine to be implemented by subclasses."""
        """
        Analysis routine called by execute_scan_analysis for a given analyzer.  Needs to be implemented for each class

        :return: Optional return for a list of key images/files generated by the analysis for use with experiment log
        """
        raise NotImplementedError

    def _handle_scan_tag(self, scan_tag: ScanTag):
        """Resolve paths, read `.ini`, load auxiliary data, and set flags."""
        self.scan_tag = scan_tag
        # The data root a host runs under (the task queue's base_directory),
        # else the configured one: the scan read is the one its status is for.
        root = getattr(self, "base_directory", None)
        self.scan_paths = (
            ScanPaths(tag=self.scan_tag, read_mode=True)
            if root is None
            else ScanPaths(tag=self.scan_tag, base_directory=root, read_mode=True)
        )
        self.scan_data = ScanData(paths=self.scan_paths)
        self.scan_directory = self.scan_data.paths.get_folder()
        self.experiment_dir = self.scan_tag.experiment
        self.ini_file_path = (
            self.scan_directory / f"ScanInfo{self.scan_directory.name}.ini"
        )
        self.scan_path: Path = self.scan_data.paths.analysis_folder()
        self.auxiliary_file_path: Path = (
            self.scan_path.parent / f"s{self.scan_tag.number}.txt"
        )
        logger.info("analysis path is : %s", self.scan_path)

        try:
            # Extract the scan parameter
            self.scan_parameter = self.extract_scan_parameter_from_ini()

            logger.info("Scan parameter is: %s.", self.scan_parameter)
            if is_noscan(self.scan_parameter):
                logger.warning(
                    "No parameter varied during the scan, setting noscan flag."
                )
                self.noscan = True

            else:
                self.noscan = False

            self.load_auxiliary_data()

            if self.auxiliary_data is None:
                logger.warning(
                    "Scan parameter not found in auxiliary data. Possible aborted scan. Skipping analysis."
                )
                return  # Stop further execution cleanly

            self.total_shots = len(self.auxiliary_data)

        except FileNotFoundError as e:
            logger.warning(
                "%s. Could not find auxiliary or .ini file in %s. Skipping analysis.",
                e,
                self.scan_directory,
            )
            return

    def extract_scan_parameter_from_ini(self) -> str:
        """Extract and normalize the scan parameter label from the `.ini` file.

        Returns
        -------
        str
            Cleaned scan parameter: colons replaced with spaces (a MasterControl
            scan saves the scalar data columns with a space between device and
            variable). Optimization scans with a "Shotnumber" parameter are
            mapped to "Bin #".
        """
        ini_contents = self.scan_data.paths.load_scan_info()
        raw_param = ini_contents["Scan Parameter"].strip().replace('"', "")
        cleaned_scan_parameter = ScanParameter(raw_string=raw_param).with_space()

        scan_mode = ini_contents.get("ScanMode", None)

        # add some special handling in case of optimization scan
        if scan_mode == "optimization" and cleaned_scan_parameter == "Shotnumber":
            cleaned_scan_parameter = "Bin #"

        return cleaned_scan_parameter

    def load_auxiliary_data(self):
        """Load auxiliary s-file (tab-delimited) and derive bins/scan values.

        Notes
        -----
        For non-``noscan`` cases, the per-bin mean of the scan parameter
        column is computed into ``self.binned_param_values``.
        """
        try:
            self.auxiliary_data = pd.read_csv(self.auxiliary_file_path, delimiter="\t")
            self.bins = self.auxiliary_data["Bin #"].values

            if not self.noscan:
                # Find the scan parameter column and calculate the binned values
                scan_param_column = self.find_scan_param_column()[0]
                self.binned_param_values = (
                    self.auxiliary_data.groupby("Bin #")[scan_param_column]
                    .mean()
                    .values
                )

        except (KeyError, FileNotFoundError) as e:
            logger.warning(
                "%s. Scan parameter not found in auxiliary data. Possible aborted scan. Skipping",
                e,
            )

    def close_or_show_plot(self):
        """Show or close figures based on `skip_plt_show`."""
        if not self.skip_plt_show:
            plt.show()  # Display for interactive use
        else:
            plt.close("all")  # Ensure plots close when not using the GUI

    def _merge_auxiliary_data(
        self,
        updates: pd.DataFrame,
        key: str = "Shotnumber",
        *,
        targets: Optional[Iterable[str]] = None,
    ) -> Optional[pd.DataFrame]:
        """Merge through the shared s-file lock and refresh in-memory data.

        ``targets`` is ``merge_sfile``'s: the columns the update owns on its
        rows (a missing value then clears the cell); ``None`` keeps the
        old-cell-wins merge.
        """
        if self.auxiliary_file_path is None:
            return None
        merged = merge_sfile(self.auxiliary_file_path, updates, key, targets=targets)
        if merged is not None:
            self.auxiliary_data = merged
        return merged

    def _prepare_updates_dataframe(
        self, data: pd.DataFrame, key: str = "Shotnumber"
    ) -> Optional[pd.DataFrame]:
        """Normalize updates through the shared scalar-table adapter."""
        return prepare_updates(data, key)

    def append_to_sfile(
        self, data: pd.DataFrame, *, targets: Optional[Iterable[str]] = None
    ) -> Optional[pd.DataFrame]:
        """
        Append or overwrite s-file columns (merging on Shotnumber with a lock).

        Only accepts a DataFrame and requires an explicit ``Shotnumber`` column
        (case-insensitive match is accepted and normalized).
        Rows without ``Shotnumber`` are dropped with a warning. ``targets``
        names the columns the update owns on its rows (see
        ``geecs_data_utils.scalar_files.merge_updates``). Returns the merged
        table, or ``None`` when nothing was written (no path, invalid
        updates, a refused merge).
        """
        if self.auxiliary_file_path is None:
            logger.warning("No auxiliary file path set; skipping s-file append.")
            return None

        updates = self._prepare_updates_dataframe(data)
        if updates is None:
            return None

        key = "Shotnumber"
        if self.auxiliary_data is not None:
            existing_cols = set(self.auxiliary_data.columns) & set(updates.columns) - {
                key
            }
            if existing_cols:
                logger.warning(
                    "append_to_sfile: columns already exist in s-file: %s (will overwrite)",
                    existing_cols,
                )

        return self._merge_auxiliary_data(updates, key=key, targets=targets)

    def scalar_sidecar_path(self) -> Optional[Path]:
        """Return the per-analyzer generated-scalar sidecar path, if available."""
        scan_path = getattr(self, "scan_path", None)
        if scan_path is None:
            logger.warning("No analysis scan path set; skipping scalar sidecar write.")
            return None

        scan_name = getattr(self.scan_directory, "name", None)
        if not scan_name and self.scan_tag is not None:
            scan_name = f"Scan{self.scan_tag.number:03d}"
        if not scan_name:
            logger.warning("No scan name set; skipping scalar sidecar write.")
            return None

        analyzer_name = (
            getattr(self, "id", None)
            or getattr(self, "_output_name", None)
            or self.device_name
        )
        if not analyzer_name:
            logger.warning("No analyzer id set; skipping scalar sidecar write.")
            return None

        return (
            Path(scan_path) / f"{scan_name}_{analyzer_name}{SCALAR_SIDECAR_EXTENSION}"
        )

    def write_scalar_sidecar(self, data: pd.DataFrame) -> Optional[Path]:
        """Write generated scalar updates beside analyzer output artifacts.

        The sidecar is intentionally independent of the mutable s-file. It
        lives directly under ``analysis/ScanNNN/`` and contains only
        analyzer-generated scalar columns, indexed by ``Shotnumber``, so
        those values survive if the watched s-file copy is deleted and
        regenerated.
        """
        updates = self._prepare_updates_dataframe(data)
        if updates is None:
            return None

        sidecar_path = self.scalar_sidecar_path()
        if sidecar_path is None:
            return None

        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        write_scalar_sidecar(sidecar_path, updates)
        logger.info("Wrote scalar sidecar to %s", sidecar_path)
        return sidecar_path

    def write_recipe_record(
        self, document: "AnalysisDocument", engine_files: Iterable[Path] = ()
    ) -> Optional[Path]:
        """Save the recipe and commits behind this run, beside the scalar sidecar.

        Called once the run has a result to write (a recipe run: at its first
        success, before any output; a scalar job: once its columns are in the
        s-file), so a run that fails outright leaves the record of the
        results still on disk. A failure is logged and returns ``None``: it
        never costs the run its results.
        """
        sidecar = self.scalar_sidecar_path()
        if sidecar is None:
            return None
        path = sidecar.with_name(sidecar.stem + RECORD_SUFFIX)
        analyzer_id = getattr(self, "id", None) or self.device_name
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return write_recipe_record(path, analyzer_id, document, engine_files)
        except OSError as exc:
            logger.warning("Recipe record %s not written: %s", path.name, exc)
            return None

    def generate_limited_shotnumber_labels(self, max_labels: int = 20) -> np.ndarray:
        """Generate evenly spaced shot-number labels with an upper bound on count.

        Parameters
        ----------
        max_labels : int, default=20
            Maximum number of labels to return.

        Returns
        -------
        numpy.ndarray
            If the total number of shots is <= `max_labels`, returns ``[1..N]``.
            Otherwise returns a range with stride chosen to produce <= `max_labels`
            labels.
        """
        if self.total_shots <= max_labels:
            # If the number of shots is less than or equal to max_labels, return the full range
            return np.arange(1, self.total_shots + 1)
        # Otherwise, return a spaced-out array with at most max_labels
        step = self.total_shots // max_labels
        return np.arange(1, self.total_shots + 1, step)

    def find_scan_param_column(self) -> tuple[Optional[str], Optional[str]]:
        """Locate the column in the auxiliary DataFrame that corresponds to the scan parameter.

        Returns
        -------
        tuple[str | None, str | None]
            ``(column_name, alias)`` where `alias` is the portion after ``'Alias:'``
            if present; both elements are ``None`` if `noscan` or a match is not found.

        Notes
        -----
        - Matching is performed against the part of the column name preceding
          ``' Alias:'`` to tolerate aliasing in s-files.
        """
        if not self.noscan:
            # Search for the first column that contains the cleaned scan parameter string
            for column in self.auxiliary_data.columns:
                # Match the part of the column before 'Alias:'
                if self.scan_parameter in column.split(" Alias:")[0]:
                    # Return the column and the alias if present
                    return column, column.split("Alias:")[
                        -1
                    ].strip() if "Alias:" in column else column

            logger.warning(
                "Warning: Could not find column containing scan parameter: %s",
                self.scan_parameter,
            )
            return None, None
        return None, None

    def find_column_for_key(self, key: str) -> Optional[str]:
        """Locate an auxiliary-data column that matches a user-supplied key string.

        Tries the key as-is, with colons replaced by spaces, and with spaces
        replaced by colons, performing a substring match against the portion of
        each column name that precedes any ``' Alias:'`` suffix.

        Parameters
        ----------
        key : str
            User-supplied string, e.g. ``'Device:Variable'`` or ``'Device Variable'``.

        Returns
        -------
        str or None
            The first matching column name (full, including any alias suffix),
            or ``None`` if no match is found.
        """
        if self.auxiliary_data is None:
            logger.warning(
                "find_column_for_key called but auxiliary_data is not loaded."
            )
            return None

        candidates = {key, key.replace(":", " "), key.replace(" ", ":")}
        for column in self.auxiliary_data.columns:
            col_base = column.split(" Alias:")[0]
            if any(c in col_base for c in candidates):
                return column

        logger.warning("Could not find auxiliary_data column matching key: '%s'", key)
        return None


# %% executable
def testing_routine():
    """Simple dev sanity check."""
    print(ScanData)
    pass


if __name__ == "__main__":
    testing_routine()
