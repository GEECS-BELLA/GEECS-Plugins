"""The history of what ran: one small JSON per analysis run that changed anything.

``analysis/ScanNNN/ScanNNN_<analyzer id>_recipe_<run id>.json``, beside the
run's scalar table. A run writes only its own file and none is ever replaced
by another run, while results stay overwritable: the records say which run
last wrote a value, they do not keep the old value. The run id is the UTC
start time to the microsecond plus six random hex digits, so one analyzer's
names sort by time and the last is its latest run::

    {"format": 1,
     "run": "20261216T031415.092653Z-3f9a1c",
     "analyzer": "U_HasoLift",
     "started": "2026-12-16T03:14:15.092653+00:00", "finished": "...",
     "state": "in_progress" | "done" | "failed",
     "degraded": true | false | null, "message": null, "counts": {...} | null,
     "code_commit": "<GEECS-Plugins commit>",
     "configs_commit": "<analysis-configs commit>",
     "recipe": {...},
     "resolved": {"steps": [...], "measure": {...}},
     "engine_files": {"<sensor>.dat": "<sha256>"},
     "units": "shot" | "bin",
     "shots_written": [1, 2], "shots_blanked": [3],
     "columns": ["U_HasoLift_phase_rms", ...],
     "sfile": null | "writing" | "written" | "refused" | "failed",
     "outputs": ["analysis/Scan012/...", "scans/Scan012/..."]}

**Which run made a shot's s-file value:** the newest record whose ``sfile``
is ``written`` and which lists the column in ``columns`` and the shot in
``shots_written`` or ``shots_blanked`` (the value is then missing). Look
across analyzers (two recipes may share an output name), newest by
``started``. **Which run made a file:** the newest record listing it in
``outputs``, relative to the day's folder; a file is listed as its write
begins, so in a run that failed or is degraded a listed file may be partial
or unchanged. File times answer neither: every analyzer rewrites the s-file.

``sfile`` is ``null`` before the merge, ``refused`` when it changed nothing
(the lock was held, the file unreadable), ``failed`` when it raised, so the
cells may or may not have changed. ``degraded`` and ``counts`` are a recipe
run's own verdict and counts, ``null`` where there is none: a run in
progress, a scalar-columns job, ``degraded`` also when the run raised.

The file is there before the run's first change, as ``in_progress``, and is
replaced by its own later versions. One still ``in_progress`` with nothing
running belongs to a run that died. Its shots and outputs are only as far as
the last save, so the run may have written more per-shot files than it
lists; with ``sfile`` ``writing`` its cells may or may not have changed.

``recipe`` is the validated document and runs again as it is; ``resolved``
is what its steps and measure were compiled to, registry defaults included
(absent for a scalar-columns job). A commit is ``null`` where there is no
git checkout to ask. ``engine_files`` is there only for a measure whose
engine reads files no repository holds (WaveKit's sensor ``.dat``, which is
also the licence, so it is named and hashed, never copied).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from geecs_data_utils.config_roots import scan_analysis_config
from geecs_schemas.analysis import AnalysisDocument

logger = logging.getLogger(__name__)

__all__ = ["RunRecord", "git_commit", "is_record"]

#: Raised when a field changes meaning or goes; a new field does not raise it.
FORMAT = 1

_RECORD_NAME = re.compile(r"_recipe_\d{8}T\d{6}\.\d{6}Z-[0-9a-f]{6}\.json$")


def is_record(path: Path) -> bool:
    """Whether ``path`` is named as a run record."""
    return _RECORD_NAME.search(path.name) is not None


def git_commit(folder: Path) -> Optional[str]:
    """The commit checked out at ``folder``, or ``None`` when git cannot say.

    ``safe.directory`` is opened for this one read: a service account
    rarely owns the checkout, or the share, it reads.
    """
    try:
        found = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("no commit for %s: %s", folder, exc)
        return None
    return found.stdout.strip() or None


#: Read once, at import: a checkout pulled under a running service must not
#: lend its new commit to the code still loaded.
CODE_COMMIT = git_commit(Path(__file__).parent)


def _hashes(files: Iterable[Path]) -> dict[str, str]:
    found = {}
    for file in files:
        try:
            found[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        except OSError as exc:
            logger.warning("Engine file %s not hashed: %s", file.name, exc)
    return found


class RunRecord:
    """One run's record: filled as the run goes, saved from its first change on.

    Built just after the run's inputs are loaded, so the configs commit is the
    one they were read under unless a pull landed in between. Nothing is written until :meth:`start` (or the
    first :meth:`save`), which a run calls before its first change. A save
    that fails is logged and leaves the last version that landed: it never
    costs the run its results. :attr:`save_failed` is whether the last save
    failed, so whether the file on disk is short of what happened.

    Parameters
    ----------
    folder : Path
        ``analysis/ScanNNN``; created on the first save.
    analyzer_id : str
        The analyzer's id, as in its scalar sidecar's name.
    document : AnalysisRecipe or ScalarJob
        What ran.
    resolved : dict, optional
        The compiled steps and measure, as JSON values.
    engine_files : iterable of Path
        Files to name and hash.
    units : str
        ``shot`` or ``bin``: what the run measured.
    """

    def __init__(
        self,
        folder: Path,
        analyzer_id: str,
        document: AnalysisDocument,
        *,
        resolved: Optional[dict[str, Any]] = None,
        engine_files: Iterable[Path] = (),
        units: str = "shot",
    ) -> None:
        now = datetime.now(timezone.utc)
        run = f"{now:%Y%m%dT%H%M%S.%fZ}-{secrets.token_hex(3)}"
        root = scan_analysis_config.base_dir
        self.path = (
            Path(folder) / f"{Path(folder).name}_{analyzer_id}_recipe_{run}.json"
        )
        self.save_failed = False
        self._started = False
        self._day = Path(folder).parent.parent
        self.content: dict[str, Any] = {
            "format": FORMAT,
            "run": run,
            "analyzer": analyzer_id,
            "started": now.isoformat(timespec="microseconds"),
            "finished": None,
            "state": "in_progress",
            "degraded": None,
            "message": None,
            "counts": None,
            "code_commit": CODE_COMMIT,
            "configs_commit": git_commit(root) if root is not None else None,
            "recipe": document.model_dump(mode="json"),
        }
        if resolved is not None:
            self.content["resolved"] = resolved
        if hashes := _hashes(engine_files):
            self.content["engine_files"] = hashes
        self.content.update(
            units=units,
            shots_written=[],
            shots_blanked=[],
            columns=[],
            sfile=None,
            outputs=[],
        )

    def start(self) -> None:
        """Put the record on disk, once: call before anything the run writes."""
        if not self._started:
            self.save()

    def wrote(self, *paths: Optional[Path]) -> None:
        """Add output files; ``None`` (nothing was written) is skipped."""
        for path in paths:
            if path is None:
                continue
            path = Path(path)
            inside = path.is_relative_to(self._day)
            self.content["outputs"].append(
                (path.relative_to(self._day) if inside else path).as_posix()
            )

    def save(self, **fields: Any) -> None:
        """Set ``fields`` and replace this run's file whole: temporary file, rename."""
        self._started = True
        self.content.update(fields)
        # Named by the run, and opened plainly: ``tempfile`` would leave the
        # record readable by the service account alone.
        part = self.path.with_name(f".{self.path.name}.part")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps(self.content, indent=1) + "\n", encoding="utf-8")
            os.replace(part, self.path)
            self.save_failed = False
        except OSError as exc:
            self.save_failed = True
            logger.warning("Run record %s not saved: %s", self.path.name, exc)
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)

    def finish(self, state: str, **fields: Any) -> None:
        """Close the record with the run's outcome; drop it if nothing changed.

        Nothing is written for a run that never started its record.
        """
        if not self._started:
            return
        if (
            state == "done"
            and not self.content["outputs"]
            and not self.content["sfile"]
        ):
            with contextlib.suppress(OSError):
                self.path.unlink(missing_ok=True)
            return
        finished = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        self.save(finished=finished, state=state, **fields)
