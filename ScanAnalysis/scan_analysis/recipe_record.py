"""What made an analysis run's outputs: the whole recipe and two commits, in one JSON.

``analysis/ScanNNN/ScanNNN_<analyzer id>_recipe.json``, beside the run's
scalar table, replaced by every run that gets a result. It describes
everything that run writes (products, s-file columns, per-shot tables); an
output older than ``written`` is an earlier run's, left in place::

    {"analyzer": "U_HasoLift",
     "written": "2026-12-15T21:04:11+00:00",
     "code_commit": "<GEECS-Plugins commit>",
     "configs_commit": "<analysis-configs commit>",
     "recipe": {...},
     "engine_files": {"<sensor>.dat": "<sha256>"}}

``recipe`` is the validated document with its defaults written out; it loads
and runs again as it is. A commit is ``null`` where there is no git checkout
to ask, and does not show edits never committed. ``engine_files`` is there
only for a measure whose engine reads files no repository holds (WaveKit's
sensor ``.dat``, which is also the licence, so it is named and hashed, never
copied).
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from geecs_data_utils.config_roots import scan_analysis_config
from geecs_schemas.analysis import AnalysisDocument

logger = logging.getLogger(__name__)

__all__ = ["RECORD_SUFFIX", "git_commit", "write_recipe_record"]

#: The file-name tail of a run's recipe record.
RECORD_SUFFIX = "_recipe.json"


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


def write_recipe_record(
    path: Path,
    analyzer_id: str,
    document: AnalysisDocument,
    engine_files: Iterable[Path] = (),
) -> Path:
    """Write one run's record; its folder must exist. ``OSError`` propagates."""
    root = scan_analysis_config.base_dir
    record = {
        "analyzer": analyzer_id,
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": CODE_COMMIT,
        "configs_commit": git_commit(root) if root is not None else None,
        "recipe": document.model_dump(mode="json"),
    }
    hashes = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in engine_files
    }
    if hashes:
        record["engine_files"] = hashes
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return path
