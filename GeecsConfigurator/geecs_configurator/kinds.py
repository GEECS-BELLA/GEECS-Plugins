"""The catalogue: every registered kind, where it is kept, its tier, and who reads it.

Storage and tier come from GEECS-Schemas (``KIND_STORAGE``, each model's
``tier``), never restated here. What this module adds is the service's own
column: each file kind's **consumers** (who reads it, when, and the apply
verb that makes a committed change take effect) and its **dry run** (the
consumer's own check, run on an unsaved draft). The applier (``apply.py``)
and the dry-run route key on these words. Pinned to the file
kinds by ``tests/test_store.py``.
"""

from __future__ import annotations

from geecs_schemas import KIND_STORAGE, SCHEMA_REGISTRY, FileStorage, NotAFile

from geecs_configurator.validation import deletable
from pydantic import BaseModel

#: The worker reopens its environment to see these (the queue idle and empty); the applier keys on these words.
REOPEN = "environment reopen (when the queue is idle and empty)"
ONBOARD = "geecs-archiver onboard"
_PER_REQUEST = "per request"


class Consumer(BaseModel):
    """One reader of a kind: who, when it reads, and what applies a committed change."""

    name: str
    reads: str
    apply: str


def _c(name: str, reads: str, apply: str = "nothing to do") -> Consumer:
    return Consumer(name=name, reads=reads, apply=apply)


#: The device registry's other readers (native_devices.yaml and panel_devices.yaml are read together).
_CANOPY_DIRECTORY = _c("Canopy's directory adapter", "both registry files on every directory call", "not yet surveyed (Raccoon caches the directory's answers)")  # fmt: skip
_ARCHIVER_REGISTRY = _c("archiver (its registry pass)", "when onboard runs", ONBOARD)  # fmt: skip
_CONTROL_ROOM_VIA_CANOPY = _c("Control Room (device pages, home, screens)", "through Canopy's GEECS module, per request", "as Canopy's directory")  # fmt: skip

#: Every file kind's readers (the brief's pickup survey and apply table).
CONSUMERS: dict[str, list[Consumer]] = {
    "trigger_profile": [
        _c("worker", "at environment open", REOPEN),
        _c("scanner preflight", "per submit, by name"),
    ],
    "scan_variables": [
        _c("worker", "at environment open", REOPEN),
        _c("scanner", "on file change"),
    ],
    "native_devices": [
        _c("worker", "at environment open", REOPEN),
        _CANOPY_DIRECTORY,
        _ARCHIVER_REGISTRY,
        _CONTROL_ROOM_VIA_CANOPY,
        _c("scanner (the settables list, readback PVs)", _PER_REQUEST),
    ],
    "shot_offsets": [_c("worker", "at environment open", REOPEN)],
    "preset": [_c("scanner", "per submit")],
    "optimizer_config": [_c("worker", _PER_REQUEST)],
    "experiment_defaults": [_c("worker", "per plan")],
    "interlocks": [
        _c(
            "interlock server",
            "at start and on Reload",
            "press Reload on the interlock page (or restart the unit)",
        )
    ],
    "operator_policy": [_c("Canopy's GEECS module", "per request, short cache")],
    "screen": [_c("Control Room", _PER_REQUEST)],
    "home_layout": [_c("Control Room", _PER_REQUEST)],
    "camera_panel": [_c("Control Room", _PER_REQUEST)],
    "plot_settings": [
        _c(
            "Data Portal (Plot and Images pages)",
            "per request, once it reads the configs repo's sets",
        )
    ],
    "column_descriptions": [
        _c(
            "Data Portal (column meanings beside its pickers, its columns page)",
            "on file change, checked at most every 30 s",
        )
    ],
    "scan_type": [
        _c(
            "Data Portal (an Analysis tab's post to the logbook)",
            "per request, from the configs root",
        )
    ],
    "panel_devices": [
        _c("worker", "at environment open (for native trigger devices)", REOPEN),
        _CANOPY_DIRECTORY,
        _ARCHIVER_REGISTRY,
        _CONTROL_ROOM_VIA_CANOPY,
        _c("scanner (the settables list's aliases)", _PER_REQUEST),
        _c("scanner (the trigger-profile preflight)", "per submit"),
    ],
    "derived_channels": [
        _c(
            "CA gateway",
            "at startup",
            "gateway restart: pending, by the scanner's Refresh devices or the maintainer, never during a scan",
        )  # fmt: skip
    ],
    "archive_policy": [_c("archiver", "when onboard runs", ONBOARD)],
    "setup": [
        _c("worker", "per apply (the scanner queues it)"),
        _c("Canopy's GEECS module", "per request, short cache (a screen button)"),
    ],
    "analysis_recipe": [
        _c("ScanAnalysis (the portal's runs)", "per run"),
        _c(
            "Data Portal (its columns' meanings)",
            "on file change, checked at most every 30 s",
        ),
    ],
    "himg_job": [_c("ScanAnalysis (the portal's runs)", "per run")],
    "scalar_job": [
        _c("ScanAnalysis (the portal's runs)", "per run"),
        _c(
            "Data Portal (its columns' meanings)",
            "on file change, checked at most every 30 s",
        ),
    ],
    "analysis_group": [_c("ScanAnalysis (the portal's runs)", "per run")],
}

#: The consumer's own check of an unsaved draft.
DRY_RUNS: dict[str, str] = {
    "trigger_profile": "the scanner's preflight with the draft inline",
    "archive_policy": "geecs-archiver onboard --dry-run --policy <draft>",
    "setup": "none before a save: Validate checks the draft against the scanner's device list, and the page's Live panel the committed setup against the readbacks",
    "analysis_recipe": "the portal's validate: the recipe bound to the analysis core's registry, its stem unique in the analyzers tree",
    "himg_job": "the portal's validate: the job's stem unique in the analyzers tree",
    "scalar_job": "the portal's validate: the job's formulas parse, its stem unique in the analyzers tree",
    "analysis_group": "the portal's validate: a run can load it (every reference names a diagnostic that loads, none twice)",
}


#: What a new document of the kind opens on (``blank.py``; the kinds without one are copied, never started blank).
BLANKS: dict[str, str] = {
    "analysis_recipe": "the portal's blank: the input, no steps, the analysis core's default measure for its frames",
    "analysis_group": "an empty group",
    "scalar_job": "one formula column over a placeholder input, to edit",
    "scan_type": "a label and no recipes, to fill in",
    "optimizer_config": "one placeholder variable and its own reading as the objective, the random generator, to edit",
}


class KindInfo(BaseModel):
    """One registered kind as the API lists it."""

    kind: str
    title: str
    storage: str  # "file", "not-a-file", or "code" (package data, read-only)
    tier: str | None
    path: str | None
    reason: str | None
    consumers: list[Consumer]
    dry_run: str
    #: Its documents are named files of a folder: copied and deleted from the editor (``validation.deletable``).
    deletable: bool = False
    #: What a new document opens on, ``""`` when the kind has no blank (``BLANKS``).
    blank: str = ""


def kinds() -> list[KindInfo]:
    """Every registered kind, file kinds first, so none is silently missing."""
    out: list[KindInfo] = []
    for kind, storage in KIND_STORAGE.items():
        model = SCHEMA_REGISTRY[kind]
        code = kind == "family_file"
        out.append(
            KindInfo(
                kind=kind,
                title=(model.__doc__ or kind).strip().splitlines()[0],
                storage="code" if code else storage.storage,
                tier="code" if code else model.tier,
                path=storage.path_pattern()
                if isinstance(storage, FileStorage)
                else None,
                reason=storage.reason if isinstance(storage, NotAFile) else None,
                consumers=CONSUMERS.get(kind, []),
                dry_run=DRY_RUNS.get(kind, "none"),
                deletable=deletable(kind),
                blank=BLANKS.get(kind, ""),
            )
        )
    order = {"file": 0, "code": 1, "not-a-file": 2}
    return sorted(out, key=lambda k: order[k.storage])
