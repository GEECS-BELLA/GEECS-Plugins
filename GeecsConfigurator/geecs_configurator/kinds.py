"""The catalogue: every registered kind, where it is kept, its tier, and who reads it.

Storage and tier come from GEECS-Schemas (``KIND_STORAGE``, each model's
``tier``), never restated here. What this module adds is the service's own
column: each file kind's **consumers** (who reads it, when, and the apply
verb that makes a committed change take effect), its **dry run** (the
consumer's own check, run on an unsaved draft) and its **guide** (its plain
name, its group in the rail and what an operator reads about it). The applier
(``apply.py``) and the dry-run route key on the first two's words. Pinned to
the file kinds by ``tests/test_store.py`` and ``tests/test_guide.py``.
"""

from __future__ import annotations

from typing import NamedTuple

from geecs_schemas import (
    KIND_STORAGE,
    REFERS_TO,
    SCHEMA_REGISTRY,
    FileStorage,
    NotAFile,
)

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
    "experiment_defaults": [
        _c("worker", "per plan"),
        _c("scanner (the shot gate's profile)", _PER_REQUEST),
    ],
    "interlocks": [
        _c(
            "interlock server",
            "at start and on Reload",
            "press Reload on the interlock page (or restart the unit)",
        ),
        _c(
            "scanner (the names in its interlocks choice)",
            "through the interlock server, per request",
        ),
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


#: The rail's groups in order, each with its one-line gloss.
GROUPS: dict[str, str] = {
    "Devices": "What we have",
    "Building blocks": "What we can do with them",
    "Runs": "What operators launch",
    "Views": "What people see",
}
#: Where a kind with no ``GUIDE`` entry is listed, last (``tests/test_guide.py`` fails until it has one).
UNGROUPED = ("Other", "Not described yet")


class Guide(NamedTuple):
    """What the page says of a kind, in the operator's words.

    ``builds_on`` holds kinds and plain words, without the kinds its
    documents name (``REFERS_TO`` adds those). "Used by" is never written
    here: it is the kinds that build on this one, then its consumers.
    """

    group: str
    name: str
    what: str
    edit_when: str
    builds_on: tuple[str, ...] = ()
    #: Said in place of an empty list where having none is normal.
    empty: str = ""


#: The plain word the page links to its All devices view.
LABVIEW = "LabVIEW devices"
_NO_EPICS = "That is normal where every device runs from LabVIEW: those come from the GEECS database and need nothing on this page."  # fmt: skip

#: Every kind the rail lists, in its order there.
GUIDE: dict[str, Guide] = {
    "panel_devices": Guide(
        "Devices",
        "EPICS devices",
        "The devices served by their own EPICS server: what each is, its short names, and how it differs from others of its type. LabVIEW devices are not listed here: they come from the GEECS database.",
        "you add an EPICS device, or its description, short names or confirmations change.",
        ("family_file",),
        _NO_EPICS,
    ),
    "native_devices": Guide(
        "Devices",
        "EPICS devices for scanning",
        "How scans use an EPICS device: what triggers it, which settings can be scanned and which values are recorded. LabVIEW devices need no entry: their numeric settings can already be scanned.",
        "an EPICS device should become scannable, or should record something different.",
        ("panel_devices", "family_file"),
        _NO_EPICS,
    ),
    "family_file": Guide(
        "Devices",
        "EPICS device types",
        "What each type of EPICS device offers: its settings and readings. Most units and limits come from the device's own EPICS server, not from here. Shared by every experiment.",
        "never here: they are part of the software and change with a pull request.",
        ("The device's EPICS server",),
    ),
    "operator_policy": Guide(
        "Devices",
        "Permissions",
        "Which operators may write to which devices, and which writes ask for a confirmation first. Nobody else can write from the control pages.",
        "someone needs control of a device, or a write should ask for a confirmation.",
        (LABVIEW, "panel_devices", "family_file"),
    ),
    "derived_channels": Guide(
        "Devices",
        "Derived channels",
        "Extra read-only values calculated live from LabVIEW device values.",
        "you want a live number that no device provides by itself.",
        (LABVIEW,),
    ),
    "archive_policy": Guide(
        "Devices",
        "Archiving",
        "What the archiver records beyond its normal set, what it leaves out, and how often it samples.",
        "history is missing for a value, or something is recorded too often.",
        (LABVIEW, "panel_devices", "native_devices", "derived_channels"),
    ),
    "shot_offsets": Guide(
        "Devices",
        "Shot timing offsets",
        "How long after the first device each device stamps the same shot, so its data is matched to the right one. Written by a measurement.",
        "a measured value is wrong. Otherwise measure again rather than edit.",
        (LABVIEW, "native_devices"),
    ),
    "scan_variables": Guide(
        "Building blocks",
        "Scan variables",
        "Friendly names for the things you scan. Each name points at one device setting.",
        "you want a new name for a setting, or a name should point somewhere else.",
        (LABVIEW, "native_devices"),
    ),
    "trigger_profile": Guide(
        "Building blocks",
        "Trigger profiles",
        "How shots are fired. Each profile lists what is written to put the machine in each state: off, standby, scan, single shot, armed.",
        "the way you trigger changes, such as laser on, laser off or no gas.",
        (LABVIEW, "native_devices", "panel_devices"),
    ),
    "setup": Guide(
        "Building blocks",
        "Setups",
        "A named machine state: the steps that put the machine there, in order. Applied from the Control Room.",
        "you want to return to a state with one button.",
        (LABVIEW, "panel_devices"),
    ),
    "interlocks": Guide(
        "Building blocks",
        "Interlocks",
        "The conditions the interlock server watches, and when each counts as unsafe. The server reports; it stops nothing itself.",
        "a condition or its limit changes. Press Reload on the interlock page afterwards.",
        (LABVIEW,),
    ),
    "analysis_recipe": Guide(
        "Building blocks",
        "Analysis recipes",
        "How one device's data is analysed: what is read, the clean-up steps, what is measured and what is drawn.",
        "you add an analysis or tune one.",
        ("A device's saved data",),
    ),
    "analysis_group": Guide(
        "Building blocks",
        "Analysis groups",
        "A set of analyses to run together on a scan. Each one's priority sets the order, not its place in the list.",
        "a different set of analyses should run.",
    ),
    "scalar_job": Guide(
        "Building blocks",
        "Computed columns",
        "New scan-data columns calculated from existing ones, shot by shot.",
        "you keep working out the same number by hand.",
        ("Scan data",),
    ),
    "himg_job": Guide(
        "Building blocks",
        "HASO file jobs",
        "Packs a HASO device's raw .himg files into one file. A job can also delete the originals once checked, or restore them.",
        "wavefront data takes too much space.",
        ("HASO scan data",),
    ),
    "preset": Guide(
        "Runs",
        "Presets",
        "A saved scan: which devices record it, what moves, and how many shots.",
        "you want a scan you can repeat. Usually saved from the scanner page.",
        (LABVIEW, "native_devices", "scan_variables"),
    ),
    "optimizer_config": Guide(
        "Runs",
        "Optimizers",
        "An automatic tuning run: what it may move, what it measures, and how it chooses the next point.",
        "the goal, the limits or the measurement changes.",
        ("scan_variables",),
    ),
    "scan_type": Guide(
        "Runs",
        "Scan types",
        "A kind of scan, and the plots it posts to the logbook when the scan ends.",
        "a routine scan should post its plots by itself.",
    ),
    "experiment_defaults": Guide(
        "Runs",
        "Experiment defaults",
        "What applies when a preset doesn't say, such as the trigger profile and background recording.",
        "the normal way of running changes for everyone.",
    ),
    "screen": Guide(
        "Views",
        "Screens",
        "A control page: a title and groups of readings, settings and buttons.",
        "operators need something else on one page.",
        (LABVIEW, "panel_devices", "derived_channels"),
    ),
    "home_layout": Guide(
        "Views",
        "Experiment tab",
        "The experiment's tab on the Control Room's home: which screens, device pages and links it shows, and in what order. The facility's front page is not set here.",
        "a screen should be easier to find.",
        ("family_file",),
    ),
    "camera_panel": Guide(
        "Views",
        "Camera panels",
        "A named set of cameras shown together. Only EPICS cameras can be shown.",
        "you want a different set of cameras side by side. Usually edited from the Control Room.",
        ("panel_devices", "native_devices"),
        "A camera panel shows EPICS cameras only, not those run from LabVIEW.",
    ),
    "plot_settings": Guide(
        "Views",
        "Plot settings",
        "Saved choices for the Data Portal's plot and image pages.",
        "you want the same plot again without setting it up. Usually saved from the Data Portal.",
        ("Scan data",),
    ),
    "column_descriptions": Guide(
        "Views",
        "Column descriptions",
        "What each data column means, in words.",
        "a column's name doesn't explain itself.",
        ("Scan data",),
    ),
}

#: A consumer's plain name, by how its ``CONSUMERS`` name starts.
_PLACES: dict[str, str] = {
    "worker": "Scan engine",
    "scanner": "Scanner",
    "Canopy": "Control Room",
    "Control Room": "Control Room",
    "archiver": "Archiver",
    "interlock server": "Interlock server",
    "CA gateway": "LabVIEW gateway",
    "Data Portal": "Data Portal",
    "ScanAnalysis": "Data Portal",
}


class Ref(BaseModel):
    """One entry of "Builds on" or "Used by": a kind (a link), or a plain word (``kind`` empty)."""

    name: str
    kind: str = ""


def _ref(word: str) -> Ref:
    guide = GUIDE.get(word)
    return Ref(name=guide.name, kind=word) if guide else Ref(name=word)


#: In ``REFERS_TO`` because the two share one namespace of names (the delete check's question), but refused as one's part.
_NAME_ONLY = {("optimizer_config", "himg_job")}


def _builds_on(kind: str) -> list[str]:
    declared = GUIDE[kind].builds_on if kind in GUIDE else ()
    named = (k for k in REFERS_TO.get(kind, ()) if (kind, k) not in _NAME_ONLY)
    return list(dict.fromkeys((*declared, *named)))


def _used_by(kind: str) -> list[Ref]:
    kinds_ = [_ref(k) for k in GUIDE if kind in _builds_on(k)]
    places = dict.fromkeys(
        next((p for start, p in _PLACES.items() if c.name.startswith(start)), c.name)
        for c in CONSUMERS.get(kind, [])
    )
    return kinds_ + [Ref(name=p) for p in places]


class KindInfo(BaseModel):
    """One registered kind as the API lists it."""

    kind: str
    title: str
    #: The plain name, and the rail's group (``""`` for a kind the rail does not list).
    name: str
    group: str
    what: str
    edit_when: str
    builds_on: list[Ref]
    used_by: list[Ref]
    empty: str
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
    """Every registered kind, none silently missing: the rail's in its order, those with no guide after them, those not a file last."""
    out: list[KindInfo] = []
    for kind, storage in KIND_STORAGE.items():
        model = SCHEMA_REGISTRY[kind]
        code = kind == "family_file"
        title = (model.__doc__ or kind).strip().splitlines()[0]
        listed = code or isinstance(storage, FileStorage)
        guide = GUIDE.get(kind) or Guide(
            UNGROUPED[0] if listed else "",
            kind.replace("_", " ").capitalize(),
            title,
            "",
        )
        out.append(
            KindInfo(
                kind=kind,
                title=title,
                name=guide.name,
                group=guide.group,
                what=guide.what,
                edit_when=guide.edit_when,
                builds_on=[_ref(w) for w in _builds_on(kind)],
                used_by=_used_by(kind),
                empty=guide.empty,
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
    order = list(GUIDE)
    return sorted(out, key=lambda k: order.index(k.kind) if k.kind in GUIDE else len(order) + (not k.group))  # fmt: skip


def rail(catalogue: list[KindInfo]) -> list[tuple[str, str, list[KindInfo]]]:
    """The rail: each group's title, gloss and kinds; a kind with no group in the last one."""
    groups = [*GROUPS.items(), UNGROUPED]
    rows = [(t, gloss, [k for k in catalogue if k.group == t]) for t, gloss in groups]
    return [row for row in rows if row[2]]
