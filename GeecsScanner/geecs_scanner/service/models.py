"""The service's answers, as Pydantic models.

Every route returns one of these; every field the page reads is named
here once.  ``state`` fields carry the kit's status words
(``geecs_web_theme.STATES``) so a chip in the page is a direct render of
the answer, never a second mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Optional

from geecs_bluesky.qs_client.progress import AxisPosition, SlowDevice
from geecs_schemas import PreflightOutcome
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from geecs_bluesky.qs_client.progress import RunProgress


class TiledWriterOut(BaseModel):
    """The Tiled writer's heartbeat as one kit word (a warning, never a gate).

    ``state`` is ``ok`` / ``degraded`` / ``failed`` (``unknown`` only while
    unset); the counts are the heartbeat's own.  Read by the page's chip,
    ``/health`` (``scripts/fleet_status.sh``'s row) and nothing that
    decides whether a scan runs.
    """

    state: str = Field(description="A kit status word")
    detail: str = ""
    pending: int = Field(default=0, description="Complete spool files waiting")
    in_progress: int = Field(
        default=0, description="Runs still open (or unfinished files)"
    )
    failed: int = Field(default=0, description="Files set aside as .failed")
    last_ok: Optional[float] = Field(
        default=None, description="Last registration, epoch"
    )
    last_error: Optional[str] = None
    stale: bool = Field(
        default=False, description="No heartbeat, or one older than three sweeps"
    )


class ShotGateOut(BaseModel):
    """A trigger profile's permission-to-fire service as one kit word (shown, never a gate here).

    ``enabled`` false when the profile names no ``shot_gate`` (the chip
    stays hidden; ``detail`` says why).  ``state``: ``ok`` safe,
    ``degraded`` connected and not safe (``detail`` the service's reason),
    ``failed`` not connected, ``unknown`` the profile could not be read or
    the reader is still connecting.  The worker enforces the gate before every
    fire; this is what the service says now, for the room.
    """

    enabled: bool = False
    state: str = Field(default="unknown", description="A kit status word")
    detail: str = ""
    safe: bool = False
    address: Optional[str] = Field(default=None, description="host:port, when enabled")
    profile: str = Field(default="", description="The trigger profile asked about")


class InterlocksOut(BaseModel):
    """The interlock server's configurations, for the form's choice (``GET /api/interlocks``).

    ``enabled`` false when no server is configured (the choice hidden).
    ``state``: ``ok`` read, ``failed`` the server did not answer or serves
    another experiment (``detail`` says which). A switch (``POST /api/interlocks``) lasts until
    the interlock server restarts, which returns it to its configured file.
    """

    enabled: bool = False
    running: Optional[str] = Field(default=None, description="What the server runs now")
    saved: list[str] = Field(
        default_factory=list, description="The saved configurations, sorted"
    )
    state: str = Field(default="unknown", description="A kit status word")
    detail: str = ""


class ScanTypeOut(BaseModel):
    """One scan type the form offers: its file stem and what operators read."""

    id: str
    title: str


class ScanTypesOut(BaseModel):
    """The scan types for the form's choice (``GET /api/scan-types``), read from the logbook.

    ``enabled`` false when no logbook is configured (the choice hidden).
    ``state``: ``ok`` read, ``unknown`` the logbook posts no types,
    ``failed`` it did not answer (the last list read kept, ``detail`` why).
    """

    enabled: bool = False
    types: list[ScanTypeOut] = Field(default_factory=list)
    state: str = Field(default="unknown", description="A kit status word")
    detail: str = ""


class InterlocksSwitchIn(BaseModel):
    """Run a saved interlock configuration now (``POST /api/interlocks``)."""

    configuration: str = Field(description="A name GET /api/interlocks lists in saved")
    operator: Optional[str] = Field(
        default=None, description="Who switches (required for a change)"
    )


class StatusOut(BaseModel):
    """One poll of the manager, plus the readiness verdict over it."""

    connected: bool
    re_state: Optional[str] = None
    manager_state: Optional[str] = None
    worker_exists: bool = False
    worker_environment_state: Optional[str] = None
    items_in_queue: int = 0
    running_item_uid: Optional[str] = None
    detail: str = ""
    readiness: str = Field(description="The readiness verdict's state word")
    readiness_detail: str = ""
    experiment: str
    identity: str = Field(description="What this process submits as")
    tiled_writer: TiledWriterOut = Field(
        description="The Tiled writer's heartbeat verdict (the page's chip); shown, never a gate"
    )
    reopening: bool = Field(
        default=False,
        description="The worker environment is being reopened (POST /api/environment/reopen)",
    )
    run_word: str = Field(
        default="unknown",
        description="What the manager is doing, in one word (idle, the run engine's word, reopening, unreachable, or the readiness word)",
    )
    run_kit: str = Field(
        default="unknown",
        description="The run word's kit status state (ok, running, paused, degraded, failed, unknown)",
    )
    start_queue_blocker: Optional[str] = Field(
        default=None,
        description="Why POST /api/queue/start is refused now, as the verb words it; null when allowed",
    )
    idle_blocker: Optional[str] = Field(
        default=None,
        description="Why an idle-only item (a move, a calibration, Set to best) is refused now, in one shared sentence (each verb's refusal names that verb); null when allowed",
    )
    reopen_blocker: Optional[str] = Field(
        default=None,
        description="Why POST /api/environment/reopen (the page's Refresh devices) is refused now, as the verb words it; null when allowed",
    )
    reopens: int = Field(
        default=0,
        description="Reopens begun since this process started; a page reads its device lists again once it moves and reopening is false",
    )


class ReopenIn(BaseModel):
    """The body of ``POST /api/environment/reopen``: who asks, and why (logged)."""

    operator: Optional[str] = None
    reason: str = ""
    restart_gateway: bool = Field(
        default=False,
        description="Restart the experiment's CA gateway while the environment is closed, so it serves the GEECS DB's devices as they are now; needs the operator",
    )


class ReopenOut(BaseModel):
    """A completed reopen: the environment is up and idle again."""

    ok: bool
    message: str
    queue_started: bool = Field(
        default=False,
        description="Items waited after the open, so the queue was started",
    )
    gateway_restarted: Optional[bool] = Field(
        default=None,
        description="Whether the CA gateway came back restarted (message says why not); null when not asked",
    )
    seconds: float = 0.0


class TriggerProfilePreflightIn(BaseModel):
    """The body of ``POST /api/preflight/trigger-profile``: an unsaved profile, and optionally a preset to check it under."""

    document: dict[str, Any] = Field(
        description="A geecs_schemas.TriggerProfile document"
    )
    preset: Optional[dict[str, Any]] = Field(
        default=None,
        description="A preset run under the draft profile (the full preflight); omitted, the profile's own checks",
    )


class QueueRow(BaseModel):
    """One queue or history item, summarized for a table row."""

    state: str = Field(description="A kit status word")
    word: str = Field(description="The word the chip shows (stopped, paused…)")
    plan: str
    summary: str
    user: str = ""
    detail: str = ""
    item_uid: Optional[str] = None
    position: Optional[int] = None
    scan_numbers: list[int] = Field(default_factory=list)
    run_uids: list[str] = Field(
        default_factory=list, description="The runs' uids — the portal's run pages"
    )
    planned_shots: Optional[int] = None
    finished_at: Optional[float] = Field(
        default=None, description="When it ended, a Unix time; a history row's alone"
    )


class QueueOut(BaseModel):
    """The running item, what waits behind it, and what finished."""

    running: Optional[QueueRow] = None
    waiting: list[QueueRow] = Field(default_factory=list)
    finished: list[QueueRow] = Field(default_factory=list)
    summary: str


class ConfigListOut(BaseModel):
    """The names of one config kind in the experiment's tree."""

    kind: str
    names: list[str]
    experiment: str
    unavailable: dict[str, str] = Field(default_factory=dict)


class ScanVariableOut(BaseModel):
    """One catalog entry as the variable picker lists it."""

    name: str
    kind: str
    target: str
    scannable: bool = True
    reason: Optional[str] = Field(
        default=None, description="Why it is not scannable today, when it is not"
    )


class PreflightQuestionOut(BaseModel):
    """One question the operator answers before the scan is queued."""

    check: str
    title: str
    message: str
    continue_label: str = "Continue"
    abort_label: str = "Abort"


class PlanCallOut(BaseModel):
    """The expanded plan call — what the queue would receive."""

    name: str
    args: list[Any]
    kwargs: dict[str, Any]
    references: list[str]


class PreflightOut(BaseModel):
    """What ``POST /api/preflight`` answers: refusal, or questions + outcomes."""

    refusal: Optional[str] = None
    questions: list[PreflightQuestionOut] = Field(default_factory=list)
    outcomes: list[PreflightOutcome] = Field(default_factory=list)
    plan: Optional[PlanCallOut] = None
    summary: str = ""
    planned_shots: Optional[int] = None


class SubmitIn(BaseModel):
    """The body of ``POST /api/submit``."""

    preset: dict[str, Any] = Field(description="A geecs_schemas.Preset document")
    acknowledged: list[str] = Field(
        default_factory=list,
        description="The `check` names of the preflight questions the operator ticked",
    )
    operator: Optional[str] = Field(default=None, description="Who pressed Start")
    clear_pending: bool = Field(
        default=False,
        description="Remove a failed item sitting at the front of the queue first",
    )
    append: bool = Field(
        default=False,
        description="Add behind the waiting items of a started queue (refused when stopped)",
    )
    interlocks: Optional[str] = Field(
        default=None,
        description="Retired (a page from before switch-on-pick): a configuration "
        "named here is refused, so an open old page fails loud instead of queuing "
        "under the interlocks it did not ask for; null or 'none' is accepted",
    )


class SubmitOut(BaseModel):
    """A queued submission."""

    item_uid: Optional[str] = None
    message: str = ""
    submitted_as: str
    planned_shots: Optional[int] = None
    summary: str = ""
    reopened: Optional[str] = Field(
        default=None,
        description="Set when the worker environment was reopened before queuing, saying which configs changed.",
    )


class VerbIn(BaseModel):
    """The body of the stop/pause/resume verbs."""

    force: bool = Field(
        default=False, description="Act on another operator's item (recorded)"
    )
    operator: Optional[str] = None


class VerbOut(BaseModel):
    """What a verb answered."""

    ok: bool
    message: str = ""


class ProgressOut(BaseModel):
    """The latest-run picture from the document and console streams."""

    available: bool
    detail: str = ""
    scan_number: Optional[int] = None
    plan_name: Optional[str] = None
    planned_total: Optional[int] = None
    shots_done: int = Field(
        default=0,
        description="Finished shots, the planned total's unit (never a refire)",
    )
    refires: int = Field(
        default=0,
        description="Rows that fired a shot again: fires beyond the shots",
    )
    pauses: int = Field(
        default=0,
        description="Times the run paused itself (any cause; never an operator's pause)",
    )
    state: Optional[str] = Field(
        default=None, description="running / paused / done / aborted from the documents"
    )
    exit_status: Optional[str] = None
    paused_reason: Optional[str] = None
    updated_at: Optional[float] = None
    scan_folder: Optional[str] = Field(
        default=None, description="The run's folder as the start document names it"
    )
    day: Optional[str] = Field(
        default=None,
        description="The run's day, ISO (from the start document's scan_tag)",
    )
    current_rate_hz: Optional[float] = Field(
        default=None,
        description="1 / the latest period: two fires of one bin, the gate hold included (the achieved rep rate)",
    )
    waiting_on: Optional[str] = Field(
        default=None,
        description="The latest shot's last required device to deliver (GEECS name)",
    )
    waiting_s: Optional[float] = Field(
        default=None,
        description="Its delay after the fire put, seconds (up to one trigger period of edge wait included)",
    )
    worker_s: Optional[float] = Field(
        default=None,
        description="The latest period less its gate hold and the previous shot's wait: the worker's own time, any throttle included",
    )
    gate_hold_s: Optional[float] = Field(
        default=None,
        description="The latest period's shot-gate hold (0: held nothing; None: no gate)",
    )
    slowest: list[SlowDevice] = Field(
        default_factory=list,
        description="The devices that delivered last on the most shots",
    )
    num_points: Optional[int] = Field(
        default=None,
        description="The trajectory's positions; None for a run that moves nothing",
    )
    step: Optional[int] = Field(
        default=None,
        description="The position being visited, from 1, in visit order; None for a run that moves nothing",
    )
    bin_number: Optional[int] = Field(
        default=None,
        description="Its bin: the place in the authored order (a random or centre-out order visits them out of it); None for a run that moves nothing",
    )
    positions: list[AxisPosition] = Field(
        default_factory=list,
        description="Each scanned variable's readback in the latest shot (empty for a count)",
    )

    @classmethod
    def of(cls, progress: RunProgress) -> ProgressOut:
        """The page's view of the shared picture (everything but ``run_uid``)."""
        return cls(**progress.model_dump(exclude={"run_uid"}))


class ConsoleLine(BaseModel):
    """One line of the manager's console-output stream."""

    seq: int
    text: str
    at: float


class HealthOut(BaseModel):
    """Liveness + the manager probe + version (the fleet-map health check)."""

    ok: bool
    version: str
    manager: bool
    readiness: str
    experiment: str
    tiled_writer: TiledWriterOut = Field(
        description="The Tiled writer's heartbeat verdict — fleet_status.sh's row"
    )


class MoveIn(BaseModel):
    """The body of ``POST /api/move``: one manual move as an ``mv`` queue item."""

    variable: str = Field(
        description="A scan-variable catalog name, a Device:Variable, or a device"
    )
    value: float
    operator: Optional[str] = None


class ItemOut(BaseModel):
    """A queued non-scan item: a move or a calibration."""

    item_uid: Optional[str] = None
    message: str = ""
    submitted_as: str
    plan: str
    summary: str = ""
    reference: Optional[str] = Field(
        default=None, description="For a move: the device reference the item carries"
    )


class SetupDiffRow(BaseModel):
    """One ``set`` step against the live readback."""

    index: int
    device: str
    variable: str
    value: Any = Field(description="What the setup writes")
    reading: Optional[Any] = Field(default=None, description="The readback now")
    ok: bool = Field(default=False, description="Whether the readback answered")
    will_change: Optional[bool] = Field(
        default=None,
        description=(
            "Whether the readback differs from the value exactly (a word by equality); "
            "null when unread. A set step carries no tolerance, so a noisy readback "
            "differs: read 'difference'"
        ),
    )
    difference: Optional[float] = Field(
        default=None, description="Reading minus value, for a number read as one"
    )
    detail: str = ""


class SetupDiffOut(BaseModel):
    """``GET /api/setups/{name}/diff``: the setup's writes against the readbacks now."""

    name: str
    digest: str
    rows: list[SetupDiffRow]
    changes: int = Field(description="Rows whose readback differs")
    unread: int = Field(description="Rows whose readback did not answer")


class CalibrationDeviceOut(BaseModel):
    """One device's stored drain offset."""

    name: str
    offset_s: float
    scatter_s: Optional[float] = None
    shots: Optional[int] = None
    geecs_device: Optional[str] = None


class CalibrationOut(BaseModel):
    """``GET /api/calibration``: the stored shot offsets, summarized."""

    stored: bool
    path: str = ""
    detail: str = ""
    reference: Optional[str] = None
    measured_at: Optional[str] = None
    trigger_profile: Optional[str] = None
    trigger_rate_hz: Optional[float] = None
    description: str = ""
    devices: list[CalibrationDeviceOut] = Field(default_factory=list)
    max_offset_s: Optional[float] = None
    max_offset_device: Optional[str] = None


class CalibrationIn(BaseModel):
    """The body of the two calibration verbs."""

    devices: list[str] = Field(
        description="The triggered devices to check or measure (at least two)"
    )
    trigger_profile: Optional[str] = None
    tolerance_s: Optional[float] = Field(
        default=None, description="check only: widest accepted disagreement"
    )
    shots: Optional[int] = Field(default=None, description="measure only")
    write: bool = Field(
        default=False, description="measure only: store the result in the configs tree"
    )
    operator: Optional[str] = None


class SavePresetIn(BaseModel):
    """The body of ``POST /api/configs/presets/{name}``."""

    preset: dict[str, Any] = Field(description="A geecs_schemas.Preset document")
    overwrite: bool = False
    operator: Optional[str] = Field(
        default=None,
        description="Who saves: the commit's author (required: an empty one is refused by the service)",
    )


class SavePresetOut(BaseModel):
    """A saved preset: committed to the configs repo's main by the configurator."""

    name: str
    path: str
    message: str
    commit: Optional[str] = None


class ScanLogOut(BaseModel):
    """A chunk of the running (or last) scan's ``scan.log``."""

    available: bool
    folder: Optional[str] = None
    offset: int = 0
    lines: list[str] = Field(default_factory=list)
    more: bool = Field(
        default=False, description="The file holds more beyond this chunk"
    )
    detail: str = ""
    scan_number: Optional[int] = None


class SettableOut(BaseModel):
    """One numeric settable as the movable panel lists it."""

    name: str = Field(
        description="The canonical Device:Variable — what a request stores"
    )
    device: str
    variable: str
    alias: str = Field(
        default="", description="The DB's curated short name; empty when none"
    )
    units: str = ""
    min: Optional[float] = None
    max: Optional[float] = None


class SettablesOut(BaseModel):
    """Every numeric settable of the experiment, aliased ones first."""

    items: list[SettableOut] = Field(default_factory=list)
    source: str = Field(description="db or demo")
    detail: str = Field(default="", description="Why the list is empty, when it is")


class DeviceVariableOut(BaseModel):
    """One variable of a device, as a setup or a picker names it."""

    name: str = Field(
        description="What a setup stores, in its one canonical spelling; where another variable's set_as is this name (current for current_sp), that variable's name is the spelling both a screen button and a queued apply_setup take"
    )
    spellings: list[str] = Field(
        default_factory=list,
        description="The other names of the same variable (m1.val for m1); a step's axis matches exactly (M1 is no m1), the rest of its name ignoring case",
    )
    axis: Optional[str] = Field(default=None, description="The axis it is on, if any")
    role: Optional[str] = Field(default=None, description="Native only: its role")
    label: str = ""
    alias: str = Field(default="", description="Display only, never stored")
    units: str = ""
    kind: Literal["number", "choice", "text"]
    integer: bool = Field(default=False, description="A number that is whole")
    min: Optional[float] = None
    max: Optional[float] = None
    options: list[str] = Field(
        default_factory=list,
        description="A choice's values; empty when not known. A text's too, where it takes only these (a LabVIEW choice whose words are too long or too many for an EPICS enum)",
    )
    reads: Optional[list[str]] = Field(
        default_factory=list,
        description="What a check reads of a 0/1 number whose own record names its states: one of these words, though a set still writes 0 or 1; empty: it reads as kind says; null: not known, the record did not answer",
    )
    writable: bool = Field(
        default=False,
        description="It is what a write goes to; false: a check reads it, and a set may name it only with set_as",
    )
    set_as: Optional[str] = Field(
        default=None,
        description="On a settable's readback: the variable a set naming it writes (current: current_sp); for such a set, the name both executors of a setup take",
    )
    hazard: bool = Field(
        default=False,
        description="A write asks the hazard confirm; true for every writable while the operator policy has never been read",
    )
    trigger: Optional[Literal["word", "number", "command"]] = Field(
        default=None,
        description="What a trigger profile's write of it gives: a state's name (a bit's too, one of reads) or text, a number, or a whole number that fires it; null: the scan worker takes no such write, or it is not writable",
    )
    readback_pv: Optional[str] = Field(
        default=None,
        description="null: written only (a stop, a reset), so no check can name it",
    )
    setpoint_pv: Optional[str] = None


class DeviceOut(BaseModel):
    """One device and its variables that hold a single value."""

    name: str
    source: Literal["native", "gateway"]
    family: str = Field(description="The family template, or the DB's device type")
    description: str = ""
    connected: Optional[bool] = Field(
        default=None,
        description="null: not known (no answer, or a record never processed)",
    )
    trigger_by_gateway: bool = Field(
        default=False,
        description="A native device not in the registry yet, and in the GEECS DB: the scan worker writes a trigger profile's write of it through the gateway, by the DB's names, which are not the ones listed here",
    )
    variables: list[DeviceVariableOut] = Field(default_factory=list)


class DeviceListOut(BaseModel):
    """Every device of the experiment with its variables, by name."""

    devices: list[DeviceOut] = Field(default_factory=list)
    complete: bool = Field(
        description="false while a source (a device file, the operator policy, the GEECS DB) has never been read: an unknown name then proves nothing, and source, writable and hazard are provisional; a last good copy counts as read. A single device left out because its files disagree is in detail alone"
    )
    detail: str = Field(default="", description="Why a part is missing, when one is")


class ScanLogListOut(BaseModel):
    """The scan-log list: the variables every scan's logbook entry shows at its start."""

    variables: list[str] = Field(
        default_factory=list, description="Canonical Device:Variable names, in order"
    )
    version: str = Field(description="The list's content hash; a save must name it")


class ScanLogListIn(BaseModel):
    """A save of the whole list, made from the version the page loaded."""

    variables: list[str]
    version: str


class LoggedVariableOut(BaseModel):
    """One experiment variable as the scan-log picker lists it."""

    name: str = Field(description="The canonical Device:Variable")
    logged: bool = Field(
        description="get='yes' in the DB — recorded in every scan, so pickable"
    )


class LoggedVariablesOut(BaseModel):
    """Every variable of the experiment, logged ones first."""

    items: list[LoggedVariableOut] = Field(default_factory=list)
    source: str = Field(description="db or demo")
    detail: str = Field(default="", description="Why the list is empty, when it is")


class ReadbackOut(BaseModel):
    """One reading of a device variable, over the gateway or from its own IOC; ``ok`` false says why in ``detail``."""

    variable: str
    pv: str = ""
    ok: bool = False
    value: Optional[float] = None
    text: Optional[str] = Field(
        default=None,
        description="The reading as a word, when read as one (a setup's diff)",
    )
    units: str = ""
    timestamp: Optional[float] = Field(
        default=None, description="The reading's own stamp, epoch seconds"
    )
    age_s: Optional[float] = Field(
        default=None, description="Now minus the reading's stamp"
    )
    detail: str = ""
    not_numeric: bool = Field(
        default=False,
        description="The gateway answered, with a value that is not a number: read it as a word (never set for no answer)",
    )


class OptimizationOut(BaseModel):
    """Latest adaptive iteration; missing or nonfinite values are null."""

    run_uid: Optional[str] = None
    config: Optional[str] = None
    iteration: int = 0
    max_iterations: Optional[int] = None
    proposal: dict[str, Optional[float]] = Field(default_factory=dict)
    measured: dict[str, Optional[float]] = Field(default_factory=dict)
    outputs: dict[str, Optional[float]] = Field(default_factory=dict)
    valid_shots: dict[str, Optional[float]] = Field(default_factory=dict)
    best: dict[str, Optional[float]] = Field(default_factory=dict)
    best_moves: dict[str, Optional[float]] = Field(default_factory=dict)
    objectives: list[str] = Field(default_factory=list)
    finished: bool = False
    scan_number: Optional[int] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    expires_at: Optional[float] = None
    exit_status: Optional[str] = None
    invalidated_reason: Optional[str] = None
    expired: bool = False


class SetBestIn(BaseModel):
    """Identify the observed run whose best physical settings should be applied."""

    run_uid: str
    operator: Optional[str] = None


class OptimizerConfigOut(BaseModel):
    """Config document, required device names and run defaults for the form."""

    name: str
    document: dict[str, Any]  # The registered OptimizerConfig's JSON representation.
    required_devices: list[str]
    shots_per_step: int
    max_iterations: Optional[int] = None
