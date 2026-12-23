"""geecs_schemas — versioned Pydantic models for every GEECS scanner config.

Configs are schemas; YAML is just serialization.  This package is the single
home of the models: presets (the saved scan: device group +
plan call), scan requests, scan variables, trigger profiles,
setups (named device states) and gateway derived channels — every one
authored in the new schema only (no legacy-YAML converter remains) — and a
Markdown reference generator (``geecs_schemas.docgen``).

It depends on Pydantic and GEST (the lightweight VOCS model), so anything — engine, GUI, scripts, docs
tooling — can import it without dragging in hardware or analysis stacks.
"""

from geecs_schemas._base import TIERS, SchemaModel, Tier, VersionedSchemaModel
from geecs_schemas.analysis import (
    AnalysisGroup,
    AnalysisRecipe,
    AnalyzerRef,
    HimgJob,
    ScalarJob,
)
from geecs_schemas.archive_policy import (
    ARCHIVE_POLICY_FILENAME,
    ARCHIVER_CONFIG_FOLDER,
    ArchivePolicy,
    SamplingOverride,
)
from geecs_schemas.derived_channels import (
    DERIVED_CHANNELS_FILENAME,
    GATEWAY_CONFIG_FOLDER,
    DerivedChannel,
    DerivedChannels,
    DerivedInput,
)
from geecs_schemas.epics import (
    DETECTOR_KINDS,
    NATIVE_DEVICES_FILENAME,
    SETPOINT_SUFFIX,
    AravisCamera,
    ArrayDetector,
    EpicsMotor,
    NativeDevice,
    NativeDevices,
    Sensor,
    SetpointDevice,
    SetpointSettable,
    Witness,
)
from geecs_schemas.epics.family import (
    REGISTRY_KIND_FAMILIES,
    FamilyAction,
    FamilyFile,
    Panel,
    PanelGroup,
    PanelTrend,
    Role,
    TweakHint,
    load_families,
    role_pv,
    role_places,
)
from geecs_schemas.epics.panel_devices import (
    PANEL_DEVICES_FILENAME,
    DeviceNames,
    PanelDevice,
    PanelDevices,
    alias_axis_problems,
    writable_roles,
)
from geecs_schemas.epics.operations import (
    OPERATOR_POLICY_FILENAME,
    HazardRule,
    JournalEntry,
    OperatorGrant,
    OperatorPolicy,
)
from geecs_schemas.screens import (
    AUTO_GROUP,
    SCREENS_DIRNAME,
    Binding,
    Bound,
    Group,
    Screen,
    ScreenError,
    ToggleValues,
    Widget,
    resolve as resolve_screen,
)
from geecs_schemas.camera_panel import (
    CAMERA_FAMILY_KIND,
    CAMERA_PANEL_COLUMNS,
    CAMERA_PANEL_MAX,
    CAMERA_PANELS_FOLDER,
    CameraPanel,
    CameraScale,
    CameraTile,
    TileDisplay,
    registry_cameras,
)
from geecs_schemas.column_descriptions import (
    COLUMN_DESCRIPTIONS_FILENAME,
    ColumnDescription,
    ColumnDescriptions,
    ColumnStatus,
)
from geecs_schemas.home_layout import (
    HOME_LAYOUT_FILENAME,
    Area,
    DevicePages,
    HomeLayout,
    HomeLink,
)
from geecs_schemas.plot_settings import (
    PLOT_SETTINGS_FOLDER,
    PLOT_SETTINGS_STEM,
    ImageCamera,
    PlotterSettings,
    ScanRef,
)
from geecs_schemas.scan_type import (
    SCAN_TYPES_FOLDER,
    PlotSetRef,
    ScanType,
    scan_type_tag,
)
from geecs_schemas.experiment_defaults import (
    EXPERIMENT_DEFAULTS_FILENAME,
    ExperimentDefaults,
)
from geecs_schemas.interlocks import (
    INTERLOCKS_FOLDER,
    AlignmentCondition,
    ConfigChangeCondition,
    ExternalCondition,
    Interlock,
    InterlockCondition,
    InterlockSet,
    StaleCondition,
    ThresholdCondition,
)
from geecs_schemas.preset import PRESETS_FOLDER, PlanCall, Preset, PresetDevice
from geecs_schemas.log_entry import (
    AnalysisPayload,
    Attachment,
    Book,
    EntryCreate,
    EntryKind,
    EntryPayload,
    EntryStatus,
    LogEntry,
    ProblemPayload,
    Section,
)
from geecs_schemas.scan_request import (
    AcquisitionMode,
    CaptureSettings,
    PositionList,
    PositionRange,
    Positions,
    PreflightCheckResult,
    PreflightOutcome,
    ScanAxis,
    ScanRequest,
    ScanRequestMode,
    SubmissionRecord,
)
from geecs_schemas.setup import (
    SETUPS_FOLDER,
    CapturedReadback,
    Setup,
    SetupApplyStep,
    SetupCapture,
    SetupCheckStep,
    SetupCycleError,
    SetupHazard,
    SetupNotFoundError,
    SetupSetStep,
    WaitStep,
    flatten_setup,
    load_setups,
    setup_digest,
    setup_hazards,
    setup_value_matches,
    split_step_variable,
    set_role,
    step_role,
    step_variable,
)
from geecs_schemas.shot_offsets import SHOT_OFFSETS_FILENAME, DeviceOffset, ShotOffsets
from geecs_schemas.references import READ_AS, REFERS_TO, references
from geecs_schemas.storage import (
    KIND_STORAGE,
    STORAGE_ROOT_PATHS,
    FileStorage,
    KindStorage,
    NotAFile,
    yaml_stem,
)
from geecs_schemas.sweep import (
    AxisSweep,
    FermatSpiralSweep,
    ListAxis,
    LogAxis,
    RangeAxis,
    RelativeSweepAxis,
    SpiralSweep,
    SquareSpiralSweep,
    Sweep,
    SweepAxis,
    X2XSweep,
)
from geecs_schemas.scan_variables import (
    SCAN_VARIABLES_FILENAME,
    SCAN_VARIABLES_FOLDER,
    ScanVariable,
    ScanVariables,
    split_device_variable,
)
from geecs_schemas.trigger_profile import (
    TRIGGER_PROFILES_FOLDER,
    ShotGateSpec,
    TriggerProfile,
    TriggerState,
    TriggerWrite,
)

__all__ = [
    "SchemaModel",
    "VersionedSchemaModel",
    "Tier",
    "TIERS",
    # references (which documents name which)
    "READ_AS",
    "REFERS_TO",
    "references",
    # storage (where each registered kind is kept)
    "KIND_STORAGE",
    "yaml_stem",
    "STORAGE_ROOT_PATHS",
    "FileStorage",
    "NotAFile",
    "KindStorage",
    # scan_request
    "ScanRequest",
    "ScanRequestMode",
    "AcquisitionMode",
    "CaptureSettings",
    "PositionRange",
    "ScanAxis",
    "PositionList",
    "Positions",
    "SubmissionRecord",
    "PreflightOutcome",
    "PreflightCheckResult",
    # archive_policy
    "ArchivePolicy",
    "SamplingOverride",
    "ARCHIVER_CONFIG_FOLDER",
    "ARCHIVE_POLICY_FILENAME",
    # derived_channels
    "DerivedChannels",
    "GATEWAY_CONFIG_FOLDER",
    "DERIVED_CHANNELS_FILENAME",
    "DerivedChannel",
    "DerivedInput",
    # preset
    "Preset",
    "PRESETS_FOLDER",
    "PresetDevice",
    "PlanCall",
    # scan_variables
    "ScanVariables",
    "SCAN_VARIABLES_FOLDER",
    "SCAN_VARIABLES_FILENAME",
    "split_device_variable",
    "ScanVariable",
    # trigger_profile
    "TriggerProfile",
    "ShotGateSpec",
    "TRIGGER_PROFILES_FOLDER",
    "TriggerState",
    "TriggerWrite",
    # epics (native EPICS devices)
    "NativeDevices",
    "NativeDevice",
    "AravisCamera",
    "ArrayDetector",
    "EpicsMotor",
    "SetpointDevice",
    "SetpointSettable",
    "Sensor",
    "Witness",
    "DETECTOR_KINDS",
    "NATIVE_DEVICES_FILENAME",
    "SETPOINT_SUFFIX",
    # epics.family / epics.panel_devices (the web estate's device data)
    "FamilyFile",
    "FamilyAction",
    "Panel",
    "PanelGroup",
    "PanelTrend",
    "Role",
    "TweakHint",
    "load_families",
    "role_pv",
    "DeviceNames",
    "alias_axis_problems",
    "writable_roles",
    "role_places",
    "REGISTRY_KIND_FAMILIES",
    "PanelDevices",
    "PanelDevice",
    "PANEL_DEVICES_FILENAME",
    # epics.operations (GeecsCanopy's device module: who may write, what was tried)
    "OperatorPolicy",
    "OperatorGrant",
    "HazardRule",
    "OPERATOR_POLICY_FILENAME",
    "JournalEntry",
    # screens (GeecsControlRoom's screen files: a control GUI as a document)
    "Screen",
    "Group",
    "Widget",
    "ToggleValues",
    "AUTO_GROUP",
    "Binding",
    "Bound",
    "ScreenError",
    "SCREENS_DIRNAME",
    # home_layout (the Control Room home's screens and links: <experiment>/home.yaml)
    "HomeLayout",
    "Area",
    "DevicePages",
    "HomeLink",
    "HOME_LAYOUT_FILENAME",
    "resolve_screen",
    # camera_panel (the Control Room's camera panels: <experiment>/camera_panels/<name>.yaml)
    "CameraPanel",
    "CameraScale",
    "CameraTile",
    "TileDisplay",
    "CAMERA_PANELS_FOLDER",
    "CAMERA_PANEL_MAX",
    "CAMERA_PANEL_COLUMNS",
    "CAMERA_FAMILY_KIND",
    "registry_cameras",
    # column_descriptions (what each data column means: <experiment>/column_descriptions.yaml)
    "ColumnDescriptions",
    "ColumnDescription",
    "ColumnStatus",
    "COLUMN_DESCRIPTIONS_FILENAME",
    # plot_settings (the Data Portal plotter's named sets: <experiment>/plot_settings/<name>.yaml)
    "PlotterSettings",
    "ImageCamera",
    "ScanRef",
    "PLOT_SETTINGS_FOLDER",
    "PLOT_SETTINGS_STEM",
    # scan_type (what kind of scan, and the figures it posts: <experiment>/scan_types/<name>.yaml)
    "ScanType",
    "PlotSetRef",
    "SCAN_TYPES_FOLDER",
    "scan_type_tag",
    # experiment_defaults
    "ExperimentDefaults",
    "EXPERIMENT_DEFAULTS_FILENAME",
    # interlocks
    "AlignmentCondition",
    "ConfigChangeCondition",
    "ExternalCondition",
    "Interlock",
    "InterlockCondition",
    "InterlockSet",
    "StaleCondition",
    "ThresholdCondition",
    "INTERLOCKS_FOLDER",
    # analysis
    "AnalysisGroup",
    "AnalysisRecipe",
    "AnalyzerRef",
    "HimgJob",
    "ScalarJob",
    # shot_offsets
    "ShotOffsets",
    "SHOT_OFFSETS_FILENAME",
    # setup (a named device state: <experiment>/setups/<name>.yaml)
    "Setup",
    "SetupSetStep",
    "SetupCheckStep",
    "SetupApplyStep",
    "SetupCapture",
    "CapturedReadback",
    "SetupCycleError",
    "SetupHazard",
    "SetupNotFoundError",
    "SETUPS_FOLDER",
    "flatten_setup",
    "load_setups",
    "setup_digest",
    "setup_hazards",
    "setup_value_matches",
    "split_step_variable",
    "set_role",
    "step_role",
    "step_variable",
    "WaitStep",
    "DeviceOffset",
    # log_entry
    "LogEntry",
    "EntryCreate",
    "Attachment",
    "AnalysisPayload",
    "ProblemPayload",
    "EntryPayload",
    "Book",
    "EntryKind",
    "EntryStatus",
    "Section",
    "SCHEMA_REGISTRY",
    "OptimizerConfig",
    "OPTIMIZER_CONFIGS_FOLDER",
    "optimizer_required_devices",
    # sweep payload (nested in a plan call, not a standalone config document)
    "Sweep",
    "SweepAxis",
    "RelativeSweepAxis",
    "AxisSweep",
    "RangeAxis",
    "ListAxis",
    "LogAxis",
    "SpiralSweep",
    "FermatSpiralSweep",
    "SquareSpiralSweep",
    "X2XSweep",
]

# kind → top-level document model, for generic tooling (loaders, editors,
# docgen). Keys are the canonical config-kind identifiers.
from .optimizer_config import (
    OPTIMIZER_CONFIGS_FOLDER,
    OptimizerConfig,
    optimizer_required_devices,
)

SCHEMA_REGISTRY: dict[str, type[VersionedSchemaModel]] = {
    "optimizer_config": OptimizerConfig,
    "preset": Preset,
    "scan_request": ScanRequest,
    "scan_variables": ScanVariables,
    "trigger_profile": TriggerProfile,
    "experiment_defaults": ExperimentDefaults,
    "interlocks": InterlockSet,
    "derived_channels": DerivedChannels,
    "archive_policy": ArchivePolicy,
    "shot_offsets": ShotOffsets,
    "native_devices": NativeDevices,
    "family_file": FamilyFile,
    "panel_devices": PanelDevices,
    "operator_policy": OperatorPolicy,
    "journal_entry": JournalEntry,
    "screen": Screen,
    "home_layout": HomeLayout,
    "camera_panel": CameraPanel,
    "plot_settings": PlotterSettings,
    "column_descriptions": ColumnDescriptions,
    "scan_type": ScanType,
    "analysis_recipe": AnalysisRecipe,
    "analysis_group": AnalysisGroup,
    "himg_job": HimgJob,
    "scalar_job": ScalarJob,
    "log_entry": LogEntry,
    "setup": Setup,
}
