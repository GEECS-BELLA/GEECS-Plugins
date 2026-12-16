"""CameraPanel — a named set of up to 8 cameras the Control Room shows together, in one window.

``<experiment>/camera_panels/<name>.yaml`` in the configs repository, the file
stem its name: the cameras in order, each by its registry name, with an
optional label for its tile. The viewer lays them out from the count (up to
:data:`CAMERA_PANEL_COLUMNS` to a row, so 8 is two rows of four). A camera's
frames come from its configured host relay, never from the file: a panel
names cameras, not URLs, so a camera with no relay shows as unavailable.

Each experiment's panels are its own folder's: the Control Room lists only
its experiment's. Whether each name is a camera of the experiment is the
registry's question (:func:`registry_cameras`), asked by the configurator's
gate on a save and on a change to the registry, not by the model: a camera
reaches the registry before a panel may name it.
"""

from __future__ import annotations

from typing import ClassVar, Literal, Optional

from pydantic import Field, field_validator

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel
from geecs_schemas.epics import NativeDevices
from geecs_schemas.epics.family import load_families
from geecs_schemas.epics.panel_devices import DeviceName, PanelDevices

#: The panels' folder in the experiment's configs folder.
CAMERA_PANELS_FOLDER = "camera_panels"

#: The most cameras one panel shows.
CAMERA_PANEL_MAX = 8

#: Tiles to a row: a panel of more cameras wraps onto a second row.
CAMERA_PANEL_COLUMNS = 4

#: The family kind that makes a registry device a camera (the Control Room's camera page kind).
CAMERA_FAMILY_KIND = "aravis_camera"


class CameraTile(SchemaModel):
    """One camera of the panel, by its registry name."""

    camera: DeviceName = Field(
        description="The camera's GEECS name, as in the experiment's device files."
    )
    label: Optional[str] = Field(
        None,
        min_length=1,
        description="What its tile reads. Absent: the camera's name.",
    )


class CameraPanel(VersionedSchemaModel):
    """A named set of cameras, shown together in the Control Room's camera panel viewer."""

    tier: ClassVar[Tier] = "operator"

    schema_version: Literal[1] = Field(1, description="Format version. Leave at 1.")
    title: str = Field(min_length=1, description="The panel's heading and its window's title.")  # fmt: skip
    cameras: list[CameraTile] = Field(
        min_length=1,
        max_length=CAMERA_PANEL_MAX,
        description=(
            f"The cameras, in order: left to right, {CAMERA_PANEL_COLUMNS} "
            f"to a row, at most {CAMERA_PANEL_MAX}."
        ),
    )

    @field_validator("cameras")
    @classmethod
    def _each_camera_once(cls, cameras: list[CameraTile]) -> list[CameraTile]:
        names = [tile.camera for tile in cameras]
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"a camera is named twice: {', '.join(twice)}")
        return cameras


def registry_cameras(native: NativeDevices, panel: PanelDevices) -> frozenset[str]:
    """The experiment's cameras: every device either file names whose family is a camera's.

    The device catalogue's join rule, as the Control Room's camera pages list
    them (and GeecsCanopy's module): the family is the native entry's, else the
    ``panel_devices.yaml`` row's (a bench camera the panel file alone names), and
    a device both files name with different families is no kind's. A wavefront
    sensor is not a camera here, though its page draws a relayed frame: its
    page is its own kind's.
    """
    families = load_families()
    out = set()
    for name in {*native.devices, *panel.devices}:
        entry, row = native.devices.get(name), panel.devices.get(name)
        if entry is not None:
            template = entry.family_template
            if row is not None and row.family != template:
                continue
        elif row is not None:
            template = row.family
        else:  # pragma: no cover - every name is one file's
            continue
        family = families.get(template)
        if family and family.kind == CAMERA_FAMILY_KIND:
            out.add(name)
    return frozenset(out)


__all__ = [
    "CAMERA_FAMILY_KIND",
    "CAMERA_PANEL_COLUMNS",
    "CAMERA_PANEL_MAX",
    "CAMERA_PANELS_FOLDER",
    "CameraPanel",
    "CameraTile",
    "registry_cameras",
]
