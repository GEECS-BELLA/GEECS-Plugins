"""ScanVariables — the catalog of things a scan is allowed to sweep.

This file gives every scannable knob a friendly name — "jet_z", "EMQ1
Current" — and says which device variable it actually moves.  You would edit
it to expose a new stage or power supply as a scan variable.

Developer notes
---------------
Successor of the legacy ``scan_devices.yaml`` (``single_scan_devices:``
friendly-name → ``Device:Variable`` strings).

- ``kind: setpoint`` — plain blocking set through the device's setpoint;
  the legacy set-and-wait semantics.  Use it only for variables whose
  readback never equals the setpoint (delays, DAC outputs).
- ``kind: motor`` — blocking move *plus* readback-tolerance polling; an
  explicit opt-in for real positioners (renders to ``CaMotor``).

A coordinate that moves several devices together is not a scan variable:
a lasting one is a soft record on an IOC, a one-off correlated scan is the
scanner's Together (correlated) axes.

Limits, units, and tolerances deliberately do **not** live here — device
facts belong below the configs (gateway PV metadata).

The optional ``confirm`` field on a simple :class:`ScanVariable` is the one
place a scan variable names a *second* device variable: it covers the case
where the variable you *set* is not the variable that *measures* the result
(the "topology C" gap — see :class:`ScanVariable`).  It is declared but not
yet enforced by the engine in v1.
"""

from __future__ import annotations

from typing import ClassVar, Literal, Optional

from pydantic import Field, field_validator

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel

#: Where an experiment's scan-variable catalogue lives: ``scan_devices/scan_variables.yaml``.
SCAN_VARIABLES_FOLDER, SCAN_VARIABLES_FILENAME = "scan_devices", "scan_variables.yaml"


def _validate_target(value: str) -> str:
    """Check that a target string looks like ``Device:Variable``.

    Parameters
    ----------
    value : str
        Candidate target string.

    Returns
    -------
    str
        The validated target string, unchanged.

    Raises
    ------
    ValueError
        If the string has no ``:`` separator or an empty device/variable part.
    """
    split_device_variable(value)
    return value


def split_device_variable(value: str) -> tuple[str, str]:
    """Split a canonical ``Device:Variable`` into its two parts, stripped.

    The one place the repo spells the rule: the first ``:`` separates the
    device from the variable (variable names may carry dots and spaces —
    ``U_ESP_JetXYZ:Position.Axis 3``), and neither part may be empty.

    Raises
    ------
    ValueError
        If the string has no ``:`` separator or an empty device/variable part.
    """
    device, sep, variable = value.partition(":")
    if not sep or not device.strip() or not variable.strip():
        raise ValueError(
            f"Target {value!r} must look like 'Device:Variable', e.g. "
            "'U_ESP_JetXYZ:Position.Axis 3'."
        )
    return device.strip(), variable.strip()


def _validate_optional_target(value: Optional[str]) -> Optional[str]:
    """Validate an optional ``Device:Variable`` string, passing ``None`` through.

    Parameters
    ----------
    value : str or None
        Candidate target string, or ``None`` when the field is unset.

    Returns
    -------
    str or None
        The validated string, or ``None`` unchanged.
    """
    return value if value is None else _validate_target(value)


class ScanVariable(SchemaModel):
    """A friendly name for one device variable you can scan.

    Points a human-readable name at the ``Device:Variable`` it moves, and
    says whether it is a plain setpoint or a motor with position readback.

    Notes
    -----
    Most scan variables are the simple case: the variable you *set* is also
    the variable that *measures* the result (a stage's ``Position.Axis N``, a
    steering-magnet ``Current``), so completion can be judged on the same
    name.  For those, leave ``confirm`` unset.

    Some devices split the two — you set one variable but a *different*
    variable reports the physical truth.  The production example is the EMQ
    triplet: the catalog's "EMQ1 Current" writes
    ``U_EMQTripletBipolar:Current_Limit.Ch1`` (a software limit), while the
    measured current is a separate variable.  GEECS binds its set-completion
    tolerance to the *written* variable, so such a set "confirms" against a
    value that is trivially correct and the real current is never checked.
    ``confirm`` names the measured variable so this split is at least
    **visible** in the config; enforcing it (a device whose ``set()``
    completes on the confirming variable) is a later engine milestone.  The
    match *tolerance* is a device fact and stays below the configs (the DB /
    gateway PV metadata), not here.
    """

    target: str = Field(
        description=(
            "The device variable this name moves, written as "
            "'Device:Variable', e.g. 'U_ESP_JetXYZ:Position.Axis 3'."
        )
    )
    kind: Literal["motor", "setpoint"] = Field(
        "setpoint",
        description=(
            "'setpoint' = write the value and wait for the device to accept "
            "it (the default). 'motor' = additionally poll the readback until "
            "the device reports it arrived — use for real positioners."
        ),
    )
    description: Optional[str] = Field(
        None,
        description=(
            "Free text for the people who edit this file: what the variable "
            "is for, units, anything the name does not say."
        ),
    )
    confirm: Optional[str] = Field(
        None,
        description=(
            "Optional 'Device:Variable' that *measures* the result when it "
            "differs from the variable being set — e.g. set a supply's "
            "current limit but confirm on its measured current. Leave unset "
            "when the set variable is also the readback (the common case). "
            "Declared but not yet enforced by the engine in v1."
        ),
    )

    _check_target = field_validator("target")(_validate_target)
    _check_confirm = field_validator("confirm")(_validate_optional_target)


class ScanVariables(VersionedSchemaModel):
    """The experiment's catalog of scannable variables, keyed by friendly name.

    Everything a scan's "Variable" dropdown offers comes from this file.
    Edit it to expose a new device knob under a readable name.

    Notes
    -----
    Replaces the legacy ``scan_devices.yaml``.  Entries default to
    ``kind: setpoint``.
    """

    tier: ClassVar[Tier] = "operator"

    variables: dict[str, ScanVariable] = Field(
        description=(
            "All scannable variables, keyed by the friendly name shown when "
            "setting up a scan."
        )
    )
