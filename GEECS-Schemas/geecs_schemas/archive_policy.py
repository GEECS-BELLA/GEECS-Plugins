"""ArchivePolicy — the per-experiment curation overlay for the Archiver Appliance.

The archive set itself is *derived*: ``geecs-archiver onboard`` enumerates the
readback of every variable the CA gateway serves (monitored ``get='yes'``
and settable alike), the settable variables' ``:SP`` setpoints, every
device's ``connected`` status PV and the gateway's derived channels from the
GEECS database, exactly as the CA gateway serves them.  This document is
the small, optional, committed set of *exceptions*: PV globs to leave out,
PVs to add, sampling for the few PVs that need a rate other than the
default, and the switches for the three optional classes.

It lives in the configs repository beside the gateway's own overlay::

    scanner_configs/experiments/<Experiment>/archiver/archive_policy.yaml

An absent file means "the defaults": everything the rule derives, sampled
every second on change.  This file — not the appliance's own store — is the
configuration of record together with the rule: ``onboard`` re-applies it
idempotently, so a PV someone archives by hand from the appliance's UI is
paused on the next run unless it is listed in ``include``.
"""

from __future__ import annotations

import re

from typing import ClassVar, Literal

from pydantic import Field, field_validator, model_validator
from pydantic.config import JsonDict

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel

SamplingMethod = Literal["MONITOR", "SCAN"]

#: Where this overlay lives inside the configs repository, per experiment:
#: ``scanner_configs/experiments/<Experiment>/archiver/archive_policy.yaml``.
ARCHIVER_CONFIG_FOLDER = "archiver"
ARCHIVE_POLICY_FILENAME = "archive_policy.yaml"

#: The characters an EPICS record name (with a field) may carry.
_RECORD_NAME = re.compile(r"[A-Za-z0-9_\-+:\[\]<>;.]+")

#: The archive set's membership rules (the include and exclude lists and the
#: three derived-rule switches) are the maintainer's: they decide what the
#: facility records at all. The sampling settings are the operator's.
_MAINTAINER: JsonDict = {"tier": "maintainer"}


class SamplingOverride(SchemaModel):
    """A sampling rule for the PVs matching one glob.

    Globs are ``fnmatch`` patterns over the full, lowercase PV name
    (``undulator:u_vacuumgauge:*``).  The last matching override wins per
    field.  At least one of ``sampling_period`` or ``sampling_method`` must be
    given.  The values are sent to the appliance with the archive request
    (its "user-specified sampling"), so what this file says is what the
    appliance does — there is no second table of named policies to agree with.
    """

    match: str = Field(
        ...,
        min_length=1,
        description="fnmatch glob over the full lowercase PV name.",
    )
    sampling_period: float | None = Field(
        default=None,
        gt=0,
        description="Sampling period in seconds (the appliance's samplingperiod).",
    )
    sampling_method: SamplingMethod | None = Field(
        default=None,
        description=(
            "MONITOR (store every change the appliance is sent; the period only "
            "sizes its buffer) or SCAN (store the latest value once per period)."
        ),
    )

    @model_validator(mode="after")
    def _at_least_one_setting(self) -> "SamplingOverride":
        if self.sampling_period is None and self.sampling_method is None:
            raise ValueError(
                f"sampling override {self.match!r} sets nothing: give sampling_period "
                "or sampling_method"
            )
        return self


class ArchivePolicy(VersionedSchemaModel):
    """The experiment's archive-set exceptions and sampling defaults."""

    tier: ClassVar[Tier] = "operator"

    exclude: list[str] = Field(
        default_factory=list,
        json_schema_extra=_MAINTAINER,
        description=(
            "fnmatch globs over full lowercase PV names that the derived rule "
            "would include but this experiment does not archive."
        ),
    )
    include: list[str] = Field(
        default_factory=list,
        json_schema_extra=_MAINTAINER,
        description=(
            "Full PV names to archive beyond what the rule derives: a gateway "
            "diagnostic such as 'undulator:cagateway:uptime', or a record of a "
            "native IOC no registry describes, such as a live analysis's "
            "'undulator:bcaveict_charge:charge_pC_RBV'. "
            "Listed PVs are never paused by onboarding; 'exclude' does not apply "
            "to them."
        ),
    )

    @field_validator("include")
    @classmethod
    def _include_is_spelled_as_served(cls, pvs: list[str]) -> list[str]:
        """An entry is a PV as some server spells it, under a lowercase prefix.

        Every entry carries only EPICS record-name characters (no space). Two
        spellings: the CA gateway's (lowercase components joined by ':', an
        optional ':SP' suffix; in this spelling a lowercase ':sp' is refused,
        the gateway never serves it), and a native IOC record's (its
        experiment and device components lowercase, as
        ``native_device_prefix`` makes them, then the record's own case, where
        a ':sp' may be the record's: ``undulator:bcaveict_charge:charge_pC_RBV``).
        A GEECS-cased name (``Undulator:U_S1H:Current``) is neither. Whether a
        cased entry names a gateway device (``undulator:u_s1h:Current``) only
        the archiver can tell, against the derived set.
        """
        for pv in pvs:
            body = pv[: -len(":SP")] if pv.endswith(":SP") else pv
            parts = body.split(":")
            if _RECORD_NAME.fullmatch(pv) is None:
                ok = False
            elif body == body.lower():
                ok = len(parts) >= 2 and all(parts) and not body.endswith(":sp")
            else:
                ok = (
                    len(parts) >= 3
                    and all(parts)
                    and parts[0] == parts[0].lower()
                    and parts[1] == parts[1].lower()
                )
            if not ok:
                raise ValueError(
                    f"include entry {pv!r} is not a served PV name: lowercase components "
                    "joined by ':' (an optional ':SP' suffix), e.g. "
                    "'undulator:u_s1h:current:SP', or a native record under a lowercase "
                    "<experiment>:<device>: prefix, e.g. "
                    "'undulator:bcaveict_charge:charge_pC_RBV'"
                )
        return pvs

    include_setpoints: bool = Field(
        default=True,
        json_schema_extra=_MAINTAINER,
        description=(
            "Archive the ':SP' setpoint PV of every settable variable. They "
            "change only on puts and carry the operator's intent and the "
            "refused-write alarm history."
        ),
    )
    include_status: bool = Field(
        default=True,
        json_schema_extra=_MAINTAINER,
        description=(
            "Archive every device's 'connected' status PV (state changes only) "
            "and the gateway's own heartbeat and devices_connected."
        ),
    )
    include_derived: bool = Field(
        default=True,
        json_schema_extra=_MAINTAINER,
        description=(
            "Archive the gateway's derived channels declared in the experiment's "
            "gateway/derived_channels.yaml."
        ),
    )
    default_sampling_period: float = Field(
        default=1.0,
        gt=0,
        description="Sampling period (seconds) for PVs no override matches.",
    )
    default_sampling_method: SamplingMethod = Field(
        default="MONITOR",
        description="Sampling method for PVs no override matches.",
    )
    sampling_overrides: list[SamplingOverride] = Field(
        default_factory=list,
        description="Per-glob sampling rules; the last matching entry wins per field.",
    )
