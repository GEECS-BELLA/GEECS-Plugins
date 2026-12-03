"""Declarative configuration for the GEECS → EPICS CA gateway.

The gateway is driven entirely by a :class:`GatewayConfig`.  Production
configs are generated from the GEECS experiment database
(:meth:`GatewayConfig.from_geecs_experiment`, pulling per-variable
units/limits/dtype); hand-built configs remain possible (see ``demo.py``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field, field_validator

from geecs_core.db.alarms import AlarmLimits
from .derived import DerivedChannelSpec
from geecs_core.pv_naming import normalize_component as normalize_pv_component

logger = logging.getLogger(__name__)

# The DB type rule lives in GEECS-Core (moved 2026-09-09, 0.20.3 / GEECS-Core 0.5.0): one home for
# the gateway, the PVA gateway and GeecsBluesky.  The private aliases keep this
# module's call sites and `audit.py` unchanged.
from geecs_core.db.variable_types import (  # noqa: E402
    DType,
    SKIP_VARTYPES as _SKIP_VARTYPES,
    VARTYPE_TO_DTYPE as _VARTYPE_TO_DTYPE,
    effective_vartype,
    enum_choices,
)

# EPICS DBR_STRING (the .DESC field's type) caps at 40 characters. A longer
# description is truncated by CA clients, so we clip it at the source with a
# warning rather than silently shipping something that displays wrong.
_MAX_DESC_LENGTH = 40


def _positive(value: Any) -> bool:
    """Whether a DB tolerance is set: a number above zero (``0``/NULL is none)."""
    try:
        return value is not None and float(value) > 0
    except (TypeError, ValueError):
        return False


class VariableSpec(BaseModel):
    """One GEECS variable exposed as EPICS PV(s).

    A readback PV (``prefix:suffix``) is always created.  When ``settable`` is
    true, a companion setpoint PV (``prefix:suffix:SP``) is created whose CA puts
    are forwarded to the device over UDP.
    """

    geecs_var: str
    pv: str | None = None
    dtype: DType = "float"
    settable: bool = False
    egu: str = ""
    precision: int = 3
    lo: float | None = None
    hi: float | None = None
    choices: list[str] = Field(default_factory=list)  # ordered options for enum
    deadband: float = 0.0  # float monitor deadband; only post when |Δ| > deadband
    # Whether a set converges: the DB gives the variable a positive
    # tolerance, so the device answers a set only once the move settled and
    # the gateway waits the long set ceiling for that reply. Every other set
    # is applied and answered at once, and waits the plain ceiling.
    converges: bool = False
    # Float archive deadband (the EPICS ADEL): a change is flagged DBE_LOG —
    # what the Archiver Appliance subscribes to — only when it moves more than
    # this from the last archived value. None: every change is archived.
    # Live (DBE_VALUE) clients see every change either way. From the DB's
    # `archive_deadband` column (PV_CONTRACT.md §4).
    archive_deadband: float | None = None
    alarm_limits: AlarmLimits | None = None
    # One-line human description for the PV's .DESC field (Phoebus/archiver
    # label). Stable *identity* only — not a change log; time-varying
    # provenance belongs in git-tracked config or the elog, never here (a
    # .DESC edit leaves no history). Clipped to 40 chars (EPICS DBR_STRING).
    description: str = ""

    @field_validator("description")
    @classmethod
    def _clip_description(cls, value: str) -> str:
        """Clip an over-long description to the EPICS DBR_STRING limit."""
        if len(value) > _MAX_DESC_LENGTH:
            logger.warning(
                "description %r exceeds %d chars (EPICS .DESC limit) — clipping",
                value,
                _MAX_DESC_LENGTH,
            )
            return value[:_MAX_DESC_LENGTH]
        return value

    @property
    def pv_suffix(self) -> str:
        """PV component for this variable (explicit ``pv`` or GEECS var), normalized."""
        raw = self.pv if self.pv is not None else self.geecs_var
        return normalize_pv_component(raw)


class DeviceSpec(BaseModel):
    """One GEECS device: connection endpoint plus the variables to expose."""

    name: str
    host: str
    port: int
    prefix: str | None = None
    experiment: str | None = None
    variables: list[VariableSpec] = Field(default_factory=list)
    # Ordered ladder of GEECS variables to use as the PV wall-clock timestamp.
    # Both are subscribed on every device: `acq_timestamp` (true shot time, only
    # on triggered devices) is preferred, falling back to `systimestamp`
    # (LabVIEW epoch, present on every device). Non-triggered devices simply lack
    # acq_timestamp and use systimestamp.
    timestamp_vars: list[str] = Field(
        default_factory=lambda: ["acq_timestamp", "systimestamp"]
    )

    @property
    def pv_prefix(self) -> str:
        """EPICS PV prefix for this device (explicit ``prefix`` or device name)."""
        return self.prefix if self.prefix is not None else self.name

    def pv_name_for(self, var: VariableSpec) -> str:
        """Full PV name for ``var``: ``[Experiment:]Device:Variable``.

        Each namespace component is normalized to the CA-safe character set; the
        variable suffix is already normalized by :attr:`VariableSpec.pv_suffix`.
        """
        parts: list[str] = []
        if self.experiment:
            parts.append(normalize_pv_component(self.experiment))
        parts.append(normalize_pv_component(self.pv_prefix))
        parts.append(var.pv_suffix)
        return ":".join(parts)

    @classmethod
    def from_db_metadata(
        cls,
        name: str,
        host: str,
        port: int,
        variables_metadata: Sequence[Mapping[str, Any]],
        *,
        dtypes: dict[str, DType] | None = None,
        prefix: str | None = None,
        experiment: str | None = None,
    ) -> "DeviceSpec":
        """Build a spec from already-fetched GEECS DB variable metadata.

        Pure and network-free: it maps the rows it is given (already down-
        selected to the served set by
        :func:`geecs_core.db.served_set.served_variables`) onto
        :class:`VariableSpec` fields (units → ``egu``, min/max → ``lo``/``hi``,
        ``set`` → ``settable``).  Every row given is served.

        Parameters
        ----------
        name : str
            GEECS device name (also the default PV prefix).
        host, port : str, int
            Device endpoint, as returned by ``GeecsDb.find_device``.
        variables_metadata : list of dict
            Rows with keys ``name``, ``units``, ``min``, ``max``, ``settable``.
        dtypes : dict, optional
            Explicit per-variable dtype overrides.  Without one, the dtype
            comes from the row's ``variabletype`` and ``choices``
            (:func:`~geecs_core.db.variable_types.effective_vartype`, then
            ``VARTYPE_TO_DTYPE``), falling back to ``"float"`` for an unknown
            type.
        prefix : str, optional
            Override the PV prefix (defaults to ``name``).

        Returns
        -------
        DeviceSpec
        """
        dtypes = dtypes or {}
        specs: list[VariableSpec] = []
        seen: set[str] = set()
        for meta in variables_metadata:
            var_name = meta["name"]
            if var_name in seen:  # DB can list a variable more than once
                continue
            seen.add(var_name)

            override = dtypes.get(var_name)
            raw_choices = (meta.get("choices") or "").strip()

            effective = effective_vartype(meta.get("variabletype"), raw_choices)

            if override is None and effective in _SKIP_VARTYPES:
                logger.debug(
                    "%s: skipping %r (type=%s — not scalar CA data)",
                    name,
                    var_name,
                    effective,
                )
                continue
            dtype: DType = override or _VARTYPE_TO_DTYPE.get(effective, "float")

            choices: list[str] = []
            if dtype == "enum":
                # not CA-representable (DBR_ENUM's limits) → fall back to a string PV
                if (served := enum_choices(raw_choices)) is None:
                    logger.debug(
                        "%s: %r enum not CA-representable (%r) → string",
                        name,
                        var_name,
                        raw_choices[:80],
                    )
                    dtype = "string"
                else:
                    choices = served

            specs.append(
                VariableSpec(
                    geecs_var=var_name,
                    dtype=dtype,
                    settable=bool(meta.get("settable", False)),
                    egu=meta.get("units") or "",
                    lo=meta.get("min"),
                    hi=meta.get("max"),
                    choices=choices,
                    # Present only once the DB SELECT exposes a description
                    # column (see CHANGELOG / design note — a deliberate
                    # on-network follow-up); absent today → "" and inert.
                    description=meta.get("description") or "",
                    # Deadband stays 0.0 — the DB "tolerance" is a *set
                    # convergence* criterion, NOT a monitor deadband; wiring
                    # it here froze sub-tolerance motion out of readbacks
                    # (shipped bug; see CLAUDE.md quirks).
                    deadband=0.0,
                    converges=_positive(meta.get("tolerance")),
                    # The archive-only deadband has its own DB column; it
                    # never touches what live clients and scans see.
                    archive_deadband=meta.get("archive_deadband"),
                )
            )
        return cls(
            name=name,
            host=host,
            port=port,
            prefix=prefix,
            experiment=experiment,
            variables=specs,
        )


class GatewayConfig(BaseModel):
    """Top-level gateway configuration: the set of devices to serve."""

    devices: list[DeviceSpec] = Field(default_factory=list)
    derived_channels: list[DerivedChannelSpec] = Field(default_factory=list)

    @classmethod
    def from_geecs_experiment(
        cls,
        experiment: str,
        *,
        subscribed_only: bool = True,
        enabled_only: bool = True,
        include_settable: bool = True,
    ) -> "GatewayConfig":
        """Build a config for a whole experiment from the GEECS database.

        Enumerates the experiment's devices (``enabled_only`` skips devices whose
        ``expt_device.enabled`` is not ``"yes"``), and builds a
        :class:`DeviceSpec` for each from its served rows via
        :meth:`DeviceSpec.from_db_metadata`, tagged with ``experiment`` as the
        PV namespace prefix.  Devices that fail to
        resolve are logged and skipped rather than aborting the whole config.

        With ``subscribed_only`` (default), only the per-shot monitoring subset is
        exposed: each device is limited to its ``get='yes'`` variables from
        ``expt_device_variable`` — a far smaller, sensible set than every
        device-type variable.  Set it false to expose every variable.

        ``include_settable`` (default true) additionally exposes each device's
        settable variables even in subscribed mode: the get-list is the
        *monitoring* subset, but settable variables are the device's *control
        surface* (camera ``save`` / ``localsavingpath``, magnet setpoints, …)
        and CA clients need their ``:SP`` PVs for writes regardless of what is
        monitored per shot.  A device with *zero* ``get='yes'`` variables still
        gets its control surface (an empty monitoring list is not "no PVs").
        The rule is :func:`geecs_core.db.served_set.served_variables`, shared
        with the archiver and the Bluesky namespace.

        Everything comes from three batched queries (endpoints, variable
        metadata, get-list) rather than per-device lookups — whole-experiment
        startup cost is constant in the number of devices.

        This is the live-from-DB path (the DB is the source of truth); further
        curation belongs in a separate overlay applied on top, not here.

        Parameters
        ----------
        experiment : str
            GEECS experiment name (e.g. ``"Undulator"``); also the PV prefix.
        subscribed_only : bool
            Limit each device to its ``get='yes'`` variables (default true).
        enabled_only : bool
            Skip devices not enabled in the experiment (default true).
        include_settable : bool
            Also expose settable (control) variables in subscribed mode
            (default true).

        Returns
        -------
        GatewayConfig
        """
        from geecs_core.db.geecs_db import GeecsDb
        from geecs_core.db.served_set import served_variables

        endpoints = GeecsDb.get_experiment_devices(
            experiment, enabled_only=enabled_only
        )
        var_map = GeecsDb.get_experiment_device_variables(
            experiment, enabled_only=enabled_only
        )
        alarm_map = GeecsDb.get_ca_alarm_limits(experiment)
        sub_map: dict[str, list[str]] | None = None
        if subscribed_only:
            sub_map = GeecsDb.get_subscribed_variables(
                experiment, enabled_only=enabled_only
            )
            for name in sub_map.keys() - endpoints.keys():
                logger.warning(
                    "from_geecs_experiment: %s has get='yes' variables but no "
                    "device-table endpoint — skipping",
                    name,
                )

        devices: list[DeviceSpec] = []
        for name, (host, port) in endpoints.items():  # the endpoint filter
            try:
                served = served_variables(
                    {name: var_map.get(name, [])},
                    sub_map,
                    include_settable=include_settable,
                )
                rows = [sv.row for sv in served.get(name, ())]
                if not rows:
                    logger.debug(
                        "from_geecs_experiment: %s exposes no variables — skipping",
                        name,
                    )
                    continue
                spec = DeviceSpec.from_db_metadata(
                    name, host, port, rows, experiment=experiment
                )
            except Exception:  # noqa: BLE001 — skip an unbuildable device
                logger.warning(
                    "from_geecs_experiment: skipping %s (could not build spec)",
                    name,
                    exc_info=True,
                )
                continue
            for var in spec.variables:
                alarm_limits = alarm_map.get((name, var.geecs_var))
                if alarm_limits is None:
                    continue
                if var.dtype not in ("float", "int"):
                    logger.warning(
                        "from_geecs_experiment: ignoring alarm limits for "
                        "%s/%s because dtype=%s is not numeric",
                        name,
                        var.geecs_var,
                        var.dtype,
                    )
                    continue
                var.alarm_limits = alarm_limits
            devices.append(spec)
        served = {(dev.name, var.geecs_var) for dev in devices for var in dev.variables}
        for device, variable in sorted(set(alarm_map) - served):
            logger.warning(
                "from_geecs_experiment: ignoring alarm limits for %s/%s because "
                "that variable is not served by the gateway",
                device,
                variable,
            )
        logger.info(
            "from_geecs_experiment(%s): built %d/%d device spec(s)",
            experiment,
            len(devices),
            len(endpoints),
        )
        return cls(devices=devices)
