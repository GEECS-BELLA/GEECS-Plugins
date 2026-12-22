"""The rule: which of an experiment's PVs the appliance archives, and how.

The set is *derived* from the GEECS database by the CA gateway's own
served-set rule (:func:`geecs_core.db.served_set.served_variables`), so the
two cannot drift; onboarding's stuck-request check
(:func:`geecs_archiver.onboard.verify`, the appliance's never-connected
list) stays as the alarm.  Per enabled device:

* the **readback** PV of every served scalar variable — monitored
  (``get='yes'``) or settable.  The gateway subscribes every served
  variable, so a settable's readback follows the device whoever changed
  it; its ``:SP`` sees only writes made through the gateway, and a change
  made in a LabVIEW GUI reaches the archive through the readback alone;
* the **``:SP`` setpoint** of every settable scalar variable (they change
  only on puts and carry the operator's intent) — ``include_setpoints``;
* the device's **``connected`` status** PV — ``include_status``;

plus, under the same ``include_status``, the gateway's own ``heartbeat`` and
``devices_connected`` (:data:`~geecs_core.pv_naming.GATEWAY_ARCHIVED_STATUS`),
the gateway's **derived channels** — ``include_derived`` — and the
policy's explicit ``include`` PVs.  Never: the timestamp variables (the
intrinsic pair and any ``…timestamp``: pure disk burn), image / array
variables (not scalar CA data) and ``path``-typed long strings (the
appliance cannot type the gateway's char-array channels; pilot 2026-10-02).
The experiment's :class:`~geecs_schemas.ArchivePolicy` then removes its
``exclude`` globs and sets per-glob sampling.

A migrated device is disabled in the DB; the **registry pass**
(:mod:`geecs_archiver.native`) derives what native EPICS IOCs serve from
the configs repository.  Every candidate carries its ``source`` (``db`` |
``registry``); both passes meet in :func:`derive_candidates`, under the
same ``exclude`` globs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Literal

from geecs_core.db.served_set import served_variables
from geecs_core.db.variable_types import (
    TIMESTAMP_LADDER,
    VARTYPE_TO_DTYPE,
    effective_vartype,
    is_scalar_vartype,
)
from geecs_core.pv_naming import (
    DEVICE_STATUS_VARIABLE,
    GATEWAY_ARCHIVED_STATUS,
    GATEWAY_DEVICE,
    device_status_pv,
    gateway_status_pv,
    pv_name,
    setpoint_pv,
)
from geecs_schemas import (
    ArchivePolicy,
    DerivedChannels,
    FamilyFile,
    NativeDevices,
    PanelDevices,
    load_families,
)

if TYPE_CHECKING:
    from geecs_core.db.geecs_db import VariableMeta

    from geecs_archiver.native import RegistryPass

Kind = Literal["readback", "setpoint", "status", "derived", "include"]
#: Where a candidate came from: the DB pass (the gateway's PVs) or the
#: registry pass (a native IOC's records, :mod:`geecs_archiver.native`).
Source = Literal["db", "registry", "include"]


class PolicyError(ValueError):
    """The policy names a PV no server can answer, found only against the derived set."""


#: The intrinsic per-device timestamps the gateways subscribe (GEECS-Core's ladder).
TIMESTAMP_VARIABLES: frozenset[str] = frozenset(TIMESTAMP_LADDER)
#: Served dtypes the appliance cannot archive from this gateway.
UNARCHIVABLE_DTYPES: frozenset[str] = frozenset({"path"})


@dataclass(frozen=True, order=True)
class ArchiveCandidate:
    """One PV the rule wants archived, with where it came from."""

    pv: str
    device: str
    variable: str
    kind: Kind
    dtype: str
    source: Source = "db"


@dataclass(frozen=True)
class Sampling:
    """How one PV is sampled: the appliance's ``samplingperiod`` / ``samplingmethod``.

    Sent with every archive request as the appliance's *user-specified*
    sampling, which takes precedence over its policy file — so the overlay is
    the one table, and what it says is what the appliance does.
    """

    period: float
    method: str

    def request(self, pv: str) -> dict[str, str]:
        """The ``archivePV`` request body entry for *pv*."""
        return {
            "pv": pv,
            "samplingperiod": f"{self.period:g}",
            "samplingmethod": self.method,
        }


def is_timestamp_variable(name: str) -> bool:
    """Whether *name* is a timestamp variable: the intrinsic two, or any device's own ``…timestamp``.

    They advance every frame by design, so archiving them is pure disk burn
    (HTU's monitoring set carries three devices' plain ``timestamp`` beside the
    intrinsic pair).
    """
    lowered = name.lower()
    return lowered in TIMESTAMP_VARIABLES or lowered.endswith("timestamp")


def classify(row: Mapping[str, object]) -> str | None:
    """The served dtype of a DB variable row, or ``None`` when it is not scalar CA data."""
    effective = effective_vartype(
        row.get("variabletype"),  # type: ignore[arg-type]
        row.get("choices"),  # type: ignore[arg-type]
    )
    if not is_scalar_vartype(effective):
        return None
    return VARTYPE_TO_DTYPE.get(effective, "float")


def is_excluded(pv: str, policy: ArchivePolicy) -> bool:
    """Whether *pv* matches one of the policy's ``exclude`` globs (case-folded)."""
    lowered = pv.lower()
    return any(fnmatchcase(lowered, glob.lower()) for glob in policy.exclude)


def sampling_for(pv: str, policy: ArchivePolicy) -> Sampling:
    """The sampling for *pv*: the defaults, then every matching override in order (last wins per field)."""
    period = policy.default_sampling_period
    method = policy.default_sampling_method
    lowered = pv.lower()
    for override in policy.sampling_overrides:
        if not fnmatchcase(lowered, override.match.lower()):
            continue
        if override.sampling_period is not None:
            period = override.sampling_period
        if override.sampling_method is not None:
            method = override.sampling_method
    return Sampling(period=period, method=method)


def gateway_status_candidates(
    experiment: str, *, served: bool, policy: ArchivePolicy
) -> list[ArchiveCandidate]:
    """The gateway's own status PVs (:data:`~geecs_core.pv_naming.GATEWAY_ARCHIVED_STATUS`).

    Under ``include_status``, like the per-device ``connected`` PVs, and only
    when some device is *served*: the gateway learns its experiment prefix
    from its devices.
    """
    if not (served and policy.include_status):
        return []
    return [
        ArchiveCandidate(
            gateway_status_pv(experiment, name), GATEWAY_DEVICE, name, "status", "int"
        )
        for name in GATEWAY_ARCHIVED_STATUS
    ]


def derive_candidates(
    experiment: str,
    endpoints: Mapping[str, object],
    var_map: Mapping[str, Sequence[VariableMeta]],
    sub_map: Mapping[str, Iterable[str]],
    *,
    policy: ArchivePolicy,
    derived: DerivedChannels | None = None,
    native: Iterable[ArchiveCandidate] = (),
) -> list[ArchiveCandidate]:
    """Apply the rule to already-fetched DB data (the pure, network-free core).

    Parameters
    ----------
    experiment : str
        GEECS experiment name; the PV namespace prefix.
    endpoints : mapping
        ``{device: (host, port)}`` — the enabled devices
        (``GeecsDb.get_experiment_devices``).  Only the keys matter here.
    var_map : mapping
        ``{device: [row, ...]}`` with ``name``, ``settable``, ``variabletype``,
        ``choices`` per row (``GeecsDb.get_experiment_device_variables``).
    sub_map : mapping
        ``{device: [variable, ...]}`` of ``get='yes'`` variables
        (``GeecsDb.get_subscribed_variables``).
    policy : ArchivePolicy
        The experiment's overlay (defaults when it has none).
    derived : DerivedChannels, optional
        The gateway's derived-channel overlay.
    native : iterable of ArchiveCandidate, optional
        The registry pass's candidates (:mod:`geecs_archiver.native`), which
        the ``exclude`` globs filter like the DB's.  A PV both passes derive
        keeps the DB's record.

    Returns
    -------
    list of ArchiveCandidate
        Sorted by PV name, after the policy's ``exclude`` globs; the policy's
        explicit ``include`` PVs are appended regardless of the globs.
    """
    out: list[ArchiveCandidate] = []
    served = served_variables(var_map, sub_map, devices=sorted(endpoints))
    for device, variables in served.items():
        for sv in variables:
            name = sv.name
            dtype = classify(sv.row) or "float"  # never None: the set is scalar-only
            if is_timestamp_variable(name) or dtype in UNARCHIVABLE_DTYPES:
                continue
            readback = pv_name(experiment, device, name)
            out.append(ArchiveCandidate(readback, device, name, "readback", dtype))
            if sv.settable and policy.include_setpoints:
                out.append(
                    ArchiveCandidate(
                        setpoint_pv(readback), device, name, "setpoint", dtype
                    )
                )
        # The gateway serves a status PV only for a device that serves something.
        if policy.include_status:
            out.append(
                ArchiveCandidate(
                    device_status_pv(experiment, device),
                    device,
                    DEVICE_STATUS_VARIABLE,
                    "status",
                    "enum",
                )
            )
    out.extend(
        gateway_status_candidates(experiment, served=bool(served), policy=policy)
    )
    if derived is not None and policy.include_derived:
        for channel in derived.derived_channels:
            out.append(  # noqa: PERF401 — clearer as a loop
                ArchiveCandidate(
                    pv_name(*channel.pv_parts(experiment)),
                    channel.device,
                    channel.pv or channel.variable,
                    "derived",
                    "float",
                )
            )
    return apply_policy(out, native, policy)


def apply_policy(
    db: Iterable[ArchiveCandidate],
    native: Iterable[ArchiveCandidate],
    policy: ArchivePolicy,
) -> list[ArchiveCandidate]:
    """Where the passes meet: the ``exclude`` globs on both, the DB's record of a PV both derive, the ``include`` PVs.

    An ``include`` PV in the gateway's spelling (all lowercase) is the
    gateway's (``source="db"``); one in a native record's case is its IOC's
    (``source="include"``). A cased entry under a device the DB pass derived
    is refused (:class:`PolicyError`): the gateway serves every name
    lowercase, so ``undulator:u_s1h:Current`` would never connect. Without
    the DB pass (``--no-db``) that check has nothing to compare with.
    """
    db = list(db)
    gateway_devices = {_device_prefix(c.pv) for c in db}
    kept = {c.pv: c for c in db if not is_excluded(c.pv, policy)}
    for candidate in native:
        if not is_excluded(candidate.pv, policy):
            kept.setdefault(candidate.pv, candidate)
    for pv in policy.include:
        gateway_spelled = pv.removesuffix(":SP") == pv.removesuffix(":SP").lower()
        if not gateway_spelled and _device_prefix(pv) in gateway_devices:
            raise PolicyError(
                f"include entry {pv!r} is cased, but its device is the gateway's, "
                f"which serves every name lowercase: write {pv.lower()!r}"
            )
        source: Source = "db" if gateway_spelled else "include"
        kept.setdefault(pv, ArchiveCandidate(pv, "", "", "include", "unknown", source))
    return sorted(kept.values())


def _device_prefix(pv: str) -> str:
    """``<experiment>:<device>``, lowercase: the part of a PV both servers spell the same."""
    return ":".join(pv.split(":")[:2]).lower()


@dataclass(frozen=True)
class ArchiveSet:
    """The derived set, and the registry pass's report (conflicts, skipped devices)."""

    candidates: list[ArchiveCandidate]
    registry: RegistryPass

    def by_source(self, source: Source) -> list[ArchiveCandidate]:
        """The candidates one pass derived."""
        return [c for c in self.candidates if c.source == source]


def build_archive_set(
    experiment: str,
    *,
    policy: ArchivePolicy,
    derived: DerivedChannels | None = None,
    registry: NativeDevices | None = None,
    panels: PanelDevices | None = None,
    families: Mapping[str, FamilyFile] | None = None,
    use_db: bool = True,
    enabled_only: bool = True,
) -> ArchiveSet:
    """Derive the experiment's archive set: the DB pass live from the GEECS database, then the registry pass.

    ``use_db=False`` reads no database (``geecs-archiver list --no-db``): the
    registry pass alone, unchecked against the DB roster, and none of the
    gateway's PVs.
    """
    from geecs_archiver.native import derive_native_candidates  # it imports this module

    endpoints: Mapping[str, object] = {}
    var_map: Mapping[str, Sequence[VariableMeta]] = {}
    sub_map: Mapping[str, Iterable[str]] = {}
    if use_db:
        from geecs_core.db.geecs_db import (
            GeecsDb,
        )  # lazy: the DB client needs lab access

        endpoints = GeecsDb.get_experiment_devices(
            experiment, enabled_only=enabled_only
        )
        var_map = GeecsDb.get_experiment_device_variables(
            experiment, enabled_only=enabled_only
        )
        sub_map = GeecsDb.get_subscribed_variables(
            experiment, enabled_only=enabled_only
        )
    native = derive_native_candidates(
        experiment,
        registry if registry is not None else NativeDevices(),
        panels if panels is not None else PanelDevices(),
        policy=policy,
        db_devices=list(endpoints) if use_db else None,
        families=families if families is not None else load_families(),
    )
    candidates = derive_candidates(
        experiment,
        endpoints,
        var_map,
        sub_map,
        policy=policy,
        derived=derived if use_db else None,
        native=native.candidates,
    )
    return ArchiveSet(candidates, native)
