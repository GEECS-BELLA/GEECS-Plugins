"""Setups applied from a screen button: the experiment's ``setups/``, executed here.

One document, two executors: GeecsBluesky's ``apply_setup`` applies a setup
as a queue item, this module applies one for an operator. Both walk it with
GEECS-Schemas' ``flatten_setup`` and judge a ``check`` with
``setup_value_matches`` (a number within its tolerance). Every ``set`` is
one ``gates.put_role`` call (policy, allow, hazard, run lock, bounds,
journal) whose rows carry the run's id; a ``wait`` sleeps; a ``check``
reads Hare (an enum as its label, as the worker's signal reads it).

A run is pre-checked before its first step, so a foreseeable refusal never
leaves it half done: every ``set``'s device, grant, allow and bounds, every
``check``'s device and role, and one hazard confirm for the whole setup.
Then the steps run in order; the first refusal, mismatch or silent Hare
fails the run there, nothing is retried and the rest is skipped. A stop
lands between steps (a wait ends early; a put in flight completes). One
run per setup at a time; a device written by one run makes another run's
``set`` on it wait. On a per-axis device a step's ``variable`` names the
axis (its setpoint to set, that setpoint's readback to check, as the
worker's namespace has it) or ``<axis>.<role>``: GEECS-Schemas'
``split_step_variable``, the one grammar; a variable naming no role
exactly is matched ignoring case, and a ``set`` naming a setpoint device's
settable by its readback writes its setpoint (:func:`target`: the worker's
spelling, so one setup runs on both). A set waits as ``put_role``
waits. A run's devices are locked per ``set``, not
for the run: another run may write a device between this run's steps. The last
``RUNS_KEPT`` runs are kept in memory; the journal is the durable record.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from geecs_schemas import (
    OperatorPolicy,
    Role,
    Setup,
    SetupCheckStep,
    SetupCycleError,
    SetupNotFoundError,
    SetupSetStep,
    flatten_setup,
    setup_digest,
    setup_value_matches,
    split_step_variable,
    step_variable,
)
from geecs_schemas.setup import ConcreteSetupStep

from geecs_canopy.freshness import is_number, json_safe
from geecs_canopy.gates import (
    PutRequest,
    Refusal,
    Stop,
    bounds_refusal,
    check_lock,
    hazardous,
    put_role,
)
from geecs_canopy.module import DevicesUnavailable, Module, SetupsUnavailable
from geecs_canopy.native import Resolved

logger = logging.getLogger(__name__)
RUNS_KEPT = 100
_ENDED = ("done", "failed", "stopped")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class StepRun:
    """One step as it ran: what it does and to what, its state, and how it ended."""

    index: int
    step: ConcreteSetupStep
    role: Optional[str] = (
        None  # the role written or read (the variable, on a DB device)
    )
    axis: Optional[str] = None
    #: The run's confirm, carried by this step's put only when the pre-check
    #: found it a hazard step: a step that turns hazardous mid-run (a policy
    #: hazard added during a wait) is refused at its put, never covered by a
    #: confirm given to other steps.
    confirmed: bool = False
    state: str = "queued"  # queued | running | done | failed | stopped | skipped
    journal_id: Optional[int] = None
    code: Optional[str] = None
    detail: Optional[str] = None
    started: Optional[str] = None
    ended: Optional[str] = None

    def body(self) -> dict[str, Any]:
        """The run route's step: camelCase, ``None`` dropped."""
        s = self.step
        body = {"index": self.index, "do": s.do, "device": getattr(s, "device", None), "role": self.role, "axis": self.axis}  # fmt: skip
        body |= {"state": self.state, "journalId": self.journal_id, "code": self.code, "detail": self.detail}  # fmt: skip
        return {k: v for k, v in (body | {"startedAt": self.started, "endedAt": self.ended}).items() if v is not None}  # fmt: skip

    def end(
        self, state: str, code: str | None = None, detail: str | None = None
    ) -> None:
        """Close the step: its state, and on failure the code and why."""
        self.state, self.code, self.detail, self.ended = state, code, detail, _now()


@dataclass
class Run:
    """One run of a plan: who asked, its state, its steps."""

    id: str
    plan: str
    operator: str
    steps: list[StepRun]
    confirm: bool = False
    key_name: Optional[str] = None
    state: str = "queued"  # queued | running | done | failed | stopped
    started: str = field(default_factory=_now)
    ended: Optional[str] = None
    stop: asyncio.Event = field(default_factory=asyncio.Event)

    def body(self) -> dict[str, Any]:
        """The run route's answer."""
        body = {"id": self.id, "plan": self.plan, "operator": self.operator, "state": self.state}  # fmt: skip
        body |= {"startedAt": self.started, "steps": [s.body() for s in self.steps]}
        return body | ({"endedAt": self.ended} if self.ended else {})


def _bind_confirm(steps: list[StepRun], hazards: list[dict[str, Any]], confirm: bool, shown: tuple[str, str | None] | None) -> None:  # fmt: skip
    """Bind the run's confirm to what was shown, and to the hazard steps alone.

    ``shown`` (a setup's run from the route: its steps' digest now, the digest
    the operator was shown): a confirm without a digest is 428
    ``confirm_unbound``, a digest that is no longer the setup's (its steps and
    its hazard steps as judged now, :func:`confirm_digest`) 409
    ``setup_changed``. Each step then carries the confirm only when it is one
    of ``hazards``, so a put judged hazardous later is refused at the gate.
    """
    if shown is not None:
        now, given = shown
        if confirm and given is None:
            raise Refusal(428, "confirm_unbound", "a confirm must name the setup it confirms: send the digest the list gave")  # fmt: skip
        if given is not None and given != confirm_digest(now, hazards):
            raise Refusal(409, "setup_changed", "the setup or its hazard steps changed since it was shown: read it again and confirm anew")  # fmt: skip
    flagged = {h["index"] for h in hazards}
    for s in steps:
        s.confirmed = confirm and s.index in flagged


def confirm_digest(steps_digest: str, hazards: list[dict[str, Any]]) -> str:
    """What an operator confirms for a setup: its steps (``setup_digest``) and its hazard steps as the module judges them.

    The list gives it beside the hazard steps; a run's request sends it back
    and the module recomputes it before the first write. A setup edited, a
    hazard added to the operator policy, a device whose family changed: any
    of them changes it, so a confirm given to one version never covers another.
    """
    canonical = json.dumps({"steps": steps_digest, "hazards": hazards}, sort_keys=True, default=str)  # fmt: skip
    return hashlib.sha256(canonical.encode()).hexdigest()


__all__ = [
    "Executor",
    "confirm_digest",
    "Run",
    "StepRun",
    "named",
    "split_variable",
    "step_variable",
    "target",
]


def split_variable(device: Resolved, variable: str) -> tuple[str, str | None]:
    """``(role name, axis)`` of a step's ``variable`` on ``device`` (:func:`geecs_schemas.split_step_variable`)."""
    return split_step_variable(variable, axes=list(device.axes), roles=device.roles)


def named(device: Resolved, step: SetupSetStep | SetupCheckStep) -> tuple[Role | None, str | None]:  # fmt: skip
    """The role and axis the step's ``variable`` names on ``device``, before :func:`target` redirects a ``set``.

    An exact role name first; else the one role whose name equals it
    ignoring case (case only: the worker's other spellings, a GEECS
    variable's ``safe_name``, an axis or a device name in another case, are
    still no role here, a refusal).
    """
    roles = {r.name: r for r in device.roles}
    name, axis = split_variable(device, step.variable)
    role = roles.get(name)
    if role is None:
        folded = [r for r in device.roles if r.name.lower() == name.lower()]
        role = folded[0] if len(folded) == 1 else None
    return role, axis


def target(device: Resolved, step: SetupSetStep | SetupCheckStep) -> tuple[Role | None, str | None]:  # fmt: skip
    """The step's role and axis on ``device`` (``None``: no such role); a ``check`` on a bare axis reads the setpoint's readback.

    A ``set`` on a setpoint device's settable, which the registry and the
    worker name by its readback (``current``), writes the one setpoint that
    reads it back and is confirmed by a set tolerance (a ``setpoint`` with
    ``tolerance_by``, the registry's settable rule): ``current`` sets
    ``current_sp`` and a ``check`` on it still reads ``current``, as the
    worker's steps do. On a per-device role only: a per-axis device's set
    names its axis (the worker binds the bare axis), so ``m1.rbv`` stays a
    readback, as does any other (``output``): not writable, refused. A grant names the role written
    (``current_sp``); a policy hazard on either name asks (:meth:`Executor._hazards`).
    """
    role, axis = named(device, step)
    roles = {r.name: r for r in device.roles}
    if axis is not None and "." not in step.variable and role is not None and isinstance(step, SetupCheckStep):  # fmt: skip
        return roles.get(role.readback or ""), axis
    if (
        role is not None
        and axis is None
        and isinstance(step, SetupSetStep)
        and not role.writable
    ):
        setters = [r for r in device.roles if r.writable and r.type == "setpoint" and r.tolerance_by and r.readback == role.name]  # fmt: skip
        if len(setters) == 1:
            return setters[0], axis
    return role, axis


class Executor:
    """The module's runs: the setups at the module's reload cadence, the runs, the device locks."""

    def __init__(self, module: Module) -> None:
        self.module = module
        self.runs: OrderedDict[str, Run] = OrderedDict()
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tasks: set[asyncio.Task] = set()

    async def setups(self) -> dict[str, Setup]:
        """The module's setups; raise ``Refusal`` 503 while one does not validate."""
        try:
            return await self.module.setups()
        except SetupsUnavailable as exc:
            raise Refusal(503, "setups_unavailable", str(exc)) from exc

    async def _context(self) -> tuple[dict[str, Resolved], OperatorPolicy]:
        try:
            devices = await self.module.devices()
        except DevicesUnavailable as exc:
            raise Refusal(503, "devices_unavailable", str(exc)) from exc
        try:
            return devices, await self.module.policy()
        except (
            Exception
        ) as exc:  # unreadable, not YAML, not valid: every write is denied
            raise Refusal(
                403, "not_permitted", f"the policy is unreadable: {exc}"
            ) from exc

    def _flatten(self, setups: dict[str, Setup], name: str) -> list[ConcreteSetupStep]:
        return [step for step, _ in self._walk(setups, name)]

    def _walk(self, setups: dict[str, Setup], name: str) -> list[tuple[ConcreteSetupStep, str | None]]:  # fmt: skip
        """The setup's concrete steps with the setup each came from (``flatten_setup``); ``Refusal`` when it cannot be walked."""
        if name not in setups:
            raise Refusal(404, "not_found", f"no setup {name!r}")
        try:
            return flatten_setup(setups[name], setups=setups)
        except SetupNotFoundError as exc:
            raise Refusal(422, "not_found", f"no setup {exc.name!r}") from exc
        except SetupCycleError as exc:
            raise Refusal(422, "bad_plan", str(exc)) from exc

    async def listing(self) -> list[dict[str, Any]]:
        """Every setup: name, description, concrete step count, its hazard steps (``None`` while unknowable), its live run."""
        setups = await self.setups()
        try:
            devices, policy = await self._context()
        except Refusal:
            devices, policy = None, None
        out = []
        for name, setup in setups.items():
            try:
                walked = self._walk(setups, name)
            except Refusal as exc:
                out.append({"name": name, "description": setup.description, "steps": 0, "problem": exc.detail})  # fmt: skip
                continue
            steps = [step for step, _ in walked]
            hazards = None if devices is None else self._hazards(steps, devices, policy)
            digest = (
                None
                if hazards is None
                else confirm_digest(setup_digest(walked), hazards)
            )
            live = next((r.id for r in self.runs.values() if r.plan == name and r.state not in _ENDED), None)  # fmt: skip
            out.append({"name": name, "description": setup.description, "steps": len(steps), "hazardSteps": hazards, "digest": digest, "running": live})  # fmt: skip
        return out

    def _hazards(self, steps: list[ConcreteSetupStep], devices: dict[str, Resolved], policy: OperatorPolicy) -> list[dict[str, Any]]:  # fmt: skip
        """The ``set`` steps that need the hazard confirm: index, device, role, value."""
        found = []
        for i, step in enumerate(steps, 1):
            if isinstance(step, SetupSetStep) and (d := devices.get(step.device)):
                role, _ = target(d, step)
                said, _ = named(
                    d, step
                )  # a policy hazard on the readback the step names asks too
                if role is not None and (hazardous(policy, d, role) or (said is not None and policy.hazardous(d.name, d.family, said.name))):  # fmt: skip
                    found.append({"index": i, "device": d.name, "role": role.name, "value": step.value})  # fmt: skip
        return found

    async def _precheck(self, steps: list[StepRun], operator: str, confirm: bool, shown: tuple[str, str | None] | None = None) -> None:  # fmt: skip
        """Refuse before the first step what a step would be refused for; fill each step's role and axis.

        ``shown``: a setup's run from the route, ``(its steps' digest now, the
        digest the operator was shown)``. A confirm must name what it confirms
        (428 ``confirm_unbound`` without one), and a digest given must still be
        the setup's: its steps and its hazard steps as judged now (409
        ``setup_changed`` otherwise), so a hazard added or changed since the
        operator looked is never confirmed by an answer to an older question.
        """
        devices, policy = await self._context()
        for s in steps:
            step = s.step
            if not isinstance(step, (SetupSetStep, SetupCheckStep)):
                continue
            where = f"step {s.index} ({step.do} {step.device} {step.variable})"
            if (d := devices.get(step.device)) is None:
                raise Refusal(404, "not_found", f"{where}: no device {step.device!r}", (s.index,))  # fmt: skip
            role, s.axis = target(d, step)
            if role is None or not d.takes_axis(role, s.axis):
                why = f"names no role of {d.name}" + (f" (an axis of {list(d.axes)} first, but for its own shared roles)" if d.axes else "")  # fmt: skip
                raise Refusal(422, "bad_request", f"{where}: {why}", (s.index,))
            s.role = role.name
            if isinstance(step, SetupSetStep):
                await self._precheck_set(s, step, d, role, operator, policy)
        hazards = self._hazards([s.step for s in steps], devices, policy)
        _bind_confirm(steps, hazards, confirm, shown)
        if hazards and not confirm:
            listed = ", ".join(f"{h['index']} ({h['device']} {h['role']})" for h in hazards)  # fmt: skip
            raise Refusal(428, "confirm_required", f"the setup writes hazard roles: steps {listed}", tuple(h["index"] for h in hazards))  # fmt: skip

    async def _precheck_set(self, s: StepRun, step: SetupSetStep, d: Resolved, role: Role, operator: str, policy: OperatorPolicy) -> None:  # fmt: skip
        """A ``set``'s gates, as ``put_role`` will judge them: grant, allow, run lock, bounds."""
        where, at = f"step {s.index} (set {step.device} {step.variable})", (s.index,)
        if not policy.permits(operator, d.name, d.family, role.name):
            raise Refusal(403, "not_permitted", f"{where}: no grant lets {operator!r} write that", at)  # fmt: skip
        if role.name not in d.writable:
            raise Refusal(403, "not_allowed", f"{where}: {role.name!r} is not writable here", at)  # fmt: skip
        if role.locked:  # a run holding the device (a scan's camera) is foreseeable
            try:
                await check_lock(self.module, d, s.axis)
            except Stop as exc:
                raise Refusal(423, exc.code, f"{where}: {exc.detail}", at) from exc
        meta = await self.module.hare.describe(d.pv(role, s.axis, write=True))
        if refusal := bounds_refusal(d, role, step.value, meta):
            raise Refusal(422, refusal[0], f"{where}: {refusal[1]}", at)

    async def start(self, name: str, operator: str, confirm: bool = False, key_name: str | None = None, digest: str | None = None) -> Run:  # fmt: skip
        """Pre-check and start the setup ``name``; raise ``Refusal`` (nothing written) when it may not run.

        ``digest``: the list's for the setup as the operator saw it
        (:func:`confirm_digest`); required with ``confirm``, checked whenever given.
        """
        walked = self._walk(await self.setups(), name)
        steps = [step for step, _ in walked]
        return await self.submit(name, steps, operator, confirm, key_name, shown=(setup_digest(walked), digest))  # fmt: skip

    async def submit(self, name: str, steps: list[ConcreteSetupStep], operator: str, confirm: bool = False, key_name: str | None = None, shown: tuple[str, str | None] | None = None) -> Run:  # fmt: skip
        """Start a run of these steps under ``name`` (a setup's, or a synthesized one's, as a restore is)."""
        run = Run(uuid.uuid4().hex[:12], name, operator, [StepRun(i, s) for i, s in enumerate(steps, 1)], confirm, key_name)  # fmt: skip
        await self._precheck(run.steps, operator, confirm, shown)
        # no await from here to the insert: two starts of one plan cannot both pass
        if any(r.plan == name and r.state not in _ENDED for r in self.runs.values()):
            raise Refusal(409, "already_running", f"{name!r} is running")
        self.runs[run.id] = run
        while len(self.runs) > RUNS_KEPT:
            oldest = next((k for k, r in self.runs.items() if r.state in _ENDED), None)
            if oldest is None:
                break
            del self.runs[oldest]
        task = asyncio.create_task(self._execute(run))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return run

    def stop(self, run_id: str) -> Run | None:
        """Ask the run to stop between steps; the run, or ``None`` when unknown."""
        if (run := self.runs.get(run_id)) is not None:
            run.stop.set()
        return run

    async def _execute(self, run: Run) -> None:
        run.state = "running"
        try:
            for s in run.steps:
                if run.stop.is_set():
                    break
                s.state, s.started = "running", _now()
                if not await self._step(run, s):
                    break
        except Exception as exc:  # a bug must not leave the run "running" forever
            logger.exception("action run %s (%s) failed", run.id, run.plan)
            current = next((s for s in run.steps if s.state == "running"), None)
            if current is not None:
                current.end("failed", "internal", repr(exc))
        for s in run.steps:
            if s.state == "queued":
                s.state = "skipped"
        states = {s.state for s in run.steps}
        # a stop asked during the last step that completed it cut nothing short
        run.state = "failed" if "failed" in states else "stopped" if states & {"stopped", "skipped"} else "done"  # fmt: skip
        run.ended = _now()

    async def _step(self, run: Run, s: StepRun) -> bool:
        """Run one step; whether the run goes on."""
        step = s.step
        if isinstance(step, SetupSetStep):
            async with self._locks[step.device]:
                if run.stop.is_set():  # stopped while another run held the device
                    s.end("stopped")
                    return False
                req = PutRequest(step.device, s.role or step.variable, step.value, run.operator, s.axis, s.confirmed, run.key_name, run.id)  # fmt: skip
                outcome = await put_role(self.module, req)
            s.journal_id = outcome.entry.id
            if outcome.entry.outcome != "accepted":
                s.end("failed", outcome.entry.canopy_code, outcome.entry.detail)
                return False
            s.end("done", detail=outcome.entry.detail)
            return True
        if isinstance(step, SetupCheckStep):
            return await self._check(s, step)
        try:  # a wait: a stop ends it early
            await asyncio.wait_for(run.stop.wait(), step.seconds)
            s.end("stopped")
            return False
        except TimeoutError:
            s.end("done")
            return True

    async def _check(self, s: StepRun, step: SetupCheckStep) -> bool:
        hare = self.module.hare
        try:
            device = (await self.module.devices())[step.device]
            pv = device.pv({r.name: r for r in device.roles}[s.role or ""], s.axis)
        except (DevicesUnavailable, KeyError) as exc:
            s.end("failed", "not_found", f"{step.device} {step.variable}: {exc}")
            return False
        wire, meta = await asyncio.gather(hare.get(pv), hare.describe(pv))
        if not wire.get(
            "connected"
        ):  # Hare silent reads disconnected: the check cannot be judged
            s.end("failed", "unreachable", f"{pv} is not connected")
            return False
        actual, choices = wire.get("value"), meta.get("enumChoices") or []
        if is_number(actual) and choices and 0 <= actual < len(choices) and actual == int(actual):  # fmt: skip
            actual = choices[
                int(actual)
            ]  # an enum reads as its label, as the worker's signal does
        if not setup_value_matches(step.expected, actual, step.tolerance):
            s.end("failed", "check_failed", f"read {json_safe(actual)!r}, expected {step.expected!r}")  # fmt: skip
            return False
        s.end("done", detail=f"read {json_safe(actual)!r}")
        return True
