"""The action executor: each test pins one rule of a run (lane X's brief)."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
import yaml

from geecs_schemas import SetupSetStep

from geecs_canopy.actions import target
from geecs_canopy.testing import live, make_env

SP, RB = "bench:ps1:current:SP", "bench:ps1:current"
SET = {"do": "set", "device": "ps1", "variable": "current_sp", "value": 1.0}


@pytest.fixture
def env(tmp_path):
    env = make_env(tmp_path)
    env.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=env.app), base_url="http://t")  # fmt: skip
    env.hare.meta[SP] = {"controlLow": 0.0, "controlHigh": 5.0}
    env.hare.meta["test:mot1:m1.VAL"] = {"controlLow": -10.0, "controlHigh": 10.0}
    return env


def library(env, **setups):
    """Write one setup file per name (``setups/<name>.yaml``)."""
    folder = env.folder / "setups"
    folder.mkdir(exist_ok=True)
    for name, steps in setups.items():
        doc = {"name": name, "steps": steps, "description": f"{name} setup"}
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(doc))


async def run(env, name, **body):
    return await env.client.post(f"/v1/actions/{name}/run", json={"operator": "ann", **body})  # fmt: skip


async def ended(env, run_id):
    for _ in range(500):
        body = (await env.client.get(f"/v1/actions/runs/{run_id}")).json()
        if body["state"] in ("done", "failed", "stopped"):
            return body
        await asyncio.sleep(0.01)
    raise AssertionError(f"run {run_id} never ended: {body}")


async def test_a_run_writes_through_the_gate_and_its_rows_carry_its_id(env):
    env.hare.values[RB] = live(1.0)
    env.hare.values["test:mot1:m1.RBV"] = live(2.0)
    move = {"do": "set", "device": "Mot1", "variable": "m1", "value": 2.0}
    check = {"do": "check", "device": "ps1", "variable": "current", "expected": 1}
    at = {"do": "check", "device": "Mot1", "variable": "m1", "expected": 2}
    library(env, park=[SET, move, {"do": "wait", "seconds": 0.01}, check, at])
    started = await run(env, "park")
    assert started.status_code == 202, started.json()
    body = await ended(env, started.json()["runId"])
    assert body["state"] == "done", body
    assert [(s["do"], s.get("role"), s.get("axis")) for s in body["steps"]][:2] == [("set", "current_sp", None), ("set", "val", "m1")]  # fmt: skip
    assert [p[:2] for p in env.hare.puts] == [(SP, 1.0), ("test:mot1:m1.VAL", 2.0)]
    rows = (await env.client.get("/v1/journal")).json()
    assert len(rows) == 4 and {r["run"] for r in rows} == {body["id"]}


async def test_the_precheck_refuses_before_any_journal_row(env):
    library(env, bad=[SET, {**SET, "device": "ghost"}], high=[{**SET, "value": 9.0}])
    refused = await run(env, "bad")
    assert (refused.status_code, refused.json()["code"], refused.json()["steps"]) == (404, "not_found", [2])  # fmt: skip
    assert (await run(env, "high")).json()["code"] == "out_of_bounds"
    assert (await run(env, "bad", operator="bob")).json()["code"] == "not_permitted"
    assert env.hare.puts == [] and (await env.client.get("/v1/journal")).json() == []


async def test_a_failed_check_stops_the_run_with_the_value_read(env):
    env.hare.values[RB] = live(0.5)
    check = {"do": "check", "device": "ps1", "variable": "current", "expected": 1}
    library(env, verify=[check, SET])
    body = await ended(env, (await run(env, "verify")).json()["runId"])
    assert body["state"] == "failed"
    assert (body["steps"][0]["code"], body["steps"][1]["state"]) == ("check_failed", "skipped")  # fmt: skip
    assert "0.5" in body["steps"][0]["detail"] and env.hare.puts == []


async def test_a_stop_lands_between_steps_and_one_plan_runs_once(env):
    library(env, slow=[{"do": "wait", "seconds": 5}, SET])
    run_id = (await run(env, "slow")).json()["runId"]
    again = await run(env, "slow")
    assert (again.status_code, again.json()["code"]) == (409, "already_running")
    await env.client.post(f"/v1/actions/runs/{run_id}/stop")
    body = await ended(env, run_id)
    assert body["state"] == "stopped" and [s["state"] for s in body["steps"]] == ["stopped", "skipped"]  # fmt: skip
    assert env.hare.puts == []


async def test_a_device_written_by_one_run_makes_another_wait(env):
    gate, order, put = asyncio.Event(), [], env.hare.put

    async def held(pv, value, *, wait, timeout):
        order.append(("start", value))
        if value == 1.0:
            await gate.wait()
        await put(pv, value, wait=wait, timeout=timeout)
        order.append(("end", value))

    env.hare.put = held
    library(env, one=[SET], two=[{**SET, "value": 2.0}])
    first = (await run(env, "one")).json()["runId"]
    await asyncio.sleep(0.05)
    second = (await run(env, "two")).json()["runId"]
    await asyncio.sleep(0.05)
    assert order == [("start", 1.0)]  # the second run's set waits for the device
    gate.set()
    await ended(env, first), await ended(env, second)
    assert order == [("start", 1.0), ("end", 1.0), ("start", 2.0), ("end", 2.0)]


async def test_a_hazard_role_anywhere_needs_the_confirm_once(env):
    policy = yaml.safe_load((env.folder / "operator_policy.yaml").read_text())
    policy["hazards"] = [{"devices": ["ps1"], "roles": ["current_sp"]}]
    (env.folder / "operator_policy.yaml").write_text(yaml.safe_dump(policy))
    library(env, twice=[SET, {**SET, "value": 2.0}])
    refused = await run(env, "twice")
    assert (refused.status_code, refused.json()["steps"]) == (428, [1, 2])
    listed = (await env.client.get("/v1/actions")).json()["plans"][0]
    assert [h["index"] for h in listed["hazardSteps"]] == [1, 2]
    started = await run(env, "twice", confirm=True, digest=listed["digest"])
    body = await ended(env, started.json()["runId"])
    assert body["state"] == "done" and len(env.hare.puts) == 2


def _hazard_on_ps1(env):
    policy = yaml.safe_load((env.folder / "operator_policy.yaml").read_text())
    policy["hazards"] = [{"devices": ["ps1"], "roles": ["current_sp"]}]
    (env.folder / "operator_policy.yaml").write_text(yaml.safe_dump(policy))


async def _listed(env, name):
    return next(p for p in (await env.client.get("/v1/actions")).json()["plans"] if p["name"] == name)  # fmt: skip


async def test_a_confirm_must_name_the_setup_it_confirms(env):
    """A bare confirm would cover whatever the setup holds when it runs: refused, nothing written."""
    _hazard_on_ps1(env)
    library(env, one=[SET])
    refused = await run(env, "one", confirm=True)
    assert (refused.status_code, refused.json()["code"]) == (428, "confirm_unbound")
    assert env.hare.puts == []


@pytest.mark.parametrize(
    "change",
    [
        "a hazard step added",  # the reviewer's reproduction on #1647
        "a hazard value changed",
        "a policy hazard added",
        "a plain step added",
    ],
)
async def test_a_setup_changed_since_it_was_shown_is_refused_before_any_write(
    env, change
):
    """The digest covers the steps and the hazard steps as judged at the run: an older confirm never covers a newer setup."""
    if change != "a policy hazard added":
        _hazard_on_ps1(env)
    library(env, park=[SET])
    shown = await _listed(env, "park")
    if change == "a hazard step added":
        library(env, park=[SET, {**SET, "value": 4.0}])
    elif change == "a hazard value changed":
        library(env, park=[{**SET, "value": 4.0}])
    elif change == "a plain step added":
        library(env, park=[SET, {"do": "wait", "seconds": 0.01}])
    else:
        _hazard_on_ps1(env)
    env.clock[0] += 3600  # past the module's reload of the setups and the policy
    refused = await run(env, "park", confirm=True, digest=shown["digest"])
    assert (refused.status_code, refused.json()["code"]) == (409, "setup_changed")
    assert env.hare.puts == []
    again = await _listed(env, "park")
    assert again["digest"] != shown["digest"]
    started = await run(env, "park", confirm=True, digest=again["digest"])
    assert (await ended(env, started.json()["runId"]))["state"] == "done"


async def test_a_step_that_turns_hazardous_mid_run_is_refused_at_its_put(env):
    """The confirm covers the hazard steps the pre-check found; a step a policy change makes hazardous during a wait is not."""
    _hazard_on_ps1(env)
    env.hare.values[RB] = live(1.0)
    move = {"do": "set", "device": "Mot1", "variable": "m1", "value": 2.0}
    library(env, park=[SET, {"do": "wait", "seconds": 0.3}, move])
    shown = await _listed(env, "park")
    started = await run(env, "park", confirm=True, digest=shown["digest"])
    assert started.status_code == 202, started.json()
    policy = yaml.safe_load((env.folder / "operator_policy.yaml").read_text())
    policy["hazards"].append({"devices": ["Mot1"], "roles": ["val"]})
    (env.folder / "operator_policy.yaml").write_text(yaml.safe_dump(policy))
    body = await ended(env, started.json()["runId"])
    assert body["state"] == "failed" and body["steps"][2]["state"] == "failed"
    assert body["steps"][2]["code"] == "confirm_required", body["steps"][2]
    assert [p[0] for p in env.hare.puts] == [SP]


async def test_a_setup_with_no_hazard_runs_with_its_digest_and_without_one(env):
    library(env, park=[SET])
    shown = await _listed(env, "park")
    assert shown["hazardSteps"] == [] and shown["digest"]
    first = await run(env, "park", digest=shown["digest"])
    assert (await ended(env, first.json()["runId"]))["state"] == "done"
    second = await run(env, "park")  # a screen button with no confirm, as before
    assert (await ended(env, second.json()["runId"]))["state"] == "done"


async def test_a_setup_that_does_not_validate_is_503(env):
    (env.folder / "setups").mkdir()
    (env.folder / "setups" / "x.yaml").write_text("name: x\nsteps: []\n")
    answer = await env.client.get("/v1/actions")
    assert (answer.status_code, answer.json()["code"]) == (503, "setups_unavailable")


async def test_an_unreadable_run_lock_refuses_before_the_first_write(env):
    expose = {"do": "set", "device": "Cam1", "variable": "exposure", "value": 0.1}
    library(env, shoot=[SET, expose])
    refused = await run(env, "shoot")
    assert (refused.status_code, refused.json()["code"], refused.json()["steps"]) == (423, "run_lock_unreadable", [2])  # fmt: skip
    assert env.hare.puts == []


async def test_a_stop_during_the_last_step_that_completes_it_is_done(env):
    gate, put = asyncio.Event(), env.hare.put

    async def held(pv, value, *, wait, timeout):
        await gate.wait()
        await put(pv, value, wait=wait, timeout=timeout)

    env.hare.put = held
    library(env, one=[SET])
    run_id = (await run(env, "one")).json()["runId"]
    await asyncio.sleep(0.05)
    await env.client.post(
        f"/v1/actions/runs/{run_id}/stop"
    )  # the put is in flight: it completes
    gate.set()
    assert (await ended(env, run_id))["state"] == "done"


async def test_a_check_matches_within_its_tolerance_and_fails_outside_it(env):
    env.hare.values[RB] = live(1.04)
    near = {"do": "check", "device": "ps1", "variable": "current", "expected": 1.0, "tolerance": 0.05}  # fmt: skip
    library(env, near=[near], far=[{**near, "tolerance": 0.01}])
    body = await ended(env, (await run(env, "near")).json()["runId"])
    assert body["state"] == "done", body
    body = await ended(env, (await run(env, "far")).json()["runId"])
    assert body["state"] == "failed" and body["steps"][0]["code"] == "check_failed"


async def test_an_unknown_setup_is_404_and_an_unknown_nested_one_422(env):
    library(env, outer=[{"do": "apply", "setup": "ghost"}])
    missing = await run(env, "nope")
    assert (missing.status_code, missing.json()["code"]) == (404, "not_found")
    nested = await run(env, "outer")
    assert nested.status_code == 422 and "ghost" in nested.json()["detail"]
    assert env.hare.puts == []


async def test_the_workers_spelling_of_a_settable_sets_its_setpoint_and_checks_its_readback(
    env,
):
    """``Current`` (any case) is the worker's name for the supply's settable: set writes current_sp, check reads current."""
    env.hare.values[RB] = live(1.0)
    worker = {"do": "set", "device": "ps1", "variable": "Current", "value": 1.0}
    lower = {**worker, "variable": "current"}
    check = {"do": "check", "device": "ps1", "variable": "CURRENT", "expected": 1}
    library(env, zero=[worker, lower, check])
    started = await run(env, "zero")
    assert started.status_code == 202, started.json()
    body = await ended(env, started.json()["runId"])
    assert body["state"] == "done", body
    assert [s.get("role") for s in body["steps"]] == [
        "current_sp",
        "current_sp",
        "current",
    ]
    assert [p[:2] for p in env.hare.puts] == [(SP, 1.0), (SP, 1.0)]


async def test_a_misspelt_variable_still_names_no_role(env):
    library(env, typo=[{**SET, "variable": "Curent"}])
    refused = await run(env, "typo")
    assert (refused.status_code, refused.json()["code"]) == (422, "bad_request")
    assert env.hare.puts == []


async def test_a_policy_hazard_on_the_readback_a_step_names_still_asks(env):
    """``hazards: [current]`` (the worker's name) asks for ``set Current``, though the write lands on current_sp."""
    policy = yaml.safe_load((env.folder / "operator_policy.yaml").read_text())
    policy["hazards"] = [{"devices": ["ps1"], "roles": ["current"]}]
    (env.folder / "operator_policy.yaml").write_text(yaml.safe_dump(policy))
    library(env, zero=[{**SET, "variable": "Current"}])
    refused = await run(env, "zero")
    assert (refused.status_code, refused.json()["steps"]) == (428, [1])
    assert env.hare.puts == []


async def test_a_readback_with_no_tolerance_confirmed_setpoint_is_not_redirected(env):
    """``output`` is no settable (output_sp has no set tolerance): a set on it is refused, nothing written."""
    library(env, off=[{**SET, "variable": "output", "value": 0}])
    refused = await run(env, "off")
    assert refused.status_code in (403, 422) and env.hare.puts == []


def _role(name, *, writable=False, type="readback", readback=None, tolerance_by=None):
    return SimpleNamespace(
        name=name,
        writable=writable,
        type=type,
        readback=readback,
        tolerance_by=tolerance_by,
    )


def _device(*roles, axes=()):
    return SimpleNamespace(roles=roles, axes=axes)


def _set(variable):
    return SetupSetStep.model_validate(
        {"do": "set", "device": "d", "variable": variable, "value": 0}
    )


def test_target_takes_an_exact_name_first_and_refuses_a_case_clash():
    exact, other = (
        _role("Current", writable=True, type="setpoint"),
        _role("current", writable=True, type="setpoint"),
    )
    device = _device(exact, other)
    assert (
        target(device, _set("Current"))[0] is exact
        and target(device, _set("current"))[0] is other
    )
    assert target(device, _set("CURRENT"))[0] is None


def test_target_redirects_only_to_the_one_tolerance_confirmed_setpoint():
    rb = _role("current")
    sp = _role(
        "current_sp",
        writable=True,
        type="setpoint",
        readback="current",
        tolerance_by="current_tol",
    )
    assert target(_device(rb, sp), _set("current"))[0] is sp
    twin = _role(
        "current_sp2",
        writable=True,
        type="setpoint",
        readback="current",
        tolerance_by="current_tol",
    )
    assert (
        target(_device(rb, sp, twin), _set("current"))[0] is rb
    )  # two setters: not guessed
    untoleranced = _role(
        "current_sp", writable=True, type="setpoint", readback="current"
    )
    assert target(_device(rb, untoleranced), _set("current"))[0] is rb


def test_target_leaves_a_motor_readback_alone():
    """motor_record's val has a set tolerance (rdbd), yet ``m1.rbv`` is no settable: the worker binds the bare axis."""
    rbv = _role("rbv")
    val = _role(
        "val", writable=True, type="setpoint", readback="rbv", tolerance_by="rdbd"
    )
    role, axis = target(_device(rbv, val, axes=("m1",)), _set("m1.rbv"))
    assert (role, axis) == (rbv, "m1")


async def test_a_setup_names_a_loops_own_role_alone_and_an_axiss_with_its_axis(env):
    """A per-axis family with shared roles: ``average`` (the loop's own) with no axis, ``y.gain`` and a bare ``x`` (its setpoint) on an axis; ``x.average`` and a bare ``gain`` name nothing."""
    from geecs_canopy.testing import PANELS, POLICY, write_documents

    write_documents(env.folder.parents[2], panels=PANELS + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y]}\n', policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"))  # fmt: skip
    for record in ("bench:stab:Average", "bench:stab:y:Gain", "bench:stab:x:Setpoint"):
        env.hare.meta[record] = {"controlLow": 0.0, "controlHigh": 1000.0}
    good = [{"do": "set", "device": "stab", "variable": v, "value": x} for v, x in (("average", 8), ("y.gain", 0.5), ("x", 300.0))]  # fmt: skip
    library(env, tune=good, wrong=[{"do": "set", "device": "stab", "variable": "x.average", "value": 8}], bare=[{"do": "set", "device": "stab", "variable": "gain", "value": 0.5}])  # fmt: skip
    started = await run(env, "tune")
    assert started.status_code == 202, started.json()
    body = await ended(env, started.json()["runId"])
    assert body["state"] == "done", body
    assert [(s.get("role"), s.get("axis")) for s in body["steps"]] == [("average", None), ("gain", "y"), ("setpoint", "x")]  # fmt: skip
    assert [p[0] for p in env.hare.puts] == ["bench:stab:Average", "bench:stab:y:Gain", "bench:stab:x:Setpoint"]  # fmt: skip
    for name in ("wrong", "bare"):
        refused = await run(env, name)
        assert refused.status_code == 422 and "names no role of stab" in refused.json()["detail"], refused.json()  # fmt: skip
    assert len(env.hare.puts) == 3
