"""The device module: each test pins one rule of the module's gates and verdicts (GeecsCanopy/CLAUDE.md)."""

import asyncio
import math

import httpx
import pytest
from geecs_schemas import JournalEntry

from geecs_canopy import canopy_surface, pin
from geecs_canopy.freshness import view
from geecs_canopy.gates import PutRequest, put_role
from geecs_canopy.hare import HareRefused
from geecs_canopy.testing import POLICY as POLICY_TEXT
from geecs_canopy.testing import live, make_env


@pytest.fixture
def env(tmp_path):
    env = make_env(tmp_path)
    env.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=env.app), base_url="http://t"
    )
    return env


async def pv(env, device, role, axis=None, write=False):
    d = (await env.module.devices())[device]
    await asyncio.sleep(0)  # the subscription runs as a task
    return d.pv(next(r for r in d.roles if r.name == role), axis, write=write)


async def roles(env, device):
    body = (await env.client.get(f"/v1/devices/{device}")).json()
    return body, {(r["role"], r["axis"]): r for r in body["roles"]}


async def put(env, device, **body):
    return await env.client.post(
        f"/v1/devices/{device}/put", json={"operator": "ann", **body}
    )


async def test_devices_come_from_the_documents_and_the_families(env):
    body = (await env.client.get("/v1/devices")).json()
    found = {(d["name"], d["family"], tuple(d["axes"])) for d in body["devices"]}
    assert found == {
        ("Cam1", "ad_camera_chain", ()),
        ("Mot1", "motor_record", ("m1",)),
        ("ps1", "easydriver", ()),
    }


async def test_a_changing_value_with_a_still_counter_is_stale(env):
    mean, counter = await pv(env, "Cam1", "mean"), await pv(env, "Cam1", "stat_counter")
    flag = await pv(env, "Cam1", "compute_statistics")
    env.hare.on_frame({mean: live(1.0), counter: live(5), flag: live(1)})
    env.clock[0] += 4
    env.hare.on_frame(
        {mean: live(2.0), counter: live(5)}
    )  # the value moves, the producer does not
    by_role = (await roles(env, "Cam1"))[1]
    assert (
        by_role[("mean", None)]["verdict"]
        == by_role[("stat_counter", None)]["verdict"]
        == "stale"
    )
    env.hare.on_frame({counter: live(6)})
    assert (await roles(env, "Cam1"))[1][("mean", None)]["verdict"] == "live"


async def test_no_evidence_yet_is_unknown_not_live(env):
    counter = await pv(env, "Cam1", "stat_counter")
    flag = await pv(env, "Cam1", "compute_statistics")
    env.hare.on_frame({await pv(env, "Cam1", "mean"): live(1.0), counter: live(5)})
    env.hare.on_frame({flag: live(1)})
    assert (await roles(env, "Cam1"))[1][("mean", None)]["verdict"] == "unknown"


async def test_a_value_whose_compute_flag_is_off_reads_off(env):
    flag = await pv(env, "Cam1", "compute_centroid")
    env.hare.on_frame({await pv(env, "Cam1", "cx"): live(3.0), flag: live(0)})
    assert (await roles(env, "Cam1"))[1][("cx", None)]["verdict"] == "off"


async def test_a_computed_value_whose_flag_is_unavailable_is_unknown(env):
    cx, flag = await pv(env, "Cam1", "cx"), await pv(env, "Cam1", "compute_centroid")
    counter = await pv(env, "Cam1", "stat_counter")
    env.hare.on_frame({cx: live(3.0), counter: live(1), flag: live(0)})
    assert (await roles(env, "Cam1"))[1][("cx", None)]["verdict"] == "off"
    env.hare.on_frame({counter: live(2), flag: {"value": None, "connected": False}})
    assert (await roles(env, "Cam1"))[1][("cx", None)]["verdict"] == "unknown"
    env.hare.on_frame({cx: live(3.0, severity="MAJOR")})  # an alarm still outranks it
    assert (await roles(env, "Cam1"))[1][("cx", None)]["verdict"] == "error"


async def test_alarm_label_evidence_requires_a_current_producer(env):
    cx, flag = await pv(env, "Cam1", "cx"), await pv(env, "Cam1", "compute_centroid")
    counter = await pv(env, "Cam1", "stat_counter")

    device = (await env.module.devices())["Cam1"]

    def position():
        body = view(
            device,
            env.module.tracker,
            env.module.settings.stale_after_s,
            bindings_only=True,
        )
        return next(r for r in body["roles"] if r["role"] == "cx")

    env.hare.on_frame({cx: live(3, severity="MAJOR"), flag: live(1), counter: live(1)})
    assert "majorCurrent" not in position()
    env.hare.on_frame({counter: live(2)})
    assert position()["majorCurrent"]
    env.hare.on_frame({flag: live(0)})
    assert "majorCurrent" not in position()
    env.hare.on_frame({flag: live(1), cx: live(3, severity="INVALID")})
    assert "majorCurrent" not in position()


async def test_disconnected_is_unreachable_and_a_fault_outranks_it(env):
    current, fault = await pv(env, "ps1", "current"), await pv(env, "ps1", "fault")
    env.hare.on_frame({current: {"value": None, "connected": False}})
    body, by_role = await roles(env, "ps1")
    assert by_role[("current", None)]["verdict"] == "unreachable"
    assert body["state"] == "unknown"  # a dropped field is not a stale or failed device
    env.hare.on_frame({fault: live(1)})
    assert (await roles(env, "ps1"))[0]["state"] == "error"


async def test_an_invalid_comm_alarm_reads_not_answering(env):
    reading = live(
        0.0, severity="INVALID", alarmStatus=9
    )  # COMM: the IOC answers, the supply does not
    current = await pv(env, "ps1", "current")
    env.hare.on_frame({current: reading})
    assert (await roles(env, "ps1"))[1][("current", None)]["verdict"] == "not answering"


async def test_a_never_processed_record_is_unknown_not_error(env):
    current, sp = await pv(env, "ps1", "current"), await pv(env, "ps1", "current_sp")
    env.hare.on_frame(
        {current: live(0.0), sp: live(0.0, severity="INVALID", alarmStatus=17)}
    )
    body, by_role = await roles(env, "ps1")
    assert by_role[("current_sp", None)]["verdict"] == "unknown"  # UDF: no value yet
    assert by_role[("current", None)]["verdict"] == "live"


async def test_nan_travels_as_null(env):
    voltage = await pv(env, "ps1", "voltage")
    env.hare.on_frame({voltage: live(math.nan)})
    assert (await roles(env, "ps1"))[1][("voltage", None)]["value"] is None


async def test_without_a_policy_every_put_is_denied(env):
    (env.folder / "operator_policy.yaml").unlink()
    response = await put(env, "ps1", role="reset", value=1)
    assert (response.status_code, response.json()["code"]) == (403, "not_permitted")
    assert env.hare.puts == []


async def test_a_wildcard_grant_lets_any_named_operator_write_and_journals_the_name(
    env,
):
    (env.folder / "operator_policy.yaml").write_text(
        'grants:\n  - {operators: ["*"], families: [easydriver], roles: [reset]}\n'
    )
    response = await env.client.post(
        "/v1/devices/ps1/put", json={"operator": "carol", "role": "reset", "value": 1}
    )
    assert response.status_code == 200, response.text
    assert env.module.journal.last(1)[0].operator == "carol"
    outside = await env.client.post(
        "/v1/devices/Mot1/put",
        json={"operator": "carol", "role": "twf", "value": 1, "axis": "m1"},
    )
    assert (outside.status_code, outside.json()["code"]) == (403, "not_permitted")


async def test_a_role_outside_the_allow_list_is_denied_before_hare(env):
    response = await put(env, "ps1", role="output_sp", value=1, confirm=True)
    assert (response.status_code, response.json()["code"]) == (403, "not_allowed")
    assert env.hare.puts == []


async def test_a_hazard_role_needs_the_confirm(env):
    denied = await put(env, "Mot1", role="homf", axis="m1", value=1)
    assert (denied.status_code, denied.json()["code"]) == (428, "confirm_required")
    assert (
        await put(env, "Mot1", role="homf", axis="m1", value=1, confirm=True)
    ).status_code == 200


async def test_a_held_or_unreadable_run_lock_denies(env):
    lock = await pv(env, "Cam1", "lock")
    unread = await put(env, "Cam1", role="exposure", value=0.1)
    assert (unread.status_code, unread.json()["code"]) == (423, "run_lock_unreadable")
    env.hare.meta[lock] = {"enumChoices": ["Free", "Locked"]}
    env.hare.values[lock] = live(1)
    held = await put(env, "Cam1", role="exposure", value=0.1)
    assert (held.status_code, held.json()["code"]) == (423, "run_lock_held")
    env.hare.values[lock] = live(0)
    assert (await put(env, "Cam1", role="exposure", value=0.1)).status_code == 200


async def test_the_bounds_gate_refuses_before_hare_and_fails_closed(env):
    sp = await pv(env, "ps1", "current_sp")
    env.hare.meta[sp] = {"controlLow": 0.0, "controlHigh": 10.0}
    beyond = await put(env, "ps1", role="current_sp", value=11.0)
    assert (beyond.status_code, beyond.json()["code"]) == (422, "out_of_bounds")
    env.hare.meta[sp] = {"controlLow": 0.0, "controlHigh": 0.0}  # unset DRVL/DRVH
    unset = await put(env, "ps1", role="current_sp", value=1.0)
    assert (unset.status_code, unset.json()["code"]) == (422, "bounds_unknown")
    assert env.hare.puts == []


async def test_an_enum_is_checked_against_the_record_choices(env):
    env.hare.meta[await pv(env, "Cam1", "transform", write=True)] = {
        "enumChoices": ["None", "Rot90", "Flip"]
    }
    assert (await put(env, "Cam1", role="transform", value="Rot45")).status_code == 422
    assert (
        await put(env, "Cam1", role="transform", value="Flip")
    ).status_code == 422  # not the family's
    nan = b'{"role": "transform", "value": NaN, "operator": "ann"}'  # JSON.parse refuses it; Python does not
    headers = {"content-type": "application/json"}
    response = await env.client.post(
        "/v1/devices/Cam1/put", content=nan, headers=headers
    )
    assert response.status_code == 422
    assert (await put(env, "Cam1", role="transform", value=1)).status_code == 200


async def test_a_hare_refusal_keeps_hares_status_and_code(env):
    env.hare.refuse = HareRefused(502, "pv_write_failed", "Write access denied")
    response = await put(env, "ps1", role="reset", value=1)
    assert response.status_code == 502
    assert response.json() | {"journalId": None} == {
        "outcome": "refused", "device": "ps1", "role": "reset", "axis": None, "journalId": None,
        "code": "pv_write_failed", "detail": "Write access denied",
    }  # fmt: skip
    attempt, outcome = env.module.journal.last(2)
    assert (attempt.outcome, outcome.attempt) == ("attempted", attempt.id)


async def test_a_clamped_write_reports_the_value_the_record_took(
    env,
):  # the clamp is silent
    sp = await pv(env, "ps1", "current_sp")
    env.hare.meta[sp] = {"controlLow": 0.0, "controlHigh": 10.0}
    env.hare.clamp[sp] = 4.0
    body = (await put(env, "ps1", role="current_sp", value=5.0)).json()
    assert (body["outcome"], body["requested"], body["value"]) == ("accepted", 5.0, 4.0)
    assert body["detail"] == "clamped: the record took 4.0"


async def test_a_role_that_settles_gets_the_settle_timeout(
    env,
):  # C3: not Hare's 5 s connect timeout
    await put(env, "Mot1", role="twf", axis="m1", value=1)
    await put(env, "ps1", role="reset", value=1)
    assert [(wait, timeout) for *_, wait, timeout in env.hare.puts] == [
        (True, 0.05),
        (True, 5.0),
    ]


async def test_a_move_outlasting_its_timeout_is_accepted_not_refused(env):
    env.hare.refuse, env.hare.slow = HareRefused(502, "pv_write_failed", "t/o"), True
    unconnected = (await put(env, "Mot1", role="twf", axis="m1", value=1)).json()
    assert unconnected["outcome"] == "refused"  # the timeout also covers connecting
    env.hare.values[await pv(env, "Mot1", "twf", "m1", write=True)] = live(1)
    body = (await put(env, "Mot1", role="twf", axis="m1", value=1)).json()
    assert body["settled"] is False
    assert (body["outcome"], body["detail"][:10]) == ("accepted", "dispatched")


async def test_a_policy_that_is_not_yaml_denies_and_is_journaled(env):
    (env.folder / "operator_policy.yaml").write_text("grants:\n\t- bad")
    response = await put(env, "ps1", role="reset", value=1)
    assert (response.status_code, response.json()["code"]) == (403, "not_permitted")
    assert env.module.journal.last(1)[0].outcome == "denied"


async def test_the_policy_is_parsed_once_while_its_text_is_unchanged(env, monkeypatch):
    """Every device read asks for the hazards: reparsing on each one saturated the module (#1571)."""
    from geecs_schemas import OperatorPolicy

    parsed = []
    real = OperatorPolicy.from_text.__func__
    monkeypatch.setattr(OperatorPolicy, "from_text", classmethod(lambda cls, text, **kw: parsed.append(text) or real(cls, text, **kw)))  # fmt: skip
    for _ in range(5):
        assert (await env.client.get("/v1/devices/ps1")).status_code == 200
    assert len(parsed) == 1
    hazard = POLICY_TEXT + "hazards:\n  - {families: [easydriver], roles: [reset]}\n"
    (env.folder / "operator_policy.yaml").write_text(hazard)
    assert (await roles(env, "ps1"))[1][("reset", None)].get("confirm") == "hazard"
    assert len(parsed) == 2


async def test_a_caller_that_changes_its_policy_changes_no_one_elses(env):
    """The kept parse is shared state behind a write gate: each call gets a copy."""
    first = await env.module.policy()
    first.grants.clear()
    assert (await put(env, "ps1", role="reset", value=1)).status_code == 200


async def test_a_policy_edited_between_two_puts_judges_the_second(env):
    """The file is read on every call: a grant withdrawn on disk denies the very next put."""
    first = await put(env, "ps1", role="reset", value=1)
    assert first.status_code == 200, first.text
    (env.folder / "operator_policy.yaml").write_text("grants: []\n")
    second = await put(env, "ps1", role="reset", value=1)
    assert (second.status_code, second.json()["code"]) == (403, "not_permitted")


async def test_a_policy_that_stops_validating_is_never_kept(env):
    """A good parse is not served once the text is bad: every put is denied until it validates again."""
    assert (await put(env, "ps1", role="reset", value=1)).status_code == 200
    (env.folder / "operator_policy.yaml").write_text("grants:\n\t- bad")
    for _ in range(2):
        response = await put(env, "ps1", role="reset", value=1)
        assert (response.status_code, response.json()["code"]) == (403, "not_permitted")
    (env.folder / "operator_policy.yaml").write_text(POLICY_TEXT)
    assert (await put(env, "ps1", role="reset", value=1)).status_code == 200


async def test_the_put_path_is_a_function_and_every_attempt_is_journaled(
    env,
):  # a restore's row
    for value in (1, 2):
        await put_role(
            env.module, PutRequest("ps1", "reset", value, "ann", key_name="ops")
        )
    rows = (await env.client.get("/v1/journal?entries=1")).json()
    entry = JournalEntry.model_validate(rows[0])
    assert (len(rows), entry.id, entry.value, entry.outcome) == (1, 3, 2, "refused")


async def test_the_journal_of_one_device_reaches_past_the_others_rows(env):
    for device in ("ps1", "ps2", "ps2", "ps2"):
        env.module.journal.record(JournalEntry(time="2026-12-23T10:00:00Z", operator="ann", device=device, role="reset", value=1, outcome="denied"))  # fmt: skip
    rows = (await env.client.get("/v1/journal?entries=2&device=ps1")).json()
    assert [r["device"] for r in rows] == ["ps1"]


async def test_no_put_reaches_hare_without_its_attempt_row(env):
    env.module.journal._db.execute("PRAGMA query_only=ON")
    response = await put(env, "ps1", role="reset", value=1)
    assert (response.status_code, response.json()["code"]) == (
        503,
        "journal_unavailable",
    )
    assert env.hare.puts == []


async def test_a_journal_failing_during_the_put_keeps_hares_answer(env):
    put_ = env.hare.put

    async def put_then_lock(*args, **kwargs):
        await put_(*args, **kwargs)
        env.module.journal._db.execute("PRAGMA query_only=ON")

    env.hare.put = put_then_lock
    body = (await put(env, "ps1", role="reset", value=1)).json()
    assert (body["outcome"], body["journalId"]) == ("accepted", None)
    assert "readonly" in body["journalError"]
    assert env.module.journal.last(1)[0].outcome == "attempted"


async def test_an_accepted_put_leaves_its_attempt_and_its_outcome(env):
    await put(env, "ps1", role="reset", value=1)
    attempt, outcome = env.module.journal.last(2)
    assert (attempt.outcome, outcome.outcome) == ("attempted", "accepted")
    assert (outcome.attempt, attempt.attempt) == (attempt.id, None)


async def test_an_operator_put_needs_no_canopy_write(env):  # Hare/Squirrel 403: live
    await put(env, "ps1", role="reset", value=1)
    row = env.module.journal.last(1)[0]
    assert (row.outcome, row.key_name) == ("accepted", "display")


def test_a_missing_canopy_name_refuses_to_start_naming_the_rollback():
    with pytest.raises(
        canopy_surface.SurfaceDrift, match=r"json:nope.*uvicorn canopy\.main:app"
    ):
        canopy_surface.self_test(
            ["json:dumps", "json:nope"], {}, installed=f"g{pin.CANOPY_COMMIT}"
        )


def test_a_pin_bump_without_reverifying_the_surface_refuses_to_start():
    with pytest.raises(canopy_surface.SurfaceDrift, match="verified at"):
        canopy_surface.self_test(
            [],
            {},
            image="ghcr.io/slaclab/canopy@sha256:0000",
            installed=f"g{pin.CANOPY_COMMIT}",
        )


LOOP = '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y]}\n'


def _with_a_loop(env) -> None:
    """Add a two-axis loop (a per-axis family with shared roles) to the experiment's documents."""
    from geecs_canopy.testing import PANELS, POLICY, write_documents

    write_documents(env.folder.parents[2], panels=PANELS + LOOP, policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"))  # fmt: skip


async def test_a_per_axis_familys_shared_role_is_served_once_with_no_axis(env):
    _with_a_loop(env)
    body, by_role = await roles(env, "stab")
    assert body["axes"] == ["x", "y"]
    mode, gain = by_role[("mode", None)], by_role[("gain", "y")]
    assert (mode["pv"], mode["writePv"], mode["shared"]) == ("bench:stab:Mode", "bench:stab:Mode", True)  # fmt: skip
    assert (gain["pv"], gain["writePv"], gain["shared"]) == ("bench:stab:y:Gain", "bench:stab:y:Gain", False)  # fmt: skip
    served = [r["role"] for r in body["roles"]]
    assert (served.count("state"), served.count("average"), served.count("setpoint")) == (1, 1, 2)  # fmt: skip
    assert ("mode", "x") not in by_role and ("gain", None) not in by_role
    # the device's own records first, then each axis's, as its page draws them
    assert [r["axis"] for r in body["roles"]] == sorted((r["axis"] for r in body["roles"]), key=lambda a: (a is not None, a))  # fmt: skip
    # each is subscribed once, where it is
    d = (await env.module.devices())["stab"]
    from geecs_canopy.freshness import watched_pvs

    watched = watched_pvs(d)
    assert watched.count("bench:stab:State_RBV") == 1 and "bench:stab:x:State_RBV" not in watched  # fmt: skip
    assert {"bench:stab:x:Value_RBV", "bench:stab:y:Value_RBV"} <= set(watched)


async def test_a_shared_role_is_written_with_no_axis_and_an_axis_role_with_its_axis(
    env,
):
    _with_a_loop(env)
    for record in (
        "bench:stab:Average",
        "bench:stab:y:Gain",
    ):  # the engine's ceilings, as DRVL/DRVH
        env.hare.meta[record] = {"controlLow": 0.0, "controlHigh": 100.0}
    ok = await put(env, "stab", role="average", value=8)
    assert ok.status_code == 200, ok.text
    assert env.hare.puts[-1][0] == "bench:stab:Average"
    named = await put(env, "stab", role="average", value=8, axis="x")
    assert named.json()["code"] == "bad_request" and "takes no axis" in named.json()["detail"]  # fmt: skip
    bare = await put(env, "stab", role="gain", value=0.5)
    assert bare.json()["code"] == "bad_request" and "takes an axis of ['x', 'y']" in bare.json()["detail"]  # fmt: skip
    assert len(env.hare.puts) == 1  # neither reached Hare
    on_y = await put(env, "stab", role="gain", value=0.5, axis="y")
    assert on_y.status_code == 200, on_y.text
    assert env.hare.puts[-1][0] == "bench:stab:y:Gain"


async def test_a_shared_role_is_listed_once_in_the_directory(env):
    _with_a_loop(env)
    from geecs_canopy.native import _listed

    listed = _listed((await env.module.devices())["stab"])
    names = [e.name for e in listed.elements]
    assert names.count("stab:mode") == 1 and "stab:x:mode" not in names
    assert {"stab:x:setpoint", "stab:y:setpoint"} <= set(names)
    assert next(e for e in listed.elements if e.name == "stab:mode").pvs == ("bench:stab:Mode",)  # fmt: skip


async def test_an_axiss_role_is_judged_by_the_devices_one_shared_counter(
    env, monkeypatch
):
    """A per-axis role whose ``fresh_by`` names a shared counter is judged from the prefix's record: stale on every axis when the device's one counter stands still."""
    import copy

    from geecs_schemas import FamilyFile, load_families

    doc = copy.deepcopy(load_families()["loop_contract"].model_dump(mode="json"))
    next(r for r in doc["roles"] if r["name"] == "value")["fresh_by"] = "heartbeat"
    families = dict(load_families()) | {"loop_contract": FamilyFile.model_validate(doc)}  # fmt: skip
    monkeypatch.setattr(
        env.module._source, "families", families
    )  # the source reads its families once
    _with_a_loop(env)
    beat = await pv(env, "stab", "heartbeat")
    vx, vy = await pv(env, "stab", "value", "x"), await pv(env, "stab", "value", "y")
    assert beat == "bench:stab:Heartbeat_RBV" and vx == "bench:stab:x:Value_RBV"
    env.hare.on_frame({beat: live(5), vx: live(1.0), vy: live(2.0)})
    env.hare.on_frame(
        {beat: live(6)}
    )  # the engine's counter advances: every axis's value is fresh
    by_role = (await roles(env, "stab"))[1]
    assert by_role[("value", "x")]["verdict"] == by_role[("value", "y")]["verdict"] == "live"  # fmt: skip
    env.clock[0] += 4
    env.hare.on_frame(
        {beat: live(6), vx: live(1.5), vy: live(2.5)}
    )  # the values move, the engine's one counter does not
    by_role = (await roles(env, "stab"))[1]
    assert by_role[("value", "x")]["verdict"] == by_role[("value", "y")]["verdict"] == "stale"  # fmt: skip
