"""``geecs-canopy squirrel-sync``: the derivation and the reconcile, each test one rule (lane P's brief)."""

from __future__ import annotations

import pathlib

import httpx
import pytest
from geecs_schemas import Role

from geecs_canopy.cli import squirrel_sync
from geecs_canopy.native import NativeSource, Resolved
from geecs_canopy.squirrel import Entry, RemoveRefused, SquirrelClient, SquirrelError, derive, reconcile  # fmt: skip
from geecs_canopy.testing import EXPERIMENT, FakeSquirrel, write_documents

MOT = "test:mot1:m1.VAL"
#: A DB-served device, as GatewaySource.resolve builds one (a role per variable, :SP written).
DB = Resolved("U_Stage", "Stage", "test:u_stage:", (), (Role.model_construct(name="Pos", suffix="Pos", type="setpoint", label="Pos", writable=True, write="Pos:SP"),), (), None, frozenset({"Pos"}), "gateway")  # fmt: skip


@pytest.fixture
def bench(tmp_path):
    write_documents(tmp_path)
    devices = NativeSource(EXPERIMENT, tmp_path / "scanner_configs" / "experiments").resolve()  # fmt: skip
    env = {"GEECS_CANOPY_EXPERIMENT": EXPERIMENT, "GEECS_CANOPY_CONFIGS_ROOT": str(tmp_path), "GEECS_CANOPY_STATE_DIR": str(tmp_path), "GEECS_CANOPY_SQUIRREL_URL": "http://canopy.test", "GEECS_CANOPY_SQUIRREL_KEY": "service-write-key"}  # fmt: skip
    return devices, env, FakeSquirrel()


def test_the_derivation_names_setpoint_readback_device_role_and_tags(bench):
    rows = derive([*bench[0], DB])
    motor, supply, db = (
        rows[MOT],
        rows["bench:ps1:current:SP"],
        rows["test:u_stage:Pos:SP"],
    )
    assert (motor.readback, motor.device, motor.role) == ("test:mot1:m1.RBV", "Mot1", "m1.val")  # fmt: skip
    assert motor.tags == {
        ("family", "motor_record"),
        ("source", "native"),
        ("axis", "m1"),
    }
    assert (supply.readback, supply.role, supply.tags) == ("bench:ps1:current", "current_sp", {("family", "easydriver"), ("source", "native")})  # fmt: skip
    assert (db.readback, db.role, db.tags) == ("test:u_stage:Pos", "Pos", {("family", "Stage"), ("source", "gateway")})  # fmt: skip
    assert "bench:ps1:reset" not in rows and not any(
        e.role == "reset" for e in rows.values()
    )  # a command is a press, not a setting
    assert all(e.abs_tolerance == 0.0 for e in rows.values())


async def test_the_sync_adds_updates_removes_and_checks(bench, capsys):
    _, env, squirrel = bench
    hand = {"id": "a" * 32, "setpointAddress": "test:hand:SP", "readbackAddress": None, "device": "x", "description": None, "absTolerance": 0.01, "relTolerance": 0.0, "tags": []}  # fmt: skip
    stale = {"id": "b" * 32, "setpointAddress": MOT, "readbackAddress": "test:mot1:m1.RBV", "device": "simmotor1", "description": "axis m1", "absTolerance": 0.01, "relTolerance": 0.0, "tags": []}  # fmt: skip
    squirrel.pvs = {hand["id"]: hand, stale["id"]: stale}
    assert await squirrel_sync(check=True, env=env, transport=squirrel.transport()) == 1
    out = capsys.readouterr().out
    assert "- test:hand:SP" in out and f"~ {MOT}  device, description, tolerance, tags" in out and "would change" in out  # fmt: skip
    assert (
        squirrel.pvs == {hand["id"]: hand, stale["id"]: stale} and not squirrel.groups
    )  # --check wrote nothing
    assert (
        await squirrel_sync(check=False, env=env, transport=squirrel.transport()) == 0
    )
    by_sp = {p["setpointAddress"]: p for p in squirrel.pvs.values()}
    assert (
        "test:hand:SP" not in by_sp and by_sp[MOT]["id"] == stale["id"]
    )  # updated in place, not recreated
    assert (by_sp[MOT]["device"], by_sp[MOT]["description"], by_sp[MOT]["absTolerance"]) == ("Mot1", "m1.val", 0.0)  # fmt: skip
    assert {t["name"] for t in by_sp[MOT]["tags"]} == {"motor_record", "native", "m1"}
    assert "bench:ps1:current:SP" in by_sp and all(k == "service-write-key" for k in squirrel.keys)  # fmt: skip
    assert (
        await squirrel_sync(check=True, env=env, transport=squirrel.transport()) == 0
    )  # idempotent


async def test_a_changed_readback_replaces_the_row_and_no_key_is_usage(bench):
    _, env, squirrel = bench
    old = {"id": "c" * 32, "setpointAddress": MOT, "readbackAddress": "test:mot1:m1.OLD", "device": "Mot1", "description": "m1.val", "absTolerance": 0.0, "relTolerance": 0.0, "tags": []}  # fmt: skip
    squirrel.pvs = {old["id"]: old}
    assert (
        await squirrel_sync(check=False, env=env, transport=squirrel.transport()) == 0
    )
    (row,) = [p for p in squirrel.pvs.values() if p["setpointAddress"] == MOT]
    assert row["id"] != old["id"] and row["readbackAddress"] == "test:mot1:m1.RBV"
    assert await squirrel_sync(check=False, env={k: v for k, v in env.items() if "KEY" not in k}) == 2  # fmt: skip


async def test_the_remove_step_is_bounded(bench, capsys):
    _, env, squirrel = bench
    foreign = {"id": "d" * 32, "setpointAddress": "other:expt:SP", "readbackAddress": None, "device": "theirs", "description": None, "absTolerance": 0.0, "relTolerance": 0.0, "tags": []}  # fmt: skip
    squirrel.pvs = {foreign["id"]: foreign}
    await squirrel_sync(check=False, env=env, transport=squirrel.transport())
    assert foreign["id"] in squirrel.pvs and "1 rows outside test: left alone" in capsys.readouterr().out  # fmt: skip
    gid = squirrel.groups and next(g["id"] for g in squirrel.groups.values() if g["name"] == "source")  # fmt: skip
    gateway_tag = next(t for t in squirrel.groups[gid]["tags"] if t["name"] == "native") | {"name": "gateway", "id": "e" * 32}  # fmt: skip
    squirrel.groups[gid]["tags"].append(gateway_tag)
    db_row = {"id": "f" * 32, "setpointAddress": "test:u_stage:Pos:SP", "readbackAddress": None, "device": "U_Stage", "description": "Pos", "absTolerance": 0.0, "relTolerance": 0.0, "tags": [gateway_tag]}  # fmt: skip
    squirrel.pvs[db_row["id"]] = db_row
    assert (
        await squirrel_sync(check=False, env=env, transport=squirrel.transport()) == 2
    )  # the DB was not read: never a DB row's removal
    assert db_row["id"] in squirrel.pvs and "DB-sourced" in capsys.readouterr().err
    many = {f"{i:032x}": {"id": f"{i:032x}", "setpointAddress": f"test:x{i}:SP", "readbackAddress": None, "device": "x", "description": None, "absTolerance": 0.0, "relTolerance": 0.0, "tags": []} for i in range(100, 112)}  # fmt: skip
    del squirrel.pvs[db_row["id"]]
    squirrel.pvs |= many
    assert (
        await squirrel_sync(check=False, env=env, transport=squirrel.transport()) == 2
    )
    assert all(k in squirrel.pvs for k in many) and "--yes" in capsys.readouterr().err
    assert (
        await squirrel_sync(
            check=False, env=env, transport=squirrel.transport(), yes=True
        )
        == 0
    )
    assert not any(k in squirrel.pvs for k in many)


async def test_squirrel_down_is_exit_3_and_a_refusal_names_what_was_applied(
    bench, capsys
):
    _, env, squirrel = bench

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    assert (
        await squirrel_sync(check=False, env=env, transport=httpx.MockTransport(down))
        == 3
    )
    stale = {"id": "b" * 32, "setpointAddress": MOT, "readbackAddress": "test:mot1:m1.OLD", "device": "x", "description": None, "absTolerance": 0.0, "relTolerance": 0.0, "tags": []}  # fmt: skip
    squirrel.pvs = {stale["id"]: stale}
    inner = squirrel.transport()

    def refuse_creates(request):
        if request.method == "POST" and request.url.path == "/squirrel/v1/pvs":
            return httpx.Response(400, json={"code": "bad_request", "detail": "no"})
        return inner.handler(request)

    assert await squirrel_sync(check=False, env=env, transport=httpx.MockTransport(refuse_creates)) == 1  # fmt: skip
    out = capsys.readouterr()
    assert (
        f"applied before the refusal:\n- {MOT}" in out.out and "answered 400" in out.err
    )


async def test_a_bench_device_that_leaves_the_panel_file_loses_its_rows(bench, capsys):
    _, env, squirrel = bench
    assert (
        await squirrel_sync(check=False, env=env, transport=squirrel.transport()) == 0
    )
    (pathlib.Path(env["GEECS_CANOPY_CONFIGS_ROOT"]) / "scanner_configs" / "experiments" / EXPERIMENT / "panel_devices.yaml").write_text("schema_version: 1\ndevices: {}\n")  # fmt: skip
    assert await squirrel_sync(check=True, env=env, transport=squirrel.transport()) == 1
    assert (
        "- bench:ps1:current:SP" in capsys.readouterr().out
    )  # its prefix is not the experiment's: the source tag owns it
    assert (
        await squirrel_sync(check=False, env=env, transport=squirrel.transport()) == 0
    )
    assert not any(
        p["setpointAddress"].startswith("bench:") for p in squirrel.pvs.values()
    )


def test_a_feedback_loop_is_served_from_a_panel_row_and_its_mode_restores_last(
    tmp_path,
):
    """A loop (``loop_contract``) needs no registry entry: a panel row resolves it with its axes, every setting is a row (the loop's own once, with no axis; each axis's under the axis), and ``mode`` settles (by the mode the engine took), so a restore writes it after the setpoints and the limits."""
    from geecs_canopy.gates import settles
    from geecs_canopy.testing import PANELS

    write_documents(tmp_path, panels=PANELS + '  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [x, y]}\n')  # fmt: skip
    devices = NativeSource(EXPERIMENT, tmp_path / "scanner_configs" / "experiments").resolve()  # fmt: skip
    loop = next(d for d in devices if d.name == "lfs")
    rows = derive([loop])
    assert rows["bench:lfs:x:Setpoint"].readback == "bench:lfs:x:Setpoint_RBV"
    assert (rows["bench:lfs:y:Setpoint"].role, rows["bench:lfs:x:Gain"].role) == ("y.setpoint", "x.gain")  # fmt: skip
    # the loop's own records are one row each, at the prefix, with no axis in the variable or the tags
    mode, average = rows["bench:lfs:Mode"], rows["bench:lfs:Average"]
    assert (mode.readback, mode.role, average.role) == ("bench:lfs:Mode_RBV", "mode", "average")  # fmt: skip
    assert not any(group == "axis" for group, _ in mode.tags | average.tags)
    assert ("axis", "x") in rows["bench:lfs:x:Gain"].tags
    assert not any(a.endswith((":x:Mode", ":y:Mode", ":x:Average")) for a in rows)
    # each limit is its own row, judged against the limit the engine applied:
    # the engine takes them in either order, so neither settles before the other
    assert rows["bench:lfs:x:LimitLow"].readback == "bench:lfs:x:LimitLow_RBV"
    assert rows["bench:lfs:y:LimitHigh"].readback == "bench:lfs:y:LimitHigh_RBV"
    assert not any(
        e.role in ("use_current", "accept") for e in rows.values()
    )  # a press is no setting
    by_name = {r.name: r for r in loop.roles}
    settling = [name for name in by_name if by_name[name].writable and settles(loop, by_name[name])]  # fmt: skip
    assert settling == ["mode"]
    assert (
        by_name["heartbeat"].type == "counter"
        and by_name["state"].fresh_by == "heartbeat"
    )  # a hung engine reads stale


async def test_tags_that_differ_only_in_case_are_one_tag():
    """Squirrel keeps one tag for a hexapod's axis ``X`` and a loop's ``x``: both rows take it, and the next check is clean."""
    squirrel = FakeSquirrel()
    client = SquirrelClient("http://canopy.test", "k", transport=squirrel.transport())
    wanted = {
        sp: Entry(sp, None, device, "val", frozenset({("axis", axis)}))
        for sp, device, axis in (("t:hex:X", "Hexapod", "X"), ("t:loop:x", "loop", "x"))
    }
    assert len((await reconcile(client, wanted)).add) == 2
    tags = [p["tags"] for p in squirrel.pvs.values()]
    assert len(tags) == 2 and len(tags[0]) == 1 and tags[0] == tags[1]
    assert not (await reconcile(client, wanted, check=True)).drift


async def test_a_tag_squirrel_cannot_give_stops_the_sync_before_any_removal():
    """A hand-made group ``Axis`` keeps ``axis`` from being created: nothing is deleted for a sync that cannot finish."""
    squirrel = FakeSquirrel()
    row = {"id": "a" * 32, "setpointAddress": "t:old", "readbackAddress": None, "device": "x", "description": None, "absTolerance": 0.0, "relTolerance": 0.0, "tags": []}  # fmt: skip
    squirrel.pvs = {row["id"]: row}
    inner = squirrel.transport()

    def no_groups(request):
        if request.url.path == "/squirrel/v1/tags/bulk":
            return httpx.Response(200, json={"warnings": ["Axis exists"]})
        return inner.handler(request)

    client = SquirrelClient("http://canopy.test", "k", transport=httpx.MockTransport(no_groups))  # fmt: skip
    wanted = {"t:n": Entry("t:n", None, "n", "val", frozenset({("axis", "x")}))}
    with pytest.raises(SquirrelError, match="no row written"):
        await reconcile(client, wanted, prefix="t:")
    assert row["id"] in squirrel.pvs


async def test_a_gateway_tag_in_another_case_still_guards_its_row():
    """The DB-sourced rows' guard tells tags apart as the plan does."""
    squirrel = FakeSquirrel()
    tag = {"id": "b" * 32, "name": "Gateway"}
    squirrel.groups = {"g": {"id": "g", "name": "source", "tags": [tag]}}
    row = {"id": "a" * 32, "setpointAddress": "t:db:SP", "readbackAddress": None, "device": "db", "description": None, "absTolerance": 0.0, "relTolerance": 0.0, "tags": [tag]}  # fmt: skip
    squirrel.pvs = {row["id"]: row}
    client = SquirrelClient("http://canopy.test", "k", transport=squirrel.transport())
    with pytest.raises(RemoveRefused, match="DB-sourced"):
        await reconcile(client, {}, prefix="t:", gateway_read=False)
    assert row["id"] in squirrel.pvs
