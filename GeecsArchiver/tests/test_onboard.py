"""Planning, applying and verifying against fakes."""

from geecs_archiver.archive_set import Sampling
from geecs_archiver.mgmt_client import PVStatus
from geecs_archiver.onboard import apply, plan_onboarding, stuck_requests, verify


def st(pv, status="Being archived", connected=True, period=1.0, method="MONITOR"):
    return PVStatus(
        pv=pv,
        status=status,
        connected=connected,
        last_event=None,
        sampling_period=period,
        appliance="appliance0",
        sampling_method=method,
    )


S1 = Sampling(1.0, "MONITOR")


def test_plan_buckets():
    desired = {
        "undulator:a:new": S1,
        "undulator:a:kept": S1,
        "undulator:a:paused": S1,
        "undulator:a:retune": Sampling(10.0, "MONITOR"),
        "undulator:a:remethod": Sampling(1.0, "SCAN"),
        "undulator:a:pending": S1,
        "undulator:a:included": S1,
    }
    statuses = [
        st("undulator:a:new", "Not being archived", None, None, None),
        st("undulator:a:kept"),
        st("undulator:a:paused", "Paused", False),
        st("undulator:a:retune", period=1.0),
        st("undulator:a:remethod", method="MONITOR"),
        st("undulator:a:pending", "Initial sampling", None, None, None),
        st("undulator:a:stale"),
        st("undulator:a:included"),
        st("undulator:a:alreadypaused", "Paused", False),
        st("other:x:y"),
    ]
    archived = [
        "undulator:a:kept",
        "undulator:a:paused",
        "undulator:a:retune",
        "undulator:a:remethod",
        "undulator:a:stale",
        "undulator:a:included",
        "undulator:a:alreadypaused",
        "other:x:y",
    ]
    plan = plan_onboarding(
        desired, statuses=statuses, archived_pvs=archived, prefix="undulator:"
    )
    assert [r["pv"] for r in plan.to_archive] == ["undulator:a:new"]
    assert plan.to_resume == ["undulator:a:paused"]
    assert plan.to_retune == [
        ("undulator:a:remethod", Sampling(1.0, "SCAN")),
        ("undulator:a:retune", Sampling(10.0, "MONITOR")),
    ]
    assert plan.to_pause == [
        "undulator:a:stale"
    ]  # never another experiment's PV, never an already-paused or desired one
    assert plan.pending == ["undulator:a:pending"]
    assert plan.unchanged == ["undulator:a:included", "undulator:a:kept"]
    assert plan.paused == ["undulator:a:alreadypaused"]
    assert not plan.is_noop
    assert "archive 1" in plan.summary()


def test_plan_is_noop_when_in_step():
    plan = plan_onboarding(
        {"undulator:a:b": S1},
        statuses=[st("undulator:a:b")],
        archived_pvs=["undulator:a:b"],
        prefix="undulator:",
    )
    assert plan.is_noop and plan.unchanged == ["undulator:a:b"]


def test_converged_plan_pauses_nothing_and_counts_the_paused():
    """Unwanted and already paused: no-op; wanted and paused: resume."""
    plan = plan_onboarding(
        {"undulator:a:kept": S1, "undulator:a:back": S1},
        statuses=[
            st("undulator:a:kept"),
            st("undulator:a:back", "Paused", False),
            st("undulator:cam:exposure:SP", "Paused", False),
            st("undulator:cam:triggerdelay:SP", "Paused", False),
        ],
        archived_pvs=[
            "undulator:a:kept",
            "undulator:a:back",
            "undulator:cam:exposure:SP",
            "undulator:cam:triggerdelay:SP",
        ],
        prefix="undulator:",
    )
    assert plan.to_pause == []
    assert plan.to_resume == ["undulator:a:back"]
    assert plan.paused == ["undulator:cam:exposure:SP", "undulator:cam:triggerdelay:SP"]
    assert "pause 0," in plan.summary() and "paused 2" in plan.summary()


def test_unwanted_pv_without_status_row_is_never_paused():
    plan = plan_onboarding(
        {},
        statuses=[st("undulator:a:gone", "Not being archived", None, None, None)],
        archived_pvs=["undulator:a:gone", "undulator:a:norow"],
        prefix="undulator:",
    )
    assert plan.is_noop


def test_known_pv_without_status_row_is_left_alone():
    plan = plan_onboarding(
        {"undulator:a:b": S1},
        statuses=[],
        archived_pvs=["undulator:a:b"],
        prefix="undulator:",
    )
    assert plan.is_noop


def test_unknown_method_never_forces_a_retune():
    plan = plan_onboarding(
        {"undulator:a:b": S1},
        statuses=[st("undulator:a:b", method=None)],
        archived_pvs=["undulator:a:b"],
        prefix="undulator:",
    )
    assert plan.is_noop


def test_never_connected_requests_outside_the_set_are_aborted():
    """#1248: a retired device's requests that never connected left a permanent drift alarm."""
    plan = plan_onboarding(
        {"undulator:a:kept": S1, "undulator:a:wanted": S1},
        statuses=[
            st("undulator:a:kept"),
            st("undulator:a:wanted", "Initial sampling", None, None, None),
        ],
        archived_pvs=["undulator:a:kept"],
        prefix="undulator:",
        never_connected=["undulator:cam:gone", "undulator:a:wanted", "other:x:gone"],
    )
    assert plan.to_abort == [
        "undulator:cam:gone"
    ]  # never desired, never another prefix
    assert plan.pending == ["undulator:a:wanted"]  # the appliance's to finish
    assert not plan.is_noop and "abort 1," in plan.summary()


def test_a_converged_appliance_plans_no_aborts():
    plan = plan_onboarding(
        {"undulator:a:kept": S1},
        statuses=[st("undulator:a:kept")],
        archived_pvs=["undulator:a:kept"],
        prefix="undulator:",
        never_connected=[],
    )
    assert plan.is_noop and plan.to_abort == []


def test_a_wanted_val_request_listed_under_its_base_name_is_not_aborted():
    """The appliance may strip a request's ``.VAL``; the base name is still wanted."""
    plan = plan_onboarding(
        {"undulator:m:x.VAL": S1},
        statuses=[st("undulator:m:x.VAL", "Initial sampling", None, None, None)],
        archived_pvs=[],
        prefix="undulator:",
        never_connected=["undulator:m:x", "undulator:m:gone"],
    )
    assert plan.to_abort == ["undulator:m:gone"]
    assert plan.pending == ["undulator:m:x.VAL"]


class FakeClient:
    """The appliance as the planner sees it: 'ghost' PVs never connect (they sit on the never-connected list)."""

    def __init__(self, flips_after=1):
        self.archived = []
        self.resumed = []
        self.retuned = []
        self.paused = []
        self.aborted = []
        self.polls = 0
        self.flips_after = flips_after

    def archive_pvs(self, requests):
        self.archived.extend(requests)
        return [
            {
                "pvName": r["pv"],
                "status": "Archive request submitted"
                if "bad" not in r["pv"]
                else "PV is not archivable",
            }
            for r in requests
        ]

    def resume(self, pv):
        self.resumed.append(pv)

    def change_archival_params(self, pv, period, method):
        self.retuned.append((pv, period, method))

    def pause(self, pv):
        self.paused.append(pv)

    def abort(self, pv):
        self.aborted.append(pv)

    def never_connected(self):
        return [
            {"pvName": "undulator:a:ghost", "startOfWorkflow": "…"},
            {"pvName": "undulator:a:ghost2"},
        ]

    def get_pv_status(self, pvs):
        self.polls += 1
        out = []
        for pv in pvs:
            if "ghost" in pv or "slow" in pv or self.polls < self.flips_after:
                out.append(
                    st(pv, "Initial sampling", None, None, None)
                )  # in the workflow, as 2.4.1 reports it
            else:
                out.append(st(pv))
        return out


def test_apply_batches_and_reports_rejections():
    plan = plan_onboarding(
        {f"undulator:a:v{i}": S1 for i in range(3)}
        | {
            "undulator:a:bad": S1,
            "undulator:a:p": S1,
            "undulator:a:r": Sampling(5.0, "SCAN"),
        },
        statuses=[
            st("undulator:a:p", "Paused", False),
            st("undulator:a:r", period=1.0),
            st("undulator:a:old"),
        ],
        archived_pvs=["undulator:a:p", "undulator:a:r", "undulator:a:old"],
        prefix="undulator:",
        never_connected=["undulator:a:gone", "undulator:a:gone2"],
    )
    client = FakeClient()
    report = apply(client, plan, batch=2)
    assert len(client.archived) == 4
    assert [r["pvName"] for r in report.rejected] == ["undulator:a:bad"]
    assert client.resumed == ["undulator:a:p"]
    assert client.retuned == [("undulator:a:r", 5.0, "SCAN")]
    assert client.paused == ["undulator:a:old"]
    assert client.aborted == report.aborted == ["undulator:a:gone", "undulator:a:gone2"]


def test_stuck_requests_is_the_appliance_list_intersected_with_what_we_want():
    assert stuck_requests(FakeClient(), ["undulator:a:ghost", "undulator:a:fine"]) == [
        "undulator:a:ghost"
    ]
    assert stuck_requests(FakeClient(), ["undulator:a:fine"]) == []


def test_verify_waits_then_classifies_with_the_never_connected_list():
    client = FakeClient(flips_after=2)
    slept = []
    clock = iter(range(0, 100, 10))
    report = verify(
        client,
        ["undulator:a:ok", "undulator:a:ghost", "undulator:a:slow"],
        wait_s=25,
        poll_s=10,
        sleep=slept.append,
        clock=lambda: next(clock),
    )
    assert report.archived == ["undulator:a:ok"]
    assert report.never_connected == [
        "undulator:a:ghost"
    ]  # same status row as 'slow'; the appliance's list tells them apart
    assert report.pending == ["undulator:a:slow"]
    assert not report.ok
    assert slept  # it waited at least once


def test_verify_returns_early_when_everything_connects():
    client = FakeClient(flips_after=1)
    report = verify(
        client,
        ["undulator:a:x"],
        wait_s=1000,
        poll_s=10,
        sleep=lambda s: (_ for _ in ()).throw(AssertionError("should not sleep")),
        clock=lambda: 0.0,
    )
    assert report.ok and report.archived == ["undulator:a:x"] and client.polls == 1


def test_a_channel_under_another_name_is_never_paused():
    """A desired alias is archived under its source; a desired .VAL under its base name."""
    desired = {"undulator:p:A:Range_RBV": S1, "undulator:z:m1.VAL": S1}
    aliases = {"undulator:p:A:Range_RBV": "undulator:p:SCOPE1:A:Range_RBV"}
    archived = [
        "undulator:p:SCOPE1:A:Range_RBV",
        "undulator:z:m1",
        "undulator:a:stale",
    ]
    plan = plan_onboarding(
        desired,
        statuses=[st(pv) for pv in [*desired, *archived]],
        archived_pvs=archived,
        prefix="undulator:",
        aliases=aliases,
    )
    assert plan.to_pause == ["undulator:a:stale"]
    assert plan.unchanged == sorted(desired)


def test_a_never_connected_alias_source_is_not_aborted():
    plan = plan_onboarding(
        {"undulator:p:A:Range_RBV": S1},
        statuses=[st("undulator:p:A:Range_RBV", "Initial sampling", None, None, None)],
        archived_pvs=[],
        prefix="undulator:",
        never_connected=["undulator:p:SCOPE1:A:Range_RBV", "undulator:a:gone"],
        aliases={"undulator:p:A:Range_RBV": "undulator:p:SCOPE1:A:Range_RBV"},
    )
    assert plan.to_abort == ["undulator:a:gone"]


def test_a_val_request_on_an_aliased_record_keeps_the_source():
    """The appliance resolves an alias from the base record, so a .VAL request looks it up there."""
    plan = plan_onboarding(
        {"undulator:dev:m1.VAL": S1},
        statuses=[st("undulator:dev:m1.VAL"), st("undulator:dev:M1")],
        archived_pvs=["undulator:dev:M1"],
        prefix="undulator:",
        aliases={"undulator:dev:m1": "undulator:dev:M1"},
    )
    assert plan.to_pause == []
