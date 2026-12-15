"""The client-side pre-submit checks over a preset (validate, worker_ready, gateway monitors, liveness)."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from geecs_bluesky.devices.ca import liveness
from geecs_bluesky.plan_names import GEECS_PLAN_NAMES
from geecs_bluesky.qs_client import submit_preflight
from geecs_bluesky.qs_client.client import QueueStatus, StubQueueClient
from geecs_bluesky.qs_client.submit_preflight import (
    PreflightReport,
    build_submission_record,
    run_submit_preflight,
)
from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_schemas import PreflightCheckResult, PreflightOutcome, Preset
from geecs_schemas.trigger_profile import TriggerProfile


def _triples(report: PreflightReport) -> list[tuple[str, str, str]]:
    """The report's outcomes as ``(check, result, detail)``, for compact asserts."""
    return [(o.check, o.result.value, o.detail) for o in report.outcomes]


class _FakeQueueClient:
    """A manager client the worker_ready check reads (status + plan list)."""

    def __init__(self, status=None, plans=None, plans_error=None, devices=None):
        self._status = status or QueueStatus(
            connected=True, re_state="idle", manager_state="idle", worker_exists=True
        )
        self._plans = list(GEECS_PLAN_NAMES) if plans is None else list(plans)
        self._plans_error = plans_error
        self._devices = (
            [
                "UC_Cam1",
                "UC_Cam1.scalars",
                "UC_Cam1.acq_timestamp",
                "UC_Cam2",
                "UC_Cam2.scalars",
                "UC_Cam2.acq_timestamp",
                "U_S1H",
                "U_S1H.current",
            ]
            if devices is None
            else list(devices)
        )
        self.closed = 0
        self.status_calls = 0

    def status(self):
        self.status_calls += 1
        return self._status

    def allowed_plan_names(self):
        if self._plans_error is not None:
            raise self._plans_error
        return list(self._plans)

    def allowed_device_names(self):
        return list(self._devices)

    def close(self):
        self.closed += 1


def _preset(**overrides) -> Preset:
    base = {
        "name": "p",
        "devices": [{"device": "UC_Cam1"}, {"device": "UC_Cam2", "save_images": False}],
        "plan": {"name": "count", "kwargs": {"num": 2}},
    }
    base.update(overrides)
    return Preset.model_validate(base)


@pytest.fixture
def engine(monkeypatch):
    """Patch the seams: the liveness probe is canned, the manager is ready."""
    reads = {"CONNECTED": "Connected", "MONITORS": "delivered"}

    # The liveness check delegates to the shared probe (its own DBR_ENUM
    # datatype=str contract is pinned in tests/test_preflight_connected.py);
    # here the probe outcome is faked from reads["CONNECTED"] — None means
    # unreadable, which the real probe reads as fail-open (not down).
    def fake_probe(experiment, device_names, *, timeout):
        if reads["CONNECTED"] == "Disconnected":
            return list(device_names)
        return []

    monkeypatch.setattr(
        "geecs_bluesky.devices.ca.liveness.probe_disconnected", fake_probe
    )
    # The gateway-monitors probe is canned too (TestGatewayMonitors runs the
    # real one over a fake aioca).
    monkeypatch.setattr(
        "geecs_bluesky.devices.ca.liveness.probe_gateway_monitors",
        lambda experiment, *, timeout, grace: reads["MONITORS"],
    )
    # No real CA: every loop stamp reads fresh unless a test says otherwise.
    monkeypatch.setattr(
        "geecs_bluesky.devices.ca.liveness.probe_stale",
        lambda experiment, names, *, timeout: [],
    )
    monkeypatch.setattr(
        submit_preflight, "_make_default_client", lambda experiment: _FakeQueueClient()
    )
    # No configs repo behind the default resolver: no default profile, so the
    # liveness list is the preset's devices alone unless a test says otherwise.
    monkeypatch.setattr(
        submit_preflight, "_make_default_resolver", lambda experiment: _FakeResolver()
    )
    return reads


class _FakeResolver:
    """A configs-repo resolver double: named trigger profiles + the defaults."""

    def __init__(self, profiles=None, default=None):
        self._profiles = dict(profiles or {})
        self._default = default

    def resolve_experiment_defaults(self):
        if self._default is None:
            return None
        return SimpleNamespace(trigger_profile=self._default)

    def resolve_trigger_profile(self, name):
        try:
            return self._profiles[name]
        except KeyError:
            raise GeecsConfigurationError(
                f"trigger profile {name!r} not found"
            ) from None


def _profile(
    name: str = "HTU-Test", device: str = "U_DG645_ShotControl"
) -> TriggerProfile:
    return TriggerProfile.model_validate(
        {
            "name": name,
            "states": {
                "ARMED": [
                    {"device": device, "variable": "Trigger.Source", "value": "single"}
                ],
                "STANDBY": [
                    {"device": device, "variable": "Trigger.Source", "value": "edges"},
                    {"device": "U_Shutter", "variable": "State", "value": "open"},
                ],
                "SINGLESHOT": [{"device": device, "variable": "Fire", "value": "on"}],
            },
        }
    )


class TestRunSubmitPreflight:
    def test_all_green_records_every_pass(self, engine):
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert report.questions == []
        assert _triples(report) == [
            ("validate", "passed", ""),
            ("worker_ready", "passed", ""),
            ("gateway_monitors", "passed", ""),
            ("gateway_liveness", "passed", ""),
            ("device_loops", "passed", ""),
        ]

    def test_a_frozen_loop_is_a_note_never_a_question(self, engine, monkeypatch):
        """Connected but its systimestamp stale: noted in the record, the scan unasked."""
        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_stale",
            lambda experiment, names, *, timeout: [
                ("UC_Cam2", 95.0),
                ("UC_Cam1", None),
            ],
        )
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None and report.questions == []
        assert (
            "device_loops",
            "passed",
            "frozen loop, recorded anyway: UC_Cam2 (not updated in 95 s), "
            "UC_Cam1 (never updated)",
        ) in _triples(report)

    def test_a_down_device_is_never_also_called_frozen(self, engine, monkeypatch):
        """Its stamp is stale because it is down: the liveness note says so, the loop note skips it."""
        asked: list[list[str]] = []

        def stale(experiment, names, *, timeout):
            asked.append(list(names))
            return [(n, 3600.0) for n in names]

        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_disconnected",
            lambda experiment, names, *, timeout: ["UC_Cam2"],
        )
        monkeypatch.setattr("geecs_bluesky.devices.ca.liveness.probe_stale", stale)
        preset = _preset(
            devices=[
                {"device": "UC_Cam1"},
                {"device": "UC_Cam2", "save_images": False, "required": False},
            ]
        )
        report = run_submit_preflight(preset, "Undulator")
        assert asked == [["UC_Cam1"]]
        notes = dict((c, d) for c, _, d in _triples(report))
        assert "UC_Cam2" in notes["gateway_liveness"]
        assert "UC_Cam2" not in notes["device_loops"]

    def test_validation_failure_is_a_refusal(self, engine, monkeypatch):
        monkeypatch.setattr(
            submit_preflight,
            "_make_default_client",
            lambda e: pytest.fail("manager must not be asked about an invalid preset"),
        )
        report = run_submit_preflight(_preset(plan=None), "Undulator")
        assert report.refusal is not None and "no plan call" in report.refusal
        assert report.questions == [] and _triples(report) == []

    def test_disconnected_device_raises_a_question(self, engine):
        engine["CONNECTED"] = "Disconnected"
        report = run_submit_preflight(_preset(), "Undulator")
        questions = [q for q in report.questions if q.check == "gateway_liveness"]
        assert len(questions) == 1
        assert "UC_Cam1" in questions[0].message and "UC_Cam2" in questions[0].message

    def test_the_question_says_which_down_devices_refuse_and_which_are_left_out(
        self, engine
    ):
        # The worker's rule (registry.drop_down_devices): required refuses,
        # the rest is left out of the scan.
        engine["CONNECTED"] = "Disconnected"
        preset = _preset(
            devices=[
                {"device": "UC_Cam1"},
                {"device": "UC_Cam2", "save_images": False, "required": False},
            ]
        )
        (question,) = run_submit_preflight(preset, "Undulator").questions
        refuses, _, left_out = question.message.partition("Not required")
        assert "UC_Cam1" in refuses and "refuses the run" in refuses
        assert "UC_Cam2" not in refuses
        assert "UC_Cam2" in left_out and "leaves them out" in left_out

    def test_a_down_device_the_run_does_not_need_is_a_note_not_a_question(
        self, engine, monkeypatch
    ):
        """The worker leaves it out by itself: nothing for the operator to acknowledge."""

        def probe(experiment, device_names, *, timeout):
            return ["UC_Cam2"]

        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_disconnected", probe
        )
        preset = _preset(
            devices=[
                {"device": "UC_Cam1"},
                {"device": "UC_Cam2", "save_images": False, "required": False},
            ]
        )
        report = run_submit_preflight(preset, "Undulator")
        assert report.refusal is None and report.questions == []
        assert (
            "gateway_liveness",
            "passed",
            "left out, disconnected and not required: UC_Cam2",
        ) in _triples(report)

    def test_a_down_condition_in_an_all_required_preset_is_a_note(
        self, engine, monkeypatch
    ):
        """Every row required (the default): a condition is still not needed, as on the worker."""
        tree = ["UC_Cam1", "UC_Cam1.scalars", "UC_Cam1.acq_timestamp"]
        tree += ["U_Gauge", "U_Gauge.scalars", "U_Gauge.pressure"]  # no stamp
        monkeypatch.setattr(
            submit_preflight,
            "_make_default_client",
            lambda experiment: _FakeQueueClient(devices=tree),
        )
        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_disconnected",
            lambda experiment, device_names, *, timeout: ["U_Gauge"],
        )
        preset = _preset(
            devices=[{"device": "UC_Cam1"}, {"device": "U_Gauge", "save_images": False}]
        )
        report = run_submit_preflight(preset, "Undulator")
        assert report.refusal is None and report.questions == []
        assert (
            "gateway_liveness",
            "passed",
            "left out, disconnected and not required: U_Gauge",
        ) in _triples(report)

    def test_a_fly_run_never_needs_the_box(self, engine, monkeypatch):
        """The worker drives no box in fly mode and never judges it: its being down asks nothing."""
        probed: list[list[str]] = []

        def probe(experiment, device_names, *, timeout):
            probed.append(list(device_names))
            return ["U_DG645_ShotControl"]

        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_disconnected", probe
        )
        preset = _preset(
            plan={"name": "count", "kwargs": {"num": 2, "acquisition": "fly"}},
            trigger_profile="HTU-Test",
        )
        report = run_submit_preflight(preset, "Undulator", trigger_profile=_profile())
        assert report.refusal is None and report.questions == []
        assert all("U_DG645_ShotControl" not in names for names in probed)

    def test_a_fly_run_naming_no_profile_never_judges_the_default(
        self, engine, monkeypatch
    ):
        """The worker builds no default profile for such a run: a broken default refuses nothing."""
        monkeypatch.setattr(
            submit_preflight,
            "_make_default_resolver",
            lambda experiment: _FakeResolver(
                {"HTU-Test": _profile()}, default="HTU-Test"
            ),
        )
        monkeypatch.setattr(
            submit_preflight,
            "native_profile_refusal",
            lambda profile, experiment, resolver: "stale native role",
        )
        fly = _preset(
            plan={"name": "count", "kwargs": {"num": 2, "acquisition": "fly"}}
        )
        assert run_submit_preflight(fly, "Undulator").refusal is None
        # strict uses the default profile, so it is judged; so is a fly run naming it
        assert (
            run_submit_preflight(_preset(), "Undulator").refusal == "stale native role"
        )
        named = _preset(
            plan={"name": "count", "kwargs": {"num": 2, "acquisition": "fly"}},
            trigger_profile="HTU-Test",
        )
        assert run_submit_preflight(named, "Undulator").refusal == "stale native role"

    def test_every_listed_device_down_is_still_a_question(self, engine, monkeypatch):
        """None needed, all down: the worker refuses the run, so the operator is told."""
        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_disconnected",
            lambda experiment, device_names, *, timeout: list(device_names),
        )
        preset = _preset(
            devices=[
                {"device": "UC_Cam1", "required": False},
                {"device": "UC_Cam2", "save_images": False, "required": False},
            ]
        )
        (question,) = run_submit_preflight(preset, "Undulator").questions
        assert "Every device the scan lists is Disconnected" in question.message
        assert "refuses the run" in question.message

    def test_a_sweep_axis_device_is_probed_and_refuses(self, engine, monkeypatch):
        calls: list[list[str]] = []

        def probe(experiment, device_names, *, timeout):
            calls.append(list(device_names))
            return ["U_S1H"]

        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_disconnected", probe
        )
        sweep = {
            "trajectory": {
                "kind": "axes",
                "axes": [
                    {
                        "kind": "range",
                        "axis": "U_S1H:Current",
                        "start": 0,
                        "stop": 1,
                        "num": 2,
                    }
                ],
            }
        }
        preset = _preset(
            devices=[{"device": "UC_Cam1"}],
            plan={"name": "sweep", "kwargs": {"sweep": sweep}},
        )
        (question,) = run_submit_preflight(preset, "Undulator").questions
        assert calls == [["UC_Cam1", "U_S1H"]]
        assert "U_S1H" in question.message and "Not required" not in question.message

    def test_unreadable_liveness_is_fail_open(self, engine):
        engine["CONNECTED"] = None  # CA read failed — not a verdict
        report = run_submit_preflight(_preset(), "Undulator")
        assert not [q for q in report.questions if q.check == "gateway_liveness"]

    def test_device_less_preset_skips_the_liveness_check(self, engine):
        report = run_submit_preflight(_preset(devices=[]), "Undulator")
        assert report.refusal is None
        assert _triples(report) == [
            ("validate", "passed", ""),
            ("worker_ready", "passed", ""),
        ]


_REAL_PROBE_GATEWAY_MONITORS = liveness.probe_gateway_monitors


class TestGatewayMonitors:
    """#1406: a gateway that answers gets but delivers no monitors refuses the submit.

    The real probe runs over a fake ``aioca`` whose one channel connects
    ``connect`` seconds after first use (``None``: never): a get waits for
    the connect within its timeout, and ``camonitor`` delivers the value
    ``late`` seconds after the connect, or never, until it is closed.
    Nothing touches the network.
    """

    PV = "undulator:cagateway:heartbeat"

    @pytest.fixture
    def aioca(self, engine, monkeypatch):
        monkeypatch.setattr(
            liveness, "probe_gateway_monitors", _REAL_PROBE_GATEWAY_MONITORS
        )
        monkeypatch.setattr(submit_preflight, "_MONITOR_TIMEOUT_S", 0.1)
        monkeypatch.setattr(submit_preflight, "_MONITOR_GRACE_S", 0.3)
        state = {
            "connect": 0.0,
            "deliver": True,
            "late": 0.0,
            "fail_get": set(),  # indices of gets that fail
            "subscribed": [],
            "closed": 0,
            "gets": [],
            "t0": None,
        }
        module = ModuleType("aioca")

        def connected_in(loop):
            if state["t0"] is None:
                state["t0"] = loop.time()
            if state["connect"] is None:
                return None
            return max(state["t0"] + state["connect"] - loop.time(), 0.0)

        def camonitor(pv, callback, **_):
            loop = asyncio.get_running_loop()
            state["subscribed"].append(pv)
            wait = connected_in(loop)
            handle = None
            if state["deliver"] and wait is not None:
                handle = loop.call_later(wait + state["late"], callback, 7)

            def close():
                state["closed"] += 1
                if handle is not None:
                    handle.cancel()

            return SimpleNamespace(close=close)

        async def caget(pv, timeout=None, datatype=None):
            index = len(state["gets"])
            state["gets"].append(pv)
            wait = connected_in(asyncio.get_running_loop())
            if wait is None or wait > timeout or index in state["fail_get"]:
                raise TimeoutError("no answer")
            await asyncio.sleep(wait)
            return 7

        module.camonitor = camonitor
        module.caget = caget
        monkeypatch.setitem(sys.modules, "aioca", module)
        return state

    @staticmethod
    def _outcome(report):
        return next(o for o in _triples(report) if o[0] == "gateway_monitors")

    def test_a_get_then_the_value_on_subscribe_passes(self, aioca):
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert self._outcome(report) == ("gateway_monitors", "passed", "")
        assert aioca["gets"] == [self.PV]  # healthy: one get, then the value
        assert aioca["subscribed"] == [self.PV]
        assert aioca["closed"] == 1

    def test_a_value_late_inside_the_grace_passes(self, aioca):
        """After the first wait, before the grace ends: delivered, never withheld."""
        aioca["late"] = 0.2
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert self._outcome(report)[1] == "passed"
        assert aioca["gets"] == [self.PV, self.PV]
        assert aioca["subscribed"] == [self.PV] and aioca["closed"] == 1

    def test_a_slow_first_get_inside_its_budget_passes(self, aioca):
        aioca["connect"] = 0.07
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert self._outcome(report)[1] == "passed"

    def test_a_channel_connecting_after_the_first_budget_is_never_refused(self, aioca):
        """The restart case: it connects late and then answers; not judged, not refused."""
        aioca["connect"] = 0.15
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert self._outcome(report)[1] == "skipped"

    def test_a_failed_first_get_is_unreachable_without_a_subscribe(self, aioca, caplog):
        aioca["connect"] = None
        with caplog.at_level("WARNING", logger="geecs_bluesky.qs_client"):
            report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert self._outcome(report)[1] == "skipped"
        assert ("gateway_liveness", "passed", "") in _triples(report)
        assert aioca["gets"] == [self.PV] and aioca["subscribed"] == []
        assert any("gateway_monitors" in r.message for r in caplog.records)

    def test_a_failed_second_get_is_unreachable(self, aioca):
        aioca["deliver"], aioca["fail_get"] = False, {1}
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert self._outcome(report)[1] == "skipped"
        assert aioca["closed"] == 1

    def test_silent_through_the_grace_with_gets_answering_is_a_refusal(self, aioca):
        aioca["deliver"] = False
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is not None
        assert "answers gets but delivers no monitors" in report.refusal
        assert "restarts itself" in report.refusal
        assert "restart geecs-ca-gateway on its host" in report.refusal
        assert "Gets answer, no monitors" in report.refusal
        assert "py-spy" not in report.refusal
        assert aioca["gets"] == [self.PV, self.PV]
        assert aioca["subscribed"] == [self.PV] and aioca["closed"] == 1

    def test_the_refusal_is_never_a_question(self, aioca):
        """Nothing to acknowledge: no question, and the liveness check never ran."""
        aioca["deliver"] = False
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is not None
        assert report.questions == []
        assert [check for check, *_ in _triples(report)] == ["validate", "worker_ready"]

    def test_a_missing_ca_extra_is_skipped_not_raised(self, aioca, monkeypatch):
        monkeypatch.setitem(sys.modules, "aioca", None)  # import raises
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert self._outcome(report)[1] == "skipped"
        assert ("gateway_liveness", "passed", "") in _triples(report)  # still runs

    def test_a_submit_with_no_devices_is_not_probed(self, aioca):
        """As ``gateway_liveness``: nothing to probe when the run lists no device and no box."""
        aioca["deliver"] = False
        report = run_submit_preflight(_preset(devices=[]), "Undulator")
        assert report.refusal is None
        assert aioca["gets"] == [] and aioca["subscribed"] == []

    def test_a_device_less_preset_with_a_box_is_probed(self, aioca, monkeypatch):
        aioca["deliver"] = False
        resolver = _FakeResolver({"HTU-Test": _profile()}, default="HTU-Test")
        report = run_submit_preflight(
            _preset(devices=[]), "Undulator", resolver=resolver
        )
        assert report.refusal is not None
        assert aioca["subscribed"] == [self.PV]


class TestTriggerProfileLiveness:
    """GEECS-Plugins#852 part 2: the box's devices are on the liveness list."""

    @staticmethod
    def _probed(monkeypatch) -> list[list[str]]:
        calls: list[list[str]] = []

        def probe(experiment, device_names, *, timeout):
            calls.append(list(device_names))
            return list(device_names)  # everything down: the question names all

        monkeypatch.setattr(
            "geecs_bluesky.devices.ca.liveness.probe_disconnected", probe
        )
        return calls

    def test_the_presets_profile_devices_join_the_list(self, engine, monkeypatch):
        calls = self._probed(monkeypatch)
        resolver = _FakeResolver({"HTU-LaserOFF": _profile("HTU-LaserOFF")})
        report = run_submit_preflight(
            _preset(trigger_profile="HTU-LaserOFF"), "Undulator", resolver=resolver
        )
        # Every device the profile writes, after the preset's, no duplicates.
        assert calls == [["UC_Cam1", "UC_Cam2", "U_DG645_ShotControl", "U_Shutter"]]
        (question,) = [q for q in report.questions if q.check == "gateway_liveness"]
        assert "U_DG645_ShotControl" in question.message

    def test_the_experiment_default_profile_is_used_when_the_preset_names_none(
        self, engine, monkeypatch
    ):
        calls = self._probed(monkeypatch)
        resolver = _FakeResolver({"HTU-Test": _profile()}, default="HTU-Test")
        run_submit_preflight(_preset(), "Undulator", resolver=resolver)
        assert calls == [["UC_Cam1", "UC_Cam2", "U_DG645_ShotControl", "U_Shutter"]]

    def test_a_device_less_preset_still_probes_the_box(self, engine, monkeypatch):
        calls = self._probed(monkeypatch)
        resolver = _FakeResolver({"HTU-Test": _profile()}, default="HTU-Test")
        report = run_submit_preflight(
            _preset(devices=[]), "Undulator", resolver=resolver
        )
        assert calls == [["U_DG645_ShotControl", "U_Shutter"]]
        assert [q.check for q in report.questions] == ["gateway_liveness"]

    def test_an_unresolvable_profile_is_fail_open(self, engine, monkeypatch, caplog):
        calls = self._probed(monkeypatch)
        resolver = _FakeResolver({})  # the named profile does not exist here
        with caplog.at_level("WARNING", logger="geecs_bluesky.qs_client"):
            report = run_submit_preflight(
                _preset(trigger_profile="HTU-Missing"), "Undulator", resolver=resolver
            )
        assert calls == [["UC_Cam1", "UC_Cam2"]]  # the preset's devices alone
        assert report.refusal is None
        assert any("HTU-Missing" in r.message for r in caplog.records)

    def test_the_default_resolver_seam_is_used_when_none_is_given(
        self, engine, monkeypatch
    ):
        calls = self._probed(monkeypatch)
        monkeypatch.setattr(
            submit_preflight,
            "_make_default_resolver",
            lambda experiment: _FakeResolver(
                {"HTU-Test": _profile()}, default="HTU-Test"
            ),
        )
        run_submit_preflight(_preset(), "Undulator")
        assert calls == [["UC_Cam1", "UC_Cam2", "U_DG645_ShotControl", "U_Shutter"]]


class TestWorkerReady:
    """#793 part 2: the execution surface is checked before queueing."""

    def test_closed_environment_is_a_refusal_naming_the_recovery(
        self, engine, monkeypatch
    ):
        fake = _FakeQueueClient(
            status=QueueStatus(connected=True, re_state=None, worker_exists=False)
        )
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is not None
        assert "worker environment is closed" in report.refusal
        assert "geecs-qserver-ready" in report.refusal
        assert "qserver environment open" in report.refusal
        assert fake.closed == 1

    def test_missing_plan_is_a_refusal_listing_what_is_allowed(
        self, engine, monkeypatch
    ):
        fake = _FakeQueueClient(plans=["mv", "scan"])
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is not None
        assert "count" in report.refusal and "mv" in report.refusal

    def test_the_presets_own_plan_is_what_is_expected(self, engine, monkeypatch):
        fake = _FakeQueueClient(plans=["sweep"])
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        preset = _preset(
            plan={
                "name": "sweep",
                "kwargs": {
                    "sweep": {
                        "trajectory": {
                            "kind": "axes",
                            "axes": [
                                {
                                    "kind": "range",
                                    "axis": "U_S1H:Current",
                                    "start": 0,
                                    "stop": 1,
                                    "num": 2,
                                }
                            ],
                        }
                    }
                },
            }
        )
        report = run_submit_preflight(preset, "Undulator")
        assert report.refusal is None
        assert ("worker_ready", "passed", "") in _triples(report)

    def test_an_unknown_device_not_required_is_left_out_not_refused(
        self, engine, monkeypatch
    ):
        """As the submit leaves it out: the outcome names it, nothing refuses."""
        fake = _FakeQueueClient(devices=["UC_Cam1", "UC_Cam1.acq_timestamp"])
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        preset = _preset(
            devices=[
                {"device": "UC_Cam1"},
                {"device": "UC_Off", "required": False, "save_images": False},
            ]
        )
        report = run_submit_preflight(preset, "Undulator")
        assert report.refusal is None
        assert (
            "worker_ready",
            "passed",
            "left out, unknown to the worker and not required: UC_Off",
        ) in _triples(report)

    def test_an_unknown_required_device_is_still_refused(self, engine, monkeypatch):
        fake = _FakeQueueClient(devices=["UC_Cam1", "UC_Cam1.acq_timestamp"])
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        preset = _preset(
            devices=[
                {"device": "UC_Cam1", "required": False},
                {"device": "UC_Need", "save_images": False},
            ]
        )
        report = run_submit_preflight(preset, "Undulator")
        assert report.refusal and "UC_Need.scalars" in report.refusal

    def test_unknown_device_reference_is_a_refusal(self, engine, monkeypatch):
        fake = _FakeQueueClient(devices=["UC_Cam1", "UC_Cam1.scalars"])
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        preset = _preset(
            devices=[
                {"device": "UC_Cam1"},
                {"device": "UC_Typo", "save_images": False},
            ],
            plan={
                "name": "sweep",
                "kwargs": {
                    "sweep": {
                        "trajectory": {
                            "kind": "axes",
                            "axes": [
                                {
                                    "kind": "range",
                                    "axis": "U_S1H:Current",
                                    "start": 0,
                                    "stop": 1,
                                    "num": 2,
                                }
                            ],
                        }
                    }
                },
            },
            trigger_profile="HTU-Normal",
        )
        report = run_submit_preflight(preset, "Undulator")
        assert report.refusal is not None
        assert "UC_Typo.scalars" in report.refusal and "U_S1H.current" in report.refusal
        assert "HTU-Normal" not in report.refusal

    def test_unreachable_manager_is_skipped_not_refused(self, engine, monkeypatch):
        fake = _FakeQueueClient(status=QueueStatus(connected=False, detail="timeout"))
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        skipped = [o for o in _triples(report) if o[0] == "worker_ready"]
        assert skipped and skipped[0][1] == "skipped"

    def test_stub_client_is_skipped(self, engine, monkeypatch):
        monkeypatch.setattr(
            submit_preflight, "_make_default_client", lambda e: StubQueueClient()
        )
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        assert (
            "worker_ready",
            "skipped",
            "no [qserver] config — submission is off",
        ) in (_triples(report))

    def test_unanswered_plan_list_is_skipped_with_a_note_not_passed(
        self, engine, monkeypatch
    ):
        fake = _FakeQueueClient(plans_error=TimeoutError("vpn"))
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is None
        outcome = next(o for o in _triples(report) if o[0] == "worker_ready")
        assert outcome[1] == "skipped" and outcome[2]

    def test_opening_environment_is_a_refusal_saying_retry(self, engine, monkeypatch):
        fake = _FakeQueueClient(
            status=QueueStatus(
                connected=True,
                re_state=None,
                manager_state="creating_environment",
                worker_exists=False,
            )
        )
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is not None and "retry" in report.refusal.lower()

    def test_empty_plan_list_is_a_refusal(self, engine, monkeypatch):
        fake = _FakeQueueClient(plans=[])
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
        report = run_submit_preflight(_preset(), "Undulator")
        assert report.refusal is not None

    def test_owned_client_is_closed_but_a_passed_one_is_not(self, engine, monkeypatch):
        owned = _FakeQueueClient()
        monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: owned)
        run_submit_preflight(_preset(), "Undulator")
        assert owned.closed == 1
        passed = _FakeQueueClient()
        report = run_submit_preflight(_preset(), "Undulator", client=passed)
        assert passed.status_calls == 1 and passed.closed == 0
        assert ("worker_ready", "passed", "") in _triples(report)


class TestBuildSubmissionRecord:
    def test_builds_an_aware_timestamp_and_outcomes(self):
        record = build_submission_record(
            [
                PreflightOutcome(check="validate", result=PreflightCheckResult.PASSED),
                PreflightOutcome(
                    check="gateway_liveness",
                    result=PreflightCheckResult.CONTINUED,
                    detail="x down",
                ),
            ],
            client="geecs-console 0.21.0",
        )
        assert record.client == "geecs-console 0.21.0"
        from datetime import datetime

        assert datetime.fromisoformat(record.submitted_at).tzinfo is not None
        assert [o.check for o in record.preflight] == ["validate", "gateway_liveness"]
        assert record.preflight[1].result.value == "continued"

    def test_record_survives_the_queue_dump(self):
        from geecs_schemas import SubmissionRecord

        record = build_submission_record([], client="c")
        again = SubmissionRecord.model_validate(record.model_dump(mode="json"))
        assert again.client == "c"


class TestReportShape:
    def test_default_report_is_empty(self):
        report = PreflightReport()
        assert report.refusal is None
        assert report.outcomes == [] and report.questions == []

    def test_outcomes_are_the_schema_model(self):
        report = PreflightReport()
        report.passed("validate")
        report.skipped("worker_ready", "unreachable")
        assert all(isinstance(o, PreflightOutcome) for o in report.outcomes)
        assert [o.result for o in report.outcomes] == [
            PreflightCheckResult.PASSED,
            PreflightCheckResult.SKIPPED,
        ]


class TestAcquisitionRules:
    """The expansion over the manager's device tree, and the retired mode."""

    TREE = [
        "UC_Plugin",
        "UC_Plugin.scalars",
        "UC_Plugin.hdf",
        "UC_Plugin.acq_timestamp",
        "UC_Native",
        "UC_Native.scalars",
        "UC_Native.save",
        "UC_Native.acq_timestamp",
        "U_ICT",
        "U_ICT.scalars",
        "U_ICT.acq_timestamp",
        "U_Gauge",
        "U_Gauge.scalars",
    ]

    def test_a_condition_is_left_out_of_required(self, engine):
        """A device with no stamp (a free-running gauge) is a condition, read in
        every row, whatever its ``required`` says: the client leaves it out.
        """
        from geecs_bluesky.qs_client.presets import expand_preset

        preset = _preset(
            devices=[{"device": "UC_Plugin", "required": False}, {"device": "U_Gauge"}]
        )
        item = expand_preset(preset, device_tree=set(self.TREE))
        assert item.args[0] == ["UC_Plugin", "U_Gauge"]
        assert item.kwargs["required"] == []

    def test_a_gated_preset_is_refused_before_the_manager_is_asked(
        self, engine, monkeypatch
    ):
        """The retired mode is refused at ``validate``, in its own words."""
        monkeypatch.setattr(
            submit_preflight,
            "_make_default_client",
            lambda e: pytest.fail("the manager must not be asked about it"),
        )
        preset = _preset(
            devices=[{"device": "UC_Plugin"}],
            plan={"name": "count", "kwargs": {"num": 3, "acquisition": "gated"}},
        )
        report = run_submit_preflight(preset, "TestExp")
        assert report.refusal and "acquisition='gated' is retired" in report.refusal
        assert "use acquisition='strict'" in report.refusal
        assert _triples(report) == [] and report.questions == []


class TestInlineTriggerProfile:
    """A draft profile checked by the worker's own rules before it is saved (the configurator's dry run)."""

    def test_the_inline_document_replaces_the_one_on_disk(self, engine, monkeypatch):
        calls = TestTriggerProfileLiveness._probed(monkeypatch)
        on_disk = _FakeResolver({"HTU-LaserOFF": _profile("HTU-LaserOFF")})
        draft = _profile("HTU-LaserOFF", device="U_DG645_New")
        run_submit_preflight(
            _preset(trigger_profile="HTU-LaserOFF"),
            "Undulator",
            resolver=on_disk,
            trigger_profile=draft,
        )
        assert calls == [["UC_Cam1", "UC_Cam2", "U_DG645_New", "U_Shutter"]]

    def test_a_scan_mode_draft_refuses_a_fly_preset_naming_it(self, engine):
        draft = _profile("HTU-LaserOFF").model_copy(update={"use_scan_mode": True})
        on_disk = _FakeResolver({"HTU-LaserOFF": _profile("HTU-LaserOFF")})
        preset = _preset(
            trigger_profile="HTU-LaserOFF",
            plan={"name": "count", "kwargs": {"num": 2, "acquisition": "fly"}},
        )
        report = run_submit_preflight(
            preset,
            "Undulator",
            resolver=on_disk,
            trigger_profile=draft,
            client=_FakeQueueClient(),
        )
        assert report.refusal and "scan mode" in report.refusal
        # the profile on disk (no scan mode) is not what was checked
        report = run_submit_preflight(
            preset, "Undulator", resolver=on_disk, client=_FakeQueueClient()
        )
        assert report.refusal is None

    def test_the_profile_alone_probes_every_device_it_writes(self, engine, monkeypatch):
        from geecs_bluesky.qs_client import run_trigger_profile_preflight

        calls = TestTriggerProfileLiveness._probed(monkeypatch)
        report = run_trigger_profile_preflight(
            _profile().model_dump(mode="json"), "Undulator"
        )
        assert report.refusal is None
        assert _triples(report)[0] == ("validate", "passed", "")
        assert calls == [["U_DG645_ShotControl", "U_Shutter"]]
        assert [q.check for q in report.questions] == ["gateway_liveness"]

    def test_a_profile_the_worker_cannot_build_is_refused(self, engine, monkeypatch):
        from geecs_bluesky.qs_client import run_trigger_profile_preflight

        calls = TestTriggerProfileLiveness._probed(monkeypatch)
        report = run_trigger_profile_preflight({"name": "empty", "states": {}}, "X")
        assert report.refusal and "names no trigger device" in report.refusal
        assert calls == []  # refused before any read

    def test_a_document_that_does_not_validate_is_refused(self, engine):
        from geecs_bluesky.qs_client import run_trigger_profile_preflight

        report = run_trigger_profile_preflight({"states": "nonsense"}, "X")
        assert report.refusal and _triples(report) == []


def test_a_preset_whose_every_device_is_unknown_is_refused(engine, monkeypatch):
    """The expansion's refusal is the preflight's, never a fail-open skip."""
    fake = _FakeQueueClient(devices=["UC_Other", "UC_Other.acq_timestamp"])
    monkeypatch.setattr(submit_preflight, "_make_default_client", lambda e: fake)
    preset = _preset(devices=[{"device": "UC_Gone", "required": False}])
    report = run_submit_preflight(preset, "Undulator")
    assert report.refusal and "knows none of its devices" in report.refusal
