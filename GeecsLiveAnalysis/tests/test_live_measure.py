"""A measure's numbers, changed while the analysis runs: what is taken, refused, flagged and put back."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from conftest import LIVE_MEASURE, frog_trace

from geecs_live_analysis import analysis
from geecs_live_analysis.analysis import (
    FLAG_EDITED,
    Analyzer,
    LiveRecipeError,
    RawFrame,
)
from geecs_live_analysis.config import load_config, read_recipe
from geecs_live_analysis.ioc import Records


def analyzer_of(path, **changes) -> Analyzer:
    if changes:
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **changes}))  # fmt: skip
    config = load_config(path)
    return Analyzer(config, read_recipe(config.recipe))


FRAME = RawFrame(frog_trace(), 7, 100.0)


def test_a_number_put_is_the_recipe_with_that_number(live_frog_path):
    live = analyzer_of(live_frog_path)
    before = live.analyze(FRAME)
    assert live.measure == live.file_measure and list(live.measure) == LIVE_MEASURE
    live.apply_measure("delt", 0.6)
    after = live.analyze(FRAME)
    # the numbers are those of a recipe file that says so
    file = live.recipe_file.path
    document = yaml.safe_load(file.read_text())
    document["measure"]["delt"] = 0.6
    said = file.with_name("said.yaml")
    said.write_text(yaml.safe_dump(document))
    offline = Analyzer(live.config, read_recipe(said)).analyze(FRAME)
    assert after.scalars == offline.scalars != before.scalars
    assert after.flags & FLAG_EDITED and not before.flags & FLAG_EDITED
    assert (live.revision, after.revision) == (1, 1) and live.superseded(before)
    assert live.measure_edits == '{"delt":0.6}'
    text = live.steps + '\n{"delt":0.6}'
    assert live.applied == f"{live.recipe_file.identity}+{hashlib.sha256(text.encode()).hexdigest()[:12]}"  # fmt: skip
    # a second number keeps the first
    live.apply_measure("iterations", 20)
    assert live.measure["delt"] == 0.6 and live.recipe.analysis.measure.iterations == 20
    live.revert()
    assert (
        not live.edited
        and live.measure_edits == ""
        and live.applied == live.recipe_file.identity
    )
    assert live.analyze(FRAME).scalars == before.scalars


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("iterations", 0),
        ("iterations", 5000),
        ("delt", 0.0),
        ("delt", float("nan")),
        ("dellam", 0.0),
        ("target_error", -1.0),
    ],  # fmt: skip
)
def test_what_the_measure_refuses_changes_nothing(live_frog_path, name, value):
    live = analyzer_of(live_frog_path)
    with pytest.raises(LiveRecipeError, match=name):
        live.apply_measure(name, value)
    assert live.revision == 0 and not live.edited


def test_a_number_that_changes_what_is_served_is_refused(live_frog_path):
    live = analyzer_of(live_frog_path, live_measure=["N"])
    with pytest.raises(LiveRecipeError, match="serves"):
        live.apply_measure("N", 128)
    assert live.revision == 0


@pytest.mark.parametrize("name", ["no_such", "kind", "delay_step"])
def test_only_a_number_of_the_measure_can_be_live(live_frog_path, name):
    with pytest.raises(LiveRecipeError, match=name):
        analyzer_of(live_frog_path, live_measure=[name])


def test_steps_and_numbers_are_edited_together(live_frog_path):
    live = analyzer_of(live_frog_path, live_steps=True)
    steps, compiled = live.check_steps('[{"step": "clip_below", "level": 2}]')
    live.apply_measure("starts", 2)  # taken between the steps' check and their take
    live.take(steps, compiled)
    assert live.recipe.analysis.measure.starts == 2
    assert live.recipe.analysis.steps[0].level == 2
    live.apply_measure("starts", 3)
    assert live.recipe.analysis.steps[0].level == 2


def test_a_slow_edit_is_reverted_whole(live_frog_path):
    live = analyzer_of(live_frog_path)
    live.apply_measure("starts", 20)
    assert not live.revert_if(0) and live.revert_if(1)
    assert live.measure == live.file_measure and live.revision == 2
    assert not live.revert_if(2)
    assert np.isfinite(live.analyze(FRAME).scalars["frog_error"])


@pytest.mark.parametrize("live_steps", [False, True])
def test_a_revert_during_a_numbers_check_stays_reverted(live_frog_path, monkeypatch, live_steps):  # fmt: skip
    live = analyzer_of(live_frog_path, live_steps=live_steps)
    live.apply_measure("starts", 20)
    if live_steps:
        live.apply_steps('[{"step": "clip_below", "level": 2}]')
    compiling, once = analysis._compile, []

    def slow(document, name):
        compiled = compiling(document, name)
        if not once:
            once.append(live.revert_if(live.revision))  # the watchdog, meanwhile
        return compiled

    monkeypatch.setattr(analysis, "_compile", slow)
    live.apply_measure("delt", 0.6)
    assert once == [True]
    assert live.measure == {**live.file_measure, "delt": 0.6}
    assert live.recipe.analysis.measure.starts == 4 and not live.recipe.analysis.steps
    assert live.steps == live.file_steps
    # the identity served is of what runs: the file's steps and the one number
    text = live.file_steps + '\n{"delt":0.6}'
    assert live.applied == f"{live.recipe_file.identity}+{hashlib.sha256(text.encode()).hexdigest()[:12]}"  # fmt: skip


def test_a_clients_put_during_a_revert_is_never_swallowed(live_frog_path):
    """The IOC's own write of a revert is known by its value, not by its record."""
    records = object.__new__(Records)
    records.analyzer = live = analyzer_of(live_frog_path)
    shown, errors = {}, []
    records.measure = {n: SimpleNamespace(get=lambda n=n: shown[n], set=lambda v, n=n: shown.update({n: v})) for n in live.measure}  # fmt: skip
    records.settings_error = SimpleNamespace(set=errors.append)
    records._show_settings = lambda rewrite=False: None
    records._own_measure = {}
    live.apply_measure("delt", 0.6)
    shown.update(live.measure)
    live.revert()
    records._rewrite_measure("delt")  # the IOC's write is on its way ...
    assert shown["delt"] == 0.85
    records._measure_put("delt", 0.7)  # ... and a client's is handled first
    assert live.measure["delt"] == 0.7 and errors == [""]
    records._measure_put("delt", 0.85)  # the IOC's own: the record follows what runs
    assert live.measure["delt"] == 0.7 and shown["delt"] == 0.7
    records._measure_put("delt", 0.7)
    assert records._own_measure == {} and errors == [""]
    records._measure_put("delt", 0.7)  # what already runs explains no refusal away
    assert errors == [""]
    # a client's put over the IOC's own write, before that was processed: nothing is left to swallow a later one
    live.revert()
    records._rewrite_measure("delt")
    shown["delt"] = 0.9
    records._measure_put("delt", 0.9)
    assert records._own_measure == {} and live.measure["delt"] == 0.9
    records._measure_put("delt", 0.85)
    assert live.measure["delt"] == 0.85
