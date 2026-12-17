"""A measure's numbers, changed while the analysis runs: what is taken, refused, flagged and put back."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import yaml
from conftest import LIVE_MEASURE, frog_trace

from geecs_live_analysis.analysis import (
    FLAG_EDITED,
    Analyzer,
    LiveRecipeError,
    RawFrame,
)
from geecs_live_analysis.config import load_config, read_recipe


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
