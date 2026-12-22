"""Columns of words: tiled_schema.word_cells / text_columns and binning.summarize_words."""

from __future__ import annotations

import numpy as np
import pandas as pd

from geecs_data_utils import tiled_schema
from geecs_data_utils.data.binning import summarize_words

FRAME = pd.DataFrame(
    {
        "Shotnumber": [1, 2, 3, 4, 5],
        "GasJetOn": ["on", "on", "off", " on ", np.nan],
        "charge": [1.0, 2.0, np.nan, 4.0, 5.0],
        "mostly numbers": [1.0, "x", 3.0, 4.0, 5.0],
        "blank": ["", " ", np.nan, "", ""],
        "flag": [True, False, True, True, False],
        "when": pd.to_datetime(["2026-12-02"] * 5),
    }
)


def test_a_column_of_words_and_nothing_else():
    assert tiled_schema.text_columns(FRAME) == ["GasJetOn"]
    words = tiled_schema.word_cells(FRAME, "GasJetOn")
    assert list(words) == ["on", "on", "off", "on"]  # stripped, the NaN dropped
    assert list(words.index) == [0, 1, 2, 3]


def test_numbers_blanks_booleans_and_dates_are_not_words():
    for column in ("charge", "mostly numbers", "blank", "flag", "when", "absent"):
        assert tiled_schema.word_cells(FRAME, column) is None, column


def test_disjoint_from_the_plot_picks():
    words = set(tiled_schema.text_columns(FRAME))
    assert not words & set(tiled_schema.plottable_columns(FRAME))


def test_counts_most_common_first_ties_in_order():
    out = summarize_words(FRAME, ["GasJetOn", "charge", "absent"])
    assert list(out) == ["GasJetOn"]  # numbers and absent columns left out
    s = out["GasJetOn"]
    assert s.counts == {"on": 3, "off": 1} and s.unknown == 1
    assert s.label == "mixed" and s.detail == "on 3 · off 1 · unknown 1"
    tie = pd.DataFrame({"w": ["b", "a", "a", "b"]})
    assert list(summarize_words(tie, ["w"])["w"].counts) == ["b", "a"]
