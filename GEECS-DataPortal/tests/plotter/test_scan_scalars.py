"""The Images page's scan scalars: picked s-file columns summarized under the conditions."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_schemas.plot_settings import MAX_SCALARS, PlotterSettings
from geecs_portal.plotter import multi, scans
from geecs_portal.plotter.settings import SettingsError, merged
import pandas as pd

from tests.plotter.conftest import CAM, SCAN_VARIABLE, post, write_scan

CHARGE = "U_ICT charge"  # 10, 12, NaN, 30 in Scan001
CHARGE_ABOVE_11 = (
    '{"groups":[{"conditions":[{"column":"U_ICT charge","low":11,"high":"inf"}]}],'
    '"nan_policy":"exclude"}'
)


class TestSettings:
    def test_none_by_default_and_an_old_set_opens(self) -> None:
        s = PlotterSettings.model_validate({"schema_version": 1})
        assert s.image_scalars == [] and s.image_scalar_stat == "mean_std"

    def test_add_drop_and_the_statistic(self) -> None:
        s = merged(PlotterSettings(), {"scaladd": CHARGE})
        s = merged(s, {"scaladd": SCAN_VARIABLE})
        s = merged(s, {"scaladd": CHARGE})  # already there: once
        assert s.image_scalars == [CHARGE, SCAN_VARIABLE]
        s = merged(s, {"scaldrop": CHARGE, "scalstat": "median_iqr"})
        assert s.image_scalars == [SCAN_VARIABLE]
        assert s.image_scalar_stat == "median_iqr"
        with pytest.raises(SettingsError):
            merged(s, {"scalstat": "mode"})

    def test_at_most_max(self) -> None:
        s = PlotterSettings(image_scalars=[f"c{i}" for i in range(MAX_SCALARS)])
        with pytest.raises(SettingsError, match="at most"):
            merged(s, {"scaladd": "one more"})


def test_nothing_shows_until_a_scalar_is_picked(
    client: TestClient, camera: Path
) -> None:
    page = post(client, scan=1, page="images", device=CAM)
    assert 'id="scan-scalars"' not in page
    assert 'id="scalars-group"' in page and "none: pick a column" in page


def test_the_line_under_the_conditions(client: TestClient, camera: Path) -> None:
    post(client, scan=1, page="images", device=CAM, scaladd=SCAN_VARIABLE)
    page = post(client, scan=1, page="images", scaladd=CHARGE)
    assert 'id="scan-scalars"' in page
    assert "U_Jet Position: 1.5 ± 0.5774" in page
    assert "U_ICT charge: 17.33 ± 11.02 (n=3)" in page  # the NaN shot left out
    assert "mean ± std over 4 shots" in page
    # the copied grid's line
    found = re.search(r'data-scalars="([^"]*)"', page)
    line = json.loads(html.unescape(found.group(1)))
    assert line.startswith("U_Jet Position: 1.5 ± 0.5774  ·  U_ICT charge:")
    assert line.endswith("(mean ± std over 4 shots)")


def test_the_shot_filters_apply(client: TestClient, camera: Path) -> None:
    body = client.get(
        "/api/images/scalars",
        params={
            "day": "2026-10-02",
            "scan": 1,
            "cols": json.dumps([CHARGE, "not here"]),
            "stat": "median_iqr",
            "filters": CHARGE_ABOVE_11,
        },
    )
    assert body.status_code == 200 and body.headers["cache-control"] == "no-cache"
    got = body.json()
    assert got["shots"] == 2  # 12 and 30
    charge, absent = got["scalars"]
    assert charge["center"] == pytest.approx(21.0)
    assert charge["text"] == "U_ICT charge: 21 [16.5 – 25.5]"
    assert absent["missing"] and absent["text"] == "not here: not in this scan"
    assert "summarize_columns" in got["code"] and "shot_rows" in got["code"]


def test_the_route_refuses_bad_parameters(client: TestClient, camera: Path) -> None:
    base = {"day": "2026-10-02", "scan": 1}
    assert (
        client.get("/api/images/scalars", params={**base, "cols": "x"}).status_code
        == 400
    )
    bad_stat = {**base, "cols": "[]", "stat": "mode"}
    assert client.get("/api/images/scalars", params=bad_stat).status_code == 400


JET = "MANPAR GasJetOn"  # words: on, on, off, on, blank in Scan003


@pytest.fixture
def worded(share: Path) -> Path:
    """Scan003 carries a column of words beside its numbers."""
    return write_scan(
        share,
        3,
        pd.DataFrame(
            {
                "Shotnumber": [1, 2, 3, 4, 5],
                "U_ICT charge": [1.0, 2.0, 3.0, 4.0, 5.0],
                JET: ["on", "on", "off", "on", ""],
                "Mode": ["seed"] * 5,
            }
        ),
    )


def _scalars(client: TestClient, cols: list[str], **extra: str) -> dict:
    body = client.get(
        "/api/images/scalars",
        params={"day": "2026-10-02", "scan": 3, "cols": json.dumps(cols), **extra},
    )
    assert body.status_code == 200
    return body.json()


def test_a_column_of_words_tallies(client: TestClient, worded: Path) -> None:
    got = _scalars(client, [JET, "Mode", CHARGE])
    jet, mode, charge = got["scalars"]
    assert jet["text"] == "MANPAR GasJetOn: mixed (on 3 · off 1 · unknown 1)"
    assert jet["words"] == {"on": 3, "off": 1} and jet["count"] == 4
    assert "center" not in jet and not jet["missing"]
    assert mode["text"] == "Mode: seed"  # one word, every shot: no count
    assert charge["text"] == "U_ICT charge: 3 ± 1.581"
    assert "summarize_words" in got["code"]


def test_the_shot_filters_apply_to_words(client: TestClient, worded: Path) -> None:
    above_2 = CHARGE_ABOVE_11.replace("11", "2.5")
    got = _scalars(client, [JET], filters=above_2)
    assert got["shots"] == 3  # shots 3, 4 and 5
    assert (
        got["scalars"][0]["text"] == "MANPAR GasJetOn: mixed (off 1 · on 1 · unknown 1)"
    )


def test_the_picker_offers_words_and_the_line_shows_them(
    client: TestClient, worded: Path
) -> None:
    page = post(client, scan=3, page="images", device=CAM)
    assert f'<option value="{JET}">' in page  # offered as a scan scalar
    page = post(client, scan=3, page="images", scaladd=JET)
    assert "MANPAR GasJetOn: mixed (on 3 · off 1 · unknown 1)" in page
    assert (
        "not in this scan"
        not in page.split('id="scalars-group"')[1].split("</details>")[0]
    )


def test_one_word_with_gaps_and_a_stray_cell_in_numbers() -> None:
    frame = pd.DataFrame({"flag": ["on", "on", ""], "charge": [1.0, "bad", 3.0]})
    got = scans.scan_scalars(frame, frozenset({2}), ["flag", "charge"], "mean_std")
    flag, charge = got["scalars"]
    assert flag["text"] == "flag: on"  # every kept shot agrees
    # the column is numbers over the scan: its kept stray cell is not a word
    assert charge["text"] == "charge: no values" and "words" not in charge
    gaps = scans.scan_scalars(frame, None, ["flag"], "mean_std")["scalars"][0]
    assert gaps["text"] == "flag: on (on 2 · unknown 1)"


def test_words_over_several_scans_and_numbers_win() -> None:
    main = pd.DataFrame({"j": ["on", "off"], "w": ["a", "b"]})
    extra = pd.DataFrame({"j": [0.0, 1.0], "v": ["x", "y"]})
    picks = list(multi.column_coverage({"m": main, "e": extra}))
    assert picks == ["j"]  # numbers in one scan: a pick, offered once
    assert multi.text_columns([main, extra], picks) == ["w", "v"]
