"""Manual bins: the viewer's bins (⚙ bins) on the Images strip and the binned plot.

Scan001 of the fake share: shots 1-4, ``Bin #`` 1 1 2 2, the jet at 1 1 2 2,
``U_ICT charge`` 10, 12, NaN, 30; the camera's shot ``n`` is a flat ``10 n``
(shot 3 has no file). Binned by charge with edges 0, 11, 40: shot 1 alone,
shots 2 and 4 together, and shot 3 (no charge) a bin of its own, last.
"""

from __future__ import annotations

import html
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from geecs_data_utils.data.binning import BinningConfig
from PIL import Image

from geecs_portal import analysis
from geecs_portal.plotter import images, scans
from tests.plotter.conftest import CAM, DAY, EXPERIMENT, SCAN_VARIABLE, post

SCAN = {"day": "2026-10-02", "scan": 1}
CHARGE = "U_ICT charge"
BY_CHARGE = BinningConfig(bin_col=CHARGE, bin_edges=(0.0, 11.0, 40.0))


def _frame(share: Path):
    run = scans.find_scan(DAY, 1, experiment=EXPERIMENT, base_path=share)
    return scans.load_frame(run)


def _pixel(response) -> int:
    assert response.status_code == 200, response.text
    return int(np.asarray(Image.open(io.BytesIO(response.content)))[2, 3].flat[0])


class TestResolving:
    def test_bin_by_x_follows_the_x_picked(self) -> None:
        cfg = BinningConfig(bin_col=analysis.FOLLOW_X, bin_count=3, agg="mean")
        assert analysis.follow_x(cfg, CHARGE).bin_col == CHARGE
        # X "" is the shot number: a no-scan splits by it, never one Bin #.
        assert analysis.follow_x(cfg, "").bin_col == analysis.SHOT_COLUMN
        assert analysis.follow_x(cfg, None).bin_col == analysis.SHOT_COLUMN

    def test_bin_number_is_no_manual_binning(self) -> None:
        assert images.manual_binning(BinningConfig(), CHARGE) is None
        assert images.manual_binning(BinningConfig(bin_width=2.0), CHARGE) is None
        assert (
            images.manual_binning(BinningConfig(bin_col="Bin #", bin_count=3), "")
            is None
        )

    def test_only_the_fields_that_pick_shots_are_kept(self) -> None:
        cfg = BinningConfig(bin_col=CHARGE, bin_count=4, agg="mean", err="std")
        kept = images.manual_binning(cfg, None)
        assert kept == BinningConfig(bin_col=CHARGE, bin_count=4)
        text = images.binning_text(kept)
        assert json.loads(text) == {"bin_col": CHARGE, "bin_count": 4}
        assert analysis.parse_bincfg(text) == kept

    @pytest.mark.parametrize(
        "raw", ['{"bin_count": 0}', '{"bin_count": 1.5}', '{"quantile_bins": 0}']
    )
    def test_a_bad_count_is_refused(self, raw: str) -> None:
        with pytest.raises(analysis.BadParam):
            analysis.parse_bincfg(raw)


class TestTiles:
    def test_manual_bins_group_the_shots_by_the_column(self, share: Path) -> None:
        frame = _frame(share)
        found = images.tiles(frame, "bins", bin_col=BY_CHARGE)
        assert [(t.rows, t.caption, t.bin) for t in found] == [
            ((1,), "5.5 · 1 shot", "5.5"),
            ((2, 4), "25.5 · 2 shots", "25.5"),
            ((3,), "no value · 1 shot", ""),
        ]

    def test_the_scan_variable_follows_the_centre(self, share: Path) -> None:
        frame = _frame(share)
        found = images.tiles(frame, "bins", frame[SCAN_VARIABLE], bin_col=BY_CHARGE)
        assert [t.caption for t in found] == [
            "5.5 · 1 · 1 shot",
            "25.5 · 1.5 · 2 shots",
            "no value · 2 · 1 shot",
        ]

    def test_a_count_spans_the_kept_shots_only(self, share: Path) -> None:
        """Charge > 11 keeps shots 2 (12) and 4 (30): two bins over 12..30."""
        frame = _frame(share)
        cfg = BinningConfig(bin_col=CHARGE, bin_count=2)
        found = images.tiles(frame, "bins", keep=frozenset({2, 4}), bin_col=cfg)
        assert [(t.rows, t.caption) for t in found] == [
            ((2,), "16.5 · 1 shot"),
            ((4,), "25.5 · 1 shot"),
        ]

    def test_a_shot_tile_names_its_bins_centre(self, share: Path) -> None:
        frame = _frame(share)
        found = images.tiles(frame, "shots", bin_col=BY_CHARGE)
        assert [t.bin for t in found] == ["5.5", "25.5", "", "25.5"]

    def test_one_shot_per_manual_bin(self, share: Path) -> None:
        frame = _frame(share)
        found = images.tiles(frame, "pick", bin_col=BY_CHARGE)
        assert [t.rows for t in found] == [(1,), (2,), (3,)]

    @pytest.mark.parametrize(
        "cfg",
        [
            BinningConfig(bin_col=CHARGE, bin_width=5.0),
            BinningConfig(bin_col=CHARGE, quantile_bins=2),
        ],
    )
    def test_no_kept_charge_is_one_unlabelled_bin_never_a_crash(
        self, share: Path, cfg: BinningConfig
    ) -> None:
        """Shot 3 alone (its charge NaN): a width or quantiles over no value."""
        frame = _frame(share)
        found = images.tiles(frame, "bins", keep=frozenset({3}), bin_col=cfg)
        assert [(t.rows, t.caption) for t in found] == [((3,), "no value · 1 shot")]
        assert images.tiles(frame, "bins", keep=frozenset(), bin_col=cfg) == []

    def test_a_missing_column_says_so(self, share: Path) -> None:
        with pytest.raises(images.NoImage, match="nope"):
            images.bins(_frame(share), BinningConfig(bin_col="nope", bin_count=2))


class TestRoutes:
    def test_a_manual_bins_tile_averages_its_shots(
        self, client: TestClient, camera: Path
    ) -> None:
        bins = images.binning_text(BY_CHARGE)
        query = {
            **SCAN,
            "device": CAM,
            "strip": "bins",
            "index": 1,
            "bins": bins,
            "zmin": 0,
            "zmax": 255,
        }
        # shots 2 and 4: (20 + 40) / 2; Bin #'s bin 1 is shot 4 alone (40)
        manual = client.get("/api/images/tile.png", params=query)
        assert _pixel(manual) == 30
        assert (
            _pixel(client.get("/api/images/tile.png", params={**query, "bins": ""}))
            == 40
        )
        strip = client.get(
            "/api/images/strip", params={**SCAN, "device": CAM, "bins": bins}
        ).json()
        assert [t["rows"] for t in strip["tiles"]] == [[1], [2, 4], [3]]
        assert all("bins=" in t["url"] for t in strip["tiles"])
        url = strip["tiles"][1]["url"] + "&zmin=0&zmax=255"
        assert client.get("/" + url).content == manual.content
        levels = client.get(
            "/api/images/levels", params={**SCAN, "device": CAM, "bins": bins}
        ).json()
        assert levels["tiles"] == 2  # shot 3's bin has no picture

    def test_the_code_rebuilds_the_manual_bins(
        self, client: TestClient, share: Path, camera: Path
    ) -> None:
        bins = images.binning_text(BY_CHARGE)
        body = client.get(
            "/api/images/strip",
            params={**SCAN, "device": CAM, "strip": "bins", "bins": bins},
        ).json()
        assert "BinningConfig(bin_col='U_ICT charge'" in body["code"]
        code = body["code"].replace(
            "experiment='Testexp'", f"experiment='Testexp', base_path={str(share)!r}"
        )
        namespace: dict = {}
        exec(code, namespace)
        # The last loadable tile is bin (2, 4): its average, 30.
        assert namespace["pixels"][2, 3] == 30

    @pytest.mark.parametrize("bins", ['{"bin_count": 0}', "{not json"])
    def test_bad_manual_bins_are_a_422(
        self, client: TestClient, camera: Path, bins: str
    ) -> None:
        query = {**SCAN, "device": CAM, "strip": "bins", "index": 0, "bins": bins}
        assert client.get("/api/images/tile.png", params=query).status_code == 422


class TestPage:
    def test_bin_by_x_bins_the_strip_by_the_x_picked(
        self, client: TestClient, camera: Path
    ) -> None:
        bincfg = json.dumps({"bin_col": "@x", "bin_edges": [0, 11, 40]})
        page = post(
            client,
            scan=1,
            page="images",
            device=CAM,
            x=CHARGE,
            xauto="false",
            bincfg=bincfg,
        )
        assert page.count('class="tile"') == 3
        assert ">25.5 · 2 shots<" in page  # X is the column binned: no repeat
        assert "3 bins of U_ICT charge" in page  # the strip's title
        assert "bins=%7B%22bin_col%22%3A%22U_ICT+charge%22" in page
        # A 2-D map's ?bin= names a Bin #: the big view ignores it here.
        assert 'data-manual-bins="true"' in page

    def test_x_as_shot_number_splits_the_shots(
        self, client: TestClient, camera: Path
    ) -> None:
        """A no-scan's X is the shot number: two equal-width bins over shots 1-4."""
        page = post(
            client,
            scan=1,
            page="images",
            device=CAM,
            x="",
            xauto="false",
            bincfg=json.dumps({"bin_col": "@x", "bin_count": 2}),
        )
        assert "2 bins of shot #" in page
        assert ">1.75 · 2 shots<" in page and ">3.25 · 2 shots<" in page

    def test_the_page_code_keeps_the_filtered_shots_and_bins(
        self, client: TestClient, share: Path, camera: Path
    ) -> None:
        """Charge > 11 keeps shots 2 and 4; two equal-width bins over 12..30."""
        filters = (
            '{"groups":[{"conditions":[{"column":"U_ICT charge","low":11,'
            '"high":"inf"}]}],"nan_policy":"exclude"}'
        )
        page = post(
            client,
            scan=1,
            page="images",
            device=CAM,
            x=CHARGE,
            xauto="false",
            filters=filters,
            bincfg=json.dumps({"bin_col": "@x", "bin_count": 2}),
        )
        assert ">16.5 · 1 shot<" in page and ">25.5 · 1 shot<" in page
        start = page.index("from datetime import date")
        code = page[start : page.index("</", start)]
        code = html.unescape(code).replace(
            "experiment='Testexp'", f"experiment='Testexp', base_path={str(share)!r}"
        )
        namespace: dict = {}
        exec(code, namespace)
        assert [
            t.rows
            for t in namespace["images"].tiles(
                namespace["frame"],
                "bins",
                keep=namespace["keep"],
                bin_col=BinningConfig(bin_col=CHARGE, bin_count=2),
            )
        ] == [(2,), (4,)]
        assert namespace["pixels"][2, 3] == 40  # the last tile: shot 4

    def test_bin_number_is_still_the_default(
        self, client: TestClient, camera: Path
    ) -> None:
        page = post(client, scan=1, page="images", device=CAM)
        assert page.count('class="tile"') == 2
        assert "&amp;bins=" not in page and "?bins=" not in page
        assert 'id="bins-open"' in page  # the drawer opens from the rail too

    def test_the_plot_bins_by_x_too(self, client: TestClient) -> None:
        bincfg = json.dumps({"bin_col": "@x", "bin_edges": [0, 11, 40]})
        response = client.get(
            "/api/figure",
            params={
                **SCAN,
                "y": SCAN_VARIABLE,
                "x": CHARGE,
                "view": "bin",
                "bincfg": bincfg,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        # The jet's median per charge bin: shot 1; shots 2 and 4; shot 3 last.
        assert body["figure"]["data"][0]["y"] == [1.0, 1.5, 2.0]
        assert "bin_col='U_ICT charge'" in body["code"]
