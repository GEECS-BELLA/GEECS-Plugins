"""The Images tab: the plotter's second page of a set (``/images``).

The image strip moved off the Plot page onto its own page, with the big
view under it; both pages save into the one set, and a change reopens the
page it was made on. The camera fixture is ``test_images.py``'s.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from geecs_portal.plotter import images
from tests.plotter.conftest import CAM, post

SCAN = {"day": "2026-10-02", "scan": 1}


def test_a_change_on_the_images_page_reopens_it(
    client: TestClient, camera: Path, settings_dir: Path
) -> None:
    response = client.post(
        "/",
        data={
            **{k: str(v) for k, v in SCAN.items()},
            "set": "default",
            "owner": "default",
            "page": "images",
            "device": CAM,
            "tab": "xy",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("./images?")
    saved = json.loads((settings_dir / "default.json").read_text())
    # The page is not a view the set keeps: the Plot page stays on its view.
    assert saved["tab"] == "xy" and saved["image_device"] == CAM


def test_the_images_page_is_the_strip_and_the_big_view(
    client: TestClient, camera: Path
) -> None:
    page = post(client, scan=1, page="images", device=CAM)
    assert 'id="strip"' in page and 'id="bigview"' in page
    assert 'data-mode="bins"' in page
    assert 'data-bin="1"' in page and 'data-bin="2"' in page
    assert 'name="page" value="images"' in page
    assert "images.js" in page and "data-figure-url" not in page
    assert 'data-value="map"' not in page  # the Plot page's switch is not here


def test_the_strip_can_be_copied_or_saved_as_one_picture(
    client: TestClient, camera: Path
) -> None:
    page = post(client, scan=1, page="images", device=CAM)
    assert "data-strip-copy" in page and "data-strip-save" in page
    # screen size by default; the switch asks for the pictures' own resolution
    assert 'data-strip-full aria-pressed="false"' in page
    assert "strip_export.js" in page
    # The picture's title line and file name name the scan and the camera.
    assert 'data-title="Scan001 · ' in page
    assert 'data-filename="Scan001_' in page and f"_{CAM}_bins" in page


def test_the_plot_page_has_no_image_view_and_an_old_images_set_opens_xy(
    client: TestClient, camera: Path, settings_dir: Path
) -> None:
    settings_dir.mkdir(parents=True, exist_ok=True)
    (settings_dir / "default.json").write_text(
        json.dumps({"schema_version": 1, "tab": "images"})
    )
    page = client.get("/", params={**SCAN, "set": "default"}).text
    assert 'data-value="images"' not in page
    assert "data-figure-url" in page and 'id="strip"' not in page
    assert 'name="tab" value="xy"' in page


def test_without_a_set_the_images_page_asks_the_name_and_comes_back(
    client: TestClient,
) -> None:
    page = client.get("/images", params=SCAN).text
    assert 'id="ask-name"' in page and 'action="/images"' in page


def test_a_vendor_device_says_so(client: TestClient, camera: Path) -> None:
    page = post(client, scan=1, page="images", device="U_Haso")
    assert "a vendor format" in page and 'id="bigview"' not in page


def test_shot_tiles_carry_their_bin(share: Path, camera: Path) -> None:
    from tests.plotter.test_images import _opened

    frame, _ = _opened(share)
    tiles = images.tiles(frame, "shots")
    assert [t.bin for t in tiles] == ["1", "1", "2", "2"]
    assert [t.bin for t in images.tiles(frame, "bins")] == ["1", "2"]


def test_a_max_tile_width_caps_the_columns(client: TestClient, camera: Path) -> None:
    import pytest

    from geecs_schemas.plot_settings import PlotterSettings
    from geecs_portal.plotter.settings import SettingsError, merged

    page = post(client, scan=1, page="images", device=CAM)
    assert 'id="tilemax"' in page and 'placeholder="none"' in page
    assert "minmax(0, 1fr)" in page  # no limit by default
    page = post(client, scan=1, page="images", device=CAM, tilemax="240")
    assert 'value="240"' in page and "minmax(0, 240px)" in page
    # empty is no limit again; out of range is refused
    assert (
        merged(PlotterSettings(image_tile_max=240), {"tilemax": ""}).image_tile_max
        is None
    )
    with pytest.raises(SettingsError, match="pixels"):
        merged(PlotterSettings(), {"tilemax": "5"})


def test_the_big_view_s_exported_trace_names_its_scan(
    client: TestClient, camera: Path
) -> None:
    """A trace device's big view copies and saves through the plot's
    labelled export (plot_tools.js), so it carries the date and scan too."""
    page = post(client, scan=1, page="images", device=CAM)
    bigview = page[page.index('id="bigview"') :]
    bigview = bigview[: bigview.index(">")]
    assert 'data-provenance="Scan001 · 2026-10-02"' in bigview


def test_the_strip_can_be_sent_to_the_scans_log_entry(
    share: Path, camera: Path, settings_dir: Path
) -> None:
    from geecs_portal.plotter.app import create_app
    from tests.plotter.conftest import EXPERIMENT

    def page(logbook_url: str) -> str:
        app = create_app(
            EXPERIMENT,
            base_directory=share,
            settings_dir=settings_dir,
            logbook_url=logbook_url,
        )
        return post(TestClient(app), scan=1, page="images", device=CAM)

    sending = page("http://logbook.example:8400")
    # The header's button, the shared send drawer, and the big view that
    # tells plot_tools.js which run to send to.
    assert "data-strip-send" in sending and 'id="send-drawer"' in sending
    assert 'id="bigview"' in sending and 'data-logbook-send="true"' in sending
    assert "data-strip-send" not in page("")  # no logbook, no button
    # The big view sends its rows too, under the same rule.
    assert "data-big-send" in sending and "data-big-send" not in page("")
