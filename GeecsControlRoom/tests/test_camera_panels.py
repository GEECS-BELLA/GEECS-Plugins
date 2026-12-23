"""The camera panels page: the experiment's panels in one list, its cameras to pick from, saving through the configurator; its link on the home."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from fastapi.testclient import TestClient

from geecs_control_room.app import create_app
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings

NATIVE = """\
devices:
  UC_Amp2: {kind: aravis_camera, trigger_source: software}
  UC_Amp4: {kind: aravis_camera, trigger_source: line1}
  U_Stage: {kind: epics_motor, axes: [x]}
"""


def _config(html: str) -> dict[str, Any]:
    found = re.search(r'<script type="application/json" id="camera-panels-config">(.*?)</script>', html, re.S)  # fmt: skip
    assert found
    return json.loads(found[1])


def _page(settings: Settings, module: ModuleClient, **changes: Any) -> str:
    with TestClient(create_app(replace(settings, **changes), module)) as c:
        return c.get("/camera-panels").text


def test_the_page_offers_the_experiments_cameras_each_marked_by_its_relay(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir
    folder.mkdir(parents=True)
    (folder / "native_devices.yaml").write_text(NATIVE)
    config = _config(_page(settings, module, frame_relays={"UC_Amp2": "https://relay.test/frame/UC_Amp2"}))  # fmt: skip
    assert config["cameras"] == [{"name": "UC_Amp2", "relay": True}, {"name": "UC_Amp4", "relay": False}]  # fmt: skip
    assert (config["experiment"], config["max"], config["columns"]) == ("Bench", 8, 4)


def test_the_saved_panels_are_listed_by_name_and_one_that_does_not_load_says_why(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    panels = settings.experiment_dir / "camera_panels"
    panels.mkdir(parents=True)
    (panels / "amps.yaml").write_text("title: Amps\ncameras:\n  - {camera: UC_Amp2, label: Amp 2}\n")  # fmt: skip
    (panels / "broken.yaml").write_text("title: Broken\ncameras: []\n")
    (panels / "notes.txt").write_text("not a panel")
    listed = _config(_page(settings, module))["panels"]
    assert listed[0] == {"name": "amps", "schema_version": 1, "title": "Amps", "cameras": [{"camera": "UC_Amp2", "label": "Amp 2", "display": None}]}  # fmt: skip
    assert listed[1]["name"] == "broken" and "at least 1" in listed[1]["problem"]
    assert len(listed) == 2


def test_a_panel_file_outside_the_configs_repository_is_listed_as_a_problem(settings: Settings, module: ModuleClient, tmp_path_factory) -> None:  # fmt: skip
    outside = tmp_path_factory.mktemp("elsewhere") / "secret.yaml"
    outside.write_text("title: Elsewhere\ncameras:\n  - {camera: UC_Amp2}\n")
    panels = settings.experiment_dir / "camera_panels"
    panels.mkdir(parents=True)
    (panels / "linked.yaml").symlink_to(outside)
    assert _config(_page(settings, module))["panels"] == [{"name": "linked", "problem": "outside the configs repository"}]  # fmt: skip


def test_a_registry_that_does_not_load_is_said_and_offers_no_camera(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir
    folder.mkdir(parents=True)
    (folder / "native_devices.yaml").write_text("devices:\n  UC_Amp2: {kind: aravis_camera}\n")  # fmt: skip
    html = _page(settings, module)
    assert _config(html)["cameras"] == []
    assert "the experiment&#39;s device files do not load" in html


def test_without_a_configurator_nothing_is_saved_and_the_page_says_so(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    html = _page(settings, module)
    assert _config(html)["api"] == ""
    assert "/static/embed.js" not in html and "In the configurator" not in html
    assert "can be looked at here but not saved" in html


def test_with_a_configurator_the_page_saves_through_its_embed(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    html = _page(settings, module, links={"config_editor": "http://cfg.test:8800/"})
    assert _config(html)["api"] == "http://cfg.test:8800"
    # the rules, then the page's own script, which loads the configurator's embed.js itself (never a blocking tag)
    assert html.index("/static/camera_panels_rules.js") < html.index(
        "/static/camera_panels.js"
    )
    assert "/static/embed.js" not in html
    assert 'href="http://cfg.test:8800/?experiment=Bench&amp;kind=camera_panel&amp;id="' in html  # fmt: skip
    assert "not saved" not in html


def test_the_home_links_the_camera_panels_page_with_or_without_a_launcher_file(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    with TestClient(create_app(settings, module), root_path="/room") as c:
        assert 'href="/room/camera-panels">Camera panels</a>' in c.get("/").text
        folder = settings.experiment_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "home.yaml").write_text("areas: [{title: HTU, screens: [beam]}]\n")
        html = c.get("/").text
        assert html.count(">Camera panels</a>") == 1


# ---- the viewer: /camera-panels/<name>


def _view(html: str) -> dict[str, Any]:
    found = re.search(r'<script type="application/json" id="panel-view-config">(.*?)</script>', html, re.S)  # fmt: skip
    assert found
    return json.loads(found[1])


def test_the_viewer_resolves_each_camera_to_its_relay_or_why_it_cannot_show(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir
    (folder / "camera_panels").mkdir(parents=True)
    (folder / "native_devices.yaml").write_text(NATIVE)
    (folder / "camera_panels" / "amps.yaml").write_text(
        "title: Amps\ncameras:\n  - {camera: UC_Amp2, label: Amp 2}\n  - {camera: UC_Amp4}\n  - {camera: UC_Gone}\n  - {camera: U_Stage}\n"
    )
    relays = {"UC_Amp2": "https://relay.test/frame/UC_Amp2", "UC_Gone": "https://relay.test/frame/UC_Gone"}  # fmt: skip
    with TestClient(create_app(replace(settings, frame_relays=relays), module)) as c:
        r = c.get("/camera-panels/amps")
    assert r.status_code == 200
    view = _view(r.text)
    assert (view["name"], view["title"], view["bin"]) == ("amps", "Amps", 2)
    assert view["tiles"] == [
        {"camera": "UC_Amp2", "label": "Amp 2", "relay": "https://relay.test/frame/UC_Amp2", "problem": None, "display": None},
        {"camera": "UC_Amp4", "label": "UC_Amp4", "relay": "", "problem": None, "display": None},  # registered, no relay: unavailable
        {"camera": "UC_Gone", "label": "UC_Gone", "relay": "", "problem": "not a camera of this experiment", "display": None},  # never its relay
        {"camera": "U_Stage", "label": "U_Stage", "relay": "", "problem": "not a camera of this experiment", "display": None},
    ]  # fmt: skip
    # four tiles: one row of four; the bar and a tile per camera, and the shared viewer's scripts before the page's
    assert (
        "grid-template-columns:repeat(4,minmax(0,1fr));grid-template-rows:repeat(1,minmax(0,1fr))"
        in r.text
        and r.text.count('class="tile"') == 4
    )
    order = [r.text.index(s) for s in ("/theme/frame-viewer.js", "/static/camera_rules.js", "/theme/frame_relay_client.js", "/static/camera_panel_view_rules.js", "/static/camera_panel_view.js")]  # fmt: skip
    assert order == sorted(order)


def test_five_to_eight_cameras_are_two_rows_of_four(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir / "camera_panels"
    folder.mkdir(parents=True)
    cameras = "".join(f"  - {{camera: UC_{i}}}\n" for i in range(5))
    (folder / "five.yaml").write_text(f"title: Five\ncameras:\n{cameras}")
    with TestClient(create_app(settings, module)) as c:
        assert (
            "repeat(4,minmax(0,1fr));grid-template-rows:repeat(2,minmax(0,1fr))"
            in c.get("/camera-panels/five").text
        )


def test_the_viewer_of_no_panel_is_404_and_of_a_broken_one_422(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir / "camera_panels"
    folder.mkdir(parents=True)
    (folder / "broken.yaml").write_text("title: Broken\ncameras: []\n")
    with TestClient(create_app(settings, module)) as c:
        assert c.get("/camera-panels/nowhere").status_code == 404
        broken = c.get("/camera-panels/broken")
    assert broken.status_code == 422 and "does not load" in broken.text


def test_a_registry_that_does_not_load_is_every_tiles_reason(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir
    (folder / "camera_panels").mkdir(parents=True)
    (folder / "native_devices.yaml").write_text(
        "devices:\n  UC_Amp2: {kind: aravis_camera}\n"
    )  # trigger_source missing
    (folder / "camera_panels" / "amps.yaml").write_text("title: Amps\ncameras:\n  - {camera: UC_Amp2}\n  - {camera: UC_Amp4}\n")  # fmt: skip
    with TestClient(
        create_app(
            replace(settings, frame_relays={"UC_Amp2": "https://relay.test/x"}), module
        )
    ) as c:
        tiles = _view(c.get("/camera-panels/amps").text)["tiles"]
    assert all(
        t["relay"] == ""
        and t["problem"].startswith("the experiment's device files do not load")
        for t in tiles
    )


def test_the_viewer_carries_its_panels_version_and_the_version_follows_a_save(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    """The viewer's check that its panel is still the one it drew: the same version until the file changes."""
    folder = settings.experiment_dir / "camera_panels"
    folder.mkdir(parents=True)
    path = folder / "amps.yaml"
    path.write_text("title: Amps\ncameras:\n  - {camera: UC_Amp2}\n")
    with TestClient(create_app(settings, module)) as c:
        drawn = _view(c.get("/camera-panels/amps").text)["version"]
        assert c.get("/camera-panels/amps/version").json() == {
            "version": drawn,
            "problem": None,
            "panel": {
                "title": "Amps",
                "cameras": [{"camera": "UC_Amp2", "label": None, "display": None}],
            },
        }
        path.write_text("title: Amps\ncameras:\n  - {camera: UC_Amp2, label: Amp 2}\n")
        changed = c.get("/camera-panels/amps/version").json()
        assert changed["version"] != drawn and changed["problem"] is None
        path.write_text(
            "title: Amps\ncameras: []\n"
        )  # no longer loads: said, not a 422 (the window keeps what it drew)
        assert c.get("/camera-panels/amps/version").json()["problem"]
        assert (
            c.get("/camera-panels/Amps/version").status_code == 404
        )  # as the page: the name exactly
        path.unlink()
        assert c.get("/camera-panels/amps/version").status_code == 404


def test_the_viewer_carries_each_tiles_saved_display_and_the_configurator(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir / "camera_panels"
    folder.mkdir(parents=True)
    (folder / "amps.yaml").write_text(
        "title: Amps\ncameras:\n  - {camera: UC_A, display: {colormap: inferno, white: 900}}\n  - {camera: UC_B}\n"
    )
    s = replace(settings, links={"config_editor": "http://cfg.test:8800/"})
    with TestClient(create_app(s, module)) as c:
        view = _view(c.get("/camera-panels/amps").text)
        answer = c.get("/camera-panels/amps/version").json()
    assert [t["display"] for t in view["tiles"]] == [
        {"colormap": "inferno", "scale": "linear", "white": 900},
        None,
    ]
    assert (view["api"], view["experiment"]) == ("http://cfg.test:8800", "Bench")
    assert (
        answer["panel"]["title"] == "Amps"
        and answer["panel"]["cameras"][0]["display"]["colormap"] == "inferno"
    )
