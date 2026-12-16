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
    assert listed[0] == {"name": "amps", "schema_version": 1, "title": "Amps", "cameras": [{"camera": "UC_Amp2", "label": "Amp 2"}]}  # fmt: skip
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
