"""The skeleton: settings, /healthz, the page shell and what it hands the browser."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_web_theme import PANE_STATES, STATES
from geecs_web_theme.testing import (
    bare_url_for_calls,
    inline_scripts,
    javascript_syntax_error,
    node_available,
    unknown_data_states,
)

from geecs_control_room.home import SCANNER_TIMEOUT_S
from geecs_control_room.module_client import READ_TIMEOUT_S
from geecs_control_room.settings import Settings, SettingsError

_TEMPLATES = sorted(
    (Path(__file__).resolve().parents[1] / "geecs_control_room" / "templates").glob(
        "*.html"
    )
)
_ENV = {
    "GEECS_EXPERIMENT": "Bench",
    "GEECS_CONFIGS_ROOT": "/configs",
    "GEECS_CONTROL_ROOM_CANOPY_URL": "http://canopy.test/",
    "GEECS_CONTROL_ROOM_READ_KEY": "k",
}


def test_settings_take_the_shared_keys_beneath_their_own() -> None:
    s = Settings.from_env(_ENV)
    assert (s.experiment, s.canopy_url, s.browser_url) == (
        "Bench",
        "http://canopy.test",
        "http://canopy.test",
    )
    assert s.experiment_dir == Path("/configs/scanner_configs/experiments/Bench")
    own = Settings.from_env(_ENV | {"GEECS_CONTROL_ROOM_EXPERIMENT": "Other"})
    assert own.experiment == "Other"


@pytest.mark.parametrize("key", sorted(_ENV))
def test_settings_refuse_a_missing_value(key: str) -> None:
    with pytest.raises(SettingsError, match=key.removeprefix("GEECS_")):
        Settings.from_env({k: v for k, v in _ENV.items() if k != key})


def test_frame_relay_map_from_environment(tmp_path):
    key = "GEECS_CONTROL_ROOM_FRAME_RELAYS"
    path = tmp_path / "relays.json"
    env = _ENV | {key: f"  {path} "}
    assert Settings.from_env(_ENV).frame_relays == {}
    for content in (None, "{", '{"Cam1": "ftp://relay.test/frame/Cam1"}'):
        if content is not None:
            path.write_text(content)
        with pytest.raises(SettingsError, match=key) as exc:
            Settings.from_env(env)
        assert str(path) in str(exc.value)
    path.write_text('{"Cam1": "https://relay.test/frame/Cam1"}')
    assert Settings.from_env(env).frame_relays == {
        "Cam1": "https://relay.test/frame/Cam1"
    }


def test_healthz(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok", "experiment": "Bench"}


def test_the_page_hands_the_browser_hare_and_the_read_key(client: TestClient) -> None:
    html = client.get("/").text
    assert '<body class="kit"' in html and "Control Room" in html
    assert 'data-hare-url="http://canopy.test/hare/v1/ws/pvs"' in html
    assert 'data-hare-key="read-key-for-tests"' in html
    for asset in ("/static/hare.js", "/static/control_room.css", "/theme/kit.css"):
        assert asset in html and client.get(asset).status_code == 200


def test_the_page_carries_the_proxy_prefix(client: TestClient) -> None:
    html = client.get("/", headers={"X-Forwarded-Prefix": "/room"}).text
    assert 'src="/room/static/hare.js"' in html and 'data-root="/room"' in html


@pytest.mark.parametrize("template", _TEMPLATES, ids=lambda p: p.name)
def test_templates_keep_the_kit_rules(template: Path) -> None:
    assert bare_url_for_calls(template) == []
    assert unknown_data_states(template, [*STATES, *PANE_STATES]) == []
    if node_available():
        for code in inline_scripts(template):
            assert javascript_syntax_error(code) is None


def test_every_polled_read_answers_inside_the_page_timeout() -> None:
    # poller.js gives up at 1.5 x the period; the home's worst case is two module reads
    # in sequence (the roster, then details + journal), the strip's one scanner read
    # (its two GETs at once), and a slow device must reach the page as unread
    static = Path(__file__).resolve().parents[1] / "geecs_control_room/static"
    assert "timeoutMs = 1.5 * pollMs" in (static / "poller.js").read_text()
    for page in ("screen.js", "home.js"):
        poll_s = int(re.search(r"POLL_MS = (\d+)", (static / page).read_text())[1]) / 1000  # fmt: skip
        assert 2 * READ_TIMEOUT_S < 1.5 * poll_s and SCANNER_TIMEOUT_S < 1.5 * poll_s, (
            page
        )


def test_wall_manifest_failure_is_local_to_the_wall(tmp_path):
    from geecs_control_room.app import create_app

    path = tmp_path / "wall.json"
    settings = Settings.from_env(_ENV | {"GEECS_CONTROL_ROOM_CAMERA_WALL": str(path)})
    with TestClient(create_app(settings)) as client:
        assert client.get("/camera-wall").status_code == 503
        assert client.get("/healthz").is_success
        path.write_text('[{"label":"Input","url":"http://camera.test/frame/input"}]')
        html = client.get("/camera-wall", headers={"X-Forwarded-Prefix": "/room"}).text
        assert 'data-bin="2"' in html
        assert 'data-frame-url="http://camera.test/frame/input"' in html
        selected = client.get(
            "/camera-wall", params={"inspect": "http://camera.test/frame/input"}
        )
        assert 'data-frame-url="http://camera.test/frame/input"' in selected.text
        assert (
            client.get("/camera-wall", params={"inspect": "unlisted"}).status_code
            == 404
        )
        assert 'src="/room/static/camera_wall.js"' in html
        assert "/device/camera/" not in html

        path.write_text(
            '[{"name":"offline-camera","label":"Reserved","offline":true},'
            '{"label":"Input","url":"http://camera.test/frame/input"}]'
        )
        response = client.get("/camera-wall")
        assert response.status_code == 200
        placeholder = response.text.split('class="panel offline-tile"', 1)[1].split(
            "</article>", 1
        )[0]
        assert "Reserved" in placeholder and "Offline" in placeholder
        assert all(
            token not in placeholder
            for token in ("data-frame-url", "data-device", "<a ", "<canvas")
        )
        assert (
            client.get("/camera-wall", params={"inspect": "offline-camera"}).status_code
            == 404
        )


@pytest.mark.parametrize(
    "entry",
    [
        '{"offline":true,"name":"held","label":"Held","url":"https://relay.test/frame/held"}',
        '{"offline":true,"label":"Unnamed"}',
        '{"name":"live","label":"Missing endpoint"}',
    ],
)
def test_wall_rejects_layout_entries_with_ambiguous_sources(tmp_path, entry):
    from geecs_control_room.app import create_app

    path = tmp_path / "wall.json"
    path.write_text(f"[{entry}]")
    settings = Settings.from_env(_ENV | {"GEECS_CONTROL_ROOM_CAMERA_WALL": str(path)})
    with TestClient(create_app(settings)) as client:
        assert client.get("/camera-wall").status_code == 503
        assert client.get("/healthz").is_success
