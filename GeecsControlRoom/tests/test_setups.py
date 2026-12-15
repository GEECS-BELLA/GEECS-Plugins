"""The setups page: one list of the module's setups, Apply, the run; its links to the configurator and from the home."""

from __future__ import annotations

from fastapi.testclient import TestClient

from geecs_control_room.app import create_app
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings
from geecs_control_room.setups import NAME_SLOT


def test_the_page_draws_the_chooser_apply_and_the_run(client: TestClient) -> None:
    html = client.get("/setups").text
    assert '<select id="setup"' in html and 'id="apply"' in html and 'id="stop"' in html
    assert 'id="steps"' in html and 'id="confirm"' in html and 'id="operator"' in html
    # the shared run client and the page's own script, after the rules and the poller they use
    order = [
        html.index(f"/static/{f}.js")
        for f in ("screen_rules", "poller", "setup_runs", "setups")
    ]
    assert order == sorted(order)
    # no configurator configured: no links to it
    assert "New or browse in the configurator" not in html
    assert 'data-edit-template=""' in html


def test_the_page_links_the_configurator_on_the_chosen_setup_and_the_library(
    settings: Settings, module: ModuleClient
) -> None:
    s = Settings(**{**settings.__dict__, "links": {"config_editor": "http://cfg.test:8800/"}})  # fmt: skip
    with TestClient(create_app(s, module)) as c:
        html = c.get("/setups").text
    # the setups list, where a new one starts
    assert (
        'href="http://cfg.test:8800/?experiment=Bench&amp;kind=setup&amp;id="' in html
    )
    # the edit link's template: the page puts the chosen name in the slot
    assert f'data-edit-template="http://cfg.test:8800/?experiment=Bench&amp;kind=setup&amp;id={NAME_SLOT}.yaml"' in html  # fmt: skip
    assert f'data-name-slot="{NAME_SLOT}"' in html


def test_the_home_links_the_setups_page_with_or_without_a_launcher_file(
    settings: Settings, module: ModuleClient
) -> None:
    with TestClient(create_app(settings, module), root_path="/room") as c:
        assert 'href="/room/setups">Setups</a>' in c.get("/").text  # no home.yaml
        folder = settings.experiment_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "home.yaml").write_text("areas: [{title: HTU, screens: [beam]}]\n")
        html = c.get("/").text
        area = html.split(">HTU</span>", 1)[1].split("</div></div>", 1)[0]
        assert 'href="/room/setups">Setups</a>' in area  # one area: beside its screens
        assert html.count(">Setups</a>") == 1
        (folder / "home.yaml").write_text("areas: [{title: A, screens: [a]}, {title: B, screens: [b]}]\n")  # fmt: skip
        html = c.get("/").text
        assert ">Setups</a>" in html.split(">Launcher</span>")[1].split("</header>")[0]
        assert html.count(">Setups</a>") == 1
