"""The plot pages drawn headless: the picture a scan type posts is the page's own.

A real Chromium (the ``render`` extra) opens the plotter, served by uvicorn
on a free port, for a shared set on one scan, and asks ``GeecsRender`` for
the picture Send would post. Skips without Playwright or its browser
(``playwright install chromium``).
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI

from geecs_portal import render
from geecs_portal.plotter.app import create_app
from tests.plotter.conftest import CAM, EXPERIMENT

pytest.importorskip("playwright")

DAY = "2026-10-02"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served(
    request,
    share: Path,
    settings_dir: Path,
    configs_root: Path,
    shared_dir: Path,
    camera,
):
    """The plotter at /plot on a real port, with two shared sets and their files' mtimes.

    Parametrized indirectly with a root path, uvicorn serves it as the
    portal's ``--root-path`` does: the bare path answers, and every link the
    page writes carries the prefix.
    """
    import uvicorn

    shared_dir.mkdir(parents=True)
    (shared_dir / "charge.yaml").write_text(
        yaml.safe_dump(
            {
                "x": "U_Jet Position",
                "x_auto": False,
                "y": "U_ICT charge",
                "y_fit": "polynomial",
                "y_fit_order": 1,
            }
        )
    )
    (shared_dir / "strip.yaml").write_text(yaml.safe_dump({"image_device": CAM}))
    (shared_dir / "map.yaml").write_text(yaml.safe_dump({"tab": "map"}))
    host = FastAPI()
    host.mount(
        "/plot",
        create_app(
            EXPERIMENT,
            base_directory=share,
            settings_dir=settings_dir,
            configs_root=configs_root,
            mount="/plot",
        ),
    )
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(host, host="127.0.0.1", port=port, log_level="warning", root_path=getattr(request, "param", "")))  # fmt: skip
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    before = {p.name: p.stat().st_mtime_ns for p in shared_dir.iterdir()}
    yield f"http://127.0.0.1:{port}", shared_dir, settings_dir, before
    server.should_exit = True
    thread.join(timeout=10)


def _render(base: str, page: str, stem: str, scan: int = 1) -> render.Rendered:
    url = render.page_url(base, page=page, set_stem=stem, day=DAY, scan=scan)
    try:
        return render.render_page(url, timeout=60)
    except render.RenderFailed as exc:
        if "no headless browser" in str(exc):
            pytest.skip("no browser: playwright install chromium")
        raise


def _png_size(png: bytes) -> tuple[int, int]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


def test_the_xy_plot_is_the_sends_picture_with_its_set_and_fit(served) -> None:
    base, shared_dir, settings_dir, before = served
    shown = _render(base, "plot", "charge")
    width, height = _png_size(shown.png)
    assert width == 1440 and height > 900  # the send's 720 px wide, at its export scale
    assert shown.set_name == "shared/charge"
    assert shown.settings["y"] == "U_ICT charge"
    assert shown.source_url == f"/plot/?day={DAY}&scan=1&set=shared%2Fcharge"
    (fit,) = shown.fits
    assert "Polynomial" in fit["title"] and fit["points"] == 3
    # nothing written: the shared files untouched, no working copy made
    assert {p.name: p.stat().st_mtime_ns for p in shared_dir.iterdir()} == before
    assert not settings_dir.exists() or not any(settings_dir.iterdir())


def test_the_images_grid_waits_for_its_levels(served) -> None:
    base, *_ = served
    shown = _render(base, "images", "strip")
    width, height = _png_size(shown.png)
    assert width > 0 and height > 0  # the fixture's camera is 6x4 pixels
    assert shown.caption.startswith("Scan001")
    assert shown.fits == []


def test_a_page_that_cannot_draw_says_why(served) -> None:
    base, *_ = served
    with pytest.raises(render.RenderFailed, match="2-D map"):
        _render(base, "plot", "map", scan=2)  # a no-scan: no variable to map


@pytest.mark.parametrize(
    ("page", "stem", "scan", "said"),
    [
        ("images", "strip", 2, "No images to show"),  # the camera is not in Scan002
        ("plot", "charge", 99, "Scan not found"),
        ("images", "no-such-set", 1, "Settings problem|no picture"),
    ],
)
def test_a_page_with_no_picture_answers_at_once(served, page, stem, scan, said) -> None:
    """Its own state's words, not a wait for a hook the page never defines."""
    base, *_ = served
    started = time.monotonic()
    with pytest.raises(render.RenderFailed, match=said):
        _render(base, page, stem, scan=scan)
    assert time.monotonic() - started < 20


def test_a_write_the_page_attempts_never_leaves_the_browser(served) -> None:
    """The guard itself: a POST to a settings set is aborted, and no file appears."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    base, shared_dir, settings_dir, _ = served
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(headless=True)
        except PlaywrightError as exc:  # no browser on this host
            pytest.skip(f"no browser: {exc}")
        try:
            page = browser.new_page()
            page.route("**/*", lambda route: render._get_only(route))
            page.goto(
                render.page_url(base, page="plot", set_stem="charge", day=DAY, scan=1)
            )
            outcome = page.evaluate(
                """async () => {
                  try {
                    await fetch("api/settings/mine", {method: "POST", body: new URLSearchParams({y: "x"})});
                    return "sent";
                  } catch (e) { return "refused"; }
                }"""
            )
        finally:
            browser.close()
    assert outcome == "refused"
    assert not settings_dir.exists() or not any(settings_dir.iterdir())


@pytest.mark.parametrize("served", ["/portal"], indirect=True)
def test_the_root_path_comes_off_every_request(served) -> None:
    """Under --root-path the page's own fetches carry the prefix; the renderer takes it off each."""
    base, *_ = served
    url = render.page_url(base, page="plot", set_stem="charge", day=DAY, scan=1)
    try:
        shown = render.render_page(url, timeout=60, strip_prefix="/portal")
    except render.RenderFailed as exc:
        if "headless browser" in str(exc):
            pytest.skip("no browser: playwright install chromium")
        raise
    assert shown.set_name == "shared/charge"
    assert (
        shown.settings["y"] == "U_ICT charge"
    )  # the page's /portal/... settings fetch
    (fit,) = shown.fits  # and its /portal/... figure fetch
    assert fit["points"] == 3


@pytest.mark.parametrize("served", ["/portal"], indirect=True)
def test_without_the_strip_a_root_path_page_does_not_draw(served) -> None:
    """The control: the prefixed fetches 404 when dialled directly, so the strip is what works."""
    base, *_ = served
    url = render.page_url(base, page="plot", set_stem="charge", day=DAY, scan=1)
    with pytest.raises(render.RenderFailed):
        render.render_page(url, timeout=15)
