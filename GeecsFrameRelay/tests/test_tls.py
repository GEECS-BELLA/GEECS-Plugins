"""HTTPS (rule 3) and the browser's side of it: TLS, exact origins, preflights."""

from __future__ import annotations

import shutil
import socket
import ssl
import subprocess
from pathlib import Path

import aiohttp
import pytest
import yaml
from aiohttp import web
from pydantic import ValidationError

from geecs_frame_relay.__main__ import main, tls_context
from geecs_frame_relay.relay import make_app
from tests.conftest import FakeContext, make_settings

EXAMPLE = Path(__file__).parent.parent / "deploy" / "relay.example.yaml"
ROOM = "https://room.example"

needs_openssl = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="openssl makes the test certificates"
)


def _ca_and_leaf(d: Path) -> tuple[Path, Path, Path]:
    """A CA, and a leaf for 127.0.0.1 it signs: (ca.crt, chain.pem, key.pem)."""

    def run(*args: str) -> None:
        subprocess.run(["openssl", *args], check=True, capture_output=True)

    run(
        "req",
        "-x509",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:P-256",
        "-nodes",
        "-keyout",
        str(d / "ca.key"),
        "-out",
        str(d / "ca.crt"),
        "-days",
        "2",
        "-subj",
        "/CN=test CA",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
        "-addext",
        "keyUsage=critical,keyCertSign",
    )
    run(
        "req",
        "-new",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:P-256",
        "-nodes",
        "-keyout",
        str(d / "key.pem"),
        "-out",
        str(d / "leaf.csr"),
        "-subj",
        "/CN=relay",
    )
    (d / "ext").write_text(
        "subjectAltName=IP:127.0.0.1\nextendedKeyUsage=serverAuth\n"
        "basicConstraints=CA:FALSE\n"
    )
    run(
        "x509",
        "-req",
        "-in",
        str(d / "leaf.csr"),
        "-CA",
        str(d / "ca.crt"),
        "-CAkey",
        str(d / "ca.key"),
        "-CAcreateserial",
        "-days",
        "2",
        "-out",
        str(d / "leaf.crt"),
        "-extfile",
        str(d / "ext"),
    )
    (d / "chain.pem").write_text(
        (d / "leaf.crt").read_text() + (d / "ca.crt").read_text()
    )
    return d / "ca.crt", d / "chain.pem", d / "key.pem"


# -- the settings ------------------------------------------------------------


def test_tls_paths_go_together() -> None:
    with pytest.raises(ValidationError, match="tls_cert and tls_key"):
        make_settings(relay={"tls_cert": "/tls/cert.pem"})
    with pytest.raises(ValidationError, match="tls_cert and tls_key"):
        make_settings(relay={"tls_key": "/tls/key.pem"})
    s = make_settings(relay={"tls_cert": "/tls/cert.pem", "tls_key": "/tls/key.pem"})
    assert s.relay.tls_cert == Path("/tls/cert.pem")


@pytest.mark.parametrize(
    "origin",
    ["https://room.example", "http://127.0.0.1:18980", "https://[::1]:8443"],
)
def test_an_origin_as_a_browser_sends_it_is_accepted(origin) -> None:
    assert make_settings(relay={"origins": [origin]}).relay.origins == [origin]


@pytest.mark.parametrize(
    "origin",
    [
        "https://room.example/",
        "https://room.example/path",
        "room.example",
        "*",
        "https://Room.Example",
    ],
)
def test_an_origin_a_browser_never_sends_is_refused(origin) -> None:
    """A trailing slash or a path would never match: refused at load, not 403 later."""
    with pytest.raises(ValidationError, match="scheme://host"):
        make_settings(relay={"origins": [origin]})


# -- the context and serve -----------------------------------------------------


def test_no_paths_is_plain_http() -> None:
    assert tls_context(None, None) is None


@needs_openssl
def test_a_mismatched_pair_refuses_to_serve(tmp_path, monkeypatch) -> None:
    """A key that is not the certificate's: serve stops, never falls back to HTTP."""
    _, chain, _ = _ca_and_leaf(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    _, _, wrong_key = _ca_and_leaf(other)
    settings = yaml.safe_load(EXAMPLE.read_text())
    settings["relay"]["tls_cert"] = str(chain)
    settings["relay"]["tls_key"] = str(wrong_key)
    path = tmp_path / "relay.yaml"
    path.write_text(yaml.safe_dump(settings))
    served: list = []
    monkeypatch.setattr(web, "run_app", lambda app, **kw: served.append(kw))
    sysfs = tmp_path / "net" / "eno1"
    sysfs.mkdir(parents=True)
    (sysfs / "speed").write_text("1000")
    assert main(["serve", str(path), "--sysfs", str(tmp_path / "net")]) == 2
    assert not served


@needs_openssl
def test_serve_passes_the_context(tmp_path, monkeypatch) -> None:
    _, chain, key = _ca_and_leaf(tmp_path)
    settings = yaml.safe_load(EXAMPLE.read_text())
    settings["relay"]["tls_cert"] = str(chain)
    settings["relay"]["tls_key"] = str(key)
    path = tmp_path / "relay.yaml"
    path.write_text(yaml.safe_dump(settings))
    served: list = []
    monkeypatch.setattr(web, "run_app", lambda app, **kw: served.append(kw))
    sysfs = tmp_path / "net" / "eno1"
    sysfs.mkdir(parents=True)
    (sysfs / "speed").write_text("1000")
    assert main(["serve", str(path), "--sysfs", str(tmp_path / "net")]) == 0
    assert isinstance(served[0]["ssl_context"], ssl.SSLContext)


@needs_openssl
async def test_https_end_to_end_with_an_allowed_origin(tmp_path) -> None:
    """A client trusting the CA reaches /status over TLS; the origin rules hold there."""
    ca, chain, key = _ca_and_leaf(tmp_path)
    settings = make_settings(
        relay={"origins": [ROOM], "tls_cert": str(chain), "tls_key": str(key)}
    )
    app = make_app(settings, lambda s: FakeContext(s))
    runner = web.AppRunner(app)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    site = web.TCPSite(
        runner,
        "127.0.0.1",
        port,
        ssl_context=tls_context(settings.relay.tls_cert, settings.relay.tls_key),
    )
    await site.start()
    trust = ssl.create_default_context(cafile=str(ca))
    url = f"https://127.0.0.1:{port}"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{url}/status", ssl=trust, headers={"Origin": ROOM}
            ) as r:
                assert r.status == 200
                assert r.headers["Access-Control-Allow-Origin"] == ROOM
            async with session.get(
                f"{url}/status",
                ssl=trust,
                headers={"Origin": "https://elsewhere.example"},
            ) as r:
                assert r.status == 403
            # Its own page's origin is https now, and allowed without listing.
            async with session.get(
                f"{url}/status",
                ssl=trust,
                headers={"Origin": f"https://127.0.0.1:{port}"},
            ) as r:
                assert r.status == 200
            # Untrusted: the default store does not know the test CA.
            with pytest.raises(aiohttp.ClientConnectorCertificateError):
                await session.get(f"{url}/status", ssl=ssl.create_default_context())
    finally:
        await runner.cleanup()


# -- preflights -----------------------------------------------------------------


@pytest.fixture
async def client(aiohttp_client):
    settings = make_settings(relay={"origins": [ROOM]})
    return await aiohttp_client(make_app(settings, lambda s: FakeContext(s)))


@pytest.mark.parametrize(
    "path,method", [("/frame/CAM", "GET"), ("/status", "GET"), ("/release", "POST")]
)
async def test_a_preflight_for_an_allowed_origin(client, path, method) -> None:
    r = await client.options(
        path, headers={"Origin": ROOM, "Access-Control-Request-Method": method}
    )
    assert r.status == 204
    assert r.headers["Access-Control-Allow-Origin"] == ROOM
    assert r.headers["Access-Control-Allow-Methods"] == method
    assert "Access-Control-Allow-Headers" not in r.headers
    assert "Access-Control-Allow-Credentials" not in r.headers


async def test_a_preflight_for_another_origin_is_403(client) -> None:
    r = await client.options(
        "/frame/CAM",
        headers={
            "Origin": "https://elsewhere.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.status == 403
    assert "Origin" in r.headers["Vary"]


async def test_a_frame_for_an_allowed_origin_names_it(client) -> None:
    """The browser's own check: the answer's Allow-Origin is the page's origin."""
    r = await client.get("/frame/CAM", params={"viewer": "a"}, headers={"Origin": ROOM})
    assert r.headers["Access-Control-Allow-Origin"] == ROOM
    assert "X-Frame-Token" in r.headers["Access-Control-Expose-Headers"]
