"""Pin ``deploy/bootstrap_host.sh``'s Redis prerequisite and root step.

Host finding 2026-09-06: the bootstrap never mentioned Redis, so a fresh
services box got none — and that did not fail loudly, because
``launch_re_manager.sh`` starts its own daemonized ``redis-server`` whenever
nothing answers on 6379 and ``geecs-qserver.service`` only orders after
``redis-server.service`` without requiring it. The omission silently became an
unsupervised Redis that dies with the launcher and returns empty.

``systemctl`` is stubbed so both branches are deterministic on a runner with
no systemd and on a host that really does run Redis, and ``site.env``'s
checkout root is redirected into ``tmp_path`` so the run never inspects real
service clones (on the services box itself, a clone there changes which
``enable --now`` lines get printed).

The stub uses systemd's real exit code: ``is-enabled`` prints ``disabled``
and exits **1**, so ``$(systemctl … || echo absent)`` would capture both and
split the warning across two lines.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="bootstrap_host.sh and its test need bash",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = REPO_ROOT / "deploy" / "bootstrap_host.sh"
SITE_ENV = REPO_ROOT / "deploy" / "site.env.example"

REDIS_ENABLED = """\
case "$*" in
    "is-enabled redis-server.service") echo enabled ;;
    *) exit 1 ;;
esac
"""
# Present but off: prints the state AND exits non-zero, like the real thing.
REDIS_DISABLED = """\
case "$*" in
    "is-enabled redis-server.service") echo disabled; exit 1 ;;
    *) exit 1 ;;
esac
"""
# No unit file: the message goes to stderr, stdout is empty, exit 1.
REDIS_ABSENT = """\
case "$*" in
    "is-enabled redis-server.service") echo "Failed to get unit file state" >&2; exit 1 ;;
    *) exit 1 ;;
esac
"""


def _site_env(tmp_path: Path) -> Path:
    """``site.env.example`` with its host paths redirected into ``tmp_path``."""
    text = SITE_ENV.read_text()
    root = tmp_path / "checkouts"
    root.mkdir(exist_ok=True)
    out = tmp_path / "site.env"
    out.write_text(
        text.replace(
            "GEECS_CHECKOUT_ROOT=/home/geecs", f"GEECS_CHECKOUT_ROOT={root}"
        ).replace("GEECS_SERVICE_HOME=/home/geecs", f"GEECS_SERVICE_HOME={root}")
    )
    return out


def _run(
    tmp_path: Path, systemctl_body: str, *extra: str
) -> subprocess.CompletedProcess[str]:
    """Dry-run the bootstrap with a stub ``systemctl`` first on PATH."""
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "systemctl"
    stub.write_text("#!/usr/bin/env bash\n" + systemctl_body)
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_dir}:{os.environ.get('PATH', '')}")
    return subprocess.run(
        ["bash", str(BOOTSTRAP), str(_site_env(tmp_path)), "--dry-run", *extra],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )


def test_rendered_config_ini_carries_the_pva_section(tmp_path: Path) -> None:
    """[pva] addr_list / file_plugin_addr_list come from site.env (the worker's plugin rule)."""
    result = _run(tmp_path, "exit 0")
    out = result.stdout
    assert "[pva]" in out, result.stderr
    assert "addr_list = 192.168.6.80 192.168.6.100" in out
    assert "file_plugin_addr_list = 192.168.6.80 192.168.6.100" in out


def test_missing_redis_unit_prints_the_package_root_step(tmp_path: Path) -> None:
    r = _run(tmp_path, REDIS_ABSENT)
    assert r.returncode == 0, r.stderr
    assert "redis-server.service is absent" in r.stdout
    # One line, not "disabled\nabsent": the state must not be doubled.
    assert "apt-get update && sudo apt-get install -y redis-server" in r.stdout
    assert "apt-get install -y redis-server" in r.stdout
    assert "enable --now redis-server.service" in r.stdout
    # The tail must not read clean after the prereq warning scrolled off.
    assert "run the Redis root step above BEFORE" in r.stderr


def test_redis_root_step_precedes_enabling_the_queueserver(tmp_path: Path) -> None:
    """geecs-qserver orders After= the Redis unit, so the install comes first."""
    r = _run(tmp_path, REDIS_ABSENT)
    assert r.stdout.index("apt-get install -y redis-server") < r.stdout.index(
        "enable --now geecs-qserver"
    )


def test_enabled_redis_unit_adds_no_root_step(tmp_path: Path) -> None:
    r = _run(tmp_path, REDIS_ENABLED)
    assert r.returncode == 0, r.stderr
    assert "redis-server.service enabled" in r.stdout
    assert "apt-get install -y redis-server" not in r.stdout
    assert "run the Redis root step above BEFORE" not in r.stderr


def test_redis_is_skipped_when_the_queueserver_is_not_wanted(tmp_path: Path) -> None:
    """``--only`` narrows the run; Redis belongs to the queueserver family."""
    r = _run(tmp_path, REDIS_ABSENT, "--only", "portal")
    assert r.returncode == 0, r.stderr
    # Match the emitted lines, not the bare word: a checkout path can
    # legitimately contain "redis" (this branch's own worktree does).
    assert "redis-server.service" not in r.stdout
    assert "apt-get install -y redis-server" not in r.stdout
    assert "run the Redis root step above BEFORE" not in r.stderr


def test_a_present_but_disabled_unit_reports_one_state_not_two(
    tmp_path: Path,
) -> None:
    """``is-enabled`` prints ``disabled`` and exits 1; capturing both doubles it."""
    r = _run(tmp_path, REDIS_DISABLED)
    assert r.returncode == 0, r.stderr
    assert "redis-server.service is disabled" in r.stdout
    assert "disabled\nabsent" not in r.stdout
    warning = next(
        ln for ln in r.stdout.splitlines() if "redis-server.service is" in ln
    )
    # The whole warning, remedy included, has to survive on its own line.
    assert warning.rstrip().endswith("the root steps below install the package")


def test_a_systemctl_that_fails_hard_does_not_abort_the_bootstrap(
    tmp_path: Path,
) -> None:
    """The script runs under ``set -e -o pipefail``.

    Exit 127 is what the shell reports for a missing ``systemctl`` (no systemd
    on the host at all); an unguarded pipeline propagates it and aborts the
    whole bootstrap in its prerequisites stage instead of printing the plan.
    Stubbed rather than removed from PATH, because ``systemctl`` lives in
    ``/usr/bin`` alongside the tools the script legitimately needs — a CI
    runner cannot be given a PATH that has the latter but not the former.
    """
    r = _run(tmp_path, "exit 127\n")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "redis-server.service is absent" in r.stdout
    assert "root steps" in r.stdout


def test_qserver_bootstrap_installs_optimizer():
    function = next(
        line
        for line in BOOTSTRAP.read_text().splitlines()
        if line.startswith("extras_of()")
    )
    result = subprocess.run(
        ["bash", "-c", function + "\nextras_of qserver"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(result.stdout.split()) >= {"ca", "tiled", "qserver", "optimize"}


def test_unknown_only_service_is_refused_not_silently_skipped(
    tmp_path: Path,
) -> None:
    """A retired or misspelled ``--only`` name must fail, not select nothing.

    ``capture`` was a real role until the daemon was retired. Selecting it
    used to match no service and exit 0, so an operator following a stale
    runbook saw a clean run that had done nothing for the role they asked
    for.
    """
    r = _run(tmp_path, REDIS_ENABLED, "--only", "capture")
    assert r.returncode == 2
    assert "unknown service 'capture'" in r.stderr
    assert "known services:" in r.stderr


def test_usage_only_list_matches_the_service_table(tmp_path: Path) -> None:
    """The ``--only`` help text is the service list, not a prose copy of it.

    The two drifted when the capture role was retired: the header kept
    advertising it and had never listed ``scanner``. Every name the usage
    line offers must be one the script will accept.
    """
    text = BOOTSTRAP.read_text()
    services = next(
        line.split("=", 1)[1].strip().strip('"').split()
        for line in text.splitlines()
        if line.startswith("SERVICES=")
    )
    advertised = next(
        line.split("subset of:", 1)[1].strip().split(",")
        for line in text.splitlines()
        if "--only LIST" in line
    )
    assert advertised == services


# --- the archiver (GeecsArchiver): Docker prerequisite, conf render, root steps ---

DOCKER_READY_SYSTEMCTL = """\
case "$*" in
    "is-enabled redis-server.service") echo enabled ;;
    "is-enabled docker.service") echo enabled ;;
    *) exit 1 ;;
esac
"""


def _run_with_docker(
    tmp_path: Path, *extra: str, in_group: bool = True, compose: bool = True
) -> subprocess.CompletedProcess[str]:
    """Dry-run with systemctl saying docker.service is enabled, a stub docker (with or
    without the compose plugin), and an ``id`` that puts the example service account in
    the docker group or not."""
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    (stub_dir / "systemctl").write_text(
        "#!/usr/bin/env bash\n" + DOCKER_READY_SYSTEMCTL
    )
    compose_rc = (
        "{ echo 'Docker Compose version v2.40.3'; exit 0; }" if compose else "exit 1"
    )
    (stub_dir / "docker").write_text(
        f'#!/usr/bin/env bash\n[ "$1 $2" = "compose version" ] && {compose_rc}; exit 1\n'
    )
    groups = "geecs docker" if in_group else "geecs"
    (stub_dir / "id").write_text(
        '#!/usr/bin/env bash\ncase "$*" in\n'
        '  "-u geecs") echo 1000 ;;\n'
        f'  "-nG geecs") echo "{groups}" ;;\n'
        '  *) exec /usr/bin/id "$@" ;;\n'
        "esac\n"
    )
    for f in ("systemctl", "docker", "id"):
        (stub_dir / f).chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{stub_dir}:{os.environ.get('PATH', '')}",
        GEECS_ETC_DIR=str(tmp_path / "etc"),  # never the host's /etc/geecs
    )
    return subprocess.run(
        ["bash", str(BOOTSTRAP), str(_site_env(tmp_path)), "--dry-run", *extra],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )


def test_archiver_is_a_service_family_with_its_own_clone_and_unit(
    tmp_path: Path,
) -> None:
    r = _run(tmp_path, REDIS_ENABLED, "--only", "archiver")
    assert r.returncode == 0, r.stderr
    assert "archiver-checkout" in r.stdout
    assert "GeecsArchiver/deploy/geecs-archiver.service" in r.stdout
    assert "render_conf.sh" in r.stdout and "deploy-staging/archiver" in r.stdout
    assert "sudo systemctl enable --now geecs-archiver" in r.stdout
    # the conf and the archive directories are installed before the unit is enabled
    assert r.stdout.index("/etc/geecs/archiver/") < r.stdout.index(
        "enable --now geecs-archiver"
    )
    assert (
        "/srv/geecs-archiver/sts" in r.stdout and "/srv/geecs-archiver/lts" in r.stdout
    )
    assert "geecs-archiver onboard --experiment Undulator --dry-run" in r.stdout


def test_missing_docker_prints_the_root_steps_before_enabling_the_archiver(
    tmp_path: Path,
) -> None:
    r = _run(
        tmp_path, REDIS_ENABLED, "--only", "archiver"
    )  # the stub systemctl knows no docker.service; no docker on PATH is not assumed
    assert r.returncode == 0, r.stderr
    assert "docker is not ready for the archiver" in r.stdout
    assert "apt-get install -y docker.io docker-compose-v2" in r.stdout
    assert "usermod -aG docker geecs" in r.stdout
    assert r.stdout.index("enable --now docker.service") < r.stdout.index(
        "enable --now geecs-archiver"
    )
    assert "run the Docker root steps above BEFORE enabling geecs-archiver" in r.stderr


def test_ready_docker_adds_no_root_step(tmp_path: Path) -> None:
    r = _run_with_docker(tmp_path, "--only", "archiver")
    assert r.returncode == 0, r.stderr
    assert "docker ready for the archiver" in r.stdout
    assert "apt-get install -y docker.io" not in r.stdout
    assert "Docker root steps" not in r.stderr


def test_docker_is_skipped_when_the_archiver_is_not_wanted(tmp_path: Path) -> None:
    r = _run(tmp_path, REDIS_ENABLED, "--only", "portal")
    assert r.returncode == 0, r.stderr
    for marker in (
        "docker is not ready",
        "apt-get install -y docker.io",
        "docker.service",
        "archiver-checkout",
        "geecs-archiver",
        "render_conf.sh",
    ):
        assert marker not in r.stdout, marker
    assert "Docker root steps" not in r.stderr


def test_archiver_keys_are_required_only_when_the_archiver_is_wanted(
    tmp_path: Path,
) -> None:
    site = _site_env(tmp_path)
    site.write_text(
        "\n".join(
            ln
            for ln in site.read_text().splitlines()
            if not ln.startswith("GEECS_ARCHIVER_")
        )
        + "\n"
    )
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    (stub_dir / "systemctl").write_text("#!/usr/bin/env bash\n" + REDIS_ENABLED)
    (stub_dir / "systemctl").chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_dir}:{os.environ.get('PATH', '')}")
    wanted = subprocess.run(
        ["bash", str(BOOTSTRAP), str(site), "--dry-run", "--only", "archiver"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )
    assert wanted.returncode == 2 and "GEECS_ARCHIVER_HOST" in wanted.stderr
    not_wanted = subprocess.run(
        ["bash", str(BOOTSTRAP), str(site), "--dry-run", "--only", "portal"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )
    assert not_wanted.returncode == 0, not_wanted.stderr


def test_rendered_config_ini_carries_the_archiver_section(tmp_path: Path) -> None:
    r = _run(tmp_path, REDIS_ENABLED)
    assert r.returncode == 0, r.stderr
    assert "[archiver]" in r.stdout
    assert "url = http://192.168.6.22:17665" in r.stdout


def test_service_account_outside_the_docker_group_is_not_ready(tmp_path: Path) -> None:
    r = _run_with_docker(tmp_path, "--only", "archiver", in_group=False)
    assert r.returncode == 0, r.stderr
    assert (
        "docker is not ready for the archiver" in r.stdout
        and "in docker group: no" in r.stdout
    )
    assert "usermod -aG docker geecs" in r.stdout


def test_docker_without_the_compose_plugin_is_not_ready(tmp_path: Path) -> None:
    r = _run_with_docker(tmp_path, "--only", "archiver", compose=False)
    assert r.returncode == 0, r.stderr
    assert (
        "docker is not ready for the archiver" in r.stdout
        and "compose plugin: no" in r.stdout
    )
    assert "apt-get install -y docker.io docker-compose-v2" in r.stdout


def test_a_site_without_archiver_keys_skips_the_archiver_by_default(
    tmp_path: Path,
) -> None:
    """The PVA 'empty = none' precedent: no GEECS_ARCHIVER_HOST, no appliance, no Docker demand.

    Canopy needs Docker too, so this site has none of its keys either.
    """
    site = _site_env(tmp_path)
    site.write_text(
        "\n".join(
            ln
            for ln in site.read_text().splitlines()
            if not ln.startswith(("GEECS_ARCHIVER_", "GEECS_CANOPY_PORT"))
        )
        + "\n"
    )
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    (stub_dir / "systemctl").write_text("#!/usr/bin/env bash\n" + REDIS_ENABLED)
    (stub_dir / "systemctl").chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_dir}:{os.environ.get('PATH', '')}")
    r = subprocess.run(
        ["bash", str(BOOTSTRAP), str(site), "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )
    assert r.returncode == 0, r.stderr
    assert "archiver: not wanted" in r.stdout
    for marker in (
        "geecs-archiver",
        "render_conf.sh",
        "docker is not ready",
        "[archiver]",
    ):
        assert marker not in r.stdout, marker
    assert (
        "sudo systemctl enable --now geecs-ca-gateway" in r.stdout
    )  # the rest of the fleet is untouched


def test_canopy_and_the_control_room_have_their_clones_units_and_root_steps(
    tmp_path: Path,
) -> None:
    r = _run_with_docker(tmp_path, "--only", "canopy,control-room")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "canopy-checkout" in out and "control-room-checkout" in out
    assert "GeecsCanopy/deploy/geecs-canopy.service" in out
    assert "GeecsControlRoom/deploy/geecs-control-room.service" in out
    assert "canopy: no host env" in out  # the image is built from the clone
    assert "deploy-staging/canopy" in out  # render_conf.sh's compose file
    assert "/etc/geecs/control-room/secrets.env" in out
    # the runbook's build + alembic + key step comes before enabling Canopy
    assert out.index("DEPLOYMENT.md §2") < out.index("enable --now geecs-canopy")
    assert "enable --now geecs-control-room" in out


def test_a_rerun_never_prints_the_lines_that_reset_the_secrets_files(
    tmp_path: Path,
) -> None:
    for folder in ("canopy", "control-room"):
        (tmp_path / "etc" / folder).mkdir(parents=True)
        (tmp_path / "etc" / folder / "secrets.env").write_text("FILLED=1\n")
    r = _run_with_docker(tmp_path, "--only", "canopy,control-room")
    assert r.returncode == 0, r.stderr
    assert "/etc/geecs/canopy/secrets.env exists: kept" in r.stdout
    assert "sudo install -m 0600" not in r.stdout
    assert "/etc/geecs/control-room/secrets.env" not in r.stdout


def test_the_canopy_root_lines_survive_the_bootstraps_extraction(
    tmp_path: Path,
) -> None:
    """The bootstrap keeps render_conf.sh's ``  sudo `` lines (a dry run never renders,
    so the test above cannot see them): a format change there must fail here."""
    import re

    boot = BOOTSTRAP.read_text()
    pattern = re.search(r"sed -n 's/\^(  sudo )/sudo /p'", boot)
    assert pattern, "the bootstrap's extraction of render_conf.sh's root lines moved"
    r = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "GeecsCanopy/deploy/render_conf.sh"),
            str(_site_env(tmp_path)),
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert r.returncode == 0, r.stderr
    kept = [ln for ln in r.stdout.splitlines() if ln.startswith(pattern.group(1))]
    for needle in (
        "-m 0755 /etc/geecs/canopy",
        "/var/lib/geecs-canopy/pgdata",
        "/etc/geecs/canopy/compose.yaml",
        "/etc/geecs/canopy/secrets.env",  # the rerun filter drops the line naming it
    ):
        assert any(needle in ln for ln in kept), needle


def _existing_config(tmp_path: Path, text: str) -> Path:
    cfg = tmp_path / "checkouts" / ".config" / "geecs_python_api" / "config.ini"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(text)
    return cfg


def test_existing_config_without_archiver_gets_the_section_appended(
    tmp_path: Path,
) -> None:
    """GPT P2 on #1036: an existing config.ini is never re-rendered, so the url must be migrated in."""
    _existing_config(tmp_path, "[tiled]\nuri = http://x:8000\napi_key = secret\n")
    r = _run(tmp_path, REDIS_ENABLED, "--only", "archiver")
    assert r.returncode == 0, r.stderr
    assert "would append [archiver] url = http://192.168.6.22:17665" in r.stdout


def test_existing_archiver_section_is_left_alone(tmp_path: Path) -> None:
    _existing_config(tmp_path, "[archiver]\nurl = http://other:17665\n")
    r = _run(tmp_path, REDIS_ENABLED, "--only", "archiver")
    assert r.returncode == 0, r.stderr
    assert "would append [archiver]" not in r.stdout


# --- geecs-mcp: the three service URLs it is a client of ([mcp]) -----------


def test_rendered_config_ini_carries_the_mcp_service_urls(tmp_path: Path) -> None:
    r = _run(tmp_path, REDIS_ENABLED)
    assert r.returncode == 0, r.stderr
    assert "[mcp]" in r.stdout
    for line in (
        "scanner_url = http://192.168.6.22:8300",
        "portal_url = http://192.168.6.22:8200",
        "logbook_url = http://192.168.6.22:8400",
    ):
        assert line in r.stdout, line


def test_existing_config_without_mcp_gets_the_urls_appended(tmp_path: Path) -> None:
    _existing_config(tmp_path, "[tiled]\nuri = http://x:8000\napi_key = secret\n")
    r = _run(tmp_path, REDIS_ENABLED, "--only", "mcp")
    assert r.returncode == 0, r.stderr
    assert "would append [mcp] scanner_url/portal_url/logbook_url" in r.stdout


def test_a_pre_rebuild_mcp_section_is_not_edited_but_the_keys_are_named(
    tmp_path: Path,
) -> None:
    """A 0.9 host's [mcp] (client_identity) has no URLs: say what to add, rewrite nothing."""
    cfg = _existing_config(tmp_path, "[mcp]\nclient_identity = geecs-mcp\n")
    r = _run(tmp_path, REDIS_ENABLED, "--only", "mcp")
    assert r.returncode == 0, r.stderr
    assert "would append [mcp]" not in r.stdout
    assert "lacks scanner_url portal_url logbook_url" in r.stdout
    assert "scanner_url = http://192.168.6.22:8300" in r.stdout
    assert cfg.read_text() == "[mcp]\nclient_identity = geecs-mcp\n"


def test_a_partial_mcp_section_names_only_the_missing_keys(tmp_path: Path) -> None:
    """Keys are read INSIDE [mcp]: a scanner_url elsewhere in the file does not count."""
    _existing_config(
        tmp_path,
        "[other]\nportal_url = http://x\n[mcp]\nscanner_url = http://h:8300\n",
    )
    r = _run(tmp_path, REDIS_ENABLED, "--only", "mcp")
    assert r.returncode == 0, r.stderr
    assert "lacks portal_url logbook_url" in r.stdout
    assert "portal_url = http://192.168.6.22:8200" in r.stdout


def test_an_mcp_header_with_a_comment_is_not_duplicated(tmp_path: Path) -> None:
    """A second [mcp] would be configparser's DuplicateSectionError — every URL lost."""
    _existing_config(
        tmp_path,
        "[mcp]  ; the agent server\nscanner_url = a\nportal_url: b\nLOGBOOK_URL = c\n",
    )
    r = _run(tmp_path, REDIS_ENABLED, "--only", "mcp")
    assert r.returncode == 0, r.stderr
    assert "would append [mcp]" not in r.stdout
    assert "lacks" not in r.stdout


def test_a_site_without_the_services_host_renders_no_mcp_section(
    tmp_path: Path,
) -> None:
    site = _site_env(tmp_path)
    site.write_text(
        "\n".join(
            ln
            for ln in site.read_text().splitlines()
            if not ln.startswith("GEECS_SERVICES_HOST=")
        )
        + "\n"
    )
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    (stub_dir / "systemctl").write_text("#!/usr/bin/env bash\n" + REDIS_ENABLED)
    (stub_dir / "systemctl").chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_dir}:{os.environ.get('PATH', '')}")
    r = subprocess.run(
        ["bash", str(BOOTSTRAP), str(site), "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )
    assert r.returncode == 0, r.stderr
    assert "[mcp]" not in r.stdout
    assert "mcp: not wanted" in r.stdout
    assert "enable --now geecs-mcp" not in r.stdout
    only = subprocess.run(
        ["bash", str(BOOTSTRAP), str(site), "--dry-run", "--only", "mcp"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )
    assert only.returncode != 0
    assert "GEECS_SERVICES_HOST" in only.stderr + only.stdout


def test_the_analysis_worker_is_deployed_only_where_the_site_names_its_port(
    tmp_path: Path,
) -> None:
    """The example names no port: a full run deploys none, and --only says why."""
    full = _run(tmp_path, "exit 1\n")
    assert full.returncode == 0, full.stderr
    assert "analysis-worker" not in full.stdout
    (tmp_path / "bin" / "systemctl").unlink()
    (tmp_path / "bin").rmdir()
    only = _run(tmp_path, "exit 1\n", "--only", "analysis-worker")
    assert only.returncode != 0
    assert "GEECS_ANALYSIS_WORKER_PORT" in only.stderr


def test_a_site_naming_the_analysis_workers_port_gets_its_clone_env_and_unit(
    tmp_path: Path, monkeypatch
) -> None:
    """Every per-service table carries the worker: clone, package, template, unit."""
    example = tmp_path / "site.env.example"
    text = SITE_ENV.read_text()
    assert "GEECS_ANALYSIS_WORKER_PORT=\n" in text
    example.write_text(
        text.replace(
            "GEECS_ANALYSIS_WORKER_PORT=\n", "GEECS_ANALYSIS_WORKER_PORT=8900\n"
        )
    )
    monkeypatch.setattr(sys.modules[__name__], "SITE_ENV", example)
    r = _run(tmp_path, "exit 1\n", "--only", "analysis-worker")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "analysis-worker-checkout" in out
    assert "analysis-worker-checkout/GeecsAnalysisWorker" in out  # the env step
    assert "GeecsAnalysisWorker/deploy/geecs-analysis-worker.service" in out
    assert "enable --now geecs-analysis-worker" in out


def test_the_facility_home_is_deployed_only_where_the_site_names_its_port(
    tmp_path: Path, monkeypatch
) -> None:
    """The example names no port: a full run deploys none; a port gets clone, env and unit."""
    full = _run(tmp_path, "exit 1\n")
    assert full.returncode == 0, full.stderr
    assert "geecs-home" not in full.stdout and "home-checkout" not in full.stdout
    (tmp_path / "bin" / "systemctl").unlink()
    (tmp_path / "bin").rmdir()
    example = tmp_path / "site.env.example"
    text = SITE_ENV.read_text()
    assert "GEECS_HOME_PORT=\n" in text
    example.write_text(text.replace("GEECS_HOME_PORT=\n", "GEECS_HOME_PORT=8850\n"))
    monkeypatch.setattr(sys.modules[__name__], "SITE_ENV", example)
    r = _run(tmp_path, "exit 1\n", "--only", "home")
    assert r.returncode == 0, r.stderr
    assert "home-checkout/GeecsHome" in r.stdout
    assert "GeecsHome/deploy/geecs-home.service" in r.stdout
    assert "enable --now geecs-home" in r.stdout


def _run_interlocks(tmp_path: Path, **keys: str) -> subprocess.CompletedProcess[str]:
    """Dry-run ``--only interlocks`` with these ``GEECS_INTERLOCKS_*`` keys replaced."""
    site = _site_env(tmp_path)
    lines = site.read_text().splitlines()
    for key, value in keys.items():
        name = f"GEECS_INTERLOCKS_{key}="
        lines = [f"{name}{value}" if line.startswith(name) else line for line in lines]
    site.write_text("\n".join(lines) + "\n")
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    (stub_dir / "systemctl").write_text("#!/usr/bin/env bash\nexit 1\n")
    (stub_dir / "systemctl").chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_dir}:{os.environ.get('PATH', '')}")
    return subprocess.run(
        ["bash", str(BOOTSTRAP), str(site), "--dry-run", "--only", "interlocks"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )


def test_interlocks_renders_its_unit(tmp_path: Path) -> None:
    """``--only interlocks`` renders the unit it then tells you to enable."""
    r = _run_interlocks(tmp_path, CONFIG="main")
    assert r.returncode == 0, r.stderr
    assert "GEECS-Interlocks/deploy/geecs-interlocks.service" in r.stdout
    assert "enable --now geecs-interlocks" in r.stdout


@pytest.mark.parametrize(
    "keys",
    [{}, {"CONFIG": "main", "STATUS_PORT": ""}, {"CONFIG": "main", "WEB_HOST": ""}],
    ids=["no-config", "blank-port", "blank-host"],
)
def test_interlocks_refuses_a_missing_key(tmp_path: Path, keys: dict[str, str]) -> None:
    """No configuration, or a blank port or host, fails before anything runs."""
    r = _run_interlocks(tmp_path, **keys)
    assert r.returncode == 2, r.stdout
    assert "site.env is missing GEECS_INTERLOCKS_" in r.stderr
