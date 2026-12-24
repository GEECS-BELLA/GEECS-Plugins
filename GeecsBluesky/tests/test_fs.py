"""The package's one atomic file write (``geecs_bluesky._fs.replace_text``)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from geecs_bluesky._fs import replace_text


def test_a_new_file_is_readable_and_an_existing_mode_is_kept(tmp_path: Path) -> None:
    """``NamedTemporaryFile`` creates 0600 and ``os.replace`` keeps it, unless the mode is set."""
    path = tmp_path / "scan.ini"
    replace_text(path, "one")
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    os.chmod(path, 0o664)
    replace_text(path, "two")
    assert stat.S_IMODE(path.stat().st_mode) == 0o664 and path.read_text() == "two"


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary(
    tmp_path: Path,
) -> None:
    """The write itself fails (as on a full share), after the temporary exists."""
    path = tmp_path / "scan.ini"
    path.write_text("before")
    with pytest.raises(UnicodeEncodeError):
        replace_text(path, "\ud800")  # a lone surrogate: UTF-8 refuses it
    assert path.read_text() == "before"
    assert [p.name for p in tmp_path.iterdir()] == ["scan.ini"]


def test_a_share_that_refuses_chmod_still_gets_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CIFS mounts without unix extensions reject ``chmod``: the mode is lost, never the file."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr("geecs_bluesky._fs.os.chmod", refuse)
    replace_text(tmp_path / "scan.ini", "kept")
    assert (tmp_path / "scan.ini").read_text() == "kept"
    assert [p.name for p in tmp_path.iterdir()] == ["scan.ini"]
