"""``live.js``: the day page's live merge never gets in the viewer's way.

Each case loads live.js under node against a fake page
(``tests/live_harness.js``: a small DOM, plain JavaScript), hands its
``merge`` a freshly fetched copy of the page and reports what happened —
which notes arrived, which stayed as the viewer had them, what the merge
returned (``done`` moves the page's stamp; ``held`` and ``deferred`` leave
it, so the next poll fetches again).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_HERE = Path(__file__).resolve().parent
_LIVE = _HERE.parent / "geecs_logbook/static/live.js"
_HARNESS = _HERE / "live_harness.js"

_RUN = r"""
const fs = require("fs");
// `node -e` has no script path in argv, so the arguments are the LAST three.
const [harness, src, name] = process.argv.slice(-3);
const run = new Function("src", "name", fs.readFileSync(harness, "utf8") + "\nreturn runCase(src, name);");
process.stdout.write(JSON.stringify(run(fs.readFileSync(src, "utf8"), name)));
"""

pytestmark = pytest.mark.skipif(not node_available(), reason="node not installed")


def run(name: str) -> dict:
    """One harness case's observations."""
    out = subprocess.run(
        ["node", "-e", _RUN, str(_HARNESS), str(_LIVE), name],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(out.stdout)


def test_new_notes_and_scans_arrive_shut_marked_and_counted() -> None:
    """New things come in closed with a "new" tag, counted in the top bar and announced."""
    r = run("inserts_shut_and_marked")
    assert r["outcome"] == "done"
    assert (r["b_open"], r["b_tag"]) == (False, "new")
    assert (r["s2_open"], r["s2_tag"]) == (False, "new")
    assert r["a_tag"] is None  # unchanged: no mark
    assert r["counter"] == "2 new ↓"
    assert r["announced"] == ["entry-b", "Scan002"]
    assert r["rail"] == 2
    assert r["order"] == [
        "dayhead",
        "section-day",
        "lookup",
        "Scan001",
        "Scan002",
        "foot",
    ]


def test_an_edit_is_swapped_in_and_keeps_its_fold() -> None:
    """Someone else's edit replaces the text; the note stays open if it was, marked "edited"."""
    r = run("an_edit_is_swapped_in_and_keeps_its_fold")
    assert r == {"outcome": "done", "open": True, "tag": "edited", "body": "rewritten"}


def test_a_note_being_edited_is_held_and_marked() -> None:
    """The viewer's in-place edit is never replaced: same node, same text, marked changed, merge held."""
    r = run("a_note_being_edited_is_held_and_marked")
    assert r["outcome"] == "held"
    assert r["same"] and r["kept_text"] == "my edit"
    assert r["tag"].startswith("changed by someone else")


def test_a_note_deleted_while_edited_stays() -> None:
    """A deletion takes an idle note away but never one holding the viewer's edit."""
    r = run("a_note_deleted_while_edited_stays")
    assert r["outcome"] == "held"
    assert r["a"] and r["a_tag"] == "deleted by someone else"
    assert r["z"] is False


def test_the_composer_is_never_replaced() -> None:
    """A composer host with half a note survives a merge as the same node, text intact."""
    r = run("the_composer_is_never_replaced")
    assert r["outcome"] == "done" and r["same"] and r["text"] == "half a note"


def test_an_autosaved_draft_is_not_added_twice() -> None:
    """The entry an open composer autosaved is not drawn again beside it."""
    r = run("an_autosaved_draft_is_not_added_twice")
    assert r == {"outcome": "done", "c": False, "counter": True}


def test_a_leaf_block_takes_the_new_text() -> None:
    """A block with no keyed children (the day's head) is compared and replaced whole."""
    assert run("a_leaf_block_takes_the_new_text")["head"] == "2 scans · 1 failed"


def test_what_this_page_added_is_not_a_change() -> None:
    """editor.js's mounted flag is not a difference: the wired form is kept, handlers and all."""
    assert run("what_this_page_added_is_not_a_change")["same"] is True


def test_the_lookup_panel_is_never_touched() -> None:
    """The lookup panel's filled table stays, though the fresh copy's is empty."""
    r = run("the_lookup_panel_is_never_touched")
    assert r["same"] and "filled by lookup.js" in r["text"] and r["reloads"] == 0


def test_the_first_scan_reloads_unless_work_is_held() -> None:
    """The day's first scan reloads an idle page; with work on it, the rest merges and the reload waits."""
    r = run("the_first_scan_reloads_unless_work_is_held")
    assert r["idle"] == {
        "outcome": "deferred",
        "reloads": 1,
        "lookup": False,
        "scan": False,
    }
    assert r["with_work"] == {
        "outcome": "held",
        "reloads": 0,
        "lookup": False,
        "scan": True,
    }


def test_a_scan_goes_only_when_two_fetches_agree() -> None:
    """A share blip that hides a folder for one fetch does not empty the page."""
    r = run("a_scan_goes_only_when_two_fetches_agree")
    assert (r["first"], r["after_first"]) == ("deferred", True)
    assert (r["other"], r["after_other"]) == (
        "deferred",
        True,
    )  # a different fetch: ask again
    assert (r["agree"], r["after_agree"]) == ("done", False)


def test_busy_states() -> None:
    """Idle only when nothing is happening; each kind of activity holds the merge."""
    r = run("busy_states")
    assert r.pop("idle") is False
    assert all(r.values()), r


def test_a_mark_clears_only_on_the_viewers_open() -> None:
    """A script's open (the merge carrying a fold) keeps the mark; the viewer's click clears it."""
    r = run("a_mark_clears_only_on_the_viewers_open")
    assert r["by_script"] == {"a": "edited", "b": "new"}
    assert r["by_viewer"] == {"a": None, "b": None}
    assert r["counter"] is True


def test_a_note_arriving_open_clears_when_seen() -> None:
    """An interscan operation arrives open and marked; a click in its body or the counter's jump clears it."""
    r = run("an_open_arrival_clears_when_seen")
    assert r["arrived"] == {"open": True, "tag": "new", "counter": "1 new ↓"}
    assert r["head_click"] == "new"
    assert r["body_click"] == {"tag": None, "hidden": True}
    assert r["counter_jump"] == {"tag": None, "hidden": True}


def test_the_reading_position_holds() -> None:
    """A note landing above the viewer does not move what they are reading.

    The page has a composer open above (its affordance row hidden, which a
    browser reports as a zero rect at top 0): the anchor must be a block
    that is drawn, not that row.
    """
    r = run("the_reading_position_holds")
    assert r["inserted"] and r["outcome"] == "done"
    assert r["after"] == r["before"] == 200


def test_a_scan_head_takes_a_new_conclusion() -> None:
    """Someone's conclusion reaches an open page's scan head; the scan stays open."""
    r = run("a_scan_head_takes_a_new_conclusion")
    assert r == {
        "outcome": "done",
        "same": True,
        "open": True,
        "text": "2.1 mm is best",
    }
