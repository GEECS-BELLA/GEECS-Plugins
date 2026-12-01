"""The .docx calibration-sheet translator and its import route."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_logbook.app import create_app
from geecs_logbook.docx_import import (
    DRAWING_NOTE,
    DocxError,
    fill_images,
    image_marker,
    translate,
)

DAY = "2026-09-11"
PNG = b"\x89PNG\r\n\x1a\n" + b"1" * 400

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
)


def p(text: str = "", mono: bool = False, style: str = "") -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    rpr = '<w:rPr><w:rFonts w:ascii="Courier New"/></w:rPr>' if mono else ""
    run = f'<w:r>{rpr}<w:t xml:space="preserve">{text}</w:t></w:r>' if text else ""
    return f"<w:p>{ppr}{run}</w:p>"


PIC = '<w:p><w:r><w:drawing><a:blip r:embed="rId9"/></w:drawing></w:r></w:p>'
SHAPES = (
    "<w:p><w:r><mc:AlternateContent><mc:Choice><w:drawing>"
    "<w:txbxContent>" + p("LC 8/92 BS") + "</w:txbxContent>"
    "</w:drawing></mc:Choice><mc:Fallback>" + p("fallback text") + "</mc:Fallback>"
    "</mc:AlternateContent></w:r></w:p>"
)


def row(label: str, *content: str) -> str:
    return f"<w:tr><w:tc>{p(label)}</w:tc><w:tc>{''.join(content) or p()}</w:tc></w:tr>"


def make_docx(body: str) -> bytes:
    rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId9" Target="media/image1.png" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "word/document.xml",
            f"<w:document {NS}><w:body>{body}</w:body></w:document>",
        )
        z.writestr("word/_rels/document.xml.rels", rels)
        z.writestr("word/media/image1.png", PNG)
    return buf.getvalue()


SHEET = make_docx(
    p("Run-Specific Calibrations", style="Heading1")
    + "<w:tbl>"
    + row("Beamsplitter", p("50:50"))
    + row("2BL Laser Energy On Target")
    + row("1BL Ghost", p("CAM-1BL-Ghost um/px = 5.9"), PIC)
    + row("Hexapod", p("+ ve x towards the doors"), p("- not a list"))
    + row("APL design", p("===== Staging ====="), p("Cap radius:   660 um", mono=True))
    + row("Ghost diagram", SHAPES)
    + "</w:tbl>"
)


def bodies(data: bytes = SHEET) -> list[str]:
    return [t.body_md for t in translate(data)]


class TestTranslate:
    def test_one_item_per_row_in_order_title_dropped(self) -> None:
        """Each calibration is its own entry; the sheet's heading alone is not one."""
        firsts = [b.splitlines()[0] for b in bodies()]
        assert firsts == [
            "### Beamsplitter",
            "### 2BL Laser Energy On Target",
            "### 1BL Ghost",
            "### Hexapod",
            "### APL design",
            "### Ghost diagram",
        ]
        assert bodies()[0] == "### Beamsplitter\n\n50:50\n"
        # A label with no content keeps its heading: a place to fill.
        assert bodies()[1] == "### 2BL Laser Energy On Target\n"

    def test_each_item_carries_only_its_own_images(self) -> None:
        items = translate(SHEET)
        with_images = [(t.body_md.splitlines()[0], t.images) for t in items if t.images]
        assert [
            (h, [(i.filename, i.data) for i in imgs]) for h, imgs in with_images
        ] == [("### 1BL Ghost", [("image1.png", PNG)])]
        ghost = items[2]
        assert f"CAM-1BL-Ghost um/px = 5.9  \n{image_marker(0)}" in ghost.body_md
        filled = fill_images(ghost.body_md, ["attachments/e1/image1.png"])
        assert filled.count("![](attachments/e1/image1.png)") == 1

    def test_image_markers_restart_per_item(self) -> None:
        """Two rows' pictures are each item's image 0, not a document-wide count."""
        two = make_docx(
            "<w:tbl>" + row("A", PIC) + row("B", p("text"), PIC) + "</w:tbl>"
        )
        a, b = translate(two)
        assert image_marker(0) in a.body_md and image_marker(0) in b.body_md
        assert len(a.images) == len(b.images) == 1

    def test_monospace_runs_are_fenced(self) -> None:
        assert "```\nCap radius:   660 um\n```" in bodies()[4]

    def test_prose_is_not_read_as_a_list(self) -> None:
        body = bodies()[3]
        assert "\\+ ve x towards the doors" in body and "\\- not a list" in body

    def test_a_shapes_drawing_leaves_a_note_and_no_jumble(self) -> None:
        body = bodies()[5]
        assert body == f"### Ghost diagram\n\n{DRAWING_NOTE}\n"
        assert all("LC 8/92" not in b and "fallback text" not in b for b in bodies())

    def test_a_merged_title_row_is_dropped_like_a_heading_title(self) -> None:
        """A title row spanning both columns is the sheet's title: no note of its own."""
        merged = (
            '<w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr>'
            + p("Run cals")
            + "</w:tc></w:tr>"
        )
        got = bodies(
            make_docx("<w:tbl>" + merged + row("Beamsplitter", p("50:50")) + "</w:tbl>")
        )
        assert got == ["### Beamsplitter\n\n50:50\n"]

    def test_group_headings_between_tables_are_kept(self) -> None:
        """Only the title before the first row is dropped; later headings stay as notes."""
        doc = make_docx(
            p("Calibrations", style="Heading1")
            + p("Laser", style="Heading2")
            + "<w:tbl>"
            + row("Beamsplitter", p("50:50"))
            + "</w:tbl>"
            + p("Electron beam", style="Heading2")
            + "<w:tbl>"
            + row("Magspec", p("200A"))
            + "</w:tbl>"
        )
        assert bodies(doc) == [
            "### Beamsplitter\n\n50:50\n",
            "### Electron beam\n",
            "### Magspec\n\n200A\n",
        ]

    def test_a_merged_row_after_the_first_item_is_kept(self) -> None:
        merged = (
            '<w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr>'
            + p("Stage 2")
            + "</w:tc></w:tr>"
        )
        doc = make_docx(
            "<w:tbl>" + row("A", p("1")) + merged + row("B", p("2")) + "</w:tbl>"
        )
        assert bodies(doc) == ["### A\n\n1\n", "Stage 2\n", "### B\n\n2\n"]

    def test_literal_marker_text_stays_text(self) -> None:
        """No sentence in the document can become an image."""
        sneaky = image_marker(0)
        [t] = translate(make_docx(p(f"see {sneaky} here") + PIC))
        filled = fill_images(t.body_md, ["attachments/e1/image1.png"])
        assert filled.count("![](attachments/e1/image1.png)") == 1
        assert "see 0 here" in filled

    def test_an_inflated_member_over_the_cap_is_refused(self, monkeypatch) -> None:
        import geecs_logbook.docx_import as mod

        monkeypatch.setattr(mod, "_MAX_XML_BYTES", 64)
        with pytest.raises(DocxError, match="cap"):
            translate(SHEET)

    def test_a_corrupt_member_is_a_docx_error(self) -> None:
        """A broken deflate stream inside document.xml is refused, not a crash."""
        raw = bytearray(SHEET)
        info = zipfile.ZipFile(io.BytesIO(SHEET)).getinfo("word/document.xml")
        start = info.header_offset + 30 + len(info.filename) + len(info.extra)
        for i in range(start, start + min(40, info.compress_size)):
            raw[i] ^= 0xFF
        with pytest.raises(DocxError):
            translate(bytes(raw))

    def test_not_a_docx(self) -> None:
        with pytest.raises(DocxError):
            translate(b"plain text")


@pytest.fixture
def writable(share: Path, tmp_path: Path) -> TestClient:
    app = create_app("Undulator", base_directory=share, notes_db=tmp_path / "notes.db")
    return TestClient(app)


def _import(client: TestClient, data: bytes = SHEET, author: str = "R. Op"):
    return client.post(
        f"/api/day/{DAY}/sections/calibrations/import",
        files={"file": ("PW calibrations.docx", data)},
        data={"author": author},
    )


class TestImportRoute:
    def test_makes_one_entry_per_item_in_order(self, writable: TestClient) -> None:
        r = _import(writable)
        assert r.status_code == 201, r.text
        made = r.json()
        assert len(made) == 6
        assert {e["section"] for e in made} == {"calibrations"}
        assert {e["author"] for e in made} == {"R. Op"}
        ghost = made[2]
        link = f"attachments/{ghost['entry_id']}/image1.png"
        assert f"![]({link})" in ghost["body_md"]
        assert [a["filename"] for a in ghost["attachments"]] == ["image1.png"]
        assert [e["attachments"] for i, e in enumerate(made) if i != 2] == [[]] * 5
        assert writable.get(f"/{link}").content == PNG
        page = writable.get(f"/day/{DAY}").text
        heads = (
            "Beamsplitter",
            "2BL Laser Energy On Target",
            "1BL Ghost",
            "Ghost diagram",
        )
        order = [page.index(h) for h in heads]
        assert order == sorted(order) and order[0] > page.index(
            'id="section-calibrations"'
        )

    def test_an_empty_document_is_a_422(self, writable: TestClient) -> None:
        empty = make_docx(p("Run-Specific Calibrations", style="Heading1"))
        assert _import(writable, data=empty).status_code == 422

    def test_the_page_offers_no_import(self, writable: TestClient) -> None:
        """The import is API-only: the empty section's page has no file picker."""
        page = writable.get(f"/day/{DAY}").text
        assert 'type="file" class="docx"' not in page and "import a Word" not in page

    def test_a_second_import_is_refused(self, writable: TestClient) -> None:
        assert _import(writable).status_code == 201
        assert _import(writable).status_code == 409

    def test_garbage_is_a_422(self, writable: TestClient) -> None:
        assert _import(writable, data=b"not a zip").status_code == 422

    def test_a_refused_import_leaves_no_files(
        self, writable: TestClient, tmp_path: Path
    ) -> None:
        """Losing the race to another start removes the files written ahead."""
        from geecs_logbook.store import NotesStore

        assert _import(writable).status_code == 201
        before = sorted((tmp_path / "attachments").iterdir())
        # The early courtesy check would 409 first; bypass it to reach the
        # binding check, as a concurrent start would.
        import geecs_logbook.routes.sections as sections

        orig = sections._refuse_if_started
        sections._refuse_if_started = lambda *a: None
        try:
            assert _import(writable).status_code == 409
        finally:
            sections._refuse_if_started = orig
        assert sorted((tmp_path / "attachments").iterdir()) == before
        store = NotesStore(tmp_path / "notes.db")
        assert len([e for e in store.for_day(DAY) if e.section]) == 6

    def test_a_blank_author_is_a_422(self, writable: TestClient) -> None:
        assert _import(writable, author="  ").status_code == 422
