"""The .docx calibration-sheet translator and its import route."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_logbook.app import create_app
from geecs_logbook.docx_import import DRAWING_NOTE, DocxError, fill_images, translate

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
    with zipfile.ZipFile(buf, "w") as z:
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


class TestTranslate:
    def test_rows_become_headings_in_order(self) -> None:
        body = translate(SHEET).body_md
        heads = [line for line in body.splitlines() if line.startswith("#")]
        assert heads == [
            "## Run-Specific Calibrations",
            "### Beamsplitter",
            "### 2BL Laser Energy On Target",
            "### 1BL Ghost",
            "### Hexapod",
            "### APL design",
            "### Ghost diagram",
        ]
        assert "### Beamsplitter\n\n50:50" in body

    def test_images_are_markers_with_their_bytes(self) -> None:
        t = translate(SHEET)
        assert [(i.filename, i.content_type, i.data) for i in t.images] == [
            ("image1.png", "image/png", PNG)
        ]
        assert "CAM-1BL-Ghost um/px = 5.9  \n{image:0}" in t.body_md
        assert (
            fill_images(t.body_md, ["attachments/e1/image1.png"]).count(
                "![](attachments/e1/image1.png)"
            )
            == 1
        )

    def test_monospace_runs_are_fenced(self) -> None:
        assert "```\nCap radius:   660 um\n```" in translate(SHEET).body_md

    def test_prose_is_not_read_as_a_list(self) -> None:
        body = translate(SHEET).body_md
        assert "\\+ ve x towards the doors" in body and "\\- not a list" in body

    def test_a_shapes_drawing_leaves_a_note_and_no_jumble(self) -> None:
        body = translate(SHEET).body_md
        assert f"### Ghost diagram\n\n{DRAWING_NOTE}" in body
        assert "LC 8/92" not in body and "fallback text" not in body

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
    def test_makes_one_calibrations_entry_with_its_images(
        self, writable: TestClient
    ) -> None:
        r = _import(writable)
        assert r.status_code == 201, r.text
        e = r.json()
        assert e["section"] == "calibrations" and e["author"] == "R. Op"
        link = f"attachments/{e['entry_id']}/image1.png"
        assert f"![]({link})" in e["body_md"]
        assert [a["filename"] for a in e["attachments"]] == ["image1.png"]
        assert writable.get(f"/{link}").content == PNG
        page = writable.get(f"/day/{DAY}").text
        assert page.index("Beamsplitter") > page.index('id="section-calibrations"')
        assert "data-import-section" not in page

    def test_the_empty_section_offers_the_import(self, writable: TestClient) -> None:
        assert 'data-import-section="calibrations"' in writable.get(f"/day/{DAY}").text

    def test_a_second_import_is_refused(self, writable: TestClient) -> None:
        assert _import(writable).status_code == 201
        assert _import(writable).status_code == 409

    def test_garbage_is_a_422(self, writable: TestClient) -> None:
        assert _import(writable, data=b"not a zip").status_code == 422

    def test_a_blank_author_is_a_422(self, writable: TestClient) -> None:
        assert _import(writable, author="  ").status_code == 422
