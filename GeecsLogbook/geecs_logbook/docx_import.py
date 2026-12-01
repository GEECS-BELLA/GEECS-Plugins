"""Translate a Word calibration sheet (.docx) into logbook entry bodies.

The shape it is built for is a run's calibration sheet: a heading and a
two-column table, one row per item (label | content), with images in the
content cells. Each such row becomes **its own entry**, a ``### label``
heading followed by its content, so one calibration is edited (and its
history read) on its own, and a folded entry shows its label; a markdown
table cannot hold the several lines and images a cell does. A row whose
content is empty keeps its heading, as a place still to fill.

Other parts of a document are carried over as plainly as they can be:
headings as headings, paragraphs as lines, a table of another width as a
markdown table, a run of monospace paragraphs (a pasted printout) as a
fenced block. Text in a drawing's text boxes is dropped — it is the
drawing's own labels, flattened into a jumble — and the drawing's picture
kept. Formatting (bold, colour, size) is not.

Stdlib only: a .docx is a zip of XML. Nothing here touches the store or
the share; :func:`translate` returns each body with each image written as
an image marker (:func:`image_marker`) and the image bytes, and the caller stores the images and
fills in their links (``routes/sections.py``).
"""

from __future__ import annotations

import re
import zipfile
import zlib
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import PurePosixPath
from typing import Iterator
from xml.etree import ElementTree as ET

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_V = "urn:schemas-microsoft-com:vml"
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"

W = f"{{{_W}}}"

#: Image types a page can draw, by the extension the docx stores them under.
IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

#: Smaller than this is a spacer pixel, not a picture anyone pasted.
_MIN_IMAGE_BYTES = 128

#: Inflated-size caps: the upload cap bounds only the compressed bytes.
_MAX_XML_BYTES = 32 * 1024 * 1024
_MAX_IMAGE_BYTES = 50 * 1024 * 1024
_MAX_TOTAL_IMAGE_BYTES = 200 * 1024 * 1024

_MARK_OPEN, _MARK_CLOSE = "\ue000", "\ue001"
_MARK_RE = re.compile(f"{_MARK_OPEN}(\\d+){_MARK_CLOSE}")
_NO_MARKS = {ord(_MARK_OPEN): None, ord(_MARK_CLOSE): None}

#: What a drawing that holds no picture becomes: a visible gap, not a silent one.
DRAWING_NOTE = (
    "*(a drawing was here that could not be imported; see the original document)*"
)

_MONO_FONTS = {"courier new", "courier", "consolas", "menlo", "monaco"}

#: A line that markdown would read as a block marker if left alone.
_BLOCK_START = re.compile(r"^(\s*)([#>+\-*]|\d+[.)])(\s|$)")


class DocxError(ValueError):
    """The upload is not a readable .docx."""


@dataclass
class Image:
    """One picture from the document, in body order."""

    filename: str
    content_type: str
    data: bytes


@dataclass
class Translated:
    """The body, each image as its :func:`image_marker`, and the images."""

    body_md: str
    images: list[Image] = field(default_factory=list)


def translate(data: bytes) -> list[Translated]:
    """Translate a .docx's bytes into entry bodies, one per calibration item.

    Each label | content row of a sheet table is one item, in document
    order, so each calibration is its own note to edit. Content outside
    those rows is one item per stretch between them; a stretch of headings
    alone (the sheet's title) is dropped, since the section names it.

    Raises
    ------
    DocxError
        When ``data`` is not a zip holding ``word/document.xml``.
    """
    try:
        archive = zipfile.ZipFile(BytesIO(data))
        root = ET.fromstring(_read(archive, "word/document.xml", _MAX_XML_BYTES))
    except (
        zipfile.BadZipFile,
        KeyError,
        ET.ParseError,
        zlib.error,
        EOFError,
        NotImplementedError,
    ) as exc:
        raise DocxError(f"not a readable .docx: {exc}") from exc
    body = root.find(f"{W}body")
    if body is None:
        raise DocxError("not a readable .docx: no document body")
    try:
        return _Translator(archive).run(body)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as exc:
        raise DocxError(f"not a readable .docx: {exc}") from exc


#: Text boxes are a drawing's own labels; a Fallback repeats its Choice.
_SKIPPED = {f"{W}txbxContent", f"{{{_MC}}}Fallback"}
_SPACES = {f"{W}tab", f"{W}br", f"{W}cr"}
_PICTURES = {f"{{{_A}}}blip", f"{{{_V}}}imagedata"}
_DRAWINGS = {f"{W}drawing", f"{W}pict", f"{{{_MC}}}AlternateContent"}


def _picture_ref(el: ET.Element) -> str | None:
    """The relationship id a ``a:blip`` or ``v:imagedata`` names."""
    return el.get(f"{{{_R}}}embed") or el.get(f"{{{_R}}}link") or el.get(f"{{{_R}}}id")


class _Blocks:
    """Paragraphs collected into markdown blocks: lines, fenced runs, headings."""

    def __init__(self) -> None:
        self.blocks: list[str] = []
        self.lines: list[str] = []
        self.mono: list[str] = []

    def _end_lines(self) -> None:
        if self.lines:
            self.blocks.append("  \n".join(self.lines))
            self.lines.clear()

    def _end_mono(self) -> None:
        while self.mono and not self.mono[-1].strip():
            self.mono.pop()
        if self.mono:
            self.blocks.append("```\n" + "\n".join(self.mono) + "\n```")
        self.mono.clear()

    def heading(self, level: int, text: str) -> None:
        self._end_lines()
        self._end_mono()
        if text.strip():
            self.blocks.append("#" * min(level + 1, 6) + " " + text.strip())

    def mono_line(self, text: str) -> None:
        self._end_lines()
        self.mono.append(text.rstrip())

    def blank(self) -> None:
        if self.mono:
            self.mono.append("")  # a gap inside a printout stays in it
        else:
            self._end_lines()

    def line(self, text: str) -> None:
        self._end_mono()
        self.lines.append(_escape_line(text.rstrip()))

    def done(self) -> list[str]:
        self._end_lines()
        self._end_mono()
        return self.blocks


class _Translator:
    def __init__(self, archive: zipfile.ZipFile) -> None:
        self.archive = archive
        self.targets = _relationships(archive)
        self.images: list[Image] = []
        self.seen: dict[str, int] = {}
        self.image_bytes = 0

    def run(self, body: ET.Element) -> list[Translated]:
        items: list[list[str]] = []
        loose: list[str] = []

        def end_loose() -> None:
            # Before the first row, a stretch of headings alone is the
            # sheet's title: dropped, since the section names it. Later, a
            # heading alone groups the rows after it and is kept as a note.
            if any(b.strip() for b in loose) and (
                items or any(b.strip() and not b.startswith("#") for b in loose)
            ):
                items.append(list(loose))
            loose.clear()

        for el in body:
            if el.tag == f"{W}p":
                loose.extend(self.paragraph_blocks([el], top_level=True))
            elif el.tag == f"{W}tbl":
                rows = self.sheet_rows(el)
                if rows is None:
                    loose.append(self.grid(_rows(el)))
                    continue
                for row in rows:
                    if row[0] is None:  # a one-cell (merged) row
                        # Before any labelled row it is the sheet's title,
                        # dropped as the heading-styled one is; later it is
                        # loose text.
                        if items:
                            loose.append(row[1])
                    else:
                        end_loose()
                        items.append(row)
        end_loose()
        return [self._item(blocks) for blocks in items]

    def _item(self, blocks: list[str]) -> Translated:
        """One item's body, its image markers renumbered from 0."""
        text = "\n\n".join(b for b in blocks if b and b.strip()).strip() + "\n"
        used: list[int] = []

        def local(m: re.Match[str]) -> str:
            n = int(m.group(1))
            if n not in used:
                used.append(n)
            return image_marker(used.index(n))

        text = _MARK_RE.sub(local, text)
        return Translated(body_md=text, images=[self.images[n] for n in used])

    # ------------------------------------------------------------ tables

    def sheet_rows(self, tbl: ET.Element) -> list[list] | None:
        """A label | content table's rows as ``[heading, content]``, else None.

        A title row merged across both columns is one cell; it does not
        make the sheet a different kind of table, and comes back as
        ``[None, text]``. A row empty in both cells is skipped; a row with
        a label and no content keeps its heading, a place to fill.
        """
        rows = _rows(tbl)
        if not (
            rows
            and all(len(r) in (1, 2) for r in rows)
            and any(len(r) == 2 for r in rows)
        ):
            return None
        out: list[list] = []
        for cells in rows:
            if len(cells) == 1:
                out.append([None, self.cell_markdown(cells[0])])
                continue
            label_cell, content_cell = cells
            label = " ".join(
                line for line in self.cell_lines(label_cell) if line
            ).strip()
            content = self.cell_markdown(content_cell)
            if label or content:
                out.append([f"### {_escape_heading(label) or '(untitled)'}", content])
        return out

    def grid(self, rows: list[list[ET.Element]]) -> str:
        width = max((len(r) for r in rows), default=0)
        if width == 0:
            return ""

        def cell(tc: ET.Element) -> str:
            text = "<br>".join(line for line in self.cell_lines(tc) if line)
            return text.replace("|", "\\|")

        lines = []
        for i, r in enumerate(rows):
            cells = [cell(tc) for tc in r] + [""] * (width - len(r))
            lines.append("| " + " | ".join(cells) + " |")
            if i == 0:
                lines.append("|" + " --- |" * width)
        return "\n".join(lines)

    def cell_lines(self, tc: ET.Element) -> list[str]:
        return [self.text(p) for p in _own_paragraphs(tc)]

    def cell_markdown(self, tc: ET.Element) -> str:
        return "\n\n".join(self.paragraph_blocks(_own_paragraphs(tc))).strip()

    # -------------------------------------------------------- paragraphs

    def paragraph_blocks(
        self, paragraphs: list[ET.Element], top_level: bool = False
    ) -> list[str]:
        """Group paragraphs into markdown blocks.

        Consecutive monospace paragraphs are one fenced block; consecutive
        ordinary lines are one paragraph with hard breaks; an empty
        paragraph ends a block. Headings count only at the top level (a
        heading style inside a table cell is decoration).
        """
        out = _Blocks()
        for p in paragraphs:
            text = self.text(p)
            heading = _heading_level(p) if top_level else 0
            if heading:
                out.heading(heading, text)
            elif _is_monospace(p) and text.strip():
                out.mono_line(text)
            elif not text.strip():
                out.blank()
            else:
                out.line(text)
        return out.done()

    def text(self, p: ET.Element) -> str:
        """A paragraph's text, images as markers, text boxes skipped."""
        return "".join(value for _, value in self._walk(p))

    def _walk(self, el: ET.Element) -> Iterator[tuple[str, str]]:
        """Yield ``("t", text)`` and ``("img", marker)`` in document order."""
        for child in el:
            tag = child.tag
            if tag in _SKIPPED:
                continue
            if tag == f"{W}t":
                # The marker's private-use delimiters cannot come from the
                # document: a literal marker in its text stays text.
                yield "t", (child.text or "").translate(_NO_MARKS)
            elif tag in _SPACES:
                yield "t", " "
            elif tag in _PICTURES:
                marker = self.image(_picture_ref(child))
                if marker:
                    yield "img", marker
            elif tag in _DRAWINGS:
                # A drawing with no picture inside (shapes, arrows, text
                # boxes) cannot be carried over; say so where it was.
                found = list(self._walk(child))
                if any(kind == "img" for kind, _ in found):
                    yield from found
                else:
                    yield "t", DRAWING_NOTE
            else:
                yield from self._walk(child)

    # ------------------------------------------------------------ images

    def image(self, rel_id: str | None) -> str | None:
        target = self.targets.get(rel_id or "")
        if target is None:
            return None
        if target in self.seen:
            return image_marker(self.seen[target])
        suffix = PurePosixPath(target).suffix.lower()
        ctype = IMAGE_TYPES.get(suffix)
        if ctype is None:
            return None
        try:
            data = _read(self.archive, target, _MAX_IMAGE_BYTES)
        except KeyError:
            return None
        self.image_bytes += len(data)
        if self.image_bytes > _MAX_TOTAL_IMAGE_BYTES:
            raise DocxError("the document's images are over the import's total cap")
        if len(data) < _MIN_IMAGE_BYTES:
            return None
        n = len(self.images)
        self.images.append(
            Image(filename=f"image{n + 1}{suffix}", content_type=ctype, data=data)
        )
        self.seen[target] = n
        return image_marker(n)


# ---------------------------------------------------------------- helpers


def image_marker(n: int) -> str:
    """The placeholder for image ``n`` in a translated body.

    Delimited by private-use characters, which :func:`translate` strips from
    the document's own text, so no sentence in a sheet can turn into one.
    """
    return f"{_MARK_OPEN}{n}{_MARK_CLOSE}"


def _read(archive: zipfile.ZipFile, name: str, cap: int) -> bytes:
    """Read one member, refusing one whose inflated size is over ``cap``.

    The upload's size bounds the compressed bytes only; a small archive can
    inflate to gigabytes, so the declared size is checked before reading,
    and the read itself is bounded in case the declaration lies.
    """
    info = archive.getinfo(name)
    if info.file_size > cap:
        raise DocxError(f"{name} is over the import's size cap")
    with archive.open(info) as f:
        data = f.read(cap + 1)
    if len(data) > cap:
        raise DocxError(f"{name} is over the import's size cap")
    return data


def fill_images(body_md: str, links: list[str]) -> str:
    """Replace each image marker ``n`` with an image of ``links[n]``.

    A marker standing alone on its line becomes a paragraph of its own, so
    consecutive pictures sit as the page's image grid draws them; a marker
    with no link (an image the store refused) is dropped.
    """

    def sub(m: re.Match[str]) -> str:
        n = int(m.group(1))
        return f"![]({links[n]})" if n < len(links) and links[n] else ""

    return _MARK_RE.sub(sub, body_md)


def _rows(tbl: ET.Element) -> list[list[ET.Element]]:
    return [list(tr.findall(f"{W}tc")) for tr in tbl.findall(f"{W}tr")]


def _relationships(archive: zipfile.ZipFile) -> dict[str, str]:
    """``rId`` → the archive path it names, from the document's rels."""
    try:
        rels = ET.fromstring(
            _read(archive, "word/_rels/document.xml.rels", _MAX_XML_BYTES)
        )
    except (KeyError, ET.ParseError):
        return {}
    out = {}
    for rel in rels.iter(f"{{{_PKG_REL}}}Relationship"):
        if rel.get("TargetMode") == "External":
            continue
        target = rel.get("Target") or ""
        path = target.lstrip("/") if target.startswith("/") else f"word/{target}"
        out[rel.get("Id") or ""] = str(PurePosixPath(path))
    return out


def _own_paragraphs(tc: ET.Element) -> list[ET.Element]:
    """A cell's paragraphs, minus those inside drawings' text boxes."""
    skip = _textbox_paragraphs(tc)
    return [p for p in tc.iter(f"{W}p") if p not in skip]


def _textbox_paragraphs(el: ET.Element) -> set[ET.Element]:
    out: set[ET.Element] = set()
    for box in el.iter(f"{W}txbxContent"):
        out.update(box.iter(f"{W}p"))
    for fb in el.iter(f"{{{_MC}}}Fallback"):
        out.update(fb.iter(f"{W}p"))
    return out


def _heading_level(p: ET.Element) -> int:
    style = p.find(f"{W}pPr/{W}pStyle")
    name = (style.get(f"{W}val") if style is not None else "") or ""
    m = re.fullmatch(r"(?i)heading\s*(\d)", name)
    if m:
        return int(m.group(1))
    return 1 if name.lower() == "title" else 0


def _is_monospace(p: ET.Element) -> bool:
    runs = [r for r in p.iter(f"{W}r") if r.find(f"{W}t") is not None]
    if not runs:
        return False
    for r in runs:
        fonts = r.find(f"{W}rPr/{W}rFonts")
        name = (fonts.get(f"{W}ascii") if fonts is not None else "") or ""
        if name.lower() not in _MONO_FONTS:
            return False
    return True


def _escape_line(line: str) -> str:
    """Keep a line of prose from being read as a list, quote or heading."""
    return _BLOCK_START.sub(lambda m: f"{m.group(1)}\\{m.group(2)}{m.group(3)}", line)


def _escape_heading(text: str) -> str:
    return text.replace("#", "\\#").strip()
