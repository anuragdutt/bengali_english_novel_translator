"""Generate chapter-ordered EPUB and searchable PDF reading editions."""

from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from itertools import groupby
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .book import BookError, digest
from .export_html import _english_styles, _indices, _line_styles, _source_styles, _styled, draft_label
from .layout import optional_json

FONT_HOME = Path("/usr/share/fonts/truetype/noto")
FONT_LICENSE = Path("/usr/share/doc/fonts-noto-core/copyright")
XHTML = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
CSS = """
body { font-family: "Noto Serif", "Noto Serif Bengali", serif; line-height: 1.55; }
body[lang="bn"] { font-family: "Noto Serif Bengali", "Noto Sans Bengali", serif; }
h1, h2 { break-after: avoid; line-height: 1.35; }
p { margin: 0 0 .8em; widows: 2; orphans: 2; }
.verse { white-space: pre-wrap; }
.draft-status { font-size: .85em; }
"""
EMBEDDED_CSS = """
@font-face { font-family: "Noto Serif Bengali"; src: url(fonts/bengali-regular.ttf); font-weight: 400; }
@font-face { font-family: "Noto Serif Bengali"; src: url(fonts/bengali-bold.ttf); font-weight: 700; }
"""


@dataclass
class Chapter:
    label: str
    paragraphs: list[str]


def chapters(state, language: str, title: str) -> list[Chapter]:
    lines, raw = _indices(state)
    styles = {key: _line_styles(line, raw.get(key, {})) for key, line in lines.items()}
    emphasis = optional_json(state.root / "english-emphasis.json", "English emphasis") if language == "en" else {}
    result = []
    for _, group in groupby(state.passages, key=lambda row: row["paragraph_id"]):
        parts = list(group)
        role = parts[0]["role"]
        if role == "heading" or not result:
            label = title
            if role == "heading":
                label = " ".join((source["text"] if language == "bn" else
                                  state.drafts[source["id"]].get("english") or source["text"]) for source in parts)
            result.append(Chapter(label, []))
        spans = []
        for source in parts:
            key = source["id"]
            original = _source_styles(source, styles)
            if language == "bn":
                text = _styled(source["text"], original)
            else:
                draft = state.drafts[key]
                english = draft.get("english") or ""
                text = _styled(english, _english_styles(english, source, original, emphasis.get(key)))
                if not english or draft["status"] not in {"manual", "translated"}:
                    label = escape(draft_label(draft))
                    text = f'<span class="draft-status">[{label}]</span>' + (f" {text}" if text else "")
            spans.append(f'<span id="passage-{escape(key, quote=True)}">{text}</span>')
        tag = "h1" if role == "heading" else "p"
        classes = ' class="verse"' if role == "verse" else ""
        separator = "\n" if role == "verse" else " "
        result[-1].paragraphs.append(f"<{tag}{classes}>{separator.join(spans)}</{tag}>")
    return result or [Chapter(title, ["<p>No aligned passages.</p>"])]


def _xhtml(title: str, language: str, body: str, styled: bool = True) -> str:
    stylesheet = '<link rel="stylesheet" href="reading.css" />' if styled else ""
    return ('<?xml version="1.0" encoding="utf-8"?>\n'
            f'<html xmlns="{XHTML}" xmlns:epub="{EPUB_NS}" xml:lang="{language}" lang="{language}">'
            f'<head><title>{escape(title)}</title>{stylesheet}</head><body lang="{language}">{body}</body></html>')


def _embedded_fonts(directory: Path | None) -> tuple[dict[str, bytes], str]:
    directory = directory or FONT_HOME
    license = directory / "OFL.txt"
    if directory == FONT_HOME and not license.is_file():
        license = FONT_LICENSE
    names = {"regular": "NotoSerifBengali-Regular.ttf", "bold": "NotoSerifBengali-Bold.ttf"}
    try:
        files = {f"bengali-{style}.ttf": (directory / name).read_bytes() for style, name in names.items()}
        notice = license.read_text(encoding="utf-8")
    except OSError:
        raise BookError("Bengali EPUB requires the Noto Serif Bengali fonts and their license. "
                        "See the README for --bengali-font-dir.") from None
    return files, notice


def _write_epub(path: Path, title: str, language: str, reading: list[Chapter],
                identifier: str, font_directory: Path | None) -> None:
    manifest = ['<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
                '<item id="css" href="reading.css" media-type="text/css"/>']
    spine, navigation = [], []
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=ZIP_STORED)
        archive.writestr("META-INF/container.xml",
                         '<?xml version="1.0" encoding="utf-8"?>'
                         '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
                         '<rootfiles><rootfile full-path="EPUB/book.opf" media-type="application/oebps-package+xml"/>'
                         '</rootfiles></container>')
        fonts, license = _embedded_fonts(font_directory)
        for name, data in fonts.items():
            archive.writestr(f"EPUB/fonts/{name}", data)
            manifest.append(f'<item id="{name.removesuffix(".ttf")}" href="fonts/{name}" media-type="font/ttf"/>')
        archive.writestr("EPUB/font-license.xhtml", _xhtml("Font license", "en", f"<pre>{escape(license)}</pre>", False))
        manifest.append('<item id="license" href="font-license.xhtml" media-type="application/xhtml+xml"/>')
        archive.writestr("EPUB/reading.css", EMBEDDED_CSS + CSS)
        for index, chapter in enumerate(reading, 1):
            key = f"chapter-{index}"
            name = f"{key}.xhtml"
            archive.writestr(f"EPUB/{name}", _xhtml(chapter.label, language, "".join(chapter.paragraphs)))
            manifest.append(f'<item id="{key}" href="{name}" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="{key}"/>')
            navigation.append(f'<li><a href="{name}">{escape(chapter.label)}</a></li>')
        toc = "সূচিপত্র" if language == "bn" else "Contents"
        archive.writestr("EPUB/nav.xhtml", _xhtml(toc, language, f'<nav epub:type="toc" id="toc">'
                                                 f'<h1>{toc}</h1><ol>{"".join(navigation)}</ol></nav>'))
        updated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        archive.writestr("EPUB/book.opf",
                         '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="book-id">'
                         '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                         f'<dc:identifier id="book-id">urn:uuid:{identifier}</dc:identifier>'
                         f'<dc:title>{escape(title)}</dc:title><dc:language>{language}</dc:language>'
                         f'<meta property="dcterms:modified">{updated}</meta></metadata>'
                         f'<manifest>{"".join(manifest)}</manifest><spine>{"".join(spine)}</spine></package>')


def _actual_text(document, pdf) -> None:
    """Add logical Unicode to WeasyPrint 70's tagged text runs for Indic extraction."""
    from pydyf import Dictionary, String
    from weasyprint.formatting_structure.boxes import TextBox

    for page, reference in zip(document.pages, pdf.page_references, strict=True):
        pdf_page = pdf.objects[int(reference.split()[0])]
        stream = pdf.objects[int(pdf_page["Contents"].split()[0])].stream
        spans = [item for index, item in enumerate(stream)
                 if isinstance(item, Dictionary) and "MCID" in item and index and stream[index - 1] == "/Span"]
        texts = [box.text for box in page._page_box.descendants() if isinstance(box, TextBox)]
        if len(spans) != len(texts):
            raise BookError("The PDF renderer could not match all searchable text runs.")
        for span, text in zip(spans, texts, strict=True):
            span["ActualText"] = String(text)


def _write_pdf(path: Path, title: str, language: str, reading: list[Chapter]) -> None:
    try:
        from weasyprint import HTML
        from weasyprint.urls import URLFetcher
    except (ImportError, OSError):
        raise BookError("Install the pdf extra and make Pango available to export searchable PDFs.") from None
    style = CSS + """
    @page { size: A5; margin: 17mm; }
    body { font-size: 11pt; }
    section + section { break-before: page; }
    """
    sections = "".join(f'<section>{"".join(chapter.paragraphs)}</section>' for chapter in reading)
    html = (f'<!doctype html><html lang="{language}"><head><meta charset="utf-8">'
            f'<title>{escape(title)}</title><style>{style}</style></head><body lang="{language}">{sections}</body></html>')
    document = HTML(string=html, url_fetcher=URLFetcher(allowed_protocols=()))
    document.write_pdf(path, pdf_tags=True, finisher=_actual_text)


def write_ebook(path: Path, state, language: str, title: str, kind: str, font_directory: Path | None) -> None:
    reading = chapters(state, language, title)
    if kind == "epub":
        identifier = str(uuid5(NAMESPACE_URL, digest([title, language, [row["id"] for row in state.passages]])))
        _write_epub(path, title, language, reading, identifier, font_directory)
    else:
        _write_pdf(path, title, language, reading)
