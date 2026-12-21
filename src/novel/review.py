"""Write an offline review of corrected Bengali and its scan evidence."""

from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from .book import staged_file

LOW_CONFIDENCE = 70
CSS = """
:root { color-scheme: light dark; font-family: system-ui, 'Noto Sans Bengali', sans-serif; }
body { margin: 0 auto; max-width: 86rem; padding: 1.25rem; }
nav { display: flex; flex-wrap: wrap; gap: .5rem 1rem; }
.page { border-top: 1px solid GrayText; margin-top: 1.5rem; }
.columns { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 1.5rem; }
img { display: block; max-width: 100%; height: auto; }
.lines { list-style: none; padding: 0; }
.lines li { margin: 0 0 .5rem; scroll-margin-top: 1rem; }
.blank { min-height: .8rem; }
.reading { display: block; white-space: pre-wrap; overflow-wrap: anywhere; }
.meta { font-size: .85rem; }
.flag { font-weight: bold; }
mark { padding: 0 .15rem; }
:target { outline: 2px solid Highlight; }
code { overflow-wrap: anywhere; }
@media (max-width: 55rem) { .columns { grid-template-columns: 1fr; } }
"""


def _raw_words(anchor: dict) -> str:
    words = []
    for word in anchor["words"]:
        text = escape(word["text"])
        confidence = word.get("confidence", -1)
        if 0 <= confidence < LOW_CONFIDENCE:
            text = f'<mark title="Tesseract confidence {confidence:.0f}">{text}</mark>'
        words.append(text)
    return " ".join(words)


def _review_line(line: dict, anchors: dict, passages: list[tuple[str, int]]) -> str:
    if "id" not in line:
        return '<li class="blank" aria-hidden="true"></li>'
    line_id = escape(line["id"], quote=True)
    text = escape(line["text"].rstrip("\r\n"))
    mapping = line["mapping"]
    anchor = anchors.get(line["id"])
    if anchor:
        label = f"Paragraph {anchor['paragraph_number']} · scan line {anchor['physical_line']}"
    elif mapping == "text":
        label = f"Source line {line['editable_line']}"
    else:
        label = f"Editable line {line['editable_line']} · scan location uncertain"
    flags = []
    if mapping in {"approximate", "unmapped"}:
        flags.append("Check line mapping")
    low = anchor and any(0 <= word.get("confidence", -1) < LOW_CONFIDENCE for word in anchor["words"])
    if low:
        flags.append("Low OCR confidence")
    if line.get("role_candidate") == "folio" and line["role"] != "folio":
        flags.append("Possible printed page number")
    if line["role"] != "body":
        flags.append(line["role"].capitalize())
    metadata = escape(label)
    if flags:
        metadata += ' · <span class="flag">' + escape(" · ".join(flags)) + "</span>"
    evidence = f'<details><summary>Raw OCR</summary><span lang="bn">{_raw_words(anchor)}</span></details>' if anchor else ""
    near = " ".join(f'<a href="#{escape(key, quote=True)}">{label.title()} scan line</a>'
                    for label, key in line.get("nearby_anchors", {}).items())
    links = " ".join(f'<a href="#passage-{escape(identifier, quote=True)}">Passage {index}</a>'
                     for identifier, index in dict.fromkeys(passages))
    return (f'<li id="{line_id}"><span class="meta">{metadata}</span>'
            f'<span class="reading" lang="bn">{text}</span>{evidence}{near} {links}</li>')


def _scan(layout: dict) -> str:
    raw = layout["scan"]
    if not raw:
        return "<p>No scan image available.</p>"
    rendered = quote(layout["ocr_image"] or raw, safe="/")
    return (f'<a href="../{quote(raw, safe="/")}">Open raw scan</a>'
            f'<img src="../{rendered}" alt="Scan {layout["scan_index"]}" loading="lazy">')


def _review_page(layout: dict, by_line: dict) -> str:
    page_id = escape(layout["page_id"], quote=True)
    anchors = {line["id"]: line for line in layout["ocr_lines"]}
    mapped = {line.get("id") for line in layout["lines"]}
    orphaned = [anchor for anchor in anchors.values() if anchor["id"] not in mapped and anchor["text"]]
    label = layout["printed_page_label"]
    candidate = layout["printed_page_label_candidate"]
    heading = f"Scan {layout['scan_index']}"
    if label:
        heading += f" · printed page {escape(label)}"
    messages = []
    if candidate and not label:
        messages.append(f"Possible printed page {escape(candidate)}")
    if layout["status"] in {"unreadable", "pending"}:
        messages.append(f'{layout["status"].capitalize()} · check this page before continuing')
    if layout.get("possible_continuation_from"):
        before = escape(layout["possible_continuation_from"], quote=True)
        messages.append(f'Possible continuation from <a href="#scan-{before}">scan {before}</a>')
    if layout.get("continues_from"):
        before = escape(layout["continues_from"], quote=True)
        messages.append(f'Explicit continuation from <a href="#scan-{before}">scan {before}</a>')
    if layout["text"] is not None:
        messages.append(f'<a href="../bn/{quote(layout["page_id"])}.txt">Open editable Bengali file</a>')
    notices = "".join(f"<p>{message}</p>" for message in messages)
    lines = "".join(_review_line(line, anchors, by_line.get(line.get("id"), [])) for line in layout["lines"])
    missing = "".join(f'<li>Scan line {line["physical_line"]} · <span lang="bn">{_raw_words(line)}</span></li>'
                      for line in orphaned)
    if missing:
        missing = f'<details open><summary>OCR lines without a matched correction</summary><ul>{missing}</ul></details>'
    return (f'<section class="page" id="scan-{page_id}"><h2>{heading}</h2>{notices}'
            f'<div class="columns"><div>{_scan(layout)}</div><div><ol class="lines">{lines}</ol>{missing}</div></div></section>')


def write_review(root: Path, layouts: list[dict], segments: list[dict]) -> Path:
    by_line = defaultdict(list)
    passage_rows = []
    for index, segment in enumerate(segments, 1):
        identifier = escape(segment["id"], quote=True)
        refs = []
        for span in segment["source_spans"]:
            line_id = escape(span["line_id"], quote=True)
            by_line[span["line_id"]].append((segment["id"], index))
            location = f"Scan {span['scan_index']}"
            if span["physical_line"] is not None:
                location += f", line {span['physical_line']}"
            refs.append(f'<a href="#{line_id}">{location}</a>')
        passage_rows.append(f'<li id="passage-{identifier}"><span class="reading" lang="bn">'
                            f'{escape(segment["text"])}</span><span class="meta">{" · ".join(dict.fromkeys(refs))}</span></li>')
    navigation = " ".join(f'<a href="#scan-{escape(layout["page_id"], quote=True)}">{layout["scan_index"]}</a>'
                          for layout in layouts)
    body = "".join(_review_page(layout, by_line) for layout in layouts)
    path = root / "review" / "index.html"
    visual = '<a href="ocr.html">Visual OCR findings</a>' if (path.parent / "ocr.html").is_file() else ""
    with staged_file(path) as output:
        output.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src file:; '
            'style-src \'unsafe-inline\'">'
            f'<title>Bengali correction review</title><style>{CSS}</style><body><main>'
            '<h1>Bengali correction review</h1><p>Edit the linked Bengali files in a text editor, '
            'then run <code>novel review --book BOOK</code> again to refresh this page.</p>'
            f'<nav aria-label="Scans">{navigation}<a href="#passages">Reading passages</a>{visual}</nav>{body}'
            f'<section id="passages"><h2>Reading passages</h2><ol>{"".join(passage_rows)}</ol></section></main></body></html>',
            encoding="utf-8",
        )
    return path
