"""Render the offline bilingual reader and scan-coordinate Bengali layer."""

import math
from collections import defaultdict
from html import escape
from itertools import groupby
from urllib.parse import quote

from .book import text_hash
from .export_state import ExportState
from .geometry import IDENTITY, inverse, map_box
from .layout import optional_json

STYLE = """
:root { color-scheme: light dark; font-family: system-ui, sans-serif; }
body { margin: auto; max-width: 82rem; padding: 1rem; }
[lang="bn"] { font-family: "Noto Serif Bengali", "Noto Sans Bengali", "Vrinda", serif; }
nav, .refs { display: flex; flex-wrap: wrap; gap: .4rem 1rem; }
.parallel { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 1.5rem; }
.parallel p, .parallel h2 { margin: 0; }
.paragraph, .review-issue, .layout-page { margin: 1rem 0; padding: .65rem 0; border-top: 1px solid GrayText; }
.read { overflow-wrap: anywhere; line-height: 1.7; }
.verse, .unplaced { white-space: pre-wrap; }
.status, .refs { font-size: .85rem; }
.status { font-weight: bold; }
:target { outline: 2px solid Highlight; scroll-margin-top: .6rem; }
.canvas-scroll { overflow: auto; }
.canvas { position: relative; background: #fff; color: #151515; }
.scan-overlay, .source-line, .finding { position: absolute; }
.scan-overlay { inset: 0; width: 100%; height: 100%; opacity: 0; pointer-events: none; }
#scan-overlay:checked ~ main .scan-overlay { opacity: .45; }
.source-line { margin: 0; white-space: pre; line-height: 1; }
.finding { box-sizing: border-box; border: 2px solid #b24a00; background: #f5a62338; pointer-events: none; }
.finding:target { background: #ffc85780; border: 3px solid #984200; }
@media (max-width: 52rem) { .parallel { grid-template-columns: 1fr; gap: .65rem; } }
"""
STYLES = ("bold", "italic")


def attr(value) -> str:
    return escape(str(value), quote=True)


def fragment(value) -> str:
    return quote(str(value), safe="")


def _asset(state: ExportState, relative: str | None) -> str | None:
    if relative:
        path = (state.root / relative).resolve()
        if path.is_relative_to(state.root) and path.is_file():
            return "../" + quote(path.relative_to(state.root).as_posix(), safe="/")
    return None


def _document(title: str, content: str) -> str:
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src file: \'self\'; style-src \'unsafe-inline\'">'
            f'<title>{escape(title)}</title><style>{STYLE}</style></head><body>{content}</body></html>')


def _ranges(text: str, spans) -> list[dict]:
    if not isinstance(spans, list):
        return []
    return [span for span in spans if isinstance(span, dict)
            and type(span.get("start")) is int and type(span.get("end")) is int
            and 0 <= span["start"] < span["end"] <= len(text)
            and any(span.get(style) is True for style in STYLES)]


def _styled(text: str, spans: list[dict]) -> str:
    if not spans:
        return escape(text)
    edges = sorted({0, len(text), *(value for item in spans for value in (item["start"], item["end"]))})
    output = []
    for start, end in zip(edges, edges[1:]):
        piece = escape(text[start:end])
        for name, tag in (("italic", "em"), ("bold", "strong")):
            if any(span.get(name) is True and span["start"] <= start < span["end"] for span in spans):
                piece = f"<{tag}>{piece}</{tag}>"
        output.append(piece)
    return "".join(output)


def _line_styles(line: dict, raw: dict) -> list[dict]:
    text = line["text"].rstrip("\r\n")
    if line["mapping"] != "exact" or raw.get("text") != text.strip():
        return []
    indent = len(text) - len(text.lstrip())
    return _ranges(text, [{**span, "start": span["start"] + indent, "end": span["end"] + indent}
                          for span in raw.get("style_spans", [])])


def _indices(state: ExportState) -> tuple[dict, dict]:
    lines = {line["id"]: line for layout in state.layouts.values() for line in layout["lines"] if "id" in line}
    raw = {line["id"]: line for layout in state.layouts.values() for line in layout["ocr_lines"]}
    return lines, raw


def _source_styles(source: dict, styles: dict) -> list[dict]:
    result = []
    for span in source["source_spans"]:
        for style in styles.get(span["line_id"], []):
            start = max(span["line_start"], style["start"])
            end = min(span["line_end"], style["end"])
            if start < end:
                shift = span["segment_start"] - span["line_start"]
                result.append({**style, "start": start + shift, "end": end + shift})
    return result


def _english_styles(english: str, source: dict, source_styles: list[dict], recorded) -> list[dict]:
    if isinstance(recorded, dict) and recorded.get("english_sha256") == text_hash(english):
        return _ranges(english, recorded.get("ranges"))
    entire = {style: True for style in STYLES if all(
        char.isspace() or any(span.get(style) is True and span["start"] <= index < span["end"]
                              for span in source_styles)
        for index, char in enumerate(source["text"])
    )}
    return [{"start": 0, "end": len(english), **entire}] if entire else []


def draft_label(draft: dict, fallback: str = "pending") -> str:
    state = draft.get("status", fallback)
    names = {"pending": "Translation pending", "failed": "Translation failed", "capped": "Translation capped",
             "stale": "Stale translation", "stale_manual": "Stale manual translation", "duplicate": "Duplicate English drafts"}
    return names.get(state, state.replace("_", " ").capitalize())


def _line_href(line_id) -> str:
    return f'bengali-layout.html#line-{fragment(line_id)}'


def _page_href(page_id) -> str:
    return f'bengali-layout.html#page-{fragment(page_id)}'


def _passage_href(identifier) -> str:
    return f'review.html#passage-{fragment(identifier)}'


def _source_links(source: dict, lines: dict) -> str:
    refs = {}
    for span in source["source_spans"]:
        line = span["line_id"]
        page = span["page_id"]
        link = _line_href(line) if line in lines else _page_href(page)
        label = f"Scan {span['scan_index']}"
        if span.get("printed_page_label"):
            label += f" · printed {span['printed_page_label']}"
        if span.get("physical_line") is not None:
            label += f" · line {span['physical_line']}"
        elif line in lines:
            label += f" · source line {lines[line]['editable_line']}"
        refs[link] = label
    return " ".join(f'<a href="{link}">{escape(label)}</a>' for link, label in refs.items())


def _coverage_status(check: dict) -> str:
    return check["status"].replace("_", " ").capitalize()


def _passage(state, source, lines, source_style, emphasis):
    identifier = source["id"]
    draft = state.drafts[identifier]
    english = draft.get("english")
    if english:
        target = _styled(english, _english_styles(english, source, source_style, emphasis.get(identifier)))
        if draft["status"] not in {"translated", "manual"}:
            target += f' <span class="status">[{escape(draft_label(draft))}]</span>'
    else:
        target = f'<span class="status">[{escape(draft_label(draft))}]</span>'
    return (_styled(source["text"], source_style), f'<span id="passage-{attr(identifier)}">{target}</span>',
            _source_links(source, lines))


def _reader_paragraph(state, sources, lines, styles, emphasis) -> str:
    head = sources[0]
    verse = head["role"] == "verse"
    tag = "h2" if head["role"] == "heading" else "p"
    klass = "read verse" if verse else "read"
    bengali, english, references = [], [], []
    for source in sources:
        identifier = source["id"]
        bn, en, refs = _passage(state, source, lines, _source_styles(source, styles), emphasis)
        check = state.coverage["translation"][identifier]
        draft = state.drafts[identifier]
        bengali.append(bn)
        english.append(en)
        flag = draft_label(draft) + " · " if draft["status"] not in {"translated", "manual"} and draft.get("english") else ""
        references.append(f'<li><a href="#passage-{fragment(identifier)}">English</a> · '
                          f'{escape(flag + _coverage_status(check))}<div class="refs">{refs}</div></li>')
    separator = "\n" if verse else " "
    return (f'<section class="paragraph" id="section-{attr(head["paragraph_id"])}"><div class="parallel">'
            f'<{tag} lang="bn" class="{klass}">{separator.join(bengali)}</{tag}>'
            f'<{tag} lang="en" class="{klass}">{separator.join(english)}</{tag}></div>'
            f'<details><summary>Source links and verification</summary><ul>{"".join(references)}</ul></details></section>')


def _box(value) -> bool:
    return (isinstance(value, list) and len(value) == 4 and
            all(type(number) in (int, float) and math.isfinite(number) for number in value)
            and 0 <= value[0] < value[2] and 0 <= value[1] < value[3])


def _findings(state: ExportState) -> tuple[dict, dict]:
    marks, links = defaultdict(list), {}
    pages = {page["id"]: page for page in state.pages}
    for phase, issues in state.issues.items():
        for issue in issues:
            key = (phase, issue["id"])
            links[key] = {}
            for index, loc in enumerate(issue["locations"]):
                page_id = loc["page_id"]
                layout = state.layouts.get(page_id, {})
                if not layout:
                    continue
                line_id = loc.get("line_id")
                line_exists = any(line.get("id") == line_id for line in layout["lines"] if "id" in line)
                location = _line_href(line_id) if line_exists else _page_href(page_id)
                box = loc.get("source_bbox_px")
                dims = layout.get("ocr_size_px")
                if dims and _box(box) and loc.get("contains_evidence", True) and not issue.get("evidence_stale"):
                    transform = inverse(pages[page_id].get("ocr_to_source", IDENTITY))
                    rectangle = map_box(box, transform, dims)
                    if _box(rectangle):
                        mark = f"finding-{phase}-{issue['id']}-{index}"
                        marks[page_id].append((mark, rectangle))
                        location = f"bengali-layout.html#{fragment(mark)}"
                label = f"Scan {layout['scan_index']}"
                if loc.get("physical_line") is not None:
                    label += f" · line {loc['physical_line']}"
                links[key][location] = label
    return marks, links


def _position(box) -> str:
    left, top, right, bottom = box
    return f"left:{left:g}px;top:{top:g}px;width:{right-left:g}px;height:{bottom-top:g}px"


def _layout_page(state, page, styles, marks) -> str:
    identifier = page["id"]
    layout = state.layouts[identifier]
    label = f"Scan {page['scan_index']}"
    if layout.get("printed_page_label"):
        label += f" · printed page {layout['printed_page_label']}"
    scan = _asset(state, layout.get("scan"))
    scan_link = f'<p><a href="{scan}">Open raw scan</a></p>' if scan else ""
    overlay = _asset(state, layout.get("ocr_image") or layout.get("scan"))
    dims = layout.get("ocr_size_px")
    positioned, unplaced = [], []
    for line in layout["lines"]:
        if "id" not in line:
            unplaced.append(line["text"])
            continue
        key = line["id"]
        text = line["text"].rstrip("\r\n")
        box = line.get("ocr_bbox_px")
        if dims and _box(box):
            visible = text.lstrip()
            leading = len(text) - len(visible)
            ink = _styled(visible, [{**span, "start": span["start"] - leading, "end": span["end"] - leading}
                                    for span in styles[key]])
            # OCR line boxes already account for the measured left edge and indent.
            font_size = box[3] - box[1]
            positioned.append(f'<div id="line-{attr(key)}" class="source-line" lang="bn" '
                              f'style="{_position(box)};font-size:{font_size:g}px">{ink}</div>')
        else:
            unplaced.append(f'<span id="line-{attr(key)}">{_styled(text, styles[key])}</span>'
                            + escape(line["text"][len(text):]))
    highlights = "".join(f'<span class="finding" id="{attr(key)}" style="{_position(box)}" aria-hidden="true"></span>'
                         for key, box in marks.get(identifier, []))
    canvas = ""
    if dims:
        width, height = dims
        image = f'<img class="scan-overlay" src="{overlay}" alt="" loading="lazy">' if overlay else ""
        canvas = (f'<div class="canvas-scroll"><div class="canvas" style="width:{width:g}px;height:{height:g}px">'
                  f'{image}{highlights}{"".join(positioned)}</div></div>')
    flow = "".join(unplaced).strip("\r\n")
    if flow.strip():
        note = '<p>Lines without a scan position</p>' if dims else ""
        flow = f'{note}<div class="unplaced" lang="bn">{flow}</div>'
    status = state.coverage["ocr"][identifier]["status"]
    return (f'<section class="layout-page" id="page-{attr(identifier)}"><h2>{escape(label)}</h2>{scan_link}'
            f'<p class="status">{escape(status.replace("_", " ").capitalize())}</p>{canvas}{flow}</section>')


def _queue(state: ExportState, phase: str, links: dict) -> str:
    title = "OCR review queue" if phase == "ocr" else "Translation review queue"
    external = _asset(state, "review/ocr.html" if phase == "ocr" else "review/translation.html")
    more = f'<p><a href="{external}">Open full {phase} review</a></p>' if external else ""
    cards = []
    for issue in state.issues[phase]:
        identifier = issue["id"]
        locations = "".join(f'<a href="{href}">{escape(label)}</a>'
                            for href, label in links[(phase, identifier)].items())
        passage = issue.get("passage_id")
        if passage in state.drafts:
            locations += f'<a href="{_passage_href(passage)}">English passage</a>'
        panel = "issue-" if phase == "ocr" else "translation-"
        details = f'<a href="{external}#{panel}{fragment(identifier)}">Review details</a>' if external else ""
        cards.append(f'<article class="review-issue" id="{phase}-issue-{attr(identifier)}">'
                     f'<h3>{escape(issue["category"].replace("_", " ").capitalize())}</h3>'
                     f'<p class="status">{escape(_coverage_status(issue))}</p>'
                     f'<p>{escape(issue.get("evidence") or "")}</p><div class="refs">{locations}{details}</div></article>')
    body = "".join(cards) if cards else "<p>No unresolved findings recorded for this queue.</p>"
    return f'<section id="{phase}-queue"><h2>{title}</h2>{more}{body}</section>'


def render_html(state: ExportState, unresolved: dict) -> tuple[str, str]:
    lines, raw = _indices(state)
    styles = {key: _line_styles(line, raw.get(key, {})) for key, line in lines.items()}
    marks, links = _findings(state)
    emphasis = optional_json(state.root / "english-emphasis.json", "English emphasis")
    page_links = " ".join(f'<a href="#page-{fragment(page["id"])}">Scan {page["scan_index"]}</a>' for page in state.pages)
    layouts = "".join(_layout_page(state, page, styles, marks) for page in state.pages)
    layout = _document("Bengali scan layout", '<h1>Bengali scan layout</h1><nav aria-label="Scans">'
                       f'<a href="review.html">Bilingual review</a>{page_links}</nav>'
                       '<input type="checkbox" id="scan-overlay"><label for="scan-overlay">Show scan overlay</label>'
                       f'<main>{layouts}</main>')
    reading = "".join(_reader_paragraph(state, list(group), lines, styles, emphasis)
                      for _, group in groupby(state.passages, key=lambda row: row["paragraph_id"]))
    pending = "".join(
        f'<li><a href="{_page_href(page_id)}">Scan {state.layouts[page_id]["scan_index"]}</a> · '
        f'{escape(_coverage_status(row))}</li>'
        for page_id, row in unresolved["ocr"].items() if row["status"] not in {"verified", "not_applicable"}
    )
    for join in unresolved["joins"]:
        if join["status"] != "verified":
            refs = " and ".join(f'<a href="{_page_href(page)}">{state.layouts[page]["scan_index"]}</a>'
                                for page in join["pages"])
            pending += f'<li>Join between scans {refs} · {escape(_coverage_status(join))}</li>'
    coverage = f'<ul>{pending}</ul>' if pending else "<p>No scans or joins await OCR review.</p>"
    extras = "".join(f'<li>{escape(row["status"].replace("_", " "))} · <code>{attr(row["id"])}</code></li>'
                     for row in unresolved["extra_drafts"])
    if extras:
        extras = f'<h3>English drafts without an aligned passage</h3><ul>{extras}</ul>'
    reader = _document("Bilingual review", '<main><h1>Bilingual review</h1><nav>'
                       '<a href="bengali-layout.html">Scan layout</a><a href="#text">Bengali and English</a>'
                       '<a href="#ocr-queue">OCR queue</a><a href="#translation-queue">Translation queue</a>'
                       '<a href="unresolved.json">Unresolved passages</a></nav>'
                       f'<p>{len(unresolved["passages"])} passages need attention.</p>'
                       f'<section id="text"><h2>Bengali and English</h2>{reading}</section>'
                       f'<section><h2>Scan and join coverage</h2>{coverage}</section>'
                       f'{_queue(state, "ocr", links)}{_queue(state, "translation", links)}{extras}</main>')
    return reader, layout
