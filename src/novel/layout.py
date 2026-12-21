"""Build the editable-to-physical line map and preserve OCR layout evidence."""

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path

from .book import BookError, read_json

FURNITURE = frozenset({"header", "footer", "folio", "footnote", "ornament"})
ROLES = FURNITURE | {"body", "heading", "verse", "dialogue"}
HEADING = re.compile(r"^(?:(?:প্রথম|দ্বিতীয়|তৃতীয়|[০-৯0-9]+)\s+)?(?:অধ্যায়|অধ্যায়|পরিচ্ছেদ)(?=\s|[০-৯0-9:ঃ।—-]|$)")
LINE_END = re.compile(r"[^\r\n]*(?:\r\n|[\r\n]|$)")
HOCR_BOX = re.compile(r"\bbbox (\d+) (\d+) (\d+) (\d+)")


def comparison_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def match_lines(before: list[str], after: list[str], *, substitutions: bool = True):
    """Match ordered lines conservatively when a repeated line is added or removed."""
    old_counts, new_counts = Counter(before), Counter(after)
    for tag, a, b, c, d in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if tag == "equal":
            for old, new in zip(range(a, b), range(c, d)):
                key = before[old]
                if old_counts[key] == new_counts[key]:
                    yield old, new, "exact"
        elif tag == "replace" and substitutions and b - a == d - c:
            for old, new in zip(range(a, b), range(c, d)):
                old_text, new_text = before[old], after[new]
                if new_counts[old_text] or old_counts[new_text]:
                    continue
                if b - a == 1 or SequenceMatcher(None, old_text, new_text, autojunk=False).ratio() >= 0.65:
                    yield old, new, "approximate"


class HocrDetails(HTMLParser):
    """Read known hOCR line and word attributes without rendering its HTML."""

    def __init__(self):
        super().__init__()
        self.lines: dict[tuple, dict] = {}
        self.words: dict[tuple, dict] = {}
        self.styles: Counter = Counter()
        self.word_bounds: tuple | None = None
        self.span_depth = 0

    def handle_starttag(self, tag, attrs):
        properties = dict(attrs)
        classes = (properties.get("class") or "").split()
        title = properties.get("title") or ""
        box = HOCR_BOX.search(title)
        if tag in {"strong", "b", "em", "i"}:
            self.styles[tag] += 1
            if self.word_bounds is not None:
                style = "bold" if tag in {"strong", "b"} else "italic"
                self.words.setdefault(self.word_bounds, {})[style] = True
        if tag == "span" and self.word_bounds is not None:
            self.span_depth += 1
        if not box:
            return
        bounds = tuple(map(int, box.groups()))
        if any(kind in classes for kind in ("ocr_line", "ocr_header", "ocr_textfloat", "ocr_caption")):
            baseline = re.search(r"\bbaseline (-?[\d.]+) (-?[\d.]+)", title)
            details = {}
            if baseline:
                details["ocr_baseline"] = list(map(float, baseline.groups()))
            if "ocr_header" in classes:
                details["role_candidate"] = "heading"
            self.lines[bounds] = details
        if "ocrx_word" in classes:
            if tag == "span":
                self.word_bounds = bounds
                self.span_depth = 1
            size = re.search(r"\bx_fsize ([\d.]+)", title)
            styles = {}
            if size:
                styles["font_size_pt"] = float(size[1])
            if self.styles["strong"] or self.styles["b"]:
                styles["bold"] = True
            if self.styles["em"] or self.styles["i"]:
                styles["italic"] = True
            if styles:
                self.words[bounds] = styles

    def handle_endtag(self, tag):
        if self.styles[tag]:
            self.styles[tag] -= 1
        if tag == "span" and self.span_depth:
            self.span_depth -= 1
            if not self.span_depth:
                self.word_bounds = None


def optional_json(path: Path, description: str) -> dict:
    try:
        value = read_json(path)
    except FileNotFoundError:
        return {}
    except (ValueError, UnicodeError):
        raise BookError(f"Invalid {description}.") from None
    if not isinstance(value, dict):
        raise BookError(f"Invalid {description}.")
    return value


def _physical_layout(page: dict, record: dict) -> list[dict]:
    details = HocrDetails()
    details.feed(record.get("raw_hocr", ""))
    lines: dict[tuple, dict] = {}
    paragraphs: dict[tuple, int] = {}
    paragraph_lines: Counter = Counter()
    paragraph_boxes = {}
    for region in record.get("regions", []):
        kind = region["kind"]
        if kind not in {"paragraph", "line", "word"}:
            continue
        key = (region["block"], region["paragraph"])
        if kind == "paragraph":
            paragraph_boxes[key] = region.get("ocr_bbox_px")
            continue
        line_key = (*key, region["line"])
        if line_key not in lines:
            paragraph_number = paragraphs.setdefault(key, len(paragraphs) + 1)
            paragraph_lines[key] += 1
            number = len(lines) + 1
            lines[line_key] = {"id": f"{page['id']}-l{number}", "physical_line": number,
                               "paragraph_number": paragraph_number, "paragraph_line": paragraph_lines[key],
                               "paragraph_id": f"{page['id']}-p{paragraph_number}", "ocr_key": list(line_key),
                               "words": []}
        line = lines[line_key]
        box = region.get("ocr_bbox_px")
        if kind == "line":
            line.update(source_bbox_px=region.get("source_bbox_px"), ocr_bbox_px=box)
            line.update(details.lines.get(tuple(box or ()), {}))
            if box and paragraph_boxes.get(key):
                line["indent_px"] = box[0] - paragraph_boxes[key][0]
        else:
            word = {**region}
            style = details.words.get(tuple(box or ()))
            if style:
                word["style"] = style
            line["words"].append(word)
    for line in lines.values():
        words = [word for word in line["words"] if word["text"]]
        line["text"] = " ".join(word["text"] for word in words)
        position = 0
        for word in words:
            stop = position + len(word["text"])
            if "style" in word:
                line.setdefault("style_spans", []).append({"start": position, "end": stop, **word["style"]})
            position = stop + 1
        if len(words) == 1 and words[0].get("role_candidate") == "folio":
            line["role_candidate"] = "folio"
    return list(lines.values())


def _editable_lines(text: str, physical: list[dict], prior: dict, page_id: str, text_only: bool) -> tuple[list[dict], int]:
    entries = [{"text": match[0], "file_start": match.start(), "file_end": match.end()}
               for match in LINE_END.finditer(text) if match[0]]
    for index, line in enumerate(entries, 1):
        line["editable_line"] = index
    visible = [line for line in entries if line["text"].strip()]
    visible_ocr = [line for line in physical if line["text"]]
    corrected_text = [comparison_text(line["text"]) for line in visible]
    for a, b, certainty in match_lines([comparison_text(line["text"]) for line in visible_ocr], corrected_text):
        anchor = visible_ocr[a]
        visible[b].update({key: anchor.get(key) for key in (
            "id", "physical_line", "paragraph_number", "paragraph_id", "paragraph_line",
            "source_bbox_px", "ocr_bbox_px", "indent_px", "ocr_baseline", "role_candidate",
        )}, mapping=certainty)
    prior_lines = [line for line in prior.get("lines", []) if line["text"].strip()]
    reused = {}
    for a, b, _ in match_lines([comparison_text(line["text"]) for line in prior_lines], corrected_text):
        if prior_lines[a]["mapping"] in {"unmapped", "text"}:
            reused[b] = prior_lines[a]["id"]
    serial = prior.get("next_editable_id", 1)
    for index, line in enumerate(visible):
        if "id" in line:
            continue
        line.update(mapping="text" if text_only else "unmapped", id=reused.get(index))
        if line["id"] is None:
            line["id"] = f"{page_id}-e{serial}"
            serial += 1
    # Give ambiguous lines their nearest mapped neighbors without assigning scan numbers.
    for ordered, key in ((visible, "before"), (reversed(visible), "after")):
        anchor = None
        for line in ordered:
            if "physical_line" in line:
                anchor = line["id"]
            elif line["mapping"] == "unmapped" and anchor:
                line.setdefault("nearby_anchors", {})[key] = anchor
    return entries, serial


def _line_role(line: dict, roles: dict, label_candidate: str | None) -> str:
    if line["id"] in roles:
        return roles[line["id"]]
    text = line["text"].strip()
    candidate = line.get("role_candidate")
    if line["mapping"] == "exact" and candidate == "folio" and text == label_candidate:
        return "folio"
    if HEADING.match(text) or (line["mapping"] == "exact" and candidate == "heading"):
        return "heading"
    if text.startswith(("—", "–")):
        return "dialogue"
    return "body"


def build_page(root: Path, page: dict, kind: str, settings: dict, prior: dict) -> dict:
    page_id = page["id"]
    path = root / "bn" / f"{page_id}.txt"
    text = path.read_bytes().decode("utf-8") if path.is_file() else None
    record = optional_json(root / "ocr" / f"{page_id}.json", f"OCR record for scan {page_id}")
    if record and record.get("page_id") != page_id:
        raise BookError(f"OCR record has a mismatched scan ID for {page_id}.")
    physical = _physical_layout(page, record)
    lines, serial = _editable_lines(text or "", physical, prior, page_id, kind == "text")
    label_candidate = record.get("printed_page_label_candidate")
    for line in lines:
        if "id" in line:
            line["role"] = _line_role(line, settings["roles"], label_candidate)
    status = "pending" if text is None else page["ingest_status"]
    if page["ingest_status"] == "unreadable" or record.get("status") == "unreadable":
        status = "unreadable"
    return {"version": 1, "page_id": page_id, "scan_index": page["scan_index"],
            "printed_page_label": settings["printed_page_labels"].get(page_id, page.get("printed_page_label")),
            "printed_page_label_candidate": label_candidate, "status": status, "scan": page.get("raw_image"),
            "ocr_image": page.get("ocr_image"), "ocr_size_px": page.get("ocr_size_px"),
            "source_size_px": page.get("source_size_px"), "text": text, "next_editable_id": serial,
            "lines": lines, "ocr_lines": physical,
            "blocks": [region for region in record.get("regions", []) if region["kind"] != "word"]}
