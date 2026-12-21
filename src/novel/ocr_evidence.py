"""Prepare raw scan views and validate their visual evidence."""

import hashlib
import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image, ImageDraw

from .book import staged_file
from .geometry import map_box, orientation_to_source
from .layout import comparison_text
from .ocr_judge import JudgeError

CATEGORIES = frozenset({"vowel_mark", "spelling", "punctuation", "number", "name", "missing_line", "duplicate_line",
                        "extra_text", "reading_order", "paragraph", "indentation", "heading", "join", "style",
                        "unreadable", "other"})
OPERATIONS = frozenset({"replace", "delete", "insert_before", "insert_after"})
ORIENT = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
          5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
          8: Image.Transpose.ROTATE_90}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _overlaps(a, b) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _inverse(matrix):
    a, b, c, d, e, f = matrix
    determinant = a * e - b * d
    return (e / determinant, -b / determinant, (b * f - e * c) / determinant,
            -d / determinant, a / determinant, (d * c - a * f) / determinant)


@dataclass
class Photo:
    root: Path
    layout: dict
    relative_path: str
    scan_hash: str
    size: tuple[int, int]
    source_size: tuple[int, int]
    orientation: int
    transpose: bool

    @classmethod
    def from_page(cls, root, layout, page, kind):
        relative_path = page.get("raw_image")
        if not relative_path:
            raise JudgeError("raw_scan_missing")
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise JudgeError("raw_scan_missing")
        try:
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            with Image.open(path) as scan:
                raw_size = scan.size
        except (OSError, ValueError, Image.DecompressionBombError):
            raise JudgeError("raw_scan_unreadable") from None
        orientation = page.get("orientation", 1)
        transpose = kind != "pdf" and orientation in ORIENT
        size = raw_size[::-1] if transpose and orientation >= 5 else raw_size
        source_size = size[::-1] if orientation >= 5 else size
        return cls(root, layout, relative_path, checksum, size, source_size, orientation, transpose)

    @property
    def page_id(self):
        return self.layout["page_id"]

    def render(self):
        with Image.open(self.root / self.relative_path) as scan:
            image = scan.convert("RGB")
        return image.transpose(ORIENT[self.orientation]) if self.transpose else image

    def to_source(self, box):
        return map_box(box, orientation_to_source(self.orientation, *self.source_size), self.source_size)

    def from_source(self, box):
        return map_box(box, _inverse(orientation_to_source(self.orientation, *self.source_size)), self.size)


@dataclass(frozen=True)
class View:
    name: str
    photo: Photo
    bounds: tuple[int, int, int, int]

    def from_normalized(self, bbox):
        if (not isinstance(bbox, list) or len(bbox) != 4 or not all(type(n) is int and 0 <= n <= 1000 for n in bbox)
                or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]):
            raise JudgeError("invalid_visual_box")
        x, y, right, bottom = self.bounds
        width, height = right - x, bottom - y
        return [x + bbox[0] * width / 1000, y + bbox[1] * height / 1000,
                x + bbox[2] * width / 1000, y + bbox[3] * height / 1000]

    def crop(self):
        return self.photo.render().crop(self.bounds)

    def evidence(self, reading: dict, segments: list[dict]) -> dict:
        lines = self.photo.layout["lines"]
        raw = {line["id"]: line for line in self.photo.layout["ocr_lines"]}
        corrected = {line["id"]: line for line in lines if "id" in line}
        context = []
        for line_id in dict.fromkeys([*raw, *corrected]):
            anchor = raw.get(line_id, {})
            edit = corrected.get(line_id, {})
            box = anchor.get("source_bbox_px") or edit.get("source_bbox_px")
            relative = None
            if box:
                photo_box = self.photo.from_source(box)
                if not _overlaps(photo_box, self.bounds):
                    continue
                left, top, right, bottom = self.bounds
                relative = [round(1000 * max(0, min(1, amount))) for amount in (
                    (photo_box[0] - left) / (right - left), (photo_box[1] - top) / (bottom - top),
                    (photo_box[2] - left) / (right - left), (photo_box[3] - top) / (bottom - top),
                )]
            context.append({"line_id": line_id, "bbox": relative, "raw_ocr": anchor.get("text"),
                            "corrected": edit.get("text"), "role": edit.get("role"),
                            "physical_line": anchor.get("physical_line"), "paragraph_number": anchor.get("paragraph_number"),
                            "line_in_paragraph": anchor.get("paragraph_line"), "indent_px": anchor.get("indent_px"),
                            "editable_line": edit.get("editable_line"), "ocr_confidence_min": _ocr_confidence(anchor)})
        visible = {line["line_id"] for line in context}
        aligned = []
        for segment in segments:
            spans = [span for span in segment["source_spans"] if span["page_id"] == self.photo.page_id and
                     span["line_id"] in visible]
            if spans:
                aligned.append({"id": segment["id"], "pages": segment["page_ids"], "paragraph": segment["paragraph_id"],
                                "fragments": [segment["text"][span["segment_start"]:span["segment_end"]] for span in spans]})
        return {"id": self.name, "page_id": self.photo.page_id, "layout": context, "aligned": aligned, "reading": reading}


def views_for_page(photo: Photo, tile_size: int) -> list[View]:
    width, height = photo.size
    full = View("page", photo, (0, 0, width, height))
    if max(width, height) <= tile_size:
        return [full]

    def starts(length):
        last = max(0, length - tile_size)
        return [*range(0, last, tile_size * 3 // 4), last]

    return [full, *(View(f"tile-{y}-{x}", photo, (x, y, min(width, x + tile_size), min(height, y + tile_size)))
                    for y in starts(height) for x in starts(width))]


def join_views(first: Photo, second: Photo, tile_size: int) -> list[View]:
    left_w, left_h = first.size
    right_w, right_h = second.size
    left_depth = min(left_h, max(1, min(tile_size, left_h // 3)))
    right_depth = min(right_h, max(1, min(tile_size, right_h // 3)))
    def line_boxes(photo):
        return [photo.from_source(line["source_bbox_px"]) for line in photo.layout["ocr_lines"]
                if line.get("text") and line.get("source_bbox_px")]

    closing, opening = line_boxes(first)[-2:], line_boxes(second)[:2]
    left_start, right_end = left_h - left_depth, right_depth
    if closing:
        left_start = min(left_start, max(0, math.floor(min(box[1] for box in closing)) - 16))
    if opening:
        right_end = max(right_end, min(right_h, math.ceil(max(box[3] for box in opening)) + 16))
    return [View("left", first, (0, left_start, left_w, left_h)),
            View("right", second, (0, 0, right_w, right_end))]


def validate_reading(reading: dict, view: View) -> dict:
    lines = reading.get("lines")
    status = reading.get("status")
    if (status not in ("readable", "blank", "unreadable") or not isinstance(lines, list) or len(lines) > 200
            or (status == "readable" and not lines) or (status == "blank" and lines)):
        raise JudgeError("invalid_independent_reading")
    for line in lines:
        if not isinstance(line, dict) or not isinstance(line.get("text"), str) or not 0 < len(line["text"].strip()) <= 1500:
            raise JudgeError("invalid_independent_reading")
        view.from_normalized(line.get("bbox"))
    return {"status": status, "lines": [{"text": line["text"], "bbox": line["bbox"]} for line in lines]}


def _ocr_confidence(anchor: dict) -> float | None:
    scores = [word["confidence"] for word in anchor.get("words", []) if word.get("confidence", -1) >= 0]
    return min(scores) if scores else None


def _locate(view: View, where: dict, context: dict, category: str) -> dict:
    bounds = view.from_normalized(where.get("bbox"))
    photo = view.photo
    physical = {line["id"]: line for line in photo.layout["ocr_lines"]}
    editable = {line["id"]: line for line in photo.layout["lines"] if "id" in line}
    allowed = {line["line_id"] for line in context["layout"]}
    line_id = where.get("line_id")
    if line_id is not None and (not isinstance(line_id, str) or line_id not in allowed):
        raise JudgeError("unknown_visual_line")
    source_box = photo.to_source(bounds)
    if line_id is None and category != "missing_line":
        candidates = [line for line in physical.values() if line.get("source_bbox_px") and
                      _overlaps(source_box, line["source_bbox_px"])]
        if len(candidates) == 1:
            line_id = candidates[0]["id"]
    anchor = physical.get(line_id, {})
    correction = editable.get(line_id, {})
    line_box = anchor.get("source_bbox_px")
    if line_box and category != "missing_line" and not _overlaps(source_box, line_box):
        raise JudgeError("visual_box_does_not_match_line")
    neighbors = []
    if category == "missing_line" or line_id is None:
        y = (source_box[1] + source_box[3]) / 2
        lines = [line for line in physical.values() if line.get("source_bbox_px")]
        for position in ("before", "after"):
            eligible = [line for line in lines if (line["source_bbox_px"][1] <= y) == (position == "before")]
            if eligible:
                closest = min(eligible, key=lambda line: abs(line["source_bbox_px"][1] - y))
                neighbors.append({"position": position, "line_id": closest["id"], "physical_line": closest["physical_line"],
                                  "source_bbox_px": closest["source_bbox_px"]})
    metadata = {} if category == "missing_line" else anchor
    return {"page_id": photo.page_id, "scan_index": photo.layout["scan_index"],
            "printed_page_label": photo.layout.get("printed_page_label"), "line_id": line_id,
            "physical_line": metadata.get("physical_line"), "paragraph_number": metadata.get("paragraph_number"),
            "paragraph_line": metadata.get("paragraph_line"), "source_bbox_px": source_box,
            "scan_bbox_px": bounds, "scan_image": photo.relative_path, "raw_ocr": anchor.get("text"),
            "ocr_confidence_min": _ocr_confidence(anchor), "current": correction.get("text"), "nearby_anchors": neighbors}


def _validate_edit(edit, locations, views, category):
    if edit is None:
        return None
    if not isinstance(edit, dict) or edit.get("op") not in tuple(OPERATIONS):
        raise JudgeError("invalid_visual_edit")
    line_id, replacement = edit.get("line_id"), edit.get("replacement")
    if not isinstance(line_id, str) or not isinstance(replacement, str) or len(replacement) > 1500 or \
            "\r" in replacement or "\n" in replacement or (edit["op"] == "delete") != (replacement == ""):
        raise JudgeError("invalid_visual_edit")
    matches = [(view.photo, line) for view in views for line in view.photo.layout["lines"] if line.get("id") == line_id]
    if len(matches) != 1 or not any(loc["line_id"] == line_id for loc in locations):
        raise JudgeError("visual_edit_has_no_editable_anchor")
    if len({loc["page_id"] for loc in locations}) != 1 or category in {"join", "indentation", "style", "reading_order"}:
        return None
    photo, line = matches[0]
    return {"op": edit["op"], "replacement": replacement, "line_id": line_id, "page_id": photo.page_id,
            "file_start": line["file_start"], "file_end": line["file_end"], "before": line["text"],
            "source_sha256": text_hash(photo.layout["text"])}


def validate_comparison(result: dict, views: list[View], context: list[dict], judge: dict) -> tuple[str, list[dict]]:
    verdict, raw = result.get("verdict"), result.get("findings")
    if (verdict not in ("pass", "flag", "uncertain") or not isinstance(raw, list) or len(raw) > 80
            or (verdict == "flag" and not raw) or (verdict == "pass" and raw)):
        raise JudgeError("invalid_comparison_verdict")
    by_name = {view.name: (view, data) for view, data in zip(views, context, strict=True)}
    findings = []
    for issue in raw:
        if not isinstance(issue, dict):
            raise JudgeError("invalid_visual_finding")
        category, severity = issue.get("category"), issue.get("severity")
        confidence = issue.get("confidence")
        evidence, suggestion = issue.get("evidence"), issue.get("suggestion")
        locations = issue.get("locations")
        if (category not in tuple(CATEGORIES) or severity not in ("low", "medium", "high")
                or confidence not in (None, "low", "medium", "high")
                or not isinstance(evidence, str) or not 0 < len(evidence.strip()) <= 2000
                or (suggestion is not None and (not isinstance(suggestion, str) or len(suggestion) > 2000))
                or not isinstance(locations, list) or not 0 < len(locations) <= 8):
            raise JudgeError("invalid_visual_finding")
        resolved = []
        for location in locations:
            if not isinstance(location, dict) or not isinstance(location.get("view"), str) or location["view"] not in by_name:
                raise JudgeError("unknown_visual_view")
            view, data = by_name[location["view"]]
            if "page_id" in location and location["page_id"] != view.photo.page_id:
                raise JudgeError("unknown_visual_page")
            resolved.append(_locate(view, location, data, category))
        if category == "join" and (len(views) != 2 or len({loc["page_id"] for loc in resolved}) != 2):
            raise JudgeError("join_evidence_requires_both_scans")
        edit = _validate_edit(issue.get("edit"), resolved, views, category)
        stable_key = [(loc["page_id"], loc["line_id"] or [round(n / 64) for n in loc["source_bbox_px"]]) for loc in resolved]
        stable_key.sort(key=lambda location: (location[0], str(location[1])))
        identifier = digest([category, stable_key])[:20]
        subject = digest([identifier, judge, edit, [loc["current"] for loc in resolved], suggestion,
                          [view.photo.scan_hash for view in views]])
        findings.append({"id": identifier, "subject": subject, "category": category, "severity": severity,
                         "model_confidence": confidence, "evidence": evidence, "suggestion": suggestion, "edit": edit, "locations": resolved,
                         "judge": judge})
    return verdict, findings


def agreement_signals(context: dict) -> tuple[list[dict], dict]:
    """Find review candidates when two independent readings support the same printed line."""
    if context["id"] != "page" or context["reading"]["status"] != "readable":
        return [], {}
    layout = context["layout"]
    corrections = [(comparison_text(line["corrected"]), line) for line in layout if line["corrected"] and line["corrected"].strip()]
    current_counts = Counter(text for text, _ in corrections)
    raw_counts = Counter(comparison_text(line["raw_ocr"]) for line in layout if line["raw_ocr"])
    visual_counts = Counter(comparison_text(line["text"]) for line in context["reading"]["lines"])
    agreement = {}
    findings = []
    for visual in context["reading"]["lines"]:
        printed = comparison_text(visual["text"])
        if raw_counts[printed] != 1 or visual_counts[printed] != 1:
            continue
        anchor = next(line for line in layout if line["raw_ocr"] and comparison_text(line["raw_ocr"]) == printed)
        if not anchor["bbox"] or not _overlaps(anchor["bbox"], visual["bbox"]):
            continue
        agreement[anchor["line_id"]] = printed
        category, edit, suggestion = None, None, None
        if current_counts[printed] > 1:
            category = "duplicate_line"
            reason = "This independently confirmed printed line occurs more than once in the corrected page."
        elif current_counts[printed] == 0:
            matches = [(text, line) for text, line in corrections if text not in raw_counts and
                       SequenceMatcher(None, printed, text, autojunk=False).ratio() >= 0.8]
            if len(matches) == 1:
                corrected, line = matches[0]
                written = SequenceMatcher(None, printed, corrected, autojunk=False)
                marked = [character for tag, a, b, c, d in written.get_opcodes() if tag != "equal"
                          for character in printed[a:b] + corrected[c:d]]
                category = "vowel_mark" if marked and all(unicodedata.category(char).startswith("M") for char in marked) else "spelling"
                reason = "The visual reading and raw OCR agree on a reading that differs from the corrected line."
                suggestion = visual["text"].strip()
                if anchor["line_id"] == line["line_id"]:
                    edit = {"op": "replace", "line_id": anchor["line_id"], "replacement": suggestion}
            elif not matches:
                category = "missing_line"
                reason = "The independent visual reading and raw OCR agree on this line, which is absent from the corrected page."
                suggestion = visual["text"].strip()
        if category:
            findings.append({"category": category, "severity": "medium", "evidence": reason, "suggestion": suggestion,
                             "locations": [{"view": context["id"], "bbox": visual["bbox"], "line_id": anchor["line_id"]}],
                             "edit": edit})
    return findings, agreement


def save_highlight(photo: Photo, where: dict, issue_id: str, position: int, *, directory: str = "ocr-evidence") -> str:
    name = f"{directory}/{issue_id}-{digest([photo.scan_hash, where['scan_bbox_px']])[:10]}-{position}.png"
    path = photo.root / "review" / name
    if not path.exists():
        x, y, right, bottom = where["scan_bbox_px"]
        pad = max(12, min(80, math.ceil((bottom - y) / 3)))
        left, top = max(0, math.floor(x) - pad), max(0, math.floor(y) - pad)
        crop = photo.render().crop((left, top, min(photo.size[0], math.ceil(right) + pad),
                                    min(photo.size[1], math.ceil(bottom) + pad)))
        highlighted = (math.floor(x) - left, math.floor(y) - top, math.ceil(right) - left - 1,
                       math.ceil(bottom) - top - 1)
        ImageDraw.Draw(crop).rectangle(highlighted, outline="#dc2626", width=3)
        crop.thumbnail((1200, 1200))
        with staged_file(path, replace=False) as temporary:
            crop.save(temporary, format="PNG")
    return name
