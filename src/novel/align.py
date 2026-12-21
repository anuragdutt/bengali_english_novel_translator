"""Reconstruct reading paragraphs and keep passage spans linked to the scans."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from .book import BookError, book_lock, read_manifest, staged_file, write_json
from .layout import FURNITURE, ROLES, build_page, comparison_text, match_lines, optional_json

SENTENCE_END = re.compile(r'''(?:[।॥?!…]+|\.{2,}|\.)(?:[”’»"')\]}]+)?''')
ABBREVIATIONS = frozenset({"ডা", "ড", "মো", "মোছা", "প্র", "ইং", "খ্রি", "শ্রী", "মি", "মিসে", "Mr", "Mrs", "Dr"})


def _sentence_ranges(text: str, role: str):
    if role in {"heading", "verse"}:
        yield 0, len(text)
        return
    start = 0
    for match in SENTENCE_END.finditer(text):
        end = match.end()
        if match[0].startswith(".") and end < len(text):
            if not text[end].isspace():
                continue
            preceding = text[start:match.start()].split()
            word = preceding[-1].lstrip("—–“‘\"(") if preceding else ""
            if match[0] == "." and (word in ABBREVIATIONS or len(word) == 1 and word.isalpha()):
                continue
        if start < end and text[start:end].strip():
            yield start, end
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    if start < len(text):
        yield start, len(text)


def _paragraphs(layout: dict) -> list[dict]:
    groups = []
    group = None
    source_paragraph = None
    explicit_indent = False
    for line in layout["lines"]:
        if "id" not in line:
            group = None
            source_paragraph = None
            continue
        role = line["role"]
        if role in FURNITURE:
            continue
        anchor = line.get("paragraph_id")
        new_paragraph = source_paragraph and anchor and source_paragraph != anchor
        indented = line["text"].startswith(("\t", "\u3000", "  "))
        quoted_dialogue = (group and role == "body" and line["text"].lstrip().startswith(("“", "‘", '"'))
                           and _ends_sentence(group))
        if quoted_dialogue:
            role = "dialogue"
        # Keep indented or manually marked dialogue starts from joining preceding prose.
        if (group is None or (role != "verse" and (new_paragraph or (indented and not explicit_indent)))
                or role in {"heading", "dialogue"} or (group["role"] == "verse") != (role == "verse")
                or group["role"] == "heading"):
            group = {"id": f"{line['id']}-paragraph", "role": role, "lines": []}
            groups.append(group)
        group["lines"].append((layout, line))
        source_paragraph = anchor or source_paragraph
        explicit_indent = indented
    return groups


def _ends_sentence(group: dict) -> bool:
    last = group["lines"][-1][1]["text"].strip()
    match = list(SENTENCE_END.finditer(last))
    return bool(match and match[-1].end() == len(last))


def _book_paragraphs(layouts: list[dict], joins: set[tuple[str, str]]) -> list[dict]:
    groups = []
    previous_page = None
    previous_group = None
    for layout in layouts:
        current = _paragraphs(layout)
        boundary = (previous_page["page_id"], layout["page_id"]) if previous_page else None
        if boundary in joins:
            if not previous_group or not current or "heading" in {previous_group["role"], current[0]["role"]}:
                raise BookError(f"Join {boundary[0]}:{boundary[1]} needs reading text on both scans and cannot join a heading.")
            if (previous_group["role"] == "verse") != (current[0]["role"] == "verse"):
                raise BookError(f"Join {boundary[0]}:{boundary[1]} mixes verse and prose.")
            first = current.pop(0)
            previous_group["lines"].extend(first["lines"])
            layout["continues_from"] = previous_page["page_id"]
            previous_page["continues_to"] = layout["page_id"]
        elif (previous_group and current and previous_group["role"] in {"body", "dialogue"}
              and current[0]["role"] == "body" and not _ends_sentence(previous_group)):
            layout["possible_continuation_from"] = previous_page["page_id"]
        groups.extend(current)
        if current:
            previous_group = current[-1]
        elif boundary not in joins:
            previous_group = None
        previous_page = layout
    return groups


def _span(layout: dict, line: dict, start: int, stop: int, segment_start: int, segment_end: int) -> dict:
    return {"page_id": layout["page_id"], "scan_index": layout["scan_index"],
            "printed_page_label": layout["printed_page_label"], "line_id": line["id"],
            "physical_line": line.get("physical_line"), "paragraph_number": line.get("paragraph_number"),
            "paragraph_line": line.get("paragraph_line"), "source_bbox_px": line.get("source_bbox_px"),
            "mapping": line["mapping"], "line_start": start, "line_end": stop,
            "segment_start": segment_start, "segment_end": segment_end}


def _segments(groups: list[dict]) -> list[dict]:
    segments = []
    for group in groups:
        texts, line_ranges = [], []
        offset = 0
        joiner = "\n" if group["role"] == "verse" else " "
        for layout, line in group["lines"]:
            text = line["text"].strip()
            if texts:
                offset += len(joiner)
            leading = len(line["text"]) - len(line["text"].lstrip())
            line_ranges.append((offset, offset + len(text), leading, layout, line))
            texts.append(text)
            offset += len(text)
            line["logical_paragraph_id"] = group["id"]
        reading = joiner.join(texts)
        line_index = 0
        for start, end in _sentence_ranges(reading, group["role"]):
            spans = []
            while line_ranges[line_index][1] <= start:
                line_index += 1
            for position in range(line_index, len(line_ranges)):
                left, right, leading, layout, line = line_ranges[position]
                if left >= end:
                    break
                begin, finish = max(start, left), min(end, right)
                if begin < finish:
                    spans.append(_span(layout, line, begin - left + leading, finish - left + leading,
                                       begin - start, finish - start))
            text = reading[start:end]
            segments.append({"text": text, "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
                             "paragraph_id": group["id"], "role": group["role"],
                             "page_ids": list(dict.fromkeys(span["page_id"] for span in spans)),
                             "source_spans": spans})
    return segments


def _read_segments(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    except FileNotFoundError:
        return []
    except (ValueError, UnicodeError):
        raise BookError("Invalid existing segments.jsonl.") from None


def _retain_segment_ids(previous: list[dict], segments: list[dict]) -> None:
    def by_line(values: list[dict]) -> dict:
        groups = defaultdict(list)
        for segment in values:
            groups[segment["source_spans"][0]["line_id"]].append(segment)
        return groups

    old = by_line(previous)
    for key, new in by_line(segments).items():
        earlier = old.get(key, [])
        before = [comparison_text(segment["text"]) for segment in earlier]
        after = [comparison_text(segment["text"]) for segment in new]
        for a, b, _ in match_lines(before, after):
            new[b]["id"] = earlier[a]["id"]
        for segment in new:
            if "id" not in segment:
                segment["id"] = uuid4().hex


def _settings(root: Path, pages: list[dict], add: list[tuple[str, str]], remove: list[tuple[str, str]]) -> dict:
    path = root / "alignment.json"
    options = optional_json(path, "alignment.json")
    joins = options.get("joins", [])
    roles = options.get("roles", {})
    labels = options.get("printed_page_labels", {})
    if not isinstance(joins, list) or any(
        not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(value, str) for value in pair)
        for pair in joins
    ):
        raise BookError("alignment.json joins must contain pairs of scan IDs.")
    if not isinstance(roles, dict) or any(not isinstance(value, str) or value not in ROLES for value in roles.values()):
        raise BookError("alignment.json contains an invalid line role.")
    ids = [page["id"] for page in pages]
    if not isinstance(labels, dict) or any(key not in ids or not isinstance(value, str) for key, value in labels.items()):
        raise BookError("alignment.json contains an invalid printed page label.")
    boundaries = set(map(tuple, joins))
    updated = (boundaries | set(add)) - set(remove)
    adjacent = set(zip(ids, ids[1:]))
    if not updated <= adjacent or not (set(add) | set(remove)) <= adjacent:
        raise BookError("Explicit joins must list consecutive scans in reading order.")
    return {**options, "joins": [list(pair) for pair in sorted(updated)], "roles": roles,
            "printed_page_labels": labels}


def align(root: Path, *, add: list[tuple[str, str]] | None = None,
          remove: list[tuple[str, str]] | None = None, review: bool = False) -> int:
    with book_lock(root):
        manifest = read_manifest(root)
        pages = manifest["pages"]
        settings = _settings(root, pages, add or [], remove or [])
        layouts = []
        previous = {}
        for page in pages:
            path = root / "layout" / f"{page['id']}.json"
            prior = optional_json(path, f"layout for scan {page['id']}")
            previous[page["id"]] = prior
            layouts.append(build_page(root, page, manifest["kind"], settings, prior))
        active_ids = {line["id"] for layout in layouts for line in layout["lines"] if "id" in line}
        inactive_roles = len(settings["roles"].keys() - active_ids)
        segments = _segments(_book_paragraphs(layouts, set(map(tuple, settings["joins"]))))
        target = root / "segments.jsonl"
        earlier = _read_segments(target)
        _retain_segment_ids(earlier, segments)
        if add or remove:
            write_json(root / "alignment.json", settings)
        for layout in layouts:
            page_id = layout["page_id"]
            if layout != previous[page_id]:
                write_json(root / "layout" / f"{page_id}.json", layout)
        if earlier != segments or not target.exists():
            with staged_file(target) as output:
                output.write_text("".join(json.dumps(segment, ensure_ascii=False) + "\n" for segment in segments),
                                  encoding="utf-8")
        if review:
            from .review import write_review

            path = write_review(root, layouts, segments)
            print(f"Review: {path}")
    incomplete = sum(layout["status"] in {"pending", "unreadable"} for layout in layouts)
    print(f"Aligned {len(segments)} passages across {len(layouts)} pages. {incomplete} pages pending or unreadable.")
    if inactive_roles:
        print(f"{inactive_roles} configured line roles have no matching editable line.")
    return 0
