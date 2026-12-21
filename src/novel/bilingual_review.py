"""Publish the offline bilingual queue, source evidence and reviewer history."""

import csv
import json
from html import escape
from pathlib import Path
from urllib.parse import quote

from .bilingual_state import issue_status
from .book import read_manifest, staged_file, write_json
from .ocr_evidence import Photo, save_highlight
from .ocr_judge import JudgeError
from .ocr_review import CSS, FILTERS, _csv_cell

OPEN_STATUSES = {"open", "stale", "pending_ocr", "deferred", "needs_recheck"}
REVIEW_CSS = CSS + """
.insertion { border-left: 3px solid #d97706; padding: 0 .15rem; }
.source-list { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit,minmax(min(100%,22rem),1fr)); }
.scan-evidence { margin: 0; }
mark { white-space: pre-wrap; }
"""


def _jsonl(path: Path, records: list[dict]) -> None:
    with staged_file(path) as output:
        output.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def _highlight(text: str, span: dict) -> str:
    start, end = span["start"], span["end"]
    if start == end and not span["approximate"]:
        center = '<mark class="insertion" aria-label="Insertion point">▏</mark>'
    else:
        center = f'<mark>{escape(text[start:end])}</mark>' if text else '<em>Draft text unavailable</em>'
    return escape(text[:start]) + center + escape(text[end:])


def _location(loc: dict) -> str:
    title = f"Scan {loc['scan_index']}"
    if loc.get("printed_page_label") is not None:
        title += f", printed page {loc['printed_page_label']}"
    if loc.get("paragraph_number") is not None:
        title += f", paragraph {loc['paragraph_number']}"
    line = loc.get("physical_line")
    if line is None:
        return title + ", physical line uncertain"
    return title + f", line {line} (paragraph line {loc.get('paragraph_line') or '?'})"


def _attach_crops(root: Path, issues: list[dict]) -> None:
    manifest = read_manifest(root)
    if manifest["kind"] == "text":
        return
    pages = {page["id"]: page for page in manifest["pages"]}
    photos = {}
    for issue in issues:
        for index, loc in enumerate(issue["locations"]):
            page_id = loc["page_id"]
            if page_id not in photos:
                metadata = pages.get(page_id)
                try:
                    photos[page_id] = Photo.from_page(root, {"page_id": page_id}, metadata, manifest["kind"]) if metadata else None
                except JudgeError:
                    photos[page_id] = None
            photo = photos[page_id]
            if photo is None:
                continue
            loc["scan_image"] = photo.relative_path
            if loc.get("source_bbox_px") and not issue.get("evidence_stale"):
                loc["highlight"] = save_highlight(photo, {"scan_bbox_px": photo.from_source(loc["source_bbox_px"])},
                                                  issue["id"], index, directory="translation-evidence")


def _filters(issues: list[dict]) -> str:
    fields = [("page", "Scan", {str(loc["scan_index"]) for issue in issues for loc in issue["locations"]})]
    fields.extend((field, label, {issue[field] for issue in issues}) for field, label in
                  (("severity", "Severity"), ("category", "Issue type"), ("status", "Decision")))
    return "".join(f'<label>{label}<select data-field="{field}"><option value="">All</option>' + "".join(
        f'<option value="{escape(value, quote=True)}">{escape(value)}</option>' for value in sorted(values)) + "</select></label>"
        for field, label, values in fields)


def _issue_html(root: Path, issue: dict) -> str:
    def field(name):
        return escape(issue[name], quote=True)

    identifier = field("id")
    locations = []
    for loc in issue["locations"]:
        raw = (f'<a href="../{quote(loc["scan_image"], safe="/")}">Open scan</a>' if loc.get("scan_image") else "")
        target = (f'<a href="index.html#{escape(loc["line_id"], quote=True)}">Bengali source line</a>'
                  if loc.get("line_id") and (root / "review" / "index.html").is_file() else "")
        crop = (f'<img src="{quote(loc["highlight"], safe="/")}" loading="lazy" alt="Highlighted Bengali scan region">'
                if loc.get("highlight") else "")
        role = " · evidence" if loc["contains_evidence"] else " · passage context"
        locations.append(f'<figure class="scan-evidence"><figcaption>{escape(_location(loc) + role)}</figcaption>'
                         f'{raw} {target}{crop}</figure>')
    warnings = []
    for row in issue.get("ocr_warnings", []):
        if row["status"] in {"not_run", "skipped", "unverified"} or row.get("open_issues") or row.get("join_warnings"):
            warnings.append(f'<li>Scan {escape(row["page_id"])} · {escape(row["status"].replace("_", " "))}'
                            f' · {row.get("open_issues", 0)} open OCR issues'
                            f'{" · join warning" if row.get("join_warnings") else ""}</li>')
    if issue["ocr_request"]:
        warnings.append('<li>OCR recheck requested. Resolve the Bengali source before changing the English.</li>')
        if (root / "review" / "ocr.html").is_file() and issue["page_ids"]:
            page = escape(issue["page_ids"][0], quote=True)
            warnings.append(f'<li><a href="ocr.html#ocr-scan-{page}">Open visual OCR coverage for this scan</a></li>')
    note = '<p>Evidence range is approximate.</p>' if issue["source_range"]["approximate"] or issue["target_range"]["approximate"] else ""
    actions = ["dismiss", "defer", "undo"]
    if not issue["target_range"]["approximate"] and not issue["ocr_request"] and issue["status"] not in {"stale", "needs_recheck"}:
        actions.insert(0, "edit")
        if isinstance(issue["replacement"], str):
            actions.insert(0, "accept")
    replacement = issue["replacement"]
    if replacement == "":
        replacement = "Delete the highlighted English span."
    page_filter = ",".join(str(loc["scan_index"]) for loc in issue["locations"])
    return (f'<article id="translation-{identifier}" data-issue data-page="{page_filter}" data-severity="{field("severity")}" '
            f'data-category="{field("category")}" data-status="{field("status")}"><h2>{field("category").replace("_", " ")} '
            f'· {field("severity")}</h2><p>{field("status").replace("_", " ")} · <code>{identifier}</code></p>{note}'
            f'<div class="source-list">{"".join(locations)}</div><dl><dt>Bengali evidence</dt>'
            f'<dd lang="bn">{_highlight(issue["bengali"], issue["source_range"])}</dd><dt>Current English</dt>'
            f'<dd>{_highlight(issue["english"], issue["target_range"])}</dd><dt>Proposed replacement</dt>'
            f'<dd>{escape(replacement if replacement is not None else "No proposed replacement")}</dd>'
            f'<dt>Reason</dt><dd>{field("evidence")}</dd></dl>'
            f'{f"<ul>{chr(10).join(warnings)}</ul>" if warnings else ""}'
            f'<p><code>novel translation-review --book BOOK --issue {identifier} --action ACTION</code> ({", ".join(actions)})</p></article>')


def _html(root: Path, report: dict, issues: list[dict], events: dict) -> Path:
    destination = root / "review" / "translation.html"
    tabs = []
    for filename, label in (("index.html", "Bengali correction"), ("ocr.html", "OCR findings")):
        if (destination.parent / filename).is_file():
            tabs.append(f'<a href="{filename}">{label}</a>')
    tabs.append('<a href="translation.html" aria-current="page">Translation findings</a>')
    coverage = "".join(f'<li><code>{escape(row["id"])}</code> · {escape(row["status"])}'
                       f'{" · " + escape(row["reason"].replace("_", " ")) if row.get("reason") else ""}</li>'
                       for row in report["passages"])
    stats = " · ".join(f"{count} {key}" for key, count in report["statistics"].items())
    audit = "".join(f'<li><code>{escape(identifier)}</code> · {escape(event["action"])} · {escape(event["at"])}</li>'
                    for identifier, actions in events.items() for event in actions)
    cards = "".join(_issue_html(root, issue) for issue in issues)
    with staged_file(destination) as staging:
        staging.write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
                           '<meta name="viewport" content="width=device-width, initial-scale=1">'
                           '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src file:; '
                           'style-src \'unsafe-inline\'; script-src \'unsafe-inline\'">'
                           f'<title>Bengali-to-English review</title><style>{REVIEW_CSS}</style><body><main>'
                           f'<h1>Bengali-to-English review</h1><nav>{"".join(tabs)}'
                           '<a href="translation-issues.csv">CSV</a><a href="translation-issues.jsonl">JSONL</a></nav>'
                           f'<p>{escape(stats)}</p><details><summary>Passage coverage</summary><ol>{coverage}</ol></details>'
                           f'<div class="filters">{_filters(issues)}</div>{cards}'
                           f'<details><summary>Decision history</summary><ul>{audit}</ul></details>'
                           f'</main><script>{FILTERS}</script></body></html>', encoding="utf-8")
    return destination


def publish_review(root: Path, report: dict, findings: list[dict], events: dict) -> tuple[Path, list[dict]]:
    order = {row["id"]: index for index, row in enumerate(report["passages"])}
    findings.sort(key=lambda issue: (order.get(issue["passage_id"], len(order)), issue["target_range"]["start"], issue["id"]))
    issues = [{**issue, "status": issue_status(issue, events.get(issue["id"], [])),
               "decision_history": events.get(issue["id"], [])} for issue in findings]
    report["open_issues"] = sum(issue["status"] in OPEN_STATUSES for issue in issues)
    _attach_crops(root, issues)
    directory = root / "review"
    _jsonl(directory / "translation-issues.jsonl", issues)
    _jsonl(directory / "translation-ocr-requests.jsonl", [
        {"issue_id": issue["id"], "passage_id": issue["passage_id"], "status": issue["status"],
         "locations": issue["locations"], "evidence": issue["evidence"]} for issue in issues
        if issue["ocr_request"] and issue["status"] in OPEN_STATUSES
    ])
    with staged_file(directory / "translation-issues.csv") as staging:
        with staging.open("w", encoding="utf-8", newline="") as stream:
            fields = ("issue_id", "passage_id", "scan", "printed_page", "paragraph", "page_line", "paragraph_line",
                      "source_bbox_px", "target_start", "target_end", "approximate", "category", "severity", "status",
                      "bengali_evidence", "current_english", "replacement", "reason", "judge_revision", "decision_history")
            writer = csv.writer(stream)
            writer.writerow(fields)
            for issue in issues:
                for loc in issue["locations"] or [{}]:
                    rng = issue["target_range"]
                    writer.writerow([_csv_cell(value) for value in (
                        issue["id"], issue["passage_id"], loc.get("scan_index"), loc.get("printed_page_label"),
                        loc.get("paragraph_number"), loc.get("physical_line"), loc.get("paragraph_line"),
                        json.dumps(loc.get("source_bbox_px")), rng["start"], rng["end"], rng["approximate"],
                        issue["category"], issue["severity"], issue["status"], issue["source_range"]["quote"],
                        rng["quote"], issue["replacement"], issue["evidence"], (issue["judge"] or {}).get("revision"),
                        json.dumps(issue["decision_history"], ensure_ascii=False),
                    )])
    output = _html(root, report, issues, events)
    write_json(directory / "translation-status.json", report)
    return output, issues
