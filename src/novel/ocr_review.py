"""Persist visual OCR review decisions and render the local issue report."""

import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote

from .book import BookError, book_lock, read_json, staged_file, write_json
from .ocr_evidence import text_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS ocr_visual_reads (signature TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ocr_visual_checks (
    unit TEXT PRIMARY KEY, signature TEXT NOT NULL, data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ocr_visual_findings (
    issue_id TEXT NOT NULL, subject TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(issue_id, subject)
);
CREATE TABLE IF NOT EXISTS ocr_review_decisions (
    id INTEGER PRIMARY KEY, issue_id TEXT NOT NULL, subject TEXT NOT NULL, action TEXT NOT NULL,
    at TEXT NOT NULL, undo_of INTEGER, delta TEXT, applied INTEGER NOT NULL
);
"""
CSS = """
:root { color-scheme: light dark; font-family: system-ui, 'Noto Sans Bengali', sans-serif; }
body { max-width: 78rem; margin: auto; padding: 1rem; }
nav, .filters { display: flex; flex-wrap: wrap; gap: .7rem 1.4rem; margin: 1rem 0; }
select { margin-left: .4rem; }
article { border: 1px solid GrayText; padding: 1rem; margin: 1rem 0; }
article:target { outline: 2px solid Highlight; }
img { width: 100%; max-width: 46rem; height: auto; }
dl { display: grid; grid-template-columns: max-content minmax(0,1fr); gap: .4rem 1rem; }
dd { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
code { overflow-wrap: anywhere; }
"""
FILTERS = """const filters = [...document.querySelectorAll('[data-field]')];
for (const filter of filters) filter.addEventListener('change', () => {
  for (const row of document.querySelectorAll('[data-issue]')) {
    row.hidden = filters.some(input => input.value && !row.dataset[input.dataset.field].split(',').includes(input.value));
  }
});"""


@contextmanager
def review_database(root: Path):
    path = root / "state.sqlite"
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    try:
        with closing(sqlite3.connect(path)) as db:
            db.executescript(SCHEMA)
            _recover_pending(root, db)
            yield db
    except sqlite3.Error:
        raise BookError("Could not read or update the visual OCR review database.") from None


def _editable(root: Path, page_id: str) -> Path:
    if not isinstance(page_id, str) or not page_id.isascii() or not page_id.isdecimal():
        raise BookError("Invalid scan ID in the review decision.")
    return root / "bn" / f"{page_id}.txt"


def _read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _apply_delta(root: Path, delta: dict) -> None:
    path = _editable(root, delta["page_id"])
    current = _read_text(path)
    checksum = text_hash(current)
    if checksum == delta["result_sha256"]:
        return
    start = delta["start"]
    end = start + len(delta["before"])
    if checksum != delta["base_sha256"] or current[start:end] != delta["before"]:
        raise BookError("The Bengali file changed. Resolve the edit conflict before continuing the review.")
    updated = current[:start] + delta["after"] + current[end:]
    if text_hash(updated) != delta["result_sha256"]:
        raise BookError("The journaled OCR edit is inconsistent.")
    with staged_file(path) as staging:
        staging.write_bytes(updated.encode("utf-8"))
        if text_hash(_read_text(path)) != checksum:
            raise BookError("The Bengali file changed while applying the edit.")


def _recover_pending(root: Path, db: sqlite3.Connection) -> None:
    for identifier, delta in db.execute("SELECT id, delta FROM ocr_review_decisions WHERE applied = 0 ORDER BY id").fetchall():
        _apply_delta(root, json.loads(delta))
        with db:
            db.execute("UPDATE ocr_review_decisions SET applied = 1 WHERE id = ?", (identifier,))


def _history(db: sqlite3.Connection) -> dict:
    events = defaultdict(list)
    for identifier, issue, subject, action, at, undo_of, delta in db.execute(
        "SELECT id, issue_id, subject, action, at, undo_of, delta FROM ocr_review_decisions WHERE applied = 1 ORDER BY id"
    ):
        events[issue].append({"id": identifier, "subject": subject, "action": action, "at": at,
                              "undo_of": undo_of, "delta": json.loads(delta) if delta else None})
    return events


def _last_active(events: list[dict]) -> dict | None:
    undone = {event["undo_of"] for event in events if event["undo_of"] is not None}
    return next((event for event in reversed(events) if event["action"] != "undo" and event["id"] not in undone), None)


def _issue_status(issue: dict, events: list[dict]) -> str:
    if issue.get("evidence_stale"):
        return "stale"
    decision = _last_active(events)
    if decision is None:
        return "open"
    if decision["subject"] != issue["subject"]:
        return "stale"
    return {"accept": "needs_recheck", "edit": "needs_recheck", "dismiss": "dismissed", "defer": "deferred"}[decision["action"]]


def _delta(root: Path, edit: dict, action: str, replacement: str | None) -> dict:
    path = _editable(root, edit["page_id"])
    current = _read_text(path)
    source_sha = text_hash(current)
    start, end, before = edit["file_start"], edit["file_end"], edit["before"]
    if source_sha != edit["source_sha256"] or current[start:end] != before:
        raise BookError("This OCR proposal is stale. Run novel align and novel verify-ocr before applying it.")
    ending = "\r\n" if before.endswith("\r\n") else before[-1:] if before.endswith(("\r", "\n")) else ""
    proposed = edit["replacement"] if action == "accept" else replacement
    if proposed is None or "\r" in proposed or "\n" in proposed:
        raise BookError("The replacement must contain one editable line.")
    separator = ending or ("\r\n" if "\r\n" in current else "\n")
    op = edit["op"]
    if op == "insert_before":
        end, before, after = start, "", proposed + separator
    elif op == "insert_after":
        start, before, after = end, "", proposed + ending if ending else separator + proposed
    elif op == "delete" and (action == "accept" or not proposed):
        after = ""
    else:
        after = proposed + ending
    if after == before:
        raise BookError("The OCR decision would make no change to the editable line.")
    return {"page_id": edit["page_id"], "start": start, "before": before, "after": after,
            "base_sha256": source_sha, "result_sha256": text_hash(current[:start] + after + current[end:])}


def _undo_delta(delta: dict | None) -> dict | None:
    if not delta:
        return None
    return {**delta, "before": delta["after"], "after": delta["before"],
            "base_sha256": delta["result_sha256"], "result_sha256": delta["base_sha256"]}


def _current_issues(root: Path, db: sqlite3.Connection, report: dict) -> list[dict]:
    results = {}
    for unit in report["units"]:
        stored = db.execute("SELECT data FROM ocr_visual_checks WHERE unit = ?", (unit,)).fetchone()
        if stored:
            for issue in json.loads(stored[0]).get("findings", []):
                results.setdefault(issue["id"], issue)
    return list(results.values())


def review_decision(root: Path, identifier: str, action: str, source: Path | None) -> int:
    with book_lock(root), review_database(root) as db:
        try:
            report = read_json(root / "review" / "ocr-status.json")
        except (OSError, ValueError):
            raise BookError("Run novel verify-ocr before applying review decisions.") from None
        issues = _current_issues(root, db, report)
        issue = next((issue for issue in issues if issue["id"] == identifier), None)
        last = _last_active(_history(db).get(identifier, []))
        undo_of = None
        if action == "undo":
            if not last:
                raise BookError("No decision is available to undo for this issue.")
            subject, undo_of = last["subject"], last["id"]
            delta = _undo_delta(last["delta"])
        else:
            if issue is None:
                raise BookError("The issue is absent from the current OCR report.")
            subject = issue["subject"]
            if last and last["subject"] == subject and last["delta"]:
                raise BookError("This issue already changed the manuscript. Recheck it or undo the previous decision.")
            if action in {"accept", "edit"}:
                if issue.get("evidence_stale"):
                    raise BookError("This OCR proposal has stale visual evidence. Run novel verify-ocr before applying it.")
                if not issue["edit"]:
                    raise BookError("This finding has no safe single-line edit. Edit the Bengali file or alignment manually and recheck.")
                replacement = _read_text(source).rstrip("\r\n") if source else None
                delta = _delta(root, issue["edit"], action, replacement)
            else:
                delta = None
        if delta and text_hash(_read_text(_editable(root, delta["page_id"]))) != delta["base_sha256"]:
            raise BookError("The Bengali file changed after the decision. Undo would overwrite a later edit.")
        with db:
            db.execute("INSERT INTO ocr_review_decisions (issue_id, subject, action, at, undo_of, delta, applied) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?)", (identifier, subject, action, datetime.now(timezone.utc).isoformat(),
                                                         undo_of, json.dumps(delta, ensure_ascii=False) if delta else None,
                                                         int(delta is None)))
        _recover_pending(root, db)
        if delta:
            affected = {delta["page_id"]}
            for entry in report["pages"]:
                if entry["page_id"] in affected:
                    entry.update(status="unverified", reason="manual_edit_requires_alignment_and_recheck")
            for entry in report["joins"]:
                if affected.intersection(entry["pages"]):
                    entry.update(status="unverified", reason="manual_edit_requires_alignment_and_recheck")
        publish(root, db, report, issues)
    print(f"Saved OCR review decision {action} for {identifier}.")
    return 0


def _sort_key(issue):
    loc = min(issue["locations"], key=lambda location: (location["scan_index"], location["source_bbox_px"][1]))
    return (loc["scan_index"], loc["paragraph_number"] or float("inf"), loc["physical_line"] or float("inf"),
            loc["source_bbox_px"][1], issue["id"])


def _location(loc):
    text = f"Scan {loc['scan_index']}"
    if loc.get("printed_page_label") is not None:
        text += f", printed page {loc['printed_page_label']}"
    if loc["paragraph_number"] is not None:
        text += f", paragraph {loc['paragraph_number']}"
    if loc["physical_line"] is not None:
        text += f", line {loc['physical_line']} (paragraph line {loc['paragraph_line']})"
    else:
        text += ", line uncertain"
    return text


def _html(root: Path, report: dict, issues: list[dict], history: dict) -> None:
    def panel(field, label, values):
        options = '<option value="">All</option>' + "".join(
            f'<option value="{escape(value, quote=True)}">{escape(value)}</option>' for value in sorted(values))
        return f'<label>{label}<select data-field="{field}">{options}</select></label>'

    coverage = "".join(f'<li id="ocr-scan-{escape(page["page_id"], quote=True)}">Scan {page["scan_index"]}: {escape(page["status"])}'
                       f'{" · " + escape(page["reason"]) if page.get("reason") else ""}</li>' for page in report["pages"])
    joins = "".join(f'<li>Scans {escape(" → ".join(join["pages"]))}: {escape(join["status"])}'
                    f'{" · " + escape(join["reason"]) if join.get("reason") else ""}</li>' for join in report["joins"])
    issue_rows = []
    for issue in issues:
        identifier = escape(issue["id"], quote=True)
        status, severity, category = (escape(issue[field], quote=True) for field in ("status", "severity", "category"))
        pages = ",".join(str(loc["scan_index"]) for loc in issue["locations"])
        locations = []
        for loc in issue["locations"]:
            heading = escape(_location(loc))
            raw = escape(loc["raw_ocr"] or "Unavailable")
            corrected = escape(loc["current"] or "No mapped editable line")
            confidence = loc.get("ocr_confidence_min")
            ocr_label = f"Raw OCR (lowest Tesseract confidence {confidence:.0f})" if confidence is not None else "Raw OCR"
            photo = quote(loc["scan_image"], safe="/")
            thumbnail = quote(loc.get("highlight", ""), safe="/")
            editable = root / "bn" / f"{loc['page_id']}.txt"
            edit_link = f'<a href="../bn/{quote(editable.name)}">Open editable Bengali</a>' if editable.is_file() else ""
            neighbors = ", ".join(str(anchor["physical_line"]) for anchor in loc.get("nearby_anchors", []))
            image = f'<img src="{thumbnail}" loading="lazy" alt="Highlighted scan region">' if thumbnail else ""
            locations.append(f'<h3>{heading}</h3><a href="../{photo}">Open scan</a> {edit_link}'
                             f'{f"<p>Nearby scan lines {escape(neighbors)}</p>" if neighbors else ""}'
                             f'{image}'
                             f'<dl><dt>{ocr_label}</dt><dd lang="bn">{raw}</dd><dt>Current Bengali</dt>'
                             f'<dd lang="bn">{corrected}</dd></dl>')
        actions = "dismiss, defer, undo"
        file_edit = ""
        if issue["edit"]:
            actions = "accept, edit (with --from-file), " + actions
            operation = escape(issue["edit"]["op"].replace("_", " "))
            replacement = escape(issue["edit"]["replacement"])
            file_edit = f'<dt>File edit</dt><dd>{operation}: <span lang="bn">{replacement}</span></dd>'
        confidence = issue.get("model_confidence")
        model_confidence = f'<dt>Judge confidence</dt><dd>{escape(confidence)}</dd>' if confidence else ""
        issue_rows.append(f'<article id="issue-{identifier}" data-issue data-page="{pages}" data-severity="{severity}" '
                          f'data-category="{category}" data-status="{status}"><h2>{category.replace("_", " ")} · {severity}</h2>'
                          f'<p>{status.replace("_", " ")} · <code>{identifier}</code></p>{"".join(locations)}'
                          f'<dl><dt>Evidence</dt><dd>{escape(issue["evidence"])}</dd><dt>Proposed reading</dt>'
                          f'<dd lang="bn">{escape(issue["suggestion"] or "No proposed text")}</dd>'
                          f'{file_edit}{model_confidence}</dl>'
                          f'<p><code>novel ocr-review --book BOOK --issue {identifier} --action ACTION</code> '
                          f'<span>({actions})</span></p></article>')
    event_rows = "".join(f'<li><code>{escape(issue)}</code> · {escape(event["action"])} · {escape(event["at"])}</li>'
                         for issue, events in sorted(history.items()) for event in events)
    filters = panel("page", "Scan", {str(loc["scan_index"]) for issue in issues for loc in issue["locations"]}) + "".join(
        panel(field, label, {issue[field] for issue in issues}) for field, label in (
            ("severity", "Severity"), ("category", "Issue type"), ("status", "Status")))
    correction = '<a href="index.html">Correction review</a>' if (root / "review" / "index.html").is_file() else ""
    with staged_file(root / "review" / "ocr.html") as staging:
        staging.write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
                           '<meta name="viewport" content="width=device-width, initial-scale=1">'
                           '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src file:; '
                           'style-src \'unsafe-inline\'; script-src \'unsafe-inline\'">'
                           f'<title>Visual OCR review</title><style>{CSS}</style><body><main><h1>Visual OCR review</h1>'
                           f'<nav>{correction}<a href="issues.csv">CSV</a>'
                           '<a href="issues.jsonl">JSONL</a></nav>'
                           f'<details><summary>Coverage</summary><ul>{coverage}{joins}</ul></details>'
                           f'<div class="filters">{filters}</div>{"".join(issue_rows)}'
                           f'<details><summary>Decision history</summary><ul>{event_rows}</ul></details>'
                           f'</main><script>{FILTERS}</script></body></html>', encoding="utf-8")


def publish(root: Path, db: sqlite3.Connection, report: dict, findings: list[dict]) -> list[dict]:
    history = _history(db)
    issues = [{**issue, "status": _issue_status(issue, history.get(issue["id"], [])),
               "decision_history": history.get(issue["id"], [])} for issue in sorted(findings, key=_sort_key)]
    open_states = {"open", "stale", "deferred", "needs_recheck"}
    report["open_issues"] = sum(issue["status"] in open_states for issue in issues)
    report["flagged_issues"] = len(issues)
    for page in report["pages"]:
        page["open_issues"] = sum(issue["status"] in open_states and
                                  any(location["page_id"] == page["page_id"] for location in issue["locations"])
                                  for issue in issues)
    for join in report["joins"]:
        join["open_issues"] = sum(issue["status"] in open_states and
                                  set(join["pages"]).issubset({loc["page_id"] for loc in issue["locations"]})
                                  for issue in issues)
    with staged_file(root / "review" / "issues.jsonl") as staging:
        staging.write_text("".join(json.dumps(issue, ensure_ascii=False) + "\n" for issue in issues), encoding="utf-8")
    with staged_file(root / "review" / "issues.csv") as staging:
        with staging.open("w", encoding="utf-8", newline="") as stream:
            fields = ("issue_id", "scan", "printed_page", "paragraph", "page_line", "paragraph_line", "source_bbox_px",
                      "category", "severity", "status", "evidence", "suggestion", "judge_revision", "decision_history")
            writer = csv.writer(stream)
            writer.writerow(fields)
            locations = [(issue, loc) for issue in issues for loc in issue["locations"]]
            locations.sort(key=lambda pair: (pair[1]["scan_index"], pair[1]["paragraph_number"] or float("inf"),
                                             pair[1]["physical_line"] or float("inf"), pair[1]["source_bbox_px"][1]))
            for issue, loc in locations:
                writer.writerow([_csv_cell(value) for value in (
                    issue["id"], loc["scan_index"], loc["printed_page_label"], loc["paragraph_number"], loc["physical_line"],
                    loc["paragraph_line"], json.dumps(loc["source_bbox_px"]), issue["category"], issue["severity"],
                    issue["status"], issue["evidence"], issue["suggestion"], issue["judge"]["revision"],
                    json.dumps(issue["decision_history"], ensure_ascii=False),
                )])
    _html(root, report, issues, history)
    write_json(root / "review" / "ocr-status.json", report)
    return issues


def _csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
