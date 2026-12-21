"""Persist bilingual checks and recover interrupted reviewer edits."""

import json
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .book import BookError, staged_file, text_hash
from .translate import _passages, _state

SCHEMA = """
CREATE TABLE IF NOT EXISTS bilingual_checks (
    passage_id TEXT PRIMARY KEY, signature TEXT NOT NULL, data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bilingual_decisions (
    id INTEGER PRIMARY KEY, issue_id TEXT NOT NULL, subject TEXT NOT NULL, action TEXT NOT NULL,
    at TEXT NOT NULL, undo_of INTEGER, delta TEXT, applied INTEGER NOT NULL
);
"""


def draft_rows(root: Path) -> list[dict]:
    try:
        with (root / "translations.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    except FileNotFoundError:
        return []
    except ValueError:
        raise BookError("Invalid translations.jsonl. Rerun novel translate to refresh the draft.") from None
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] or
                not isinstance(row.get("status"), str) or
                (row.get("english") is not None and not isinstance(row["english"], str))):
            raise BookError("Invalid translation row. Rerun novel translate to refresh the draft.")
    return rows


def override(db, identifier):
    record = db.execute("SELECT source_sha256, english FROM translation_overrides WHERE passage_id = ?", (identifier,)).fetchone()
    return list(record) if record else None


@contextmanager
def bilingual_db(root: Path):
    with _state(root) as db:
        db.executescript(SCHEMA)
        recover_decisions(root, db)
        yield db


def history(db) -> dict:
    events = defaultdict(list)
    for identifier, issue, subject, action, written_at, undo_of, delta in db.execute(
        "SELECT id, issue_id, subject, action, at, undo_of, delta FROM bilingual_decisions WHERE applied = 1 ORDER BY id"
    ):
        events[issue].append({"id": identifier, "subject": subject, "action": action, "at": written_at,
                              "undo_of": undo_of, "delta": json.loads(delta) if delta else None})
    return events


def last_active(events: list[dict]) -> dict | None:
    undone = {event["undo_of"] for event in events if event["undo_of"] is not None}
    return next((event for event in reversed(events) if event["action"] != "undo" and event["id"] not in undone), None)


def issue_status(issue, events):
    if issue.get("evidence_stale"):
        return "stale"
    decision = last_active(events)
    if decision is None:
        return "pending_ocr" if issue["ocr_request"] else "open"
    if decision["subject"] != issue["subject"]:
        return "stale"
    return {"accept": "needs_recheck", "edit": "needs_recheck", "dismiss": "dismissed", "defer": "deferred"}[decision["action"]]


def proposed_delta(db, issue: dict, target: dict, replacement: str) -> dict:
    english = target.get("english")
    current = override(db, target["id"])
    if not isinstance(english, str) or text_hash(english) != issue.get("english_sha256") or \
            target.get("source_sha256") != issue.get("source_sha256") or \
            (current is not None and current != [target.get("override_source_sha256"), english]):
        raise BookError("The English translation or Bengali source changed. Recheck the passage before applying this issue.")
    bounds = issue["target_range"]
    start, end = bounds["start"], bounds["end"]
    if bounds["approximate"] or not 0 <= start <= end <= len(english) or english[start:end] != bounds["quote"]:
        raise BookError("This finding has no exact English edit span.")
    revised = english[:start] + replacement + english[end:]
    if not revised.strip() or revised == english:
        raise BookError("This edit would empty the passage or leave it unchanged.")
    after = {**target, "english": revised, "status": "manual", "override_source_sha256": target["source_sha256"]}
    return {"before": target, "after": after, "old_override": current,
            "new_override": [target["source_sha256"], revised]}


def undo_delta(delta: dict | None) -> dict | None:
    if not delta:
        return None
    return {"before": delta["after"], "after": delta["before"],
            "old_override": delta["new_override"], "new_override": delta["old_override"]}


def record_decision(root: Path, db, issue_id: str, subject: str, action: str, delta, undo_of=None) -> None:
    with db:
        db.execute("INSERT INTO bilingual_decisions (issue_id,subject,action,at,undo_of,delta,applied) VALUES (?,?,?,?,?,?,?)",
                   (issue_id, subject, action, datetime.now(timezone.utc).isoformat(), undo_of,
                    json.dumps(delta, ensure_ascii=False) if delta else None, int(delta is None)))
    recover_decisions(root, db)


def recover_decisions(root: Path, db) -> None:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bilingual_decisions'").fetchone():
        return
    pending = db.execute("SELECT id, delta FROM bilingual_decisions WHERE applied = 0 ORDER BY id").fetchall()
    if not pending:
        return
    sources = {passage["id"]: passage["source_sha256"] for passage in _passages(root)}
    for event_id, serialized in pending:
        delta = json.loads(serialized)
        before, after = delta["before"], delta["after"]
        identifier = before["id"]
        if sources.get(identifier) != before.get("source_sha256"):
            raise BookError("A pending English review edit conflicts with a later Bengali source revision.")
        rows = draft_rows(root)
        matches = [index for index, row in enumerate(rows) if row["id"] == identifier]
        if len(matches) != 1 or rows[matches[0]] not in (before, after) or override(db, identifier) != delta["old_override"]:
            raise BookError("A pending English review edit conflicts with a later draft or manual override.")
        index = matches[0]
        if rows[index] == before:
            _write_draft_edit(root, rows, index, after)
        with db:
            if delta["new_override"] is None:
                db.execute("DELETE FROM translation_overrides WHERE passage_id = ?", (identifier,))
            else:
                db.execute("INSERT OR REPLACE INTO translation_overrides VALUES (?, ?, ?)",
                           (identifier, *delta["new_override"]))
            editor = after.get("rewriter_provenance", after.get("rewriter"))
            if delta["new_override"] is not None and editor:
                db.execute("INSERT OR REPLACE INTO translation_rewriters VALUES (?, ?)",
                           (identifier, json.dumps(editor, ensure_ascii=False)))
            else:
                db.execute("DELETE FROM translation_rewriters WHERE passage_id = ?", (identifier,))
            db.execute("UPDATE bilingual_decisions SET applied = 1 WHERE id = ?", (event_id,))


def _write_draft_edit(root: Path, rows: list[dict], index: int, after: dict) -> None:
    with staged_file(root / "translations.jsonl") as output:
        with output.open("w", encoding="utf-8") as stream:
            for position, row in enumerate(rows):
                stream.write(json.dumps(after if position == index else row, ensure_ascii=False) + "\n")
        if draft_rows(root) != rows:
            raise BookError("The English draft changed while applying the review decision.")
