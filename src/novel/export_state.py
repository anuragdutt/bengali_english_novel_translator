"""Read the saved manuscript and review state without running inference."""

import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path

from .bilingual_state import bilingual_db, draft_rows
from .book import BookError, read_manifest, text_hash
from .layout import optional_json
from .translate import _passages, saved_rewriters

OPEN = {"open", "deferred", "stale", "pending_ocr", "needs_recheck"}


@dataclass
class ExportState:
    root: Path
    pages: list[dict]
    layouts: dict[str, dict]
    passages: list[dict]
    drafts: dict[str, dict]
    issues: dict[str, list[dict]]
    coverage: dict


def _issues(root: Path, name: str) -> list[dict]:
    try:
        with (root / "review" / name).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        return [row for row in rows if row.get("status") in OPEN]
    except FileNotFoundError:
        return []
    except (ValueError, AttributeError):
        raise BookError("Invalid saved review findings. Refresh the review before exporting.") from None


def _db(root: Path):
    path = root / "state.sqlite"
    if not path.is_file():
        return nullcontext(None)
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True))


def _tables(db) -> set[str]:
    return {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")} if db else set()


def _project_drafts(sources: list[dict], rows: list[dict], overrides: dict, editors: dict) -> tuple[dict, list[dict], list[dict]]:
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)
    displayed, replacements, added = {}, {}, []
    for source in sources:
        identifier = source["id"]
        matches = by_id.pop(identifier, [])
        row = matches[0] if len(matches) == 1 else None
        manual = overrides.get(identifier)
        if manual:
            source_hash, english = manual
            status = "manual" if source_hash == source["source_sha256"] else "stale_manual"
            # Keep valid original model provenance and source anchors for cached verification.
            displayed[identifier] = {**(row or {}), **{key: source[key] for key in
                                   ("id", "page_ids", "source_spans", "paragraph_id", "role", "source_sha256")},
                                   "english": english, "override_source_sha256": source_hash, "status": status}
            if identifier in editors:
                displayed[identifier]["rewriter_provenance"] = editors[identifier]
            if row:
                replacements[identifier] = displayed[identifier]
            elif not matches:
                added.append(displayed[identifier])
        elif row:
            stale = row.get("source_sha256") != source["source_sha256"]
            status = "stale_manual" if row["status"] in {"manual", "stale_manual"} else "stale"
            displayed[identifier] = {**row, "status": status} if stale and row.get("english") else row
        else:
            displayed[identifier] = {"status": "duplicate" if matches else "pending", "english": None}
    projected = [replacements.get(row["id"], row) for row in rows] + added
    extra = [{"id": identifier, "status": "orphaned_override" if identifier in overrides else "extra_draft"}
             for identifier in sorted((by_id.keys() | overrides.keys()) - displayed.keys())]
    return displayed, projected, extra


def _translation_coverage(root, db, tables, sources, projected, displayed) -> dict:
    report = optional_json(root / "review" / "translation-status.json", "translation verification status")
    prior = {row["id"]: row for row in report.get("passages", [])}
    checks = {}
    if prior and "bilingual_checks" in tables:
        try:
            from .model_identity import configured_models
            from .translation_verification import _plans, _report_settings

            _, visual, judge = configured_models(root)
            plans, _ = _plans(root, db, sources, projected, _report_settings(root, judge), visual)
            stored = dict(db.execute("SELECT passage_id,signature FROM bilingual_checks"))
            checks = {plan.source["id"]: not plan.reason and stored.get(plan.source["id"]) == plan.signature
                      for plan in plans}
        except (BookError, ImportError):
            # A removed reviewer environment or checkpoint cannot validate old results.
            pass
    result = {}
    for source in sources:
        identifier = source["id"]
        draft = displayed[identifier]
        english = draft.get("english")
        old = prior.get(identifier)
        if draft["status"] in {"stale", "stale_manual"}:
            result[identifier] = {"status": "stale", "reason": "bengali_source_changed"}
        elif not old:
            result[identifier] = {"status": "not_run", "reason": None}
        elif (old.get("stale") or old.get("source_sha256") != source["source_sha256"]
              or old.get("english_sha256") != (text_hash(english) if english else None)
              or old["status"] in {"verified", "flagged", "uncertain"} and not checks.get(identifier)):
            result[identifier] = {"status": "stale", "reason": "recheck_required"}
        else:
            result[identifier] = {"status": old["status"], "reason": old.get("reason")}
    return result


def _ocr_coverage(root: Path, manifest: dict, layouts: dict) -> tuple[dict, list[dict]]:
    report = optional_json(root / "review" / "ocr-status.json", "visual OCR status")
    prior = {row["page_id"]: row for row in report.get("pages", [])}
    coverage = {}
    for page in manifest["pages"]:
        identifier = page["id"]
        layout = layouts[identifier]
        old = prior.get(identifier, {})
        state, reason = old.get("status", "not_run"), old.get("reason")
        if manifest["kind"] == "text":
            state, reason = "not_applicable", None
        elif layout["status"] in {"pending", "unreadable"}:
            state, reason = layout["status"], None
        elif layout.get("text") is not None and old.get("source_sha256") and \
                old["source_sha256"] != text_hash(layout["text"]):
            state, reason = "stale", "bengali_source_changed"
        coverage[identifier] = {"status": state, "reason": reason}
    prior_joins = {(tuple(row["pages"]), row["type"]): row for row in report.get("joins", [])}
    joins = []
    for identifier, layout in layouts.items():
        explicit = layout.get("continues_from")
        before = explicit or layout.get("possible_continuation_from")
        if before:
            kind = "explicit" if explicit else "possible"
            pages = (before, identifier)
            old = prior_joins.get((pages, kind), {})
            state, reason = old.get("status", "not_run"), old.get("reason")
            if any(coverage[page]["status"] == "stale" for page in pages):
                state, reason = "stale", "bengali_source_changed"
            joins.append({"pages": list(pages), "type": kind, "status": state, "reason": reason})
    return coverage, joins


def load_export(root: Path) -> ExportState:
    manifest = read_manifest(root)
    sources = _passages(root)
    layouts = {page["id"]: optional_json(root / "layout" / f"{page['id']}.json", "page layout")
               for page in manifest["pages"]}
    with _db(root) as db:
        tables = _tables(db)
        interrupted = "bilingual_decisions" in tables and db.execute(
            "SELECT 1 FROM bilingual_decisions WHERE applied = 0 LIMIT 1").fetchone()
    if interrupted:
        with bilingual_db(root):
            pass
    with _db(root) as db:
        tables = _tables(db)
        overrides = {identifier: (source, english) for identifier, source, english in db.execute(
            "SELECT passage_id,source_sha256,english FROM translation_overrides"
        )} if "translation_overrides" in tables else {}
        displayed, projected, extra = _project_drafts(sources, draft_rows(root), overrides,
                                                     saved_rewriters(db) if db else {})
        translation = _translation_coverage(root, db, tables, sources, projected, displayed)
    ocr, joins = _ocr_coverage(root, manifest, layouts)
    issues = {phase: _issues(root, name) for phase, name in
              (("ocr", "issues.jsonl"), ("translation", "translation-issues.jsonl"))}
    for issue in issues["ocr"]:
        if any(ocr.get(loc["page_id"], {}).get("status") == "stale" for loc in issue["locations"]):
            issue.update(status="stale", evidence_stale=True)
    source_hashes = {source["id"]: source["source_sha256"] for source in sources}
    for issue in issues["translation"]:
        identifier = issue["passage_id"]
        english = displayed.get(identifier, {}).get("english")
        english_hash = text_hash(english) if english else None
        if (translation.get(identifier, {}).get("status") == "stale" or
                ("english_sha256" in issue and issue["english_sha256"] != english_hash) or
                ("source_sha256" in issue and issue["source_sha256"] != source_hashes.get(identifier))):
            issue.update(status="stale", evidence_stale=True)
    return ExportState(root, manifest["pages"], layouts, sources, displayed, issues,
                       {"ocr": ocr, "joins": joins, "translation": translation, "extra_drafts": extra})


def unresolved(state: ExportState) -> dict:
    by_page, by_passage = defaultdict(list), defaultdict(list)
    for item in state.issues["ocr"]:
        for page_id in dict.fromkeys(location["page_id"] for location in item["locations"]):
            by_page[page_id].append(item["id"])
    for item in state.issues["translation"]:
        by_passage[item["passage_id"]].append(item["id"])
    passages = []
    for source in state.passages:
        identifier = source["id"]
        draft, check = state.drafts[identifier], state.coverage["translation"][identifier]
        ocr_findings = [issue for page in source["page_ids"] for issue in by_page[page]]
        ocr_pending = [page for page in source["page_ids"]
                       if state.coverage["ocr"][page]["status"] not in {"verified", "not_applicable"}]
        if (draft["status"] not in {"manual", "translated"} or check["status"] != "verified" or
                ocr_findings or ocr_pending or by_passage[identifier]):
            passages.append({"id": identifier, "page_ids": source["page_ids"], "draft_status": draft["status"],
                             "draft_error": draft.get("error"), "translation_review": check,
                             "ocr_attention_pages": ocr_pending, "ocr_issues": list(dict.fromkeys(ocr_findings)),
                             "translation_issues": by_passage[identifier]})
    return {"version": 1, "passages": passages, **state.coverage,
            "issues": {phase: [{key: item[key] for key in ("id", "category", "status")} for item in items]
                       for phase, items in state.issues.items()}}


def counts(values) -> str:
    tally = Counter(values)
    return ", ".join(f"{count} {status.replace('_', ' ')}" for status, count in sorted(tally.items())) or "none"
