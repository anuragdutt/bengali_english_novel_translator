"""Propose and explicitly review selective, reversible literary edits."""

import json
import re
from html import escape
from pathlib import Path

from .bilingual_state import bilingual_db, draft_rows, history, last_active, override, proposed_delta, record_decision, undo_delta
from .book import BookError, book_lock, digest, staged_file, text_hash
from .export_html import _document
from .layout import comparison_text
from .literary_model import LiteraryModel, LiterarySettings
from .model_identity import LITERARY_EDITOR, configured_models, ensure_independent, resolve_identity
from .ocr_judge import JudgeError
from .translate import _passages
from .translation_verification import _glossary, _neighbors

TABLE = "CREATE TABLE IF NOT EXISTS literary_proposals (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
ADDRESS = {
    "respectful": ("আপনি", "আপনার", "আপনাকে", "আপনারা"),
    "familiar": ("তুমি", "তোমার", "তোমাকে", "তোমরা"),
    "intimate_or_pointed": ("তুই", "তোর", "তোকে", "তোরা"),
}
ADDRESS_FORMS = {form: register for register, forms in ADDRESS.items() for form in forms}
ADDRESS_PATTERN = re.compile(r"(?<![\w\u0980-\u09ff])(" + "|".join(ADDRESS_FORMS) + r")(?![\w\u0980-\u09ff])")
BATCH_SIZE = 4


def address_forms(text: str) -> list[dict]:
    return [{"form": match[0], "register": ADDRESS_FORMS[match[0]]} for match in ADDRESS_PATTERN.finditer(text)]


def _missing_terms(english: str, glossary: dict) -> list[str]:
    draft = comparison_text(english).casefold()
    return [term for term in dict.fromkeys(glossary.values())
            if not re.search(r"(?<!\w)" + re.escape(comparison_text(term).casefold()) + r"(?!\w)", draft)]


def _sources_and_drafts(root: Path, db) -> tuple[list[dict], dict, dict]:
    sources = _passages(root)
    positions = {row["id"]: index for index, row in enumerate(sources)}
    drafts, duplicates = {}, set()
    for row in draft_rows(root):
        identifier = row["id"]
        if identifier in drafts:
            duplicates.add(identifier)
        drafts[identifier] = row
    for identifier in duplicates:
        drafts.pop(identifier)
    for identifier, row in list(drafts.items()):
        saved = override(db, identifier)
        if saved and saved != [row.get("override_source_sha256"), row.get("english")]:
            drafts.pop(identifier)
    return sources, positions, drafts


def _payload(sources, positions, drafts, glossary, identifier, modes) -> dict | None:
    target = drafts.get(identifier)
    if identifier not in positions or not target or target["status"] not in {"translated", "manual"}:
        return None
    position = positions[identifier]
    source = sources[position]
    if target.get("source_sha256") != source["source_sha256"] or not (target.get("english") or "").strip():
        return None
    neighboring = _neighbors(sources, drafts, position) if modes["context"] else []
    terms = {term: glossary[term] for term in sorted(glossary) if term in source["text"]} if modes["glossary"] else {}
    terms = dict(list(terms.items())[:12])
    return {"id": "passage", "bengali": source["text"], "english": target["english"], "role": source.get("role"),
            "address_forms": address_forms(source["text"]), "neighbors": neighboring,
            "glossary": terms, "missing_approved_english": _missing_terms(target["english"], terms)}


def _signature(identifier: str, payload: dict, modes: dict, author: dict) -> str:
    return digest([identifier, payload, modes, author])


def _validate(value: dict, payload: dict) -> tuple[str | None, str]:
    if not isinstance(value, dict) or value.get("id") != payload["id"] or "english" not in value:
        raise JudgeError("invalid_literary_response")
    english, reason = value["english"], value.get("reason")
    if not isinstance(reason, str) or not 0 < len(reason.strip()) <= 600:
        raise JudgeError("invalid_literary_reason")
    if english is None:
        return None, reason.strip()
    if (not isinstance(english, str) or not english.strip() or len(english) > 2 * len(payload["english"]) + 80
            or any(ord(char) < 32 and char not in "\r\n\t" for char in english)):
        raise JudgeError("invalid_literary_replacement")
    english = english.strip()
    if payload["role"] == "verse" and len(english.splitlines()) != len(payload["english"].splitlines()):
        raise JudgeError("literary_verse_line_count_changed")
    return (None if english == payload["english"] else english), reason.strip()


def _stored(db) -> list[dict]:
    return [json.loads(value) for value, in db.execute("SELECT data FROM literary_proposals ORDER BY rowid")]


def _save(db, row: dict) -> None:
    with db:
        db.execute("INSERT OR REPLACE INTO literary_proposals VALUES (?,?)",
                   (row["id"], json.dumps(row, ensure_ascii=False)))


def _check_batch(backend, payloads: list[dict]) -> list:
    try:
        results = backend.propose_many(payloads)
        if len(results) != len(payloads):
            raise JudgeError("incomplete_literary_batch")
    except JudgeError as error:
        if len(payloads) == 1:
            return [error]
        return [_check_batch(backend, [payload])[0] for payload in payloads]
    return results


def _publish(root: Path, db) -> None:
    proposals = _stored(db)
    events = history(db)
    output = root / "review" / "literary.html"
    articles = []
    for row in proposals:
        identifier = row["id"]
        event = last_active(events.get("literary-" + identifier, []))
        decision = event["action"] if event else row["status"]
        flags = [key for key, enabled in row["modes"].items() if enabled]
        original = escape(row["original"])
        revised = escape(row.get("revised") or (row["original"] if row["status"] == "unchanged" else "No revision available"))
        missing = row.get("remaining_glossary", [])
        glossary_note = f'<p class="status">Approved terms still missing · {escape(", ".join(missing))}</p>' if missing else ""
        articles.append(f'<article class="review-issue" id="proposal-{identifier}">'
                        f'<h2>{escape(decision.capitalize())} · <code>{identifier}</code></h2>'
                        f'<p class="status">{escape(", ".join(flags) if flags else "Current passage only")}</p>'
                        f'<p lang="bn" class="verse">{escape(row["source"])}</p>'
                        f'<div class="parallel"><div><h3>Original English</h3><p class="verse">{original}</p></div>'
                        f'<div><h3>Proposed English</h3><p class="verse">{revised}</p></div></div>'
                        f'<p>{escape(row.get("reason") or row.get("error", ""))}</p>{glossary_note}</article>')
    content = ('<h1>Literary review</h1><nav><a href="literary-proposals.jsonl">Proposal data</a></nav>'
               '<p>Use the proposal ID with <code>novel refinement-review</code> to accept, dismiss, or undo a decision.</p>'
               + "".join(articles))
    with staged_file(output.with_name("literary-proposals.jsonl")) as staged:
        staged.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in proposals), encoding="utf-8")
    with staged_file(output) as staged:
        staged.write_text(_document("Literary review", content), encoding="utf-8")


def refine(root: Path, selected: list[str], *, use_context: bool, use_glossary: bool, max_new_tokens: int) -> int:
    identity = resolve_identity(*LITERARY_EDITOR)
    translator, ocr, judge = configured_models(root)
    ensure_independent(judge, identity)
    ensure_independent(identity, translator, ocr)
    settings = LiterarySettings(identity, max_new_tokens)
    author = settings.provenance()
    modes = {"context": use_context, "glossary": use_glossary}
    failures = reused = saved = 0
    with book_lock(root), bilingual_db(root) as db:
        db.execute(TABLE)
        sources, positions, drafts = _sources_and_drafts(root, db)
        glossary = _glossary(root) if use_glossary else {}
        plans = []
        for identifier in dict.fromkeys(selected):
            payload = _payload(sources, positions, drafts, glossary, identifier, modes)
            if payload is None:
                raise BookError("Each selected passage needs one current English draft. Refresh the draft first.")
            original = drafts[identifier].get("provenance")
            if not isinstance(original, dict):
                raise BookError("The draft has no checkpoint provenance. Refresh it before refining.")
            ensure_independent(identity, resolve_identity(original.get("model_id"), original.get("revision")))
            signature = _signature(identifier, payload, modes, author)
            plans.append((identifier, payload, signature))

        cached = {row["id"]: row for row in _stored(db)}
        pending = [plan for plan in plans if plan[2][:24] not in cached or cached[plan[2][:24]]["status"] == "unverified"]
        reused = len(plans) - len(pending)
        try:
            backend, unavailable = None, None
            if pending:
                try:
                    backend = LiteraryModel(settings)
                except JudgeError as error:
                    unavailable = error
            for index in range(0, len(pending), BATCH_SIZE):
                batch = pending[index:index + BATCH_SIZE]
                responses = [unavailable] * len(batch) if unavailable else _check_batch(backend, [row[1] for row in batch])
                for (identifier, payload, signature), response in zip(batch, responses, strict=True):
                    row = {"id": signature[:24], "passage_id": identifier, "signature": signature, "author": author,
                           "modes": modes, "source_sha256": text_hash(payload["bengali"]), "source": payload["bengali"],
                           "original_sha256": text_hash(payload["english"]), "original": payload["english"],
                           "context_sha256": digest(payload["neighbors"]), "glossary_sha256": digest(payload["glossary"]),
                           "address_forms": payload["address_forms"]}
                    try:
                        if isinstance(response, JudgeError):
                            raise response
                        revised, reason = _validate(response, payload)
                    except JudgeError as error:
                        failures += 1
                        row.update(status="unverified", error=str(error))
                    else:
                        saved += 1
                        row.update(status="proposed" if revised else "unchanged", revised=revised, reason=reason,
                                   remaining_glossary=_missing_terms(revised or payload["english"], payload["glossary"]))
                    _save(db, row)
        except KeyboardInterrupt:
            _publish(root, db)
            print("Literary review interrupted. Saved proposals can be reused.")
            return 130
        _publish(root, db)
    print(f"Literary review: {root / 'review' / 'literary.html'}")
    print(f"{saved} checked, {reused} reused, {failures} unverified.")
    return int(bool(failures))


def review_refinement(root: Path, identifier: str, action: str) -> int:
    with book_lock(root), bilingual_db(root) as db:
        db.execute(TABLE)
        record = db.execute("SELECT data FROM literary_proposals WHERE id = ?", (identifier,)).fetchone()
        if not record:
            raise BookError("Unknown literary proposal. Run novel refine first.")
        row = json.loads(record[0])
        key = "literary-" + identifier
        last = last_active(history(db).get(key, []))
        sources, positions, drafts = _sources_and_drafts(root, db)
        passage = row["passage_id"]
        delta, undo_of = None, None
        target = drafts.get(passage)
        if action == "undo":
            if not last:
                raise BookError("No literary decision is available to undo.")
            delta, undo_of = undo_delta(last["delta"]), last["id"]
            if delta and (target != delta["before"] or override(db, passage) != delta["old_override"]
                          or passage not in positions
                          or sources[positions[passage]]["source_sha256"] != target["source_sha256"]):
                raise BookError("The passage changed. Undo would replace a later edit.")
        elif action == "accept":
            glossary = _glossary(root) if row["modes"]["glossary"] else {}
            payload = _payload(sources, positions, drafts, glossary, passage, row["modes"])
            if not row.get("revised") or payload is None:
                raise BookError("The proposal has no applicable replacement.")
            if _signature(passage, payload, row["modes"], row["author"]) != row["signature"]:
                raise BookError("The passage or its literary context changed. Generate a fresh proposal.")
            _, ocr, judge = configured_models(root)
            editor = resolve_identity(row["author"]["model_id"], row["author"]["revision"])
            ensure_independent(judge, editor)
            ensure_independent(ocr, editor)
            evidence = {"english_sha256": row["original_sha256"], "source_sha256": row["source_sha256"],
                        "target_range": {"start": 0, "end": len(row["original"]), "quote": row["original"],
                                         "approximate": False}}
            delta = proposed_delta(db, evidence, target, row["revised"])
            delta["after"]["rewriter_provenance"] = row["author"]
        elif last and last["action"] == "accept":
            raise BookError("Undo the accepted edit before dismissing its proposal.")
        record_decision(root, db, key, row["signature"], action, delta, undo_of)
        _publish(root, db)
    print(f"Saved literary decision {action} for {identifier}.")
    return 0
