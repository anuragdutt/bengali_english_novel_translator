"""Review aligned translations and invalidate checks when their evidence changes."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .bilingual_evidence import structural_issue, validate_verdict
from .bilingual_judge import BilingualJudge, BilingualSettings
from .bilingual_state import bilingual_db, draft_rows, history, last_active, override, proposed_delta, record_decision, undo_delta
from .book import BookError, book_lock, read_json
from .gpu_workers import run_gpu_workers
from .model_identity import configured_models, ensure_independent, resolve_identity
from .ocr_evidence import digest, text_hash
from .ocr_judge import JudgeError
from .translate import _ocr_review_state, _passages

READY = frozenset({"translated", "manual"})


@dataclass
class CheckPlan:
    source: dict
    target: dict | None
    signature: str
    payload: dict | None
    structural: list[dict]
    reason: str | None
    stale: bool = False


def _glossary(root: Path) -> dict[str, str]:
    try:
        data = read_json(root / "translation-glossary.json")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        raise BookError("Cannot read translation-glossary.json.") from None
    if not isinstance(data, dict) or any(not key.strip() or not isinstance(value, str) or not value.strip()
                                         or len(key) > 120 or len(value) > 200 for key, value in data.items()):
        raise BookError("translation-glossary.json must map Bengali terms to approved English strings.")
    return data


def _neighbors(sources: list[dict], targets: dict, pos: int) -> list[dict]:
    neighbors = []
    for index in (pos - 1, pos + 1):
        if 0 <= index < len(sources):
            source = sources[index]
            target = targets.get(source["id"]) or {}
            english = target.get("english") if target.get("source_sha256") == source["source_sha256"] else None
            neighbors.append({"id": source["id"], "role": source.get("role"), "bengali": source["text"][:400],
                              "english": english[:400] if english else None})
    return neighbors


def _source_emphasis(root: Path, source: dict, layouts: dict) -> list[dict]:
    emphasis = []
    for span in source["source_spans"]:
        if span.get("mapping") != "exact":
            continue
        page_id = span["page_id"]
        if page_id not in layouts:
            layout = read_json(root / "layout" / f"{page_id}.json")
            physical = {line["id"]: line for line in layout["ocr_lines"]}
            editable = {line["id"]: line for line in layout["lines"] if "id" in line}
            layouts[page_id] = physical, editable
        physical, editable = layouts[page_id]
        original, current = physical.get(span["line_id"]), editable.get(span["line_id"])
        if not original or not current or original["text"] != current["text"].strip():
            continue
        indent = len(current["text"]) - len(current["text"].lstrip())
        for run in original.get("style_spans", []):
            styles = [style for style in ("bold", "italic") if run.get(style)]
            start = max(run["start"] + indent, span["line_start"])
            end = min(run["end"] + indent, span["line_end"])
            if styles and start < end:
                emphasis.append({"bengali": current["text"][start:end], "styles": styles})
    return emphasis


def _author_reason(target, judge, ocr) -> str | None:
    identities = [target.get("provenance")]
    rewriter = target.get("rewriter_provenance", target.get("rewriter"))
    if rewriter is not None:
        identities.append(rewriter)
    try:
        for index, author in enumerate(identities):
            if not isinstance(author, dict):
                return "missing_author_provenance"
            identity = resolve_identity(author.get("model_id"), author.get("revision"))
            ensure_independent(judge, identity)
            if index == 0:
                ensure_independent(ocr, identity)
    except BookError:
        return "author_family_unresolved_or_conflicts_with_judge"
    return None


def _draft_reason(db, source, target, judge, ocr) -> str | None:
    if target["source_sha256"] != source["source_sha256"] or target.get("status") == "stale_manual":
        return "stale_bengali_source"
    current = override(db, source["id"])
    if current is not None and current != [target.get("override_source_sha256"), target.get("english")]:
        return "manual_override_draft_is_stale"
    if target.get("status") not in READY or not (target.get("english") or "").strip():
        return "english_draft_not_ready"
    return _author_reason(target, judge, ocr)


def _plans(root, db, sources, rows, settings, ocr):
    glossary = _glossary(root)
    indexed = defaultdict(list)
    for row in rows:
        indexed[row["id"]].append(row)
    source_ids = {source["id"] for source in sources}
    unique = {key: values[0] for key, values in indexed.items() if len(values) == 1 and key in source_ids}
    intended = [source["id"] for source in sources if source["id"] in unique]
    actual = [row["id"] for row in rows if row["id"] in unique]
    disordered = {left for left, right in zip(intended, actual, strict=True) if left != right}
    provenance = settings.provenance()
    plans = []
    layouts = {}
    for pos, source in enumerate(sources):
        identifier = source["id"]
        target = unique.get(identifier)
        neighboring = _neighbors(sources, unique, pos)
        relevant = source["text"] + " ".join(item["bengali"] for item in neighboring)
        terms = {key: glossary[key] for key in sorted(glossary) if key in relevant}
        payload = {"id": identifier, "bengali": source["text"], "english": target.get("english") if target else None,
                   "role": source.get("role"), "source_pages": source["page_ids"], "neighbors": neighboring,
                   "glossary": dict(list(terms.items())[:12])}
        emphasis = _source_emphasis(root, source, layouts)
        if emphasis:
            payload["source_emphasis"] = emphasis
        target_identity = {key: target.get(key) for key in (
            "status", "source_sha256", "source_spans", "page_ids", "paragraph_id", "role", "provenance",
            "override_source_sha256", "rewriter_provenance", "rewriter",
        )} if target else None
        signature = digest([payload, source["source_spans"], target_identity, identifier in disordered, len(indexed[identifier]),
                            override(db, identifier), provenance])
        errors = []
        reason = None
        if target is None:
            reason = "duplicate_translation" if indexed[identifier] else "missing_translation"
            kind = "duplicate_passage" if indexed[identifier] else "missing_passage"
            errors.append((kind, "Several English rows share this ID." if indexed[identifier] else "No English draft row exists for this passage."))
        elif not isinstance(target.get("source_sha256"), str):
            reason = "missing_bengali_source_hash"
        else:
            reason = _draft_reason(db, source, target, settings.identity, ocr)
        if target:
            if identifier in disordered:
                errors.append(("reordered_passage", "The passage is in a different order in the English draft."))
            if any(target.get(key) != source.get(key) for key in ("paragraph_id", "role", "page_ids", "source_spans")):
                errors.append(("source_mapping", "The English row has different source anchors, paragraph or role metadata."))
            if source.get("role") == "verse" and (english := target.get("english")) and \
                    len(source["text"].splitlines()) != len(english.splitlines()):
                errors.append(("verse_break", "The English draft has a different number of verse lines."))
        structural = [structural_issue(source, target, category, detail, signature) for category, detail in errors]
        plans.append(CheckPlan(source, target, signature, payload if not reason else None, structural, reason))
    extras = [structural_issue(None, values[0], "extra_passage", "This English ID is absent from the source alignment.",
                               digest([values, provenance])) for key, values in indexed.items() if key not in source_ids]
    return plans, extras


def _unverified(plan: CheckPlan, reason: str) -> dict:
    return {"status": "unverified", "reason": reason, "findings": plan.structural}


def _attempt(backend, batch: list[CheckPlan], judge: dict) -> list[dict]:
    try:
        answers = backend.check([plan.payload for plan in batch])
        if len(answers) != len(batch):
            raise JudgeError("incomplete_bilingual_batch")
    except JudgeError as error:
        return [_unverified(plan, str(error)) for plan in batch]
    results = []
    for plan, value in zip(batch, answers, strict=True):
        try:
            if isinstance(value, JudgeError):
                raise value
            verdict, findings = validate_verdict(value, plan.source, plan.target, plan.signature, judge)
        except JudgeError as error:
            results.append(_unverified(plan, str(error)))
        else:
            issues = plan.structural + findings
            status = "uncertain" if verdict == "uncertain" else "flagged" if issues else "verified"
            results.append({"status": status, "reason": "source_or_meaning_uncertain" if verdict == "uncertain" else None,
                            "findings": issues})
    return results


def _save(db, plan, result):
    with db:
        db.execute("INSERT OR REPLACE INTO bilingual_checks VALUES (?,?,?)",
                   (plan.source["id"], plan.signature, json.dumps(result, ensure_ascii=False)))


def _run_pending(db, pending, settings, batch_size, results):
    if not pending:
        return False
    try:
        backend = BilingualJudge(settings)
    except JudgeError as error:
        for plan in pending:
            value = _unverified(plan, str(error))
            results[plan.source["id"]] = value
            _save(db, plan, value)
        return False
    except KeyboardInterrupt:
        return True
    judge = settings.provenance()
    try:
        for index in range(0, len(pending), batch_size):
            group = pending[index:index + batch_size]
            retry = []
            for plan, result in zip(group, _attempt(backend, group, judge), strict=True):
                if len(group) > 1 and result["status"] == "unverified":
                    retry.append(plan)
                else:
                    results[plan.source["id"]] = result
                    _save(db, plan, result)
            for plan in retry:
                result = _attempt(backend, [plan], judge)[0]
                results[plan.source["id"]] = result
                _save(db, plan, result)
    except KeyboardInterrupt:
        return True
    return False


def _report_settings(root: Path, judge) -> BilingualSettings:
    try:
        prior = read_json(root / "review" / "translation-status.json")["judge"]
        return BilingualSettings(judge, prior["device"], prior["max_new_tokens"], prior["max_input_tokens"],
                                 recorded_dependencies=prior["dependencies"])
    except (OSError, ValueError, KeyError, TypeError):
        return BilingualSettings(judge)


def _cached_checks(db) -> dict:
    return {identifier: (signature, json.loads(data)) for identifier, signature, data in
            db.execute("SELECT passage_id,signature,data FROM bilingual_checks")}


def _reusable(prior, plan: CheckPlan, scope: str, cache_only: bool) -> bool:
    return bool(prior and prior[0] == plan.signature and
                (cache_only or scope == "changed" and prior[1]["status"] != "unverified"))


def _bilingual_worker(root, settings, ocr, scope, batch_size, index, workers):
    with bilingual_db(root) as db:
        plans, _ = _plans(root, db, _passages(root), draft_rows(root), settings, ocr)
        previous = _cached_checks(db)
        pending = [plan for position, plan in enumerate(plans) if position % workers == index and not plan.reason
                   and not _reusable(previous.get(plan.source["id"]), plan, scope, False)]
        if _run_pending(db, pending, settings, batch_size, {}):
            raise KeyboardInterrupt


def verify_translation(root: Path, *, scope: str = "changed", device: str = "cpu", max_new_tokens: int = 256,
                       batch_size: int = 4, refresh_only: bool = False, workers: int = 1) -> int:
    from .bilingual_review import publish_review

    _, ocr, judge = configured_models(root)
    settings = BilingualSettings(judge, device, max_new_tokens)
    with book_lock(root), bilingual_db(root) as db:
        if refresh_only:
            settings = _report_settings(root, judge)
        elif workers > 1:
            run_gpu_workers(_bilingual_worker, (root, settings, ocr, scope, batch_size), device=device, count=workers)
        cache_only = refresh_only or workers > 1
        plans, extras = _plans(root, db, _passages(root), draft_rows(root), settings, ocr)
        previous = _cached_checks(db)
        pending, results = [], {}
        reused = 0
        for plan in plans:
            identifier = plan.source["id"]
            prior = previous.get(identifier)
            plan.stale = bool(prior and prior[0] != plan.signature or plan.reason in {"stale_bengali_source", "manual_override_draft_is_stale"})
            if plan.reason:
                results[identifier] = _unverified(plan, plan.reason)
            elif _reusable(prior, plan, scope, cache_only):
                results[identifier] = prior[1]
                reused += 1
            elif cache_only:
                results[identifier] = _unverified(plan, "recheck_required")
            else:
                pending.append(plan)
        interrupted = False if cache_only else _run_pending(db, pending, settings, batch_size, results)
        for plan in pending:
            results.setdefault(plan.source["id"], _unverified(plan, "interrupted"))
        warnings = _ocr_review_state(root)
        issues, coverage = [], []
        for plan in plans:
            identifier = plan.source["id"]
            result = results[identifier]
            seen = {issue["id"] for issue in result["findings"]}
            prior = previous.get(identifier)
            if result["status"] == "unverified" and prior:
                result = {**result, "findings": [*result["findings"], *({**issue, "evidence_stale": True}
                          for issue in prior[1]["findings"] if issue["id"] not in seen)]}
            for issue in result["findings"]:
                issues.append({**issue, "ocr_warnings": [warnings.get(page, {"page_id": page, "status": "not_run"})
                                                          for page in issue["page_ids"]]})
            stale = plan.stale and result["status"] == "unverified"
            pages = plan.source["page_ids"]
            coverage.append({"id": identifier, "page_ids": pages, "status": result["status"], "reason": result["reason"],
                             "stale": stale, "source_sha256": plan.source["source_sha256"],
                             "english_sha256": text_hash(plan.target["english"]) if plan.target and plan.target.get("english") else None})
        counts = Counter(record["status"] for record in coverage)
        stale = sum(record["stale"] for record in coverage)
        stats = {"checked": counts["verified"] + counts["flagged"] + counts["uncertain"], "flagged": counts["flagged"],
                 "uncertain": counts["uncertain"], "unverified": counts["unverified"], "stale": stale,
                 "extra": len(extras), "reused": reused}
        report = {"version": 1, "judge": settings.provenance(), "passages": coverage, "statistics": stats}
        output, issues = publish_review(root, report, [*issues, *extras], history(db))
    print(f"Translation review: {output}")
    print(f"Passages: {stats['checked']} checked, {stats['flagged']} flagged, {stats['uncertain']} uncertain, "
          f"{stats['unverified']} unverified, {stats['stale']} stale. {stats['extra']} extra rows; {stats['reused']} checks reused.")
    for issue in issues[:15]:
        print(f"{issue['id']} · passage {issue['passage_id']} · scans {', '.join(issue['page_ids']) or '?'} · {issue['category']}")
    return 130 if interrupted else int(not refresh_only and bool(counts["unverified"] or counts["uncertain"] or extras))


def decide_translation(root: Path, identifier: str, action: str, replacement_file: Path | None) -> int:
    with book_lock(root), bilingual_db(root) as db:
        try:
            records = [json.loads(line) for line in (root / "review" / "translation-issues.jsonl").read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError):
            raise BookError("Run novel verify-translation before applying decisions.") from None
        issue = next((item for item in records if item["id"] == identifier), None)
        last = last_active(history(db).get(identifier, []))
        undo_of = None
        if action == "undo":
            if not last:
                raise BookError("No translation decision is available to undo.")
            delta, subject, undo_of = undo_delta(last["delta"]), last["subject"], last["id"]
        else:
            if issue is None or issue["status"] == "stale":
                raise BookError("The translation finding is absent or stale. Recheck the passage.")
            subject = issue["subject"]
            delta = None
            if action in {"accept", "edit"}:
                if issue["status"] == "needs_recheck" or issue["ocr_request"] or issue["target_range"]["approximate"]:
                    raise BookError("This finding has no current exact English edit span.")
                if action == "accept" and not isinstance(issue["replacement"], str):
                    raise BookError("This finding has no current actionable English replacement.")
                matches = [row for row in draft_rows(root) if row["id"] == issue["passage_id"]]
                if len(matches) != 1:
                    raise BookError("The English draft contains a missing or duplicate passage.")
                _, ocr, judge = configured_models(root)
                plans, _ = _plans(root, db, _passages(root), draft_rows(root), _report_settings(root, judge), ocr)
                plan = next((plan for plan in plans if plan.source["id"] == issue["passage_id"]), None)
                checked = db.execute("SELECT signature FROM bilingual_checks WHERE passage_id = ?",
                                     (issue["passage_id"],)).fetchone()
                if not plan or not checked or plan.signature != checked[0]:
                    raise BookError("The passage or its review context changed. Recheck before applying this decision.")
                replacement = replacement_file.read_text(encoding="utf-8").rstrip("\r\n") if replacement_file else issue["replacement"]
                delta = proposed_delta(db, issue, matches[0], replacement)
        if delta:
            current = next((source for source in _passages(root) if source["id"] == delta["before"]["id"]), None)
            matches = [row for row in draft_rows(root) if row["id"] == delta["before"]["id"]]
            if (not current or current["source_sha256"] != delta["before"]["source_sha256"] or matches != [delta["before"]]
                    or override(db, delta["before"]["id"]) != delta["old_override"]):
                raise BookError("The passage changed. This decision would replace a later edit.")
        record_decision(root, db, identifier, subject, action, delta, undo_of)
    print(f"Saved translation review decision {action} for {identifier}.")
    return verify_translation(root, refresh_only=True)
