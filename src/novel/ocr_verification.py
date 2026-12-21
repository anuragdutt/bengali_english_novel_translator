"""Orchestrate independent scan readings, visual comparison and OCR review."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .align import _read_segments
from .book import BookError, book_lock, read_manifest
from .gpu_workers import run_gpu_workers
from .layout import comparison_text, optional_json
from .model_identity import configured_models
from .ocr_evidence import (Photo, agreement_signals, digest, join_views, save_highlight, text_hash,
                           validate_comparison, validate_reading, views_for_page)
from .ocr_judge import JudgeError, JudgeSettings, VisualJudge
from .ocr_review import publish, review_database

MAX_CONTEXT_CHARS = 60_000


def _layout(root: Path, page: dict) -> dict:
    page_id = page["id"]
    layout = optional_json(root / "layout" / f"{page_id}.json", f"layout for scan {page_id}")
    if layout.get("page_id") != page_id or layout.get("text") is None or layout.get("status") == "pending":
        raise JudgeError("alignment_missing")
    path = root / "bn" / f"{page_id}.txt"
    try:
        if path.read_bytes().decode("utf-8") != layout["text"]:
            raise JudgeError("alignment_stale")
    except (OSError, UnicodeError):
        raise JudgeError("editable_bengali_unavailable") from None
    return layout


def _neighbors(layout: dict, layouts: dict, pages: list[dict]) -> dict:
    index = layout["scan_index"] - 1
    snippets = {}
    for label, offset in (("previous", -1), ("next", 1)):
        pos = index + offset
        if 0 <= pos < len(pages):
            other = layouts.get(pages[pos]["id"], {})
            lines = [line["text"] for line in other.get("lines", []) if "id" in line]
            snippets[label] = {"page_id": pages[pos]["id"], "lines": lines[-3:] if offset < 0 else lines[:3]}
    return snippets


def _read(db, backend, view, image, judge):
    reader = {key: value for key, value in judge.items() if key != "comparison_prompt_version"}
    signature = digest([view.photo.scan_hash, view.photo.orientation, view.bounds, reader])
    cached = db.execute("SELECT data FROM ocr_visual_reads WHERE signature = ?", (signature,)).fetchone()
    if cached:
        return json.loads(cached[0]), False
    reading = validate_reading(backend.read(image), view)
    if reading["status"] != "unreadable":
        with db:
            db.execute("INSERT OR REPLACE INTO ocr_visual_reads VALUES (?, ?)", (signature, json.dumps(reading, ensure_ascii=False)))
    return reading, True


def _unverified(reason: str) -> dict:
    return {"status": "unverified", "reason": reason, "findings": []}


def _validate_with_partial_findings(result, views, contexts, judge):
    try:
        verdict, findings = validate_comparison(result, views, contexts, judge)
        return verdict, findings, None
    except JudgeError as original:
        raw = result.get("findings")
        if result.get("verdict") not in ("flag", "uncertain") or not isinstance(raw, list) or not 1 < len(raw) <= 80:
            raise
        valid = []
        for candidate in raw:
            try:
                _, findings = validate_comparison({"verdict": "flag", "findings": [candidate]}, views, contexts, judge)
            except JudgeError:
                continue
            valid.extend(findings)
        if not valid:
            raise
        return "uncertain", valid, str(original)


def _run_check(db, backend, views, segments, neighbors, judge, joined):
    images, contexts = [], []
    independent_runs = 0
    reading_failures = []
    for view in views:
        image = view.crop()
        # Preserve the complete page or crop; downscale only to bound model cost.
        image.thumbnail((1200, 1200))
        try:
            reading, ran = _read(db, backend, view, image, judge)
        except JudgeError as error:
            if str(error) not in {"model_output_token_cap", "invalid_model_json", "invalid_model_object",
                                  "invalid_independent_reading", "invalid_visual_box"}:
                raise
            reading_failures.append(str(error))
            reading, ran = {"status": "unavailable", "lines": []}, True
        independent_runs += int(ran)
        images.append(image)
        contexts.append(view.evidence(reading, segments[view.photo.page_id]))
    payload = {"kind": "cross_page_join" if joined else "scan", "join": joined,
               "neighbor_context": neighbors, "views": contexts}
    if len(json.dumps(payload, ensure_ascii=False)) > MAX_CONTEXT_CHARS:
        return _unverified("comparison_context_exceeds_limit"), independent_runs
    unreadable = [view for view, context in zip(views, contexts, strict=True) if context["reading"]["status"] == "unreadable"]
    blank_conflicts = [view for view, context in zip(views, contexts, strict=True)
                       if view.name == "page" and context["reading"]["status"] == "blank" and view.photo.layout["text"].strip()]
    unclear = unreadable + blank_conflicts
    if unclear:
        result = {"verdict": "uncertain", "findings": [{"category": "unreadable", "severity": "high",
                   "locations": [{"view": view.name, "bbox": [0, 0, 1000, 1000], "line_id": None}],
                   "evidence": ("The independent visual reading marked this region unreadable." if view in unreadable else
                                "The judge read this scan as blank, but the editable page contains text. Check the scan manually."),
                   "suggestion": None, "edit": None} for view in unclear]}
    else:
        try:
            result = backend.compare(images, payload)
        except JudgeError as error:
            if not reading_failures:
                raise
            reason = f"independent_reading_{reading_failures[0]}; comparison_{error}"
            return _unverified(reason), independent_runs
    verdict, findings, error = _validate_with_partial_findings(result, views, contexts, judge)
    if len(views) == 1 and contexts[0]["id"] == "page":
        signals, agreement = agreement_signals(contexts[0])
        verified = []
        for issue in findings:
            suggestion = comparison_text(issue["suggestion"] or "")
            contradicted = any(suggestion and loc["line_id"] in agreement and suggestion not in agreement[loc["line_id"]]
                               for loc in issue["locations"])
            if issue["category"] in {"spelling", "vowel_mark", "number", "name", "punctuation"} and contradicted:
                continue
            verified.append(issue)
        findings = verified
        if signals:
            _, supported = validate_comparison({"verdict": "flag", "findings": signals}, views, contexts, judge)
            known = {issue["id"] for issue in findings}
            findings.extend({**issue, "origin": "independent_reading_and_raw_ocr"} for issue in supported if issue["id"] not in known)
        if verdict == "pass" and findings:
            verdict = "flag"
        elif verdict == "flag" and not findings:
            verdict, error = "uncertain", "model_finding_conflicts_with_independent_evidence"
    photos = {view.photo.page_id: view.photo for view in views}
    for issue in findings:
        issue["subject"] = digest([issue["subject"], {key: photo.layout["text"] for key, photo in photos.items()}, joined])
        for index, location in enumerate(issue["locations"]):
            location["highlight"] = save_highlight(photos[location["page_id"]], location, issue["id"], index)
    status = {"pass": "verified", "flag": "flagged", "uncertain": "unverified"}[verdict]
    reason = error or ("independent_blank_conflicts_with_transcription" if blank_conflicts else
                       "independent_reading_unreadable" if unreadable else "judge_abstained")
    if reading_failures:
        status = "unverified"
        incomplete = f"independent_reading_{reading_failures[0]}"
        reason = f"{incomplete}; comparison_{error}" if error else incomplete
    elif status != "unverified":
        reason = None
    return {"status": status, "reason": reason, "findings": findings}, independent_runs


def _check_signature(views, segments, neighbors, judge, joined):
    inputs = [{"bounds": view.bounds, "scan_hash": view.photo.scan_hash, "orientation": view.photo.orientation,
               "layout": view.photo.layout, "segments": segments[view.photo.page_id]} for view in views]
    return digest([inputs, neighbors, judge, joined, "visual_check_v1"])


class VerificationRun:
    def __init__(self, db, settings, scope, segments, layouts, layout_errors, pages):
        self.db = db
        self.settings = settings
        self.scope = scope
        self.segments = segments
        self.layouts = layouts
        self.layout_errors = layout_errors
        self.pages = pages
        self.judge = settings.provenance()
        self.backend = None
        self.load_error = None
        self.interrupted = False
        self.findings = {}
        self.units = []
        self.counts = Counter()

    def _remember(self, unit: str, result: dict) -> dict:
        self.units.append(unit)
        for issue in result["findings"]:
            current = self.findings.get(issue["id"])
            if current is None or current.get("evidence_stale") and not issue.get("evidence_stale"):
                self.findings[issue["id"]] = issue
        return {"unit": unit, "status": result["status"], "reason": result["reason"]}

    def keep_stale(self, prefix: str, reason: str) -> list[dict]:
        checks = []
        rows = self.db.execute("SELECT unit, signature, data FROM ocr_visual_checks WHERE unit LIKE ? ORDER BY unit",
                               (prefix + "%",)).fetchall()
        for unit, signature, value in rows:
            result = _unverified(reason)
            result["findings"] = [{**issue, "evidence_stale": True} for issue in json.loads(value)["findings"]]
            with self.db:
                self.db.execute("UPDATE ocr_visual_checks SET data = ? WHERE unit = ? AND signature = ?",
                                (json.dumps(result, ensure_ascii=False), unit, signature))
            checks.append(self._remember(unit, result))
        return checks

    def check(self, unit: str, views: list, joined: str | None = None) -> dict:
        neighbors = {view.photo.page_id: _neighbors(view.photo.layout, self.layouts, self.pages) for view in views}
        signature = _check_signature(views, self.segments, neighbors, self.judge, joined)
        row = self.db.execute("SELECT signature, data FROM ocr_visual_checks WHERE unit = ?", (unit,)).fetchone()
        previous = json.loads(row[1]) if row else None
        cached = previous if row and row[0] == signature else None
        if cached and (self.scope == "cached" or self.scope == "changed" and cached["status"] != "unverified"):
            result = cached
            self.counts["cached_checks"] += 1
        elif self.scope == "cached":
            result = _unverified("missing_current_worker_result")
            if previous:
                result["findings"] = [{**issue, "evidence_stale": True} for issue in previous["findings"]]
        else:
            if self.backend is None and self.load_error is None:
                try:
                    self.backend = VisualJudge(self.settings)
                except KeyboardInterrupt:
                    self.interrupted = True
                    self.load_error = "interrupted"
                except JudgeError as error:
                    self.load_error = str(error)
            if self.load_error:
                result = _unverified(self.load_error)
            else:
                try:
                    self.counts["checks_run"] += 1
                    result, independent = _run_check(self.db, self.backend, views, self.segments, neighbors, self.judge, joined)
                    self.counts["independent_reads"] += independent
                except KeyboardInterrupt:
                    self.interrupted = True
                    self.load_error = "interrupted"
                    result = _unverified(self.load_error)
                except (JudgeError, OSError, ValueError) as error:
                    result = _unverified(str(error) if isinstance(error, JudgeError) else type(error).__name__)
            if result["status"] == "unverified" and previous:
                existing = {issue["id"] for issue in result["findings"]}
                result["findings"].extend({**issue, "evidence_stale": True}
                                          for issue in previous["findings"] if issue["id"] not in existing)
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO ocr_visual_checks VALUES (?, ?, ?)",
                                (unit, signature, json.dumps(result, ensure_ascii=False)))
        return self._remember(unit, result)


def _scan_report(root: Path, manifest: dict, run: VerificationRun, tile_size: int,
                 selected: set[str] | None = None) -> dict:
    photos = {}
    summary = []
    joins = []
    pages = {page["id"]: page for page in manifest["pages"]}
    active = [page for page in pages.values() if selected is None or page["id"] in selected]
    for page in active:
        page_id = page["id"]
        row = {"page_id": page_id, "scan_index": page["scan_index"]}
        if manifest["kind"] == "text":
            summary.append({**row, "status": "skipped", "reason": "text_input_has_no_scan", "checks": []})
            continue
        layout = run.layouts.get(page_id)
        if not layout:
            reason = run.layout_errors[page_id]
            summary.append({**row, "status": "unverified", "reason": reason,
                            "checks": run.keep_stale(f"page:{page_id}:", reason)})
            continue
        row["source_sha256"] = text_hash(layout["text"])
        try:
            photo = Photo.from_page(root, layout, page, manifest["kind"])
        except JudgeError as error:
            summary.append({**row, "status": "unverified", "reason": str(error),
                            "checks": run.keep_stale(f"page:{page_id}:", str(error))})
            continue
        photos[page_id] = photo
        checks = [run.check(f"page:{page_id}:{view.name}", [view]) for view in views_for_page(photo, tile_size)]
        results = {check["status"] for check in checks}
        status = "unverified" if "unverified" in results else "flagged" if "flagged" in results else "verified"
        reasons = sorted({check["reason"] for check in checks if check["reason"]})
        summary.append({**row, "status": status, "reason": ", ".join(reasons) or None, "checks": checks})
    for page in active:
        target = page["id"]
        layout = run.layouts.get(target, {})
        confirmed = layout.get("continues_from")
        potential = layout.get("possible_continuation_from")
        start = confirmed or potential
        if not start:
            continue
        row = {"pages": [start, target], "type": "explicit" if confirmed else "possible"}
        if selected is not None and start not in selected and start in run.layouts:
            try:
                photos[start] = Photo.from_page(root, run.layouts[start], pages[start], manifest["kind"])
            except JudgeError:
                pass
        if start not in photos or target not in photos:
            joins.append({**row, "status": "unverified", "reason": "join_scan_unavailable"})
            continue
        views = join_views(photos[start], photos[target], tile_size)
        joins.append({**row, **run.check(f"join:{start}:{target}", views, joined=row["type"])})
    return {"version": 1, "judge": run.judge, "pages": summary, "joins": joins, "units": run.units,
            "statistics": dict(run.counts)}


def _scan_inputs(root: Path, manifest: dict) -> tuple[dict, dict, dict]:
    segments = defaultdict(list)
    align_exists = (root / "segments.jsonl").is_file()
    if align_exists:
        for passage in _read_segments(root / "segments.jsonl"):
            for page_id in passage["page_ids"]:
                segments[page_id].append(passage)
    layouts, errors = {}, {}
    if manifest["kind"] != "text":
        for page in manifest["pages"]:
            try:
                if not align_exists:
                    raise JudgeError("alignment_missing")
                layouts[page["id"]] = _layout(root, page)
            except BookError as error:
                errors[page["id"]] = str(error)
    return segments, layouts, errors


def _ocr_worker(root, settings, scope, tile_size, batch_size, index, workers):
    manifest = read_manifest(root)
    pages = manifest["pages"]
    assigned = [page["id"] for position, page in enumerate(pages) if position % workers == index]
    segments, layouts, errors = _scan_inputs(root, manifest)

    def scan_subset(backend, slot):
        selected = set(assigned[slot::batch_size])
        with review_database(root) as db:
            run = VerificationRun(db, settings, scope, segments, layouts, errors, pages)
            run.backend = backend
            _scan_report(root, manifest, run, tile_size, selected)
        if run.interrupted:
            raise KeyboardInterrupt

    if batch_size == 1:
        scan_subset(None, 0)
    else:
        from .visual_batch import run_visual_batches

        run_visual_batches(settings, batch_size, scan_subset)


def verify_ocr(root: Path, settings: JudgeSettings, *, scope: str, tile_size: int, workers: int = 1,
               batch_size: int = 1) -> int:
    if tile_size < 128:
        raise BookError("OCR judge tile size must be at least 128 pixels.")
    _, identity, _ = configured_models(root)
    settings = replace(settings, model_id=identity.model_id, revision=identity.revision)
    with book_lock(root), review_database(root) as db:
        manifest = read_manifest(root)
        if workers > 1:
            run_gpu_workers(_ocr_worker, (root, settings, scope, tile_size, batch_size), device=settings.device, count=workers)
            scope = "cached"
        elif batch_size > 1:
            _ocr_worker(root, settings, scope, tile_size, batch_size, 0, 1)
            scope = "cached"
        segments, layouts, errors = _scan_inputs(root, manifest)
        run = VerificationRun(db, settings, scope, segments, layouts, errors, manifest["pages"])
        report = _scan_report(root, manifest, run, tile_size)
        with db:
            db.executemany("INSERT OR REPLACE INTO ocr_visual_findings VALUES (?, ?, ?)",
                           [(issue["id"], issue["subject"], json.dumps(issue, ensure_ascii=False)) for issue in run.findings.values()])
        issues = publish(root, db, report, list(run.findings.values()))
    counts = Counter(row["status"] for row in report["pages"])
    joins = Counter(row["status"] for row in report["joins"])
    checked = counts["verified"] + counts["flagged"]
    print(f"OCR review: {root / 'review' / 'ocr.html'}")
    print(f"Pages: {checked} checked, {counts['flagged']} flagged, {counts['unverified']} unverified, "
          f"{counts['skipped']} skipped. Joins: {joins['unverified']} unverified of {len(report['joins'])}.")
    if checked or issues or not counts["unverified"]:
        print(f"Findings: {report['flagged_issues']} total, {report['open_issues']} open. "
              f"{run.counts['cached_checks']} checks reused.")
    else:
        print("Findings unavailable because verification did not complete.")
    for issue in issues[:15]:
        where = ", ".join(f"scan {loc['scan_index']} line {loc['physical_line'] or '?'}" for loc in issue["locations"])
        print(f"{issue['id']} · {where} · {issue['category']}")
    for page in (row for row in report["pages"] if row["status"] == "unverified"):
        print(f"Scan {page['scan_index']} unverified: {page['reason']}")
    return 130 if run.interrupted else int(bool(counts["unverified"] or joins["unverified"]))
