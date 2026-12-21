"""Save resumable translations and keep every passage linked to its source."""

import json
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

from .book import BookError, book_lock, read_json, read_manifest, staged_file, text_hash
from .gpu_workers import run_gpu_workers
from .translation_model import BatchMemoryError, ModelSettings, PassageError, load_backend, normalize

SCHEMA = """
CREATE TABLE IF NOT EXISTS translation_cache (
    cache_key TEXT PRIMARY KEY,
    result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS translation_errors (
    cache_key TEXT PRIMARY KEY,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS translation_overrides (
    passage_id TEXT PRIMARY KEY,
    source_sha256 TEXT NOT NULL,
    english TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS translation_rewriters (
    passage_id TEXT PRIMARY KEY,
    provenance TEXT NOT NULL
);
"""


def _passages(root: Path) -> list[dict]:
    try:
        with (root / "segments.jsonl").open(encoding="utf-8") as stream:
            passages = [json.loads(line) for line in stream if line.strip()]
    except FileNotFoundError:
        raise BookError("Run novel align before translating the book.") from None
    except ValueError:
        raise BookError("Invalid segments.jsonl. Run novel align again.") from None
    ids = set()
    for passage in passages:
        if (not isinstance(passage, dict) or not isinstance(passage.get("id"), str) or not passage["id"]
                or passage["id"] in ids or not isinstance(passage.get("text"), str) or not passage["text"].strip()
                or passage.get("source_sha256") != text_hash(passage["text"])
                or not isinstance(passage.get("page_ids"), list) or not isinstance(passage.get("source_spans"), list)):
            raise BookError("Invalid or duplicate aligned passage. Run novel align again.")
        ids.add(passage["id"])
    for page in read_manifest(root)["pages"]:
        page_id = page["id"]
        editable = root / "bn" / f"{page_id}.txt"
        try:
            layout = read_json(root / "layout" / f"{page_id}.json")
        except (OSError, ValueError):
            raise BookError("Translation needs current page layouts. Run novel align again.") from None
        text = editable.read_bytes().decode("utf-8") if editable.is_file() else None
        if layout.get("text") != text:
            raise BookError(f"The Bengali text of scan {page_id} changed. Run novel align before translating.")
    return passages


@contextmanager
def _state(root: Path):
    path = root / "state.sqlite"
    path.touch(mode=0o600, exist_ok=True)
    try:
        with closing(sqlite3.connect(path)) as db:
            db.executescript(SCHEMA)
            yield db
    except sqlite3.Error:
        raise BookError("Could not read or update the book's translation database.") from None


def _cache_key(text: str, verse: bool, provenance: str) -> str:
    return text_hash(json.dumps([text, verse, provenance], ensure_ascii=False))


def _save_result(db: sqlite3.Connection, key: str, result: dict) -> None:
    db.execute("INSERT OR REPLACE INTO translation_cache VALUES (?, ?)", (key, json.dumps(result, ensure_ascii=False)))
    db.execute("DELETE FROM translation_errors WHERE cache_key = ?", (key,))


def _save_failure(db: sqlite3.Connection, key: str, reason: str) -> None:
    db.execute("INSERT OR REPLACE INTO translation_errors VALUES (?, ?)", (key, reason))


def saved_rewriters(db: sqlite3.Connection) -> dict:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='translation_rewriters'").fetchone():
        return {}
    return {identifier: json.loads(data) for identifier, data in
            db.execute("SELECT passage_id, provenance FROM translation_rewriters")}


def _ocr_review_state(root: Path) -> dict:
    try:
        report = read_json(root / "review" / "ocr-status.json")
    except (OSError, ValueError):
        return {}
    pages = {}
    for row in report["pages"]:
        page_id = row["page_id"]
        status = row["status"]
        path = root / "bn" / f"{page_id}.txt"
        if status in {"verified", "flagged"} and (not path.is_file() or
                text_hash(path.read_bytes().decode("utf-8")) != row.get("source_sha256")):
            status = "unverified"
        pages[page_id] = {"page_id": page_id, "status": status, "open_issues": row.get("open_issues", 0)}
    for join in report["joins"]:
        if join["status"] == "unverified" or (join["status"] == "flagged" and join.get("open_issues", 1)) or any(
                pages.get(page_id, {}).get("status") == "unverified" for page_id in join["pages"]):
            for page_id in join["pages"]:
                if page_id in pages:
                    pages[page_id].setdefault("join_warnings", []).append(join["pages"])
    return pages


def _generate_pending(db: sqlite3.Connection, backend, pending: dict, batch_size: int) -> int:
    jobs = list(pending.items())
    done = 0
    index = 0
    while index < len(jobs):
        batch = jobs[index:index + batch_size]
        try:
            results = backend.translate([value for _, value in batch], batch_size)
            if len(results) != len(batch):
                raise PassageError("incomplete_batch")
        except BatchMemoryError:
            if batch_size > 1:
                batch_size = max(1, batch_size // 2)
                print(f"CUDA memory exhausted. Retrying with batch size {batch_size}.")
                continue
            with db:
                _save_failure(db, batch[0][0], "cuda_out_of_memory")
        except PassageError as error:
            if len(batch) > 1:
                # Isolate the invalid passage while still committing its neighbors.
                batch_size = max(1, len(batch) // 2)
                continue
            with db:
                _save_failure(db, batch[0][0], str(error))
        else:
            with db:
                for (key, _), result in zip(batch, results, strict=True):
                    if not result.english.strip():
                        _save_failure(db, key, "empty_translation")
                        continue
                    _save_result(db, key, asdict(result))
                    done += 1
        index += len(batch)
    return done


def _publish(root: Path, db: sqlite3.Connection, passages: list[dict], keys: dict,
             overrides: dict, provenance: dict) -> Counter:
    counts = Counter()
    visual_review = _ocr_review_state(root)
    editors = saved_rewriters(db)
    with staged_file(root / "translations.jsonl") as staging:
        with staging.open("w", encoding="utf-8") as stream:
            for passage in passages:
                identifier = passage["id"]
                key = keys[identifier]
                cached = db.execute("SELECT result FROM translation_cache WHERE cache_key = ?", (key,)).fetchone()
                failure = db.execute("SELECT reason FROM translation_errors WHERE cache_key = ?", (key,)).fetchone()
                model_output = json.loads(cached[0]) if cached else None
                override = overrides.get(identifier)
                english = model_output["english"] if model_output else None
                status = ("capped" if model_output["capped"] else "translated") if model_output else ("failed" if failure else "pending")
                if override:
                    source_sha, english = override
                    status = "manual" if source_sha == passage["source_sha256"] else "stale_manual"
                counts[status] += 1
                output = {"id": identifier, "source_sha256": passage["source_sha256"], "source_spans": passage["source_spans"],
                          "page_ids": passage["page_ids"], "paragraph_id": passage.get("paragraph_id"), "role": passage.get("role"),
                          "english": english, "status": status, "provenance": provenance, "cache_key": key,
                          "model_output": model_output, "override_source_sha256": override[0] if override else None,
                          "error": failure[0] if failure and not override else None,
                          "ocr_review": [visual_review.get(page_id, {"page_id": page_id, "status": "not_run"})
                                         for page_id in passage["page_ids"]]}
                if override and identifier in editors:
                    output["rewriter_provenance"] = editors[identifier]
                stream.write(json.dumps(output, ensure_ascii=False) + "\n")
    return counts


def _translation_worker(root, settings, jobs, batch_size, trust_reviewed_code, index, workers):
    pending = dict(jobs[index::workers])
    if pending:
        backend = load_backend(settings, trust_reviewed_code=trust_reviewed_code)
        with _state(root) as db:
            _generate_pending(db, backend, pending, batch_size)


def translate(root: Path, settings: ModelSettings, *, batch_size: int, trust_reviewed_code: bool, workers: int = 1) -> int:
    from .bilingual_state import recover_decisions

    if settings.device == "cpu" and settings.precision != "float32":
        raise BookError("CPU translation requires float32 precision.")
    provenance = settings.provenance()
    configuration = json.dumps(provenance, sort_keys=True)
    with book_lock(root), _state(root) as db:
        recover_decisions(root, db)
        passages = _passages(root)
        overrides = {identifier: (source, english) for identifier, source, english in
                     db.execute("SELECT passage_id, source_sha256, english FROM translation_overrides")}
        keys, pending = {}, {}
        hits = set()
        for passage in passages:
            identifier = passage["id"]
            verse = passage.get("role") == "verse"
            source = normalize(passage["text"], verse)
            key = _cache_key(source, verse, configuration)
            keys[identifier] = key
            if identifier in overrides or key in pending or key in hits:
                continue
            if db.execute("SELECT 1 FROM translation_cache WHERE cache_key = ?", (key,)).fetchone():
                hits.add(key)
            else:
                pending[key] = (source, verse)
        generated = 0
        interrupted = False
        if pending:
            try:
                if workers > 1:
                    run_gpu_workers(_translation_worker, (root, settings, list(pending.items()), batch_size,
                                                            trust_reviewed_code), device=settings.device, count=workers)
                else:
                    backend = load_backend(settings, trust_reviewed_code=trust_reviewed_code)
                    _generate_pending(db, backend, pending, batch_size)
            except KeyboardInterrupt:
                interrupted = True
            generated = sum(db.execute("SELECT 1 FROM translation_cache WHERE cache_key = ?", (key,)).fetchone() is not None
                            for key in pending)
        counts = _publish(root, db, passages, keys, overrides, provenance)
    summary = ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in sorted(counts.items())) or "no passages"
    print(f"Translation: {generated} generated, {len(hits)} cached; {summary}.")
    if interrupted:
        print("Translation interrupted. Committed batches are available for resume.")
        return 130
    return int(bool(counts["failed"] or counts["pending"]))


def override_translation(root: Path, identifier: str, source: Path) -> int:
    from .bilingual_state import recover_decisions

    english = source.read_text(encoding="utf-8").strip()
    if not english:
        raise BookError("The English override file is empty.")
    with book_lock(root):
        passage = next((record for record in _passages(root) if record["id"] == identifier), None)
        if passage is None:
            raise BookError("That passage ID is absent from the current alignment.")
        with _state(root) as db:
            recover_decisions(root, db)
            with db:
                db.execute("INSERT OR REPLACE INTO translation_overrides VALUES (?, ?, ?)",
                           (identifier, passage["source_sha256"], english))
    print("Manual translation saved. Rerun novel translate to refresh translations.jsonl.")
    return 0
