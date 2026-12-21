"""Time local OCR and translation while leaving manuscript artifacts untouched."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .align import _sentence_ranges
from .book import BookError, digest, run_tool
from .evaluation_metrics import ratio
from .translate import _cache_key, _generate_pending, _state
from .translation_model import BatchMemoryError, ModelSettings, PassageError, load_backend


def measure_ocr(root: Path, pages: list[dict]) -> dict:
    from .ocr import _tesseract_page

    selected = [page for page in pages if page["ingest_status"] == "ready"]
    if not selected:
        return {"status": "unavailable", "reason": "no_ready_scans"}
    try:
        engine = run_tool(["tesseract", "--version"], timeout=10).splitlines()[0]
        languages = run_tool(["tesseract", "--list-langs"], timeout=10).split()
        if "ben" not in languages:
            return {"status": "unavailable", "reason": "missing_bengali_language_data"}
    except BookError as error:
        return {"status": "unavailable", "reason": str(error)}
    times, statuses = {}, Counter()
    start = perf_counter()
    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        for page in selected:
            begun = perf_counter()
            try:
                result = _tesseract_page(root, page, engine, scratch=scratch)
            except (BookError, OSError):
                statuses["failed"] += 1
            else:
                statuses[result["status"]] += 1
            times[page["id"]] = perf_counter() - begun
    duration = perf_counter() - start
    return {"status": "measured", "engine": engine, "seconds": duration, "attempted_pages": len(selected),
            "recognized_pages": statuses["recognized"], "failed_pages": statuses["failed"],
            "unreadable_pages": statuses["unreadable"], "page_seconds": times,
            "pages_per_minute": ratio(60 * statuses["recognized"], duration)}


class TimedBackend:
    def __init__(self, backend, synchronize):
        self.backend = backend
        self.synchronize = synchronize
        self.seconds = 0.0
        self.batch_sizes = Counter()

    def translate(self, passages, batch_size):
        self.synchronize()
        started = perf_counter()
        try:
            return self.backend.translate(passages, batch_size)
        finally:
            self.synchronize()
            self.seconds += perf_counter() - started
            self.batch_sizes[len(passages)] += 1


def _device_measurement(settings: ModelSettings):
    if settings.device == "cpu":
        return None, lambda: None
    try:
        import torch
    except ImportError:
        raise BookError("PyTorch is required for CUDA evaluation.") from None
    if not torch.cuda.is_available():
        raise BookError("No CUDA device is available to the current PyTorch process.")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda, torch.cuda.synchronize


def _generate(db, pending: dict, settings: ModelSettings, batch_size: int, trust: bool) -> dict:
    if not pending:
        return {"status": "cached"}
    try:
        gpu, synchronize = _device_measurement(settings)
        started = perf_counter()
        backend = load_backend(settings, trust_reviewed_code=trust)
        synchronize()
    except BookError as error:
        return {"status": "unavailable", "reason": str(error)}
    load_seconds = perf_counter() - started

    started = perf_counter()
    warmup_ok = False
    try:
        output = backend.translate([next(iter(pending.values()))], 1)
        warmup_ok = len(output) == 1
    except (BatchMemoryError, PassageError):
        pass
    synchronize()
    warmup_seconds = perf_counter() - started
    timed = TimedBackend(backend, synchronize)
    done = _generate_pending(db, timed, pending, batch_size)
    fresh_sentences = 0
    for key, (text, verse) in pending.items():
        if not verse and _cached(db, key):
            fresh_sentences += sum(1 for _ in _sentence_ranges(text, "body"))
    return {"status": "measured", "model_load_seconds": load_seconds, "warmup_seconds": warmup_seconds,
            "warmup_ok": warmup_ok, "inference_seconds": timed.seconds, "generated_unique_inputs": done,
            "attempted_unique_inputs": len(pending), "attempted_batch_sizes": dict(timed.batch_sizes),
            "passages_per_second": ratio(done, timed.seconds), "sentences_per_second": ratio(fresh_sentences, timed.seconds),
            "generated_source_sentences": fresh_sentences,
            "gpu_peak_allocated_bytes": gpu.max_memory_allocated() if gpu else None,
            "gpu_peak_reserved_bytes": gpu.max_memory_reserved() if gpu else None}


def _cached(db, key: str) -> dict | None:
    row = db.execute("SELECT result FROM translation_cache WHERE cache_key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def benchmark(output: Path, jobs: dict, settings: ModelSettings, *, batch_size: int, trust: bool) -> tuple[dict, dict]:
    provenance = settings.provenance()
    base = {"provenance": provenance, "batch_size": batch_size, "input_variants": len(jobs)}
    if not jobs:
        return {**base, "status": "unavailable", "reason": "no_paired_inputs"}, {}
    config = json.dumps(provenance, sort_keys=True)
    keys = {identifier: _cache_key(text, verse, config) for identifier, (text, verse) in jobs.items()}
    unique = {keys[identifier]: value for identifier, value in jobs.items()}
    with _state(output) as db:
        db.execute("CREATE TABLE IF NOT EXISTS benchmark_runs (signature TEXT PRIMARY KEY, runtime TEXT NOT NULL)")
        signature = digest([list(unique), batch_size])
        pending = {key: job for key, job in unique.items() if _cached(db, key) is None}
        runtime = _generate(db, pending, settings, batch_size, trust)
        if runtime["status"] == "measured" and len(pending) == len(unique) == runtime["generated_unique_inputs"]:
            with db:
                db.execute("INSERT OR REPLACE INTO benchmark_runs VALUES (?, ?)", (signature, json.dumps(runtime)))
        elif runtime["status"] == "cached":
            previous = db.execute("SELECT runtime FROM benchmark_runs WHERE signature = ?", (signature,)).fetchone()
            if previous:
                runtime["previous_full_measurement"] = json.loads(previous[0])
        results = {}
        for identifier, key in keys.items():
            result = _cached(db, key)
            if result:
                results[identifier] = result
            else:
                error = db.execute("SELECT reason FROM translation_errors WHERE cache_key = ?", (key,)).fetchone()
                results[identifier] = {"error": error[0] if error else runtime.get("reason", "no_result")}
    return {**base, **runtime, "unique_input_count": len(unique), "unique_cache_hits": len(unique) - len(pending),
            "deduplicated_inputs": len(jobs) - len(unique),
            "translated_variants": sum("english" in result and not result["capped"] for result in results.values()),
            "capped_variants": sum(bool(result.get("capped")) for result in results.values()),
            "failed_variants": sum("error" in result for result in results.values())}, results
