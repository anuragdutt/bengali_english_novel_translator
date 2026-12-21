"""Evaluate a private annotated sample with the existing pipeline artifacts."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .bilingual_state import draft_rows
from .book import BookError, book_lock, read_json, read_manifest, staged_file, text_hash, write_json
from .evaluation_metrics import error_rates, judge_scores, ocr_errors, words
from .evaluation_runtime import benchmark, measure_ocr
from .translate import _passages
from .translation_model import ModelSettings, normalize

FIDELITY = frozenset({"omission", "addition", "name", "pronoun", "relationship", "tone", "other"})


def _optional(path: Path, default):
    try:
        return read_json(path)
    except FileNotFoundError:
        return default
    except ValueError:
        raise BookError("Invalid JSON in an evaluation input or pipeline artifact.") from None


def _is_offsets(value) -> bool:
    return (isinstance(value, list) and len(value) == 2 and all(type(number) is int for number in value)
            and 0 <= value[0] <= value[1])


def _gold_finding(item) -> bool:
    if not isinstance(item, dict) or not isinstance(item.get("category"), str) or not item["category"]:
        return False
    if "target" in item and not _is_offsets(item["target"]):
        return False
    locations = item.get("locations", [])
    return isinstance(locations, list) and all(
        isinstance(loc, dict) and isinstance(loc.get("page_id"), str) and
        bool(loc.keys() & {"line_id", "physical_line", "source_bbox_px"}) and
        loc.keys() <= {"page_id", "line_id", "physical_line", "source_bbox_px"} for loc in locations
    )


def _reference(data: bytes) -> dict:
    try:
        ref = json.loads(data)
    except ValueError:
        raise BookError("Invalid evaluation reference JSON.") from None
    if not isinstance(ref, dict) or ref.get("version") != 1:
        raise BookError("Evaluation reference requires version 1.")
    pages, passages, judges = ref.get("pages"), ref.get("passages", {}), ref.get("judges", {})
    if not isinstance(pages, dict) or not pages:
        raise BookError("Evaluation reference requires a nonempty pages object.")
    for page in pages.values():
        if (not isinstance(page, dict) or not isinstance(page.get("text"), str)
                or not isinstance(page.get("tags", []), list)
                or not all(isinstance(tag, str) and tag for tag in page.get("tags", []))):
            raise BookError("Each reference page needs text and optional tags.")
    if not isinstance(passages, dict):
        raise BookError("Reference passages must be a JSON object.")
    for passage in passages.values():
        if (not isinstance(passage, dict) or not isinstance(passage.get("raw_bengali", ""), str)
                or not isinstance(passage.get("corrected_bengali", ""), str)
                or not isinstance(passage.get("fidelity", {}), dict)):
            raise BookError("Each reference passage needs an optional raw Bengali string and fidelity object.")
        for review in passage.get("fidelity", {}).values():
            if (not isinstance(review, dict) or not isinstance(review.get("english_sha256"), str)
                    or review.get("reviewer", "human") not in ("human", "synthetic_rubric")
                    or not isinstance(review.get("errors"), list) or
                    any(not isinstance(error, str) or error not in FIDELITY for error in review["errors"])):
                raise BookError("A fidelity review requires an English hash and a list of error categories.")
    if not isinstance(judges, dict) or judges.keys() - {"ocr", "translation"}:
        raise BookError("Judge references must be keyed by ocr or translation.")
    for units in judges.values():
        if not isinstance(units, dict) or not all(
            isinstance(findings, list) and all(_gold_finding(item) for item in findings) for findings in units.values()
        ):
            raise BookError("Each annotated judge unit must contain a list of valid findings.")
    return ref


def _ocr_snapshot(root: Path, sample: dict) -> tuple[dict, dict]:
    entries, raw = {}, {}
    micro = Counter()
    for identifier, reference in sample.items():
        record = _optional(root / "ocr" / f"{identifier}.json", {})
        state = record.get("status")
        entry = {"tags": reference.get("tags", []), "status": state or "missing"}
        if state in {"recognized", "blank", "unreadable"} and record.get("page_id") == identifier:
            text = record.get("text")
            if not isinstance(text, str):
                raise BookError("A sampled OCR record has no text field.")
            raw[identifier] = text
            counts = ocr_errors(reference["text"], text)
            micro.update(counts)
            entry.update(error_rates(counts))
            entry["engine"] = record.get("engine")
        corrected = root / "bn" / f"{identifier}.txt"
        if corrected.is_file():
            entry["corrected_matches_reference"] = words(reference["text"]) == words(corrected.read_text(encoding="utf-8"))
        entries[identifier] = entry
    return {"normalization": "NFC with Unicode whitespace collapsed to single spaces and case and punctuation retained",
            "sampled_pages": len(sample), "scored_pages": len(raw), "pages": entries, "micro": error_rates(micro)}, raw


def _jsonl(path: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except FileNotFoundError:
        return []
    except ValueError:
        raise BookError("Invalid JSONL in an evaluation pipeline artifact.") from None


def _ocr_unit(issue: dict) -> str | None:
    return ":".join(sorted({loc["page_id"] for loc in issue["locations"]})) or None


def _judge_report(root: Path, kind: str, gold: dict, passages: dict) -> dict:
    report = _optional(root / "review" / f"{kind}-status.json", {})
    if not gold:
        return {"status": "unavailable", "reason": "no_human_annotations", "provenance": report.get("judge")}
    statuses = {}
    if kind == "ocr":
        pages = {}
        for row in report.get("pages", []):
            path = root / "bn" / f"{row['page_id']}.txt"
            current_hash = text_hash(path.read_bytes().decode("utf-8")) if path.is_file() else None
            pages[row["page_id"]] = row["status"] if row.get("source_sha256") in (None, current_hash) else "stale"
        statuses.update(pages)
        for row in report.get("joins", []):
            statuses[":".join(sorted(row["pages"]))] = (
                "stale" if any(pages.get(page) == "stale" for page in row["pages"]) else row["status"]
            )
    else:
        current = defaultdict(list)
        for row in draft_rows(root):
            current[row["id"]].append(text_hash(row["english"]) if row.get("english") else None)
        for row in report.get("passages", []):
            identifier = row["id"]
            source = passages.get(identifier, {})
            fresh = (not row.get("stale") and row["source_sha256"] == source.get("source_sha256")
                     and current[identifier] == [row["english_sha256"]])
            statuses[identifier] = row["status"] if fresh else "stale"

    judged, complete = defaultdict(list), defaultdict(list)
    filename = "issues.jsonl" if kind == "ocr" else "translation-issues.jsonl"
    for issue in _jsonl(root / "review" / filename):
        if issue.get("evidence_stale"):
            continue
        unit = _ocr_unit(issue) if kind == "ocr" else issue["passage_id"]
        complete[unit].append(issue)
        if issue.get("judge"):
            judged[unit].append(issue)
    return {"status": "scored" if report else "unavailable", "provenance": report.get("judge"),
            "model_only": judge_scores(gold, judged, statuses), "pipeline": judge_scores(gold, complete, statuses)}


def _translation_inputs(pairs: dict, passages: dict, raw: dict, page_scores: dict) -> tuple[dict, dict]:
    jobs, coverage = {}, {}
    for identifier, pair in pairs.items():
        if identifier not in passages:
            raise BookError("A reference passage ID is absent from the current alignment.")
        source = passages[identifier]
        if not set(source["page_ids"]) <= raw.keys():
            coverage[identifier] = "missing_raw_ocr"
            continue
        if pair.get("source_sha256", source["source_sha256"]) != source["source_sha256"]:
            coverage[identifier] = "stale_reference_passage"
            continue
        verse = source.get("role") == "verse"
        corrected = normalize(source["text"], verse)
        verified = pair.get("corrected_bengali")
        if verified is not None:
            matches_reference = corrected == normalize(verified, verse)
        else:
            matches_reference = all(page_scores[page].get("corrected_matches_reference") for page in source["page_ids"])
        if not matches_reference:
            coverage[identifier] = "corrected_text_differs_from_reference"
            continue
        sample = " ".join(words(pair.get("raw_bengali", "")))
        if not sample:
            coverage[identifier] = "missing_raw_pair"
            continue
        ocr_text = " ".join(word for page in source["page_ids"] for word in words(raw[page]))
        if f" {sample} " not in f" {ocr_text} ":
            raise BookError("A paired raw Bengali excerpt is absent from its stored OCR pages.")
        jobs[(identifier, "corrected")] = (corrected, verse)
        jobs[(identifier, "raw")] = (normalize(pair["raw_bengali"], verse), verse)
        coverage[identifier] = "paired"
    return jobs, coverage


def _fidelity(results: dict, pairs: dict, model: str) -> dict:
    summary = {}
    for variant in ("corrected", "raw"):
        counts = Counter()
        tokens = Counter()
        quality = Counter()
        reviewers = Counter()
        for (identifier, name), result in results.items():
            if name != variant:
                continue
            counts["requested"] += 1
            if "english" not in result or result["capped"]:
                continue
            counts["translated"] += 1
            tokens.update({key: result[key] for key in ("source_tokens", "generated_tokens")})
            rating = pairs[identifier].get("fidelity", {}).get(f"{model}:{variant}")
            if rating and rating["english_sha256"] == text_hash(result["english"]):
                reviewers[rating.get("reviewer", "human")] += 1
                counts["error_free"] += not rating["errors"]
                quality.update(set(rating["errors"]))
            elif rating:
                counts["stale_annotations"] += 1
        summary[variant] = {"requested": counts["requested"], "translated": counts["translated"],
                            "reviewed": sum(reviewers.values()), "human_reviewed": reviewers["human"],
                            "reviewer_counts": dict(reviewers), "error_free": counts["error_free"],
                            "stale_annotations": counts["stale_annotations"], "errors_by_category": dict(quality),
                            "mean_source_tokens": tokens["source_tokens"] / counts["translated"] if counts["translated"] else None,
                            "mean_generated_tokens": tokens["generated_tokens"] / counts["translated"] if counts["translated"] else None}
    return summary


def _recommendation(models: dict, pair_count: int) -> dict:
    complete = [model for model, run in models.items()
                if pair_count and run["translated_variants"] == pair_count * 2]
    if len(complete) == 1:
        return {"model": complete[0], "basis": "only_checkpoint_that_translated_every_paired_variant",
                "quality_comparison": "unavailable"}
    reviewed = [model for model in complete
                if all(entry["human_reviewed"] == pair_count for entry in models[model]["fidelity"].values())]
    if len(reviewed) == len(complete) == 2:
        winners = sorted(reviewed, key=lambda model: (models[model]["fidelity"]["corrected"]["error_free"],
                                                        models[model]["fidelity"]["raw"]["error_free"], model == "200m"),
                         reverse=True)
        return {"model": winners[0], "basis": "human_reviewed_corrected_then_raw_fidelity_with_200m_tie_break",
                "quality_comparison": "complete"}
    return {"model": None, "basis": "insufficient_comparative_evidence", "quality_comparison": "unavailable"}


def evaluate(root: Path, reference: Path, output: Path, *, models: list[str], batch_size: int,
             device: str, precision: str, measure_runtime: bool, trust_reviewed_code: bool) -> int:
    if output == root or output in root.parents:
        raise BookError("Choose a separate directory for the evaluation outputs.")
    if reference in (output / "evaluation.json", output / "drafts.jsonl", output / "state.sqlite"):
        raise BookError("The evaluation reference must be separate from its generated files.")
    if device == "cpu" and precision != "float32":
        raise BookError("CPU translation requires float32 precision.")
    reference_data = reference.read_bytes()
    ref = _reference(reference_data)
    pairs = ref.get("passages", {})
    with book_lock(root):
        manifest = read_manifest(root)
        selected = [page for page in manifest["pages"] if page["id"] in ref["pages"]]
        if len(selected) != len(ref["pages"]):
            raise BookError("A reference page ID is absent from the book manifest.")
        ocr, raw = _ocr_snapshot(root, ref["pages"])
        gold = ref.get("judges", {})
        needs_alignment = pairs or gold.get("translation")
        passages = {row["id"]: row for row in _passages(root)} if needs_alignment else {}
        sampled = ref["pages"].keys()
        if any(not set(unit.split(":")) <= sampled for unit in gold.get("ocr", {})):
            raise BookError("Every annotated OCR page or join must come from the sample.")
        for identifier in pairs.keys() | gold.get("translation", {}).keys():
            if identifier not in passages or not set(passages[identifier]["page_ids"]) <= sampled:
                raise BookError("Every evaluation passage must come from the sampled pages and current alignment.")
        jobs, pairing = _translation_inputs(pairs, passages, raw, ocr["pages"])
        judges = {kind: _judge_report(root, kind, gold.get(kind, {}), passages)
                  for kind in ("ocr", "translation")}
        ocr["runtime"] = measure_ocr(root, selected) if measure_runtime else {"status": "not_requested"}

    report = {"version": 1, "reference_sha256": hashlib.sha256(reference_data).hexdigest(),
              "ocr": ocr, "judges": judges, "pairing": pairing, "models": {}}
    with book_lock(output):
        drafts = []
        for model in dict.fromkeys(models):
            settings = ModelSettings(model, device, precision, beams=5, max_new_tokens=255)
            profile, results = benchmark(output, jobs, settings, batch_size=batch_size, trust=trust_reviewed_code)
            profile["fidelity"] = _fidelity(results, pairs, model)
            report["models"][model] = profile
            for (identifier, variant), result in results.items():
                drafts.append({"passage_id": identifier, "model": model, "variant": variant,
                               "english_sha256": text_hash(result["english"]) if "english" in result else None, **result})
        report["recommendation"] = _recommendation(report["models"], len(jobs) // 2)
        if models:
            with staged_file(output / "drafts.jsonl") as staging:
                staging.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in drafts), encoding="utf-8")
        write_json(output / "evaluation.json", report)
    print(f"Evaluation: {output / 'evaluation.json'}")
    print(f"OCR: {len(raw)}/{len(selected)} pages scored. Paired passages: {len(jobs) // 2}/{len(pairs)}.")
    for model, measures in report["models"].items():
        print(f"{model}: {measures['status']}, {measures.get('translated_variants', 0)}/{len(jobs)} translated variants.")
    return 0
