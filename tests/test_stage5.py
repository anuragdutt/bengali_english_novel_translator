import json
from types import SimpleNamespace

import pytest

from novel import cli, evaluation_runtime
from novel.book import BookError, read_json, write_json
from novel.evaluation_metrics import judge_scores, ocr_errors
from novel.ocr_evidence import text_hash
from novel.translation_model import TranslationResult


def test_ocr_errors_preserve_punctuation_and_normalize_bengali():
    pytest.importorskip("rapidfuzz")
    assert ocr_errors("ঘড়ি\n   বাজে।", "ঘড়ি বাজে") == {
        "character_edits": 1, "reference_characters": 10, "word_edits": 1, "reference_words": 2,
    }
    assert ocr_errors("", "অতি")["reference_characters"] == 0


def test_judge_scores_pair_exact_locations_once_and_count_abstentions():
    exact = {"category": "omission", "target": [3, 3], "locations": [{"page_id": "00002", "line_id": "l2"}]}
    gold = {"found": [exact], "missed": [{"category": "addition"}], "clean": [],
            "unreadable_clean": [], "missing": [{"category": "tone"}]}
    observed = {"found": [{"category": "omission", "target_range": {"start": 1, "end": 1}, "locations": []},
                          {"category": "omission", "target_range": {"start": 3, "end": 3, "approximate": False},
                           "locations": [{"page_id": "00001", "contains_evidence": False},
                                         {"page_id": "00002", "line_id": "l2", "contains_evidence": True}]}],
                "clean": [{"category": "tone"}], "missed": [{"category": "addition"}]}
    result = judge_scores(gold, observed, {"found": "flagged", "clean": "flagged", "missed": "stale",
                                          "unreadable_clean": "unverified"})
    assert (result["true_positives"], result["false_positives"], result["false_negatives"]) == (1, 2, 2)
    assert result["exact_location_matches"] == 1
    assert result["coverage"] == 2 / 5 and result["abstentions"] == 3
    assert result["clean_units"] == 2 and result["checked_clean_units"] == 1
    assert result["false_alarm_rate"] == 1
    assert result["by_category"]["addition"]["gold_coverage"] == 0


@pytest.fixture
def sample(tmp_path):
    root = tmp_path / "book"
    text = tmp_path / "source.txt"
    text.write_text("মীরা এলো।\fহাওয়া বইল।", encoding="utf-8")
    assert cli.main(["ingest", str(text), "--book", str(root)]) == 0
    assert cli.main(["align", "--book", str(root)]) == 0
    rows = [json.loads(line) for line in (root / "segments.jsonl").read_text().splitlines()]
    raw = ["মীরা গেল।", "হাওয়া বইল।"]
    reference = {"version": 1, "pages": {}, "passages": {}}
    for passage, ocr in zip(rows, raw, strict=True):
        page, = passage["page_ids"]
        write_json(root / "ocr" / f"{page}.json", {"page_id": page, "status": "recognized", "text": ocr})
        reference["pages"][page] = {"text": passage["text"]}
        reference["passages"][passage["id"]] = {"raw_bengali": ocr, "source_sha256": passage["source_sha256"]}
    path = tmp_path / "reference.json"
    write_json(path, reference)
    output = tmp_path / "evaluation"
    return root, path, output, rows


def _evaluate(sample, *options):
    root, path, output, _ = sample
    return cli.main(["evaluate", "--book", str(root), "--reference", str(path), "--output", str(output), *options])


def test_benchmark_pairs_cache_and_preserves_book(sample, monkeypatch, capsys):
    pytest.importorskip("rapidfuzz")
    root, path, output, rows = sample
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    load_calls = []

    def load(settings, **_):
        load_calls.append(settings.model)
        if settings.model == "1b":
            raise BookError("Synthetic missing checkpoint.")
        return SimpleNamespace(translate=lambda pairs, _: [
            TranslationResult("Original English " + text, 6, 4, 1, False) for text, _ in pairs
        ])

    monkeypatch.setattr(evaluation_runtime, "load_backend", load)
    assert _evaluate(sample, "--batch-size", "2") == 0
    measured = read_json(output / "evaluation.json")
    assert measured["ocr"]["micro"]["word_edits"] == 1
    profile = measured["models"]["200m"]
    assert profile["generated_unique_inputs"] == 3 and profile["translated_variants"] == 4
    assert profile["deduplicated_inputs"] == 1 and profile["gpu_peak_allocated_bytes"] is None
    assert measured["models"]["1b"]["status"] == "unavailable"
    assert measured["recommendation"]["model"] == "200m"
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert "Original English" not in capsys.readouterr().out
    report = (output / "evaluation.json").read_text()
    assert "Original English" not in report and "মীরা" not in report

    reference = read_json(path)
    ref_row = reference["passages"][rows[0]["id"]]
    ref_row["fidelity"] = {
        "200m:corrected": {"english_sha256": text_hash("Original English " + rows[0]["text"]),
                           "reviewer": "synthetic_rubric", "errors": []},
        "200m:raw": {"english_sha256": "0" * 64, "errors": ["omission"]},
    }
    write_json(path, reference)
    assert _evaluate(sample, "--model", "200m", "--batch-size", "2") == 0
    cached = read_json(output / "evaluation.json")["models"]["200m"]
    assert cached["status"] == "cached" and cached["unique_cache_hits"] == 3
    assert cached["previous_full_measurement"]["attempted_batch_sizes"] == {"2": 1, "1": 1}
    assert cached["fidelity"]["corrected"]["reviewed"] == 1
    assert cached["fidelity"]["corrected"]["human_reviewed"] == 0
    assert cached["fidelity"]["raw"]["stale_annotations"] == 1
    assert load_calls == ["200m", "1b"]


def test_rejects_mismatched_raw_pair_before_loading(sample, monkeypatch, capsys):
    pytest.importorskip("rapidfuzz")
    _, reference, output, rows = sample
    data = read_json(reference)
    data["passages"][rows[0]["id"]]["raw_bengali"] = "অন্য লেখা।"
    write_json(reference, data)
    monkeypatch.setattr(evaluation_runtime, "load_backend", lambda *args, **kwargs: pytest.fail("model loaded"))
    assert _evaluate(sample) == 1
    assert "absent from its stored OCR pages" in capsys.readouterr().err
    assert not (output / "evaluation.json").exists()


def test_stale_drafts_and_structural_findings_get_separate_scores(sample):
    pytest.importorskip("rapidfuzz")
    root, reference, output, rows = sample
    draft = [{"id": row["id"], "status": "translated", "english": "Opening line."} for row in rows]
    (root / "translations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in draft))
    coverage = [{**row, "status": "flagged", "english_sha256": text_hash("Opening line.")} for row in rows]
    coverage[1]["english_sha256"] = text_hash("An older draft.")
    write_json(root / "review" / "translation-status.json", {"judge": {"model_id": "synthetic"}, "passages": coverage})
    findings = [{"passage_id": row["id"], "category": "verse_break", "status": "open", "judge": None} for row in rows]
    (root / "review" / "translation-issues.jsonl").write_text("".join(json.dumps(row) + "\n" for row in findings))
    data = read_json(reference)
    data["judges"] = {"translation": {row["id"]: [{"category": "verse_break"}] for row in rows}}
    write_json(reference, data)
    assert _evaluate(sample, "--score-only") == 0
    scores = read_json(output / "evaluation.json")["judges"]["translation"]
    assert scores["model_only"]["true_positives"] == 0
    assert scores["pipeline"]["true_positives"] == 1
    assert scores["pipeline"]["status_counts"]["stale"] == 1
    assert not (output / "drafts.jsonl").exists()


def test_interrupted_benchmark_reuses_committed_batch(sample, monkeypatch):
    pytest.importorskip("rapidfuzz")
    _, _, output, _ = sample
    attempts = 0

    def translate(pairs, _):
        nonlocal attempts
        attempts += 1
        if attempts == 3:
            raise KeyboardInterrupt
        return [TranslationResult("An original test sentence.", 6, 5, 1, False)] * len(pairs)

    monkeypatch.setattr(evaluation_runtime, "load_backend", lambda *args, **kwargs: SimpleNamespace(translate=translate))
    assert _evaluate(sample, "--model", "200m", "--batch-size", "1") == 130
    assert _evaluate(sample, "--model", "200m", "--batch-size", "1") == 0
    profile = read_json(output / "evaluation.json")["models"]["200m"]
    assert profile["unique_cache_hits"] == 1
    assert profile["generated_unique_inputs"] == 2
    assert profile["translated_variants"] == 4
