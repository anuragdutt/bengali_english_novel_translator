import json
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from novel import bilingual_judge, bilingual_state, cli, translation_verification as verification
from novel.book import BookError, read_json, write_json
from novel.bilingual_evidence import validate_verdict
from novel.model_identity import OCR_MODEL, TRANSLATORS, configured_models
from novel.ocr_judge import JudgeError

PAGE_ONE = ["মীরা আসেনি।", "রিনা চিঠি লিখল এবং খাম বন্ধ করল।", "শিশুটি বই পড়ল।", "মা বললেন, ‘চলো।’",
            "আকাশে মেঘ\nনদীতে ঢেউ", "সে দরজা খুলে"]
PAGE_TWO = ["বাইরে গেল।", "বৃষ্টি থেমে গেছে।", "তিনি পুরনো বাড়িতে ফিরলেন।"]
ENGLISH = ["Mira came.", "Rina wrote the letter.", "The child read a book at noon.", "Father said, ‘Let’s go.’",
           "Clouds in the sky, waves in the river", "They opened the door.", "The rain has let up.",
           "They returned to the old house."]
CATEGORIES = ["negation", "omission", "addition", "speaker", "structure", "omission", None, None]


def _read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_lines(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _run(root, command, *args):
    return cli.main([command, "--book", str(root), *args])


def make_book(root: Path, *, scan: bool = False) -> tuple[list[dict], list[dict]]:
    from PIL import Image, ImageDraw

    (root / "bn").mkdir(parents=True)
    (root / "pages").mkdir()
    pages = []
    for index, paragraphs in enumerate((PAGE_ONE, PAGE_TWO), 1):
        page_id = f"{index:05d}"
        page = {"id": page_id, "scan_index": index, "ingest_status": "ready" if scan else "text"}
        (root / "bn" / f"{page_id}.txt").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
        if scan:
            size = (600, 650)
            image = Image.new("RGB", size, "white")
            page["raw_image"] = f"pages/{page_id}.png"
            page["ocr_image"] = page["raw_image"]
            page["source_size_px"] = page["ocr_size_px"] = size
            regions = []
            y = 30
            for paragraph_id, paragraph in enumerate(paragraphs, 1):
                for line_id, line in enumerate(paragraph.splitlines(), 1):
                    box = [30, y, 550, y + 24]
                    ImageDraw.Draw(image).rectangle(box, fill="black")
                    shape = {"block": 1, "paragraph": paragraph_id, "line": line_id,
                             "ocr_bbox_px": box, "source_bbox_px": box}
                    regions += [{"kind": "line", **shape}, {"kind": "word", "text": line, "confidence": 93, **shape}]
                    y += 65
            image.save(root / page["raw_image"])
            write_json(root / "ocr" / f"{page_id}.json", {"page_id": page_id, "status": "recognized", "regions": regions})
        pages.append(page)
    write_json(root / "manifest.json", {"version": 1, "kind": "scan" if scan else "text", "pages": pages})
    assert _run(root, "align") == 0
    first = read_json(root / "layout/00001.json")
    roles = {line["id"]: "verse" for line in first["lines"] if line["text"].strip() in PAGE_ONE[4].splitlines()}
    write_json(root / "alignment.json", {"roles": roles,
               "printed_page_labels": {"00001": "৪২", "00002": "৪৩"}})
    assert _run(root, "align", "--join", "1:2") == 0
    sources = _read_lines(root / "segments.jsonl")
    assert len(sources) == len(ENGLISH)
    model, revision = TRANSLATORS["200m"]
    rows = [{key: source[key] for key in ("id", "page_ids", "source_sha256", "source_spans", "role", "paragraph_id")}
            | {"english": english, "status": "translated", "provenance": {"model_id": model, "revision": revision},
               "override_source_sha256": None, "model_output": {"english": english}} for source, english in zip(sources, ENGLISH, strict=True)]
    _write_lines(root / "translations.jsonl", rows)
    return sources, rows


def _answer(payload):
    source = payload["bengali"]
    english = payload["english"]
    if english == ENGLISH[0]:
        category, src, dst, revised = "negation", "আসেনি", "came", "did not come"
    elif english == ENGLISH[1]:
        category, src, dst, revised = "omission", "খাম বন্ধ করল", "", " and sealed the envelope"
    elif english == ENGLISH[2]:
        category, src, dst, revised = "addition", "বই পড়ল", " at noon", ""
    elif english == ENGLISH[3]:
        category, src, dst, revised = "speaker", "মা", "Father", "Mother"
    elif english == ENGLISH[4]:
        category, src, dst, revised = "structure", source, ", ", "\n"
    elif english == ENGLISH[5]:
        category, src, dst, revised = "omission", "বাইরে গেল", "", " and went outside"
    else:
        return {"id": payload["id"], "verdict": "pass", "findings": []}
    issue = {"category": category, "severity": "high", "source_quote": src, "target_quote": dst,
             "evidence": "Seeded synthetic error", "replacement": revised}
    if not dst:
        issue.update(target_start=len(english) - 1, target_end=len(english) - 1)
    return {"id": payload["id"], "verdict": "flag", "findings": [issue]}


@pytest.fixture
def substitute(monkeypatch):
    calls = []

    def check(batch):
        calls.append([entry["id"] for entry in batch])
        return [_answer(entry) for entry in batch]

    monkeypatch.setattr(verification, "BilingualJudge", lambda settings: SimpleNamespace(check=check))
    return calls


def _find(root):
    return _read_lines(root / "review/translation-issues.jsonl")


def _decision(root, issue, action, *options):
    return _run(root, "translation-review", "--issue", issue["id"], "--action", action, *options)


def test_seeded_errors_controls_cross_page_offsets_and_review_links(tmp_path, substitute, capsys):
    sources, rows = make_book(tmp_path, scan=True)
    (tmp_path / "review").mkdir()
    (tmp_path / "review/ocr.html").write_text("OCR control", encoding="utf-8")
    write_json(tmp_path / "review/ocr-status.json", {"pages": [{"page_id": page, "status": "verified", "open_issues": 0,
               "source_sha256": verification.text_hash((tmp_path / f"bn/{page}.txt").read_text())} for page in ("00001", "00002")], "joins": []})
    assert _run(tmp_path, "review") == 0
    assert _run(tmp_path, "verify-translation", "--batch-size", "3") == 0
    coverage = read_json(tmp_path / "review/translation-status.json")
    assert coverage["statistics"] == {"checked": 8, "flagged": 6, "uncertain": 0, "unverified": 0, "stale": 0, "extra": 0, "reused": 0}
    issues = _find(tmp_path)
    for source, category in zip(sources, CATEGORIES, strict=True):
        if category:
            assert any(issue["passage_id"] == source["id"] and issue["category"] == category for issue in issues)
    cross = next(issue for issue in issues if issue["passage_id"] == rows[5]["id"])
    assert {loc["printed_page_label"] for loc in cross["locations"]} == {"৪২", "৪৩"}
    assert {loc["page_id"] for loc in cross["locations"] if loc["contains_evidence"]} == {"00002"}
    assert cross["target_range"]["start"] == cross["target_range"]["end"] == len(ENGLISH[5]) - 1
    assert all(loc["source_bbox_px"] and loc["paragraph_line"] for loc in cross["locations"])
    assert all((tmp_path / "review" / loc["highlight"]).is_file() for loc in cross["locations"])
    report = tmp_path / "review/translation.html"
    assert 'aria-label="Insertion point"' in report.read_text(encoding="utf-8")
    assert _links_resolve(report)
    assert (tmp_path / "review/translation-issues.csv").read_text().count(cross["id"]) == 2
    assert PAGE_ONE[0] not in capsys.readouterr().out
    count = len(substitute)
    assert _run(tmp_path, "verify-translation") == 0
    assert len(substitute) == count


def _links_resolve(path):
    class Links(HTMLParser):
        links = []
        def handle_starttag(self, tag, attrs):
            self.links.extend(value for key, value in attrs if key in {"href", "src"})
    parser = Links()
    parser.feed(path.read_text(encoding="utf-8"))
    return all((path.parent / unquote(value.split("#", 1)[0])).exists() for value in parser.links)


def test_structural_audit_and_failed_batches_remain_visible(tmp_path, substitute, monkeypatch):
    sources, rows = make_book(tmp_path)
    extra = {**rows[0], "id": "extra-draft"}
    _write_lines(tmp_path / "translations.jsonl", [rows[2], rows[1], rows[2], rows[0], *rows[4:], extra])
    original = verification.BilingualJudge
    attempts = []

    def broken_once(batch):
        attempts.append(len(batch))
        if len(batch) > 1:
            return []
        return original(None).check(batch)

    monkeypatch.setattr(verification, "BilingualJudge", lambda _: SimpleNamespace(check=broken_once))
    assert _run(tmp_path, "verify-translation") == 1
    statuses = read_json(tmp_path / "review/translation-status.json")["passages"]
    assert statuses[2]["reason"] == "duplicate_translation"
    assert statuses[3]["reason"] == "missing_translation"
    assert len(attempts) > 1 and 1 in attempts
    assert {"reordered_passage", "duplicate_passage", "missing_passage", "extra_passage"} <= {i["category"] for i in _find(tmp_path)}


def test_manual_actions_preserve_original_model_and_recheck_neighbors(tmp_path, substitute, monkeypatch):
    sources, rows = make_book(tmp_path)
    raw = (tmp_path / "bn/00001.txt").read_bytes()
    assert _run(tmp_path, "verify-translation") == 0
    issue = next(issue for issue in _find(tmp_path) if issue["category"] == "negation")
    assert _decision(tmp_path, issue, "defer") == 0
    assert _decision(tmp_path, issue, "dismiss") == 0
    assert _decision(tmp_path, issue, "undo") == 0
    with monkeypatch.context() as patch:
        patch.setattr(bilingual_judge, "version", lambda _: "different-review-environment")
        assert _run(tmp_path, "review", "--phase", "translation") == 0
        assert read_json(tmp_path / "review/translation-status.json")["statistics"]["reused"] == 8
        assert _decision(tmp_path, issue, "accept") == 0
    changed = _read_lines(tmp_path / "translations.jsonl")
    assert changed[0]["english"] == "Mira did not come."
    assert changed[0]["model_output"] == rows[0]["model_output"]
    assert changed[1:] == rows[1:]
    assert (tmp_path / "bn/00001.txt").read_bytes() == raw
    assert _decision(tmp_path, issue, "accept") == 1
    previous_calls = len(substitute)
    assert _run(tmp_path, "verify-translation") == 0
    assert [identifier for call in substitute[previous_calls:] for identifier in call] == [row["id"] for row in sources[:2]]
    assert _decision(tmp_path, issue, "undo") == 0
    assert _read_lines(tmp_path / "translations.jsonl") == rows


def test_invalid_spans_and_unknown_subject_are_not_verified(tmp_path, monkeypatch):
    sources, rows = make_book(tmp_path)
    payload = {"id": sources[0]["id"], "bengali": sources[0]["text"], "english": rows[0]["english"]}
    invalid = _answer(payload)
    invalid["findings"][0].update(target_start=0, target_end=4)
    with pytest.raises(JudgeError, match="offsets"):
        validate_verdict(invalid, sources[0], rows[0], "signature", {})
    wrong = {"id": "other", "verdict": "pass", "findings": []}
    monkeypatch.setattr(verification, "BilingualJudge", lambda _: SimpleNamespace(check=lambda batch: [wrong for _ in batch]))
    assert _run(tmp_path, "verify-translation") == 1
    assert read_json(tmp_path / "review/translation-status.json")["statistics"]["checked"] == 0


def test_rejects_quantized_family_alias_in_doctor_and_at_startup(tmp_path, monkeypatch):
    repo = "local/ocr-quantized-alias"
    revision = "1" * 40
    cache = tmp_path / "hf-cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    write_json(cache / "models--local--ocr-quantized-alias" / "snapshots" / revision / "config.json",
               {"model_type": "qwen3_vl_moe", "quantization_config": {"bits": 4}})
    write_json(tmp_path / "models.json", {"translation_judge": {"model_id": repo, "revision": revision}})
    with pytest.raises(BookError, match="independent model families"):
        configured_models(tmp_path)
    assert cli.main(["doctor", "--book", str(tmp_path)]) == 1
    assert _run(tmp_path, "verify-translation") == 1


def test_rewriter_and_missing_judge_cannot_verify_passages(tmp_path, monkeypatch):
    _, rows = make_book(tmp_path)
    rows[0]["rewriter_provenance"] = {"model_id": "google/gemma-4-E4B-it", "revision": "9" * 40}
    rows[1]["provenance"] = {"model_id": OCR_MODEL[0], "revision": OCR_MODEL[1]}
    _write_lines(tmp_path / "translations.jsonl", rows)

    def unavailable(*args):
        raise JudgeError("missing_gemma_checkpoint")

    monkeypatch.setattr(verification, "BilingualJudge", unavailable)
    assert _run(tmp_path, "verify-translation") == 1
    report = read_json(tmp_path / "review/translation-status.json")
    assert report["statistics"]["unverified"] == 8
    assert report["passages"][0]["reason"] == report["passages"][1]["reason"] == "author_family_unresolved_or_conflicts_with_judge"
    assert report["passages"][2]["reason"] == "missing_gemma_checkpoint"


def test_documented_glossary_is_scoped_and_suspect_source_routes_to_ocr(tmp_path, monkeypatch):
    sources, _ = make_book(tmp_path)
    write_json(tmp_path / "translation-glossary.json", {"মীরা": "Mira", "অপ্রাসঙ্গিক": "irrelevant"})
    seen = []

    def check(batch):
        seen.extend(batch)
        return [{"id": item["id"], "verdict": "flag", "findings": [{
            "category": "source_suspect", "severity": "medium", "source_quote": "মীরা", "target_quote": "Mira",
            "evidence": "Inspect the Bengali name in the scan.", "replacement": "Mina",
        }]} if item["id"] == sources[0]["id"] else {"id": item["id"], "verdict": "pass", "findings": []}
                for item in batch]

    monkeypatch.setattr(verification, "BilingualJudge", lambda _: SimpleNamespace(check=check))
    assert _run(tmp_path, "verify-translation") == 1
    assert seen[0]["glossary"] == {"মীরা": "Mira"}
    assert seen[-1]["glossary"] == {}
    request = next(issue for issue in _find(tmp_path) if issue["category"] == "source_suspect")
    assert request["status"] == "pending_ocr" and request["replacement"] is None
    assert _decision(tmp_path, request, "accept") == 1
    outbound = _read_lines(tmp_path / "review/translation-ocr-requests.jsonl")
    assert outbound[0]["passage_id"] == sources[0]["id"] and outbound[0]["locations"][0]["page_id"] == "00001"


def test_recovery_preserves_draft_when_review_edit_interrupts(tmp_path, substitute, monkeypatch):
    _, rows = make_book(tmp_path)
    assert _run(tmp_path, "verify-translation") == 0
    issue = next(issue for issue in _find(tmp_path) if issue["category"] == "negation")

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(bilingual_state, "_write_draft_edit", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _decision(tmp_path, issue, "accept")
    assert _read_lines(tmp_path / "translations.jsonl") == rows
    assert _decision(tmp_path, issue, "undo") == 0
    assert _read_lines(tmp_path / "translations.jsonl") == rows


def test_ambiguous_target_quote_keeps_the_passage_without_an_auto_edit(tmp_path):
    sources, rows = make_book(tmp_path)
    target = {**rows[0], "english": "Mira came, then Rina came."}
    result = {"id": sources[0]["id"], "verdict": "flag", "findings": [{"category": "negation", "severity": "high",
              "source_quote": "আসেনি", "target_quote": "came", "evidence": "Negation missing", "replacement": "did not come"}]}
    _, issues = validate_verdict(result, sources[0], target, "signature", {})
    assert issues[0]["target_range"]["approximate"] and issues[0]["replacement"] is None


def test_exact_evidence_allows_a_human_replacement_without_a_model_suggestion(tmp_path, monkeypatch):
    make_book(tmp_path)

    def without_proposals(batch):
        answers = [_answer(entry) for entry in batch]
        for value in answers:
            for issue in value["findings"]:
                issue["replacement"] = None
        return answers

    monkeypatch.setattr(verification, "BilingualJudge", lambda _: SimpleNamespace(check=without_proposals))
    assert _run(tmp_path, "verify-translation") == 0
    issue = next(item for item in _find(tmp_path) if item["category"] == "negation")
    assert _decision(tmp_path, issue, "accept") == 1
    replacement = tmp_path / "rewrite.txt"
    replacement.write_text("never arrived\n", encoding="utf-8")
    assert _decision(tmp_path, issue, "edit", "--from-file", str(replacement)) == 0
    assert _read_lines(tmp_path / "translations.jsonl")[0]["english"] == "Mira never arrived."


def test_interrupted_batch_leaves_committed_checks_available_for_resume(tmp_path, substitute, monkeypatch):
    sources, _ = make_book(tmp_path)
    original = verification.BilingualJudge

    def interrupted(batch):
        if batch[0]["id"] == sources[4]["id"]:
            raise KeyboardInterrupt
        return original(None).check(batch)

    with monkeypatch.context() as patch:
        patch.setattr(verification, "BilingualJudge", lambda _: SimpleNamespace(check=interrupted))
        assert _run(tmp_path, "verify-translation", "--batch-size", "4") == 130
    report = read_json(tmp_path / "review/translation-status.json")
    assert report["statistics"]["checked"] == 4
    assert report["statistics"]["unverified"] == 4
    calls_before = len(substitute)
    assert _run(tmp_path, "verify-translation", "--batch-size", "4") == 0
    assert substitute[calls_before:] == [[item["id"] for item in sources[4:]]]


def test_neighbor_edit_invalidates_a_previously_proposed_replacement(tmp_path, substitute):
    _, rows = make_book(tmp_path)
    assert _run(tmp_path, "verify-translation") == 0
    proposal = next(item for item in _find(tmp_path) if item["category"] == "negation")
    rows[1]["english"] = "Rina wrote the letter and sealed the envelope."
    _write_lines(tmp_path / "translations.jsonl", rows)
    assert _decision(tmp_path, proposal, "accept") == 1
    assert _read_lines(tmp_path / "translations.jsonl")[0]["english"] == ENGLISH[0]


def test_bilingual_worker_partitions_merge_without_serial_recheck(tmp_path, substitute, monkeypatch):
    sources, _ = make_book(tmp_path)

    def dispatch(target, arguments, *, device, count):
        assert (device, count) == ("cuda", 2)
        for index in range(count):
            target(*arguments, index, count)

    monkeypatch.setattr(verification, "run_gpu_workers", dispatch)
    assert _run(tmp_path, "verify-translation", "--device", "cuda", "--workers", "2") == 0
    report = read_json(tmp_path / "review/translation-status.json")
    identifiers = [source["id"] for source in sources]
    assert substitute == [identifiers[::2], identifiers[1::2]]
    assert [row["id"] for row in report["passages"]] == identifiers
    assert report["statistics"]["reused"] == len(sources)
