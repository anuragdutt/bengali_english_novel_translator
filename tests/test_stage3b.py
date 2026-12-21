import json
from pathlib import Path

import pytest

from novel import cli
from novel.book import read_json, write_json
from novel.ocr_judge import JudgeError, parse_response

pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from novel import ocr_review, ocr_verification
from novel.ocr_evidence import Photo, View, agreement_signals, join_views, validate_comparison, views_for_page
from novel.translate import _ocr_review_state

PAGE_ONE = ("মীরা জানালা খুলল।", "বাইরে বৃষ্টি হল।", "কালি শুকিয়ে গেছে।")
PAGE_TWO = ("ঘরে আলো জ্বলল।", "তারপর সবাই চলে গেল।")
CLEAN = ("সকালটা ছিল শান্ত।",)


def make_fixture(root: Path, *, font: str | None = None, simple: bool = False):
    """Draw private synthetic scans and seed OCR/editing disagreement at known boxes."""
    (root / "pages").mkdir(parents=True)
    (root / "bn").mkdir()
    text_font = ImageFont.truetype(font, 34) if font else None
    sample = [(PAGE_ONE, "মিরা জানালা খুলল।\nবাইরে বৃষ্টি হল।\nকালি শুকিয়ে গেছে।\n")]
    if not simple:
        sample = [(PAGE_ONE, "মিরা জানালা খুলল।\nকালি শুকিয়ে গেছে।\nকালি শুকিয়ে গেছে।\n"),
                  (PAGE_TWO, "তারপর সবাই চলে গেল।\n\nঘরে আলো জ্বলল।\n"),
                  (CLEAN, "সকালটা ছিল শান্ত।\n"), (("কুয়াশায় পথ ঢাকল।",), "কুয়াশায় পথ ঢাকল।\n")]
    manifest = []
    for index, (source, edited) in enumerate(sample, 1):
        page_id = f"{index:05d}"
        size = (600, 340)
        scan = Image.new("RGB", size, "white")
        drawing = ImageDraw.Draw(scan)
        raw_regions = []
        for line_no, text in enumerate(source, 1):
            x, y = (98 if index == 2 and line_no == 1 else 44), 42 + 71 * (line_no - 1)
            if text_font:
                drawing.text((x, y), text, font=text_font, fill="#555" if index == 4 else "black", language="bn")
                raw_box = list(drawing.textbbox((x, y), text, font=text_font, language="bn"))
            else:
                raw_box = [x, y, x + 310, y + 30]
                drawing.rectangle(raw_box, fill="black")
            paragraph = line_no if index == 2 else 1
            line = line_no if index != 2 else 1
            base = {"block": 1, "paragraph": paragraph, "line": line,
                    "ocr_bbox_px": raw_box, "source_bbox_px": raw_box}
            raw_regions.append({"kind": "line", **base})
            raw_regions.append({"kind": "word", "confidence": 90, "text": text, **base})
        if index == 4:
            scan = scan.filter(ImageFilter.GaussianBlur(13))
        image = f"pages/{page_id}.png"
        scan.save(root / image)
        (root / "bn" / f"{page_id}.txt").write_text(edited, encoding="utf-8")
        write_json(root / "ocr" / f"{page_id}.json", {"page_id": page_id, "status": "recognized", "regions": raw_regions})
        manifest.append({"id": page_id, "scan_index": index, "ingest_status": "ready", "raw_image": image,
                         "ocr_image": image, "orientation": 1, "source_size_px": size, "ocr_size_px": size})
    write_json(root / "manifest.json", {"version": 1, "kind": "scan", "pages": manifest})
    args = ["align", "--book", str(root)]
    if not simple:
        args += ["--join", "1:2"]
    assert cli.main(args) == 0


def _issue(category, *locations, edit=None):
    return {"category": category, "severity": "medium", "locations": list(locations), "evidence": "Evidence in synthetic scan",
            "suggestion": "মীরা জানালা খুলল।" if edit else None, "edit": edit}


def _location(view="page", box=None, line=None):
    return {"view": view, "bbox": box or [60, 115, 600, 220], "line_id": line}


class FixtureJudge:
    calls: list = []

    def __init__(self, settings):
        pass

    def read(self, image):
        self.calls.append(("read", image.size))
        return {"status": "readable", "lines": [{"text": "মীরা জানালা খুলল।", "bbox": [65, 115, 590, 220]}]}

    def compare(self, images, evidence):
        views = evidence["views"]
        assert all(view["reading"]["lines"] and "layout" in view and "aligned" in view for view in views)
        self.calls.append(("compare", tuple(view["page_id"] for view in views)))
        first = views[0]
        if len(views) == 2:
            findings = [_issue("join", _location("left"), _location("right"))]
        elif first["page_id"] == "00001":
            anchor = next(line for line in first["layout"] if line["line_id"] == "00001-l1")
            edit = {"op": "replace", "line_id": "00001-l1", "replacement": "মীরা জানালা খুলল।"} if anchor["corrected"] else None
            findings = [_issue("vowel_mark", _location(line="00001-l1"), edit=edit)]
            if any(line["corrected"] is None and line["raw_ocr"] == PAGE_ONE[1] for line in first["layout"]):
                findings.extend([_issue("missing_line", _location(box=[55, 330, 650, 430])),
                                 _issue("duplicate_line", _location(box=[55, 540, 650, 635]))])
        elif first["page_id"] == "00002":
            findings = [_issue("reading_order", _location()), _issue("indentation", _location(box=[100, 110, 660, 225]))]
        elif first["page_id"] == "00004":
            return {"verdict": "uncertain", "findings": []}
        else:
            findings = []
        return {"verdict": "flag" if findings else "pass", "findings": findings}


def _verify(root, scope="changed"):
    return cli.main(["verify-ocr", "--book", str(root), "--scope", scope])


def _issues(root):
    return [json.loads(line) for line in (root / "review/issues.jsonl").read_text(encoding="utf-8").splitlines()]


def _decide(root, issue, action, *extra):
    return cli.main(["ocr-review", "--book", str(root), "--issue", issue, "--action", action, *extra])


@pytest.fixture
def substitute(monkeypatch):
    FixtureJudge.calls = []
    monkeypatch.setattr(ocr_verification, "VisualJudge", FixtureJudge)
    return FixtureJudge.calls


def test_seeded_issues_full_control_join_and_unreadable(tmp_path, substitute, capsys):
    make_fixture(tmp_path)
    assert _verify(tmp_path) == 1
    report = read_json(tmp_path / "review/ocr-status.json")
    assert [page["status"] for page in report["pages"]] == ["flagged", "flagged", "verified", "unverified"]
    assert report["joins"][0]["status"] == "flagged"
    assert {issue["category"] for issue in _issues(tmp_path)} == {
        "vowel_mark", "missing_line", "duplicate_line", "reading_order", "indentation", "join",
    }
    missing = next(issue for issue in _issues(tmp_path) if issue["category"] == "missing_line")["locations"][0]
    assert missing["physical_line"] is None and missing["nearby_anchors"]
    assert missing["source_bbox_px"] == [33, 112.2, 390, 146.2]
    join = next(issue for issue in _issues(tmp_path) if issue["category"] == "join")
    assert {location["page_id"] for location in join["locations"]} == {"00001", "00002"}
    for location in join["locations"]:
        assert (tmp_path / "review" / location["highlight"]).is_file()
    out = capsys.readouterr().out
    assert "3 checked, 2 flagged, 1 unverified" in out and "Scan 4 unverified" in out
    assert PAGE_ONE[0] not in out
    html = (tmp_path / "review/ocr.html").read_text(encoding="utf-8")
    assert 'data-field="severity"' in html and 'data-field="category"' in html and 'data-field="status"' in html
    assert f'id="issue-{join["id"]}"' in html
    assert (tmp_path / "review/issues.csv").read_text(encoding="utf-8").count(join["id"]) == 2
    lengths = len(substitute)
    assert _verify(tmp_path) == 1
    assert substitute[lengths:] == [("compare", ("00004",))]


def test_human_decisions_edit_undo_and_stale_files(tmp_path, substitute):
    make_fixture(tmp_path, simple=True)
    assert _verify(tmp_path) == 0
    issue = _issues(tmp_path)[0]["id"]
    source = tmp_path / "bn/00001.txt"
    original = source.read_bytes()
    raw_ocr = (tmp_path / "ocr/00001.json").read_bytes()
    assert _decide(tmp_path, issue, "dismiss") == 0
    assert _issues(tmp_path)[0]["status"] == "dismissed"
    assert _decide(tmp_path, issue, "undo") == 0
    assert _issues(tmp_path)[0]["status"] == "open"
    assert _decide(tmp_path, issue, "defer") == 0
    assert _issues(tmp_path)[0]["status"] == "deferred"
    assert _decide(tmp_path, issue, "accept") == 0
    assert source.read_text(encoding="utf-8").startswith(PAGE_ONE[0])
    assert read_json(tmp_path / "review/ocr-status.json")["pages"][0]["status"] == "unverified"
    assert _issues(tmp_path)[0]["status"] == "needs_recheck"
    assert _decide(tmp_path, issue, "undo") == 0
    assert source.read_bytes() == original
    assert (tmp_path / "ocr/00001.json").read_bytes() == raw_ocr
    replacement = tmp_path / "replacement.txt"
    replacement.write_text("মীরা দরজা খুলল।\n", encoding="utf-8")
    assert _decide(tmp_path, issue, "edit", "--from-file", str(replacement)) == 0
    assert source.read_text(encoding="utf-8").startswith("মীরা দরজা খুলল।\n")
    assert _decide(tmp_path, issue, "undo") == 0
    source.write_bytes(original + "নতুন লাইন।\n".encode())
    assert _decide(tmp_path, issue, "accept") == 1


def test_interrupted_decision_is_recovered_and_can_be_undone(tmp_path, substitute, monkeypatch):
    make_fixture(tmp_path, simple=True)
    assert _verify(tmp_path) == 0
    issue = _issues(tmp_path)[0]["id"]
    path = tmp_path / "bn/00001.txt"
    before = path.read_bytes()

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ocr_review, "_apply_delta", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _decide(tmp_path, issue, "accept")
    assert path.read_bytes() == before
    assert _decide(tmp_path, issue, "undo") == 0
    assert path.read_bytes() == before
    assert [event["action"] for event in _issues(tmp_path)[0]["decision_history"]] == ["accept", "undo"]


def test_interrupted_visual_run_publishes_partial_coverage_and_resumes(tmp_path, substitute, monkeypatch):
    make_fixture(tmp_path)
    compare = FixtureJudge.compare

    def interrupt_second(self, images, evidence):
        if evidence["views"][0]["page_id"] == "00002":
            raise KeyboardInterrupt
        return compare(self, images, evidence)

    with monkeypatch.context() as patch:
        patch.setattr(FixtureJudge, "compare", interrupt_second)
        assert _verify(tmp_path) == 130
    report = read_json(tmp_path / "review/ocr-status.json")
    assert [row["status"] for row in report["pages"]] == ["flagged", "unverified", "unverified", "unverified"]
    assert report["pages"][1]["reason"] == "interrupted"
    calls = len(substitute)
    assert _verify(tmp_path) == 1
    assert ("compare", ("00001",)) not in substitute[calls:]
    assert ("compare", ("00002",)) in substitute[calls:]


def test_changed_source_reopens_reviewed_issue_and_reuses_independent_read(tmp_path, substitute):
    make_fixture(tmp_path, simple=True)
    assert _verify(tmp_path) == 0
    issue_id = _issues(tmp_path)[0]["id"]
    assert _decide(tmp_path, issue_id, "dismiss") == 0
    path = tmp_path / "bn/00001.txt"
    path.write_bytes(path.read_bytes() + "আর একটি বাক্য।\n".encode())
    assert cli.main(["align", "--book", str(tmp_path)]) == 0
    starts = len(substitute)
    assert _verify(tmp_path) == 0
    assert substitute[starts:] == [("compare", ("00001",))]
    issue = _issues(tmp_path)[0]
    assert issue["id"] == issue_id and issue["status"] == "stale"


def test_draft_translation_carries_open_and_stale_visual_warnings(tmp_path, substitute):
    make_fixture(tmp_path, simple=True)
    assert _verify(tmp_path) == 0
    assert _ocr_review_state(tmp_path)["00001"] == {"page_id": "00001", "status": "flagged", "open_issues": 1}
    file = tmp_path / "bn/00001.txt"
    file.write_bytes(file.read_bytes() + "নতুন লাইন।\n".encode())
    assert _ocr_review_state(tmp_path)["00001"]["status"] == "unverified"
    assert _verify(tmp_path) == 1
    assert _issues(tmp_path)[0]["status"] == "stale"


def test_malformed_output_and_missing_judge_are_unverified(tmp_path, substitute, monkeypatch):
    make_fixture(tmp_path, simple=True)

    def invalid(*args):
        return {"verdict": "flag", "findings": [_issue("spelling", _location(box=[0, 0, 1001, 20]))]}

    with monkeypatch.context() as patch:
        patch.setattr(FixtureJudge, "compare", invalid)
        assert _verify(tmp_path) == 1
        assert read_json(tmp_path / "review/ocr-status.json")["pages"][0]["reason"] == "invalid_visual_box"
    assert _verify(tmp_path) == 0

    def unavailable(*args):
        raise JudgeError("missing_checkpoint")

    monkeypatch.setattr(ocr_verification, "VisualJudge", unavailable)
    assert _verify(tmp_path, "all") == 1
    assert read_json(tmp_path / "review/ocr-status.json")["pages"][0]["reason"] == "missing_checkpoint"
    assert _issues(tmp_path)[0]["status"] == "stale"


def test_text_only_inputs_are_reported_as_skipped(tmp_path, monkeypatch):
    write_json(tmp_path / "manifest.json", {"version": 1, "kind": "text", "pages": [{"id": "00001", "scan_index": 1}]})
    monkeypatch.setattr(ocr_verification, "VisualJudge", lambda _: pytest.fail("text-only input attempted model load"))
    assert _verify(tmp_path) == 0
    assert read_json(tmp_path / "review/ocr-status.json")["pages"][0]["status"] == "skipped"


def test_blank_visual_reading_with_corrected_text_cannot_pass(tmp_path, substitute, monkeypatch):
    make_fixture(tmp_path, simple=True)
    monkeypatch.setattr(FixtureJudge, "read", lambda *args: {"status": "blank", "lines": []})
    assert _verify(tmp_path) == 1
    assert read_json(tmp_path / "review/ocr-status.json")["pages"][0]["reason"] == "independent_blank_conflicts_with_transcription"
    assert _issues(tmp_path)[0]["category"] == "unreadable"
    assert substitute == []


def test_independent_agreement_flags_vowel_omission_and_duplicate():
    normalized = [[70, 125, 520, 220], [70, 330, 520, 425], [70, 540, 520, 635]]
    layout = [{"line_id": f"line-{index}", "bbox": box, "raw_ocr": raw, "corrected": corrected}
              for index, (box, raw, corrected) in enumerate(zip(normalized, PAGE_ONE,
                  ("মিরা জানালা খুলল।", None, PAGE_ONE[2]), strict=True))]
    layout.append({"line_id": "duplicated", "bbox": None, "raw_ocr": None, "corrected": PAGE_ONE[2]})
    signals, agreement = agreement_signals({"id": "page", "layout": layout, "reading": {"status": "readable", "lines": [
        {"text": text, "bbox": box} for text, box in zip(PAGE_ONE, normalized, strict=True)
    ]}})
    assert len(agreement) == 3
    assert [issue["category"] for issue in signals] == ["vowel_mark", "missing_line", "duplicate_line"]
    assert signals[0]["edit"]["replacement"] == PAGE_ONE[0]


def test_rotated_scan_coordinates_and_overlapping_tiles(tmp_path):
    photo = Photo(tmp_path, {"page_id": "00001"}, "pages/00001.png", "sha", (800, 600), (600, 800), 6, True)
    full, *tiles = views_for_page(photo, 512)
    assert full.bounds == (0, 0, 800, 600)
    assert tiles[0].bounds == (0, 0, 512, 512) and tiles[-1].bounds[2:] == photo.size
    assert tiles[1].bounds[0] < tiles[0].bounds[2]
    view = View("page", photo, (0, 0, 800, 600))
    assert photo.to_source(view.from_normalized([100, 200, 300, 400])) == [120, 560, 240, 720]


def test_join_crops_include_text_above_and_below_large_margins(tmp_path):
    def photo(page, box):
        layout = {"page_id": page, "ocr_lines": [{"text": "কথা", "source_bbox_px": box}]}
        return Photo(tmp_path, layout, "pages/scan.png", "sha", (600, 1000), (600, 1000), 1, False)

    left, right = join_views(photo("00001", [20, 500, 250, 535]), photo("00002", [20, 420, 250, 460]), 512)
    assert left.bounds == (0, 484, 600, 1000)
    assert right.bounds == (0, 0, 600, 476)


def test_rejects_unstructured_and_wrong_page_output(tmp_path):
    with pytest.raises(JudgeError, match="invalid_model_json"):
        parse_response('Here is {"status":"readable"}')
    assert parse_response('```json\n{"status":"blank"}\n```') == {"status": "blank"}
    photo = Photo(tmp_path, {"page_id": "00001", "ocr_lines": [], "lines": []}, "pages/00001.png", "sha", (100, 100),
                  (100, 100), 1, False)
    location = {**_location(), "page_id": "00099"}
    with pytest.raises(JudgeError, match="unknown_visual_page"):
        validate_comparison({"verdict": "flag", "findings": [_issue("spelling", location)]},
                            [View("page", photo, (0, 0, 100, 100))], [{"layout": []}], {})


def test_ocr_worker_partitions_keep_cross_worker_join_and_merge_once(tmp_path, substitute, monkeypatch):
    make_fixture(tmp_path)

    def dispatch(target, arguments, *, device, count):
        assert (device, count) == ("cuda", 2)
        for index in range(count):
            target(*arguments, index, count)

    monkeypatch.setattr(ocr_verification, "run_gpu_workers", dispatch)
    assert cli.main(["verify-ocr", "--book", str(tmp_path), "--device", "cuda", "--workers", "2"]) == 1
    report = read_json(tmp_path / "review/ocr-status.json")
    assert [row["status"] for row in report["pages"]] == ["flagged", "flagged", "verified", "unverified"]
    assert report["joins"][0]["status"] == "flagged"
    assert report["statistics"]["cached_checks"] == 5
    assert sum(kind == "compare" for kind, _ in substitute) == 5


def test_capped_independent_read_preserves_visual_findings_without_marking_page_verified(tmp_path, substitute, monkeypatch):
    make_fixture(tmp_path, simple=True)

    def cap(*args):
        raise JudgeError("model_output_token_cap")

    def compare(self, images, evidence):
        assert evidence["views"][0]["reading"]["status"] == "unavailable"
        return {"verdict": "flag", "findings": [_issue("spelling", _location(line="00001-l1"))]}

    monkeypatch.setattr(FixtureJudge, "read", cap)
    monkeypatch.setattr(FixtureJudge, "compare", compare)
    assert _verify(tmp_path) == 1
    report = read_json(tmp_path / "review/ocr-status.json")
    assert report["pages"][0]["status"] == "unverified"
    assert report["pages"][0]["reason"] == "independent_reading_model_output_token_cap"
    assert [row["category"] for row in _issues(tmp_path)] == ["spelling"]


def test_visual_batch_dispatch_keeps_responses_with_their_requests(monkeypatch):
    from threading import Barrier
    from types import SimpleNamespace

    from novel import visual_batch

    calls, results = [], {}
    ready = Barrier(2)

    def generate_batch(requests):
        calls.append([prompt for _, prompt in requests])
        if len(requests) > 1:
            raise JudgeError("synthetic_batch_error")
        return [{"prompt": requests[0][1]}]

    def task(proxy, index):
        prompt = f"synthetic-{index}"
        ready.wait()
        results[index] = proxy._generate([], prompt)

    monkeypatch.setattr(visual_batch, "VisualJudge", lambda _: SimpleNamespace(generate_batch=generate_batch))
    visual_batch.run_visual_batches(ocr_verification.JudgeSettings(), 2, task)
    assert results == {0: {"prompt": "synthetic-0"}, 1: {"prompt": "synthetic-1"}}
    assert any(len(batch) == 2 for batch in calls)
