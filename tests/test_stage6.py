import json
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from novel import cli, export, translate, translation_verification
from novel.book import read_json, text_hash, write_json
from novel.translation_model import TranslationResult
from test_stage4b import make_book


def _run(root, command, *args):
    return cli.main([command, "--book", str(root), *args])


class Document(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = {}
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids[attrs["id"]] = (tag, attrs)
        self.links.extend(value for key, value in attributes if key in {"href", "src"})


def _assert_links(path):
    for link in Document(path).links:
        target, _, anchor = link.partition("#")
        target_path = path.parent / unquote(target) if target else path
        assert target_path.is_file(), link
        if anchor:
            assert unquote(anchor) in Document(target_path).ids, link


def _rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_rows(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _ban_inference(*args, **kwargs):
    pytest.fail("The export attempted model inference.")


def test_export_preserves_cross_page_anchors_scan_positions_and_queues(tmp_path, monkeypatch, capsys):
    sources, _ = make_book(tmp_path, scan=True)
    cross = next(source for source in sources if len(source["page_ids"]) > 1)
    first, last = cross["source_spans"]
    write_json(tmp_path / "review" / "ocr-status.json", {"pages": [
        {"page_id": "00001", "status": "flagged",
         "source_sha256": text_hash((tmp_path / "bn/00001.txt").read_text())}
    ]})
    _write_rows(tmp_path / "review" / "issues.jsonl", [{"id": "visual", "status": "open", "category": "spelling",
                "locations": [first], "evidence": "<img src=outside>"}])
    _write_rows(tmp_path / "review" / "translation-issues.jsonl", [{"id": "bilingual", "status": "deferred",
                "category": "omission", "passage_id": cross["id"], "evidence": "Omitted the final action.",
                "locations": [{**first, "contains_evidence": False}, {**last, "contains_evidence": True}]}])
    monkeypatch.setattr(translation_verification, "BilingualJudge", _ban_inference)
    monkeypatch.setattr(translate, "load_backend", _ban_inference)

    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert _run(tmp_path, "export") == 0
    assert {path: path.read_bytes() for path in before} == before
    output = tmp_path / "exports"
    reader, layout = output / "review.html", output / "bengali-layout.html"
    _assert_links(reader)
    _assert_links(layout)
    reader_html = reader.read_text()
    assert f'#line-{first["line_id"]}' in reader_html
    assert f'#line-{last["line_id"]}' in reader_html
    assert "&lt;img src=outside&gt;" in reader_html
    assert "scan-overlay" in Document(layout).ids
    assert "finding-ocr-visual-0" in Document(layout).ids
    assert "finding-translation-bilingual-1" in Document(layout).ids
    assert "finding-translation-bilingual-0" not in Document(layout).ids
    css = Document(layout).ids[f'line-{first["line_id"]}'][1]["style"]
    assert "left:30px" in css and f'top:{first["source_bbox_px"][1]:g}px' in css
    expected_layout = b"\f".join((tmp_path / f"bn/{page}.txt").read_bytes() for page in ("00001", "00002"))
    assert (output / "bengali-layout.txt").read_bytes() == expected_layout
    report = read_json(output / "unresolved.json")
    cross_record = next(row for row in report["passages"] if row["id"] == cross["id"])
    assert cross_record["ocr_issues"] == ["visual"] and cross_record["translation_issues"] == ["bilingual"]
    assert "Omitted the final action" not in capsys.readouterr().out


def test_exports_chapters_repeated_dialogue_emphasis_and_missing_drafts(tmp_path):
    book = tmp_path / "book"
    original = tmp_path / "story.txt"
    original.write_text("অধ্যায় ১\n\n—যাব?\n\n—যাব?\n\nনদীতে ঢেউ\nআকাশে মেঘ\fঅধ্যায় ২\n\nপথ শেষ।")
    assert _run(book, "ingest", str(original)) == 0
    assert _run(book, "align") == 0
    layout = read_json(book / "layout/00001.json")
    verse = {line["id"]: "verse" for line in layout["lines"] if line["text"].strip() in {"নদীতে ঢেউ", "আকাশে মেঘ"}}
    write_json(book / "alignment.json", {"roles": verse})
    assert _run(book, "align") == 0
    sources = _rows(book / "segments.jsonl")
    english = ["Chapter One", "Shall we go?", "Shall we go?", "Waves on the river\nClouds in the sky", "Chapter Two"]
    rows = [{**source, "english": draft, "status": "translated"} for source, draft in zip(sources, english)]
    _write_rows(book / "translations.jsonl", rows)
    write_json(book / "english-emphasis.json", {rows[0]["id"]: {"english_sha256": text_hash(english[0]),
               "ranges": [{"start": 0, "end": len(english[0]), "italic": True}]}})
    assert _run(book, "export") == 0
    output = book / "exports"
    result = (output / "english.txt").read_text()
    assert result.count("Shall we go?") == 2
    assert result.index("Chapter One") < result.index("Waves on the river\nClouds in the sky") < result.index("Chapter Two")
    assert "[Translation pending]" in result
    assert (output / "bengali-layout.txt").read_bytes() == original.read_bytes()
    markup = (output / "review.html").read_text()
    assert "<em>Chapter One</em>" in markup
    assert 'class="read verse"' in markup
    sections = [attributes["id"] for tag, attributes in Document(output / "review.html").ids.values()
                if tag == "section" and attributes.get("class") == "paragraph"]
    assert sections == list(dict.fromkeys(f"section-{row['paragraph_id']}" for row in sources))
    _assert_links(output / "review.html")


def test_source_emphasis_is_preserved_when_it_covers_the_whole_translation(tmp_path):
    sources, drafts = make_book(tmp_path, scan=True)
    record_path = tmp_path / "ocr/00001.json"
    record = read_json(record_path)
    bounds = " ".join(map(str, sources[0]["source_spans"][0]["source_bbox_px"]))
    record["raw_hocr"] = f'<strong><span class="ocrx_word" title="bbox {bounds}">word</span></strong>'
    write_json(record_path, record)
    assert _run(tmp_path, "align") == 0
    assert _run(tmp_path, "export", "--formats", "html") == 0
    output = tmp_path / "exports"
    assert f'<strong>{sources[0]["text"]}</strong>' in (output / "bengali-layout.html").read_text()
    assert f'<strong>{drafts[0]["english"]}</strong>' in (output / "review.html").read_text()


def test_override_is_exported_immediately_and_stales_verified_neighbors(tmp_path, monkeypatch):
    sources, rows = make_book(tmp_path)
    substitute = SimpleNamespace(check=lambda batch: [
        {"id": row["id"], "verdict": "pass", "findings": []} for row in batch
    ])
    monkeypatch.setattr(translation_verification, "BilingualJudge", lambda _: substitute)
    assert _run(tmp_path, "verify-translation") == 0
    edit = tmp_path / "replacement.txt"
    edit.write_text("Mira never arrived.", encoding="utf-8")
    assert _run(tmp_path, "override-translation", "--passage", sources[0]["id"], "--from-file", str(edit)) == 0
    monkeypatch.setattr(translation_verification, "BilingualJudge", _ban_inference)
    monkeypatch.setattr(translate, "load_backend", _ban_inference)
    assert _run(tmp_path, "export") == 0
    assert _rows(tmp_path / "translations.jsonl") == rows
    output = tmp_path / "exports"
    assert "Mira never arrived." in (output / "english.txt").read_text()
    report = read_json(output / "unresolved.json")
    assert [report["translation"][row["id"]]["status"] for row in sources[:3]] == ["stale", "stale", "verified"]
    assert report["passages"][0]["draft_status"] == "manual"

    text = tmp_path / "bn/00001.txt"
    text.write_text(text.read_text().replace("মীরা আসেনি", "মীরা আসেননি"))
    assert _run(tmp_path, "align") == 0
    assert _run(tmp_path, "export") == 0
    assert "[Stale manual translation] Mira never arrived." in (output / "english.txt").read_text()
    states = read_json(output / "unresolved.json")
    assert states["passages"][0]["draft_status"] == "stale_manual"


def test_manual_override_survives_cached_translation_regeneration(tmp_path, monkeypatch):
    sources, _ = make_book(tmp_path)
    monkeypatch.setattr(translate, "load_backend", lambda *args, **kwargs: SimpleNamespace(
        translate=lambda pairs, batch_size: [TranslationResult("First draft.", 2, 3, 1, False) for _ in pairs]
    ))
    assert _run(tmp_path, "translate", "--model", "200m") == 0
    replacement = tmp_path / "edit.txt"
    replacement.write_text("Corrected English.")
    assert _run(tmp_path, "override-translation", "--passage", sources[0]["id"], "--from-file", str(replacement)) == 0
    monkeypatch.setattr(translate, "load_backend", _ban_inference)
    assert _run(tmp_path, "translate", "--model", "200m") == 0
    assert _run(tmp_path, "export", "--formats", "txt") == 0
    assert (tmp_path / "exports/english.txt").read_text().startswith("Corrected English.")
    assert not (tmp_path / "exports/review.html").exists()


def test_failed_and_duplicate_outputs_are_explicit(tmp_path):
    sources, rows = make_book(tmp_path)
    rows[0].update(status="failed", english=None, error="empty_translation")
    rows.insert(2, {**rows[1], "english": "Conflicting draft."})
    _write_rows(tmp_path / "translations.jsonl", rows)
    assert _run(tmp_path, "export", "--formats", "txt") == 0
    contents = (tmp_path / "exports/english.txt").read_text()
    assert contents.startswith("[Translation failed]\n\n[Duplicate English drafts]")
    report = read_json(tmp_path / "exports/unresolved.json")
    assert report["passages"][0]["draft_error"] == "empty_translation"
    assert report["passages"][1]["id"] == sources[1]["id"]


def test_interrupted_export_keeps_existing_publication(tmp_path, monkeypatch):
    make_book(tmp_path)
    assert _run(tmp_path, "export") == 0
    output = tmp_path / "exports"
    original = {path: path.read_bytes() for path in output.iterdir()}
    staged_file = export.staged_file

    def interrupt(path):
        if path.name == "bengali-layout.html":
            raise KeyboardInterrupt
        return staged_file(path)

    monkeypatch.setattr(export, "staged_file", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, "export")
    assert original == {path: path.read_bytes() for path in output.iterdir()}


def test_status_before_alignment_and_unknown_format(tmp_path, capsys):
    original = tmp_path / "story.txt"
    original.write_text("গল্প।")
    book = tmp_path / "book"
    assert _run(book, "ingest", str(original)) == 0
    assert _run(book, "status") == 0
    assert "Alignment has not run." in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        _run(book, "export", "--formats", "mobi")
    assert error.value.code == 2
