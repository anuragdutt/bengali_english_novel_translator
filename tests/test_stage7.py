import json
import shutil
import sqlite3
import subprocess
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZIP_STORED, ZipFile

import pytest

from novel import cli, ebook, literary, translate, translation_verification
from novel.book import read_json, write_json
from novel.ocr_judge import JudgeError
from novel.translation_model import TranslationResult
from test_stage4b import make_book


def _run(root, command, *args):
    return cli.main([command, "--book", str(root), *args])


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def reading_book(tmp_path):
    root = tmp_path / "book"
    story = tmp_path / "chapters.txt"
    story.write_text("অধ্যায় ১\n\nমীরা জানালা খুলল। তিন দিন পরে ডাকপিয়ন চিঠি আনল।\n\n"
                     "যুক্তাক্ষরগুলো রাখা হয়েছে।\fঅধ্যায় ২\n\n—তুমি যাবে?\n\n—তুমি যাবে?\n", encoding="utf-8")
    assert _run(root, "ingest", str(story)) == 0
    assert _run(root, "align") == 0
    return root


def test_epub_embeds_bengali_fonts_and_links_chapters(reading_book, monkeypatch):
    monkeypatch.setattr(ebook, "_embedded_fonts", lambda _: (
        {"bengali-regular.ttf": b"synthetic regular", "bengali-bold.ttf": b"synthetic bold"}, "Synthetic license"
    ))
    assert _run(reading_book, "export", "--formats", "epub", "--title", "A & B") == 0
    root = reading_book / "exports"
    ns = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/",
          "h": "http://www.w3.org/1999/xhtml"}
    with ZipFile(root / "bengali.epub") as archive:
        entry = archive.infolist()[0]
        assert (entry.filename, entry.compress_type, archive.read(entry)) == ("mimetype", ZIP_STORED, b"application/epub+zip")
        package = ElementTree.fromstring(archive.read("EPUB/book.opf"))
        assert package.findtext("opf:metadata/dc:title", namespaces=ns) == "A & B"
        assert package.findtext("opf:metadata/dc:language", namespaces=ns) == "bn"
        ids = [item.attrib["idref"] for item in package.findall("opf:spine/opf:itemref", ns)]
        lookup = {item.attrib["id"]: item.attrib["href"] for item in package.findall("opf:manifest/opf:item", ns)}
        names = [lookup[item] for item in ids]
        assert names == ["chapter-1.xhtml", "chapter-2.xhtml"]
        nav = ElementTree.fromstring(archive.read("EPUB/nav.xhtml"))
        assert [a.attrib["href"] for a in nav.findall(".//h:a", ns)] == names
        assert "Noto Serif Bengali" in archive.read("EPUB/reading.css").decode()
        assert archive.read("EPUB/fonts/bengali-regular.ttf") == b"synthetic regular"
        assert b"Synthetic license" in archive.read("EPUB/font-license.xhtml")
        chapter = ElementTree.fromstring(archive.read("EPUB/chapter-2.xhtml"))
        assert "".join(chapter.itertext()).count("—তুমি যাবে?") == 2
        assert not any(":" in name for name in archive.namelist())
    with ZipFile(root / "english.epub") as archive:
        assert b"Translation pending" in archive.read("EPUB/chapter-1.xhtml")


def test_pdf_extracts_bengali_in_logical_order_and_separates_chapters(reading_book):
    pytest.importorskip("weasyprint")
    if not shutil.which("pdftotext") or not shutil.which("pdffonts") or not ebook.FONT_HOME.is_dir():
        pytest.skip("Bengali PDF verification needs Poppler and Noto Bengali")
    assert _run(reading_book, "export", "--formats", "pdf") == 0
    path = reading_book / "exports" / "bengali.pdf"
    extracted = subprocess.check_output(["pdftotext", str(path), "-"], encoding="utf-8")
    assert "মীরা জানালা খুলল।" in extracted
    assert "তিন দিন পরে ডাকপিয়ন চিঠি আনল।" in " ".join(extracted.split())
    assert "যুক্তাক্ষরগুলো রাখা হয়েছে।" in extracted
    assert extracted.count("—তুমি যাবে?") == 2
    assert extracted.index("অধ্যায় ১") < extracted.index("\f") < extracted.index("অধ্যায় ২")
    fonts = subprocess.check_output(["pdffonts", str(path)], encoding="utf-8")
    assert any("Noto-Serif-Bengali" in line and "yes yes yes" in line for line in fonts.splitlines())


def test_address_register_keeps_distinct_forms_and_word_boundaries():
    forms = literary.address_forms("‘আপনি’ আসুন, তুমি এসো, আর তুই আয়। আপনারা, তোমরা, তোদের। অতুই।")
    assert forms == [
        {"form": "আপনি", "register": "respectful"}, {"form": "তুমি", "register": "familiar"},
        {"form": "তুই", "register": "intimate_or_pointed"}, {"form": "আপনারা", "register": "respectful"},
        {"form": "তোমরা", "register": "familiar"},
    ]


def _editor(monkeypatch, seen):
    def propose(payload):
        seen.append(payload)
        return {"id": "passage", "english": "Mira never arrived.", "reason": "Preserves the negation in the source."}
    monkeypatch.setattr(literary, "LiteraryModel", lambda _: SimpleNamespace(
        propose_many=lambda payloads: [propose(payload) for payload in payloads]
    ))


def test_selective_proposals_reuse_work_and_compare_matched_modes(tmp_path, monkeypatch):
    sources, _ = make_book(tmp_path)
    identifier = sources[0]["id"]
    write_json(tmp_path / "translation-glossary.json", {"মীরা": "Mira", "রিনা": "Rina"})
    seen = []
    _editor(monkeypatch, seen)
    original = (tmp_path / "translations.jsonl").read_bytes()
    assert _run(tmp_path, "refine", "--passage", identifier, "--no-context", "--no-glossary") == 0
    assert _run(tmp_path, "refine", "--passage", identifier) == 0
    assert _run(tmp_path, "refine", "--passage", identifier) == 0
    assert len(seen) == 2 and seen[0]["neighbors"] == [] and seen[0]["glossary"] == {}
    assert seen[1]["neighbors"] and seen[1]["glossary"] == {"মীরা": "Mira"}
    assert seen[1]["missing_approved_english"] == []
    assert (tmp_path / "translations.jsonl").read_bytes() == original
    rows = _rows(tmp_path / "review/literary-proposals.jsonl")
    assert len(rows) == 2 and all(row["passage_id"] == identifier for row in rows)
    assert "Mira came." in (tmp_path / "review/literary.html").read_text()
    baseline = tmp_path / "rubric.json"
    write_json(baseline, {"version": 1, "passages": {identifier: {
        "original_sha256": rows[0]["original_sha256"],
        "checks": [{"category": "fidelity", "require_any": ["never arrived"]},
                   {"category": "fidelity", "forbid_any": ["never arrived"]}],
    }}})
    assert _run(tmp_path, "refinement-benchmark", "--reference", str(baseline)) == 0
    report = read_json(tmp_path / "review/literary-evaluation.json")
    assert len(report["variants"]) == 2
    assert all(item["evaluated"] == item["totals"]["improvements"] == item["totals"]["regressions"] == 1
               for item in report["variants"])


def test_stale_neighbor_blocks_acceptance_and_clean_proposal_can_be_undone(tmp_path, monkeypatch):
    sources, original = make_book(tmp_path)
    identifier = sources[0]["id"]
    seen = []
    _editor(monkeypatch, seen)
    assert _run(tmp_path, "refine", "--passage", identifier) == 0
    review = tmp_path / "review/literary-proposals.jsonl"
    previous = _rows(review)[0]["id"]
    changed = tmp_path / "neighbor.txt"
    changed.write_text("Rina drafted and sealed the letter.")
    assert _run(tmp_path, "override-translation", "--passage", sources[1]["id"], "--from-file", str(changed)) == 0
    assert _run(tmp_path, "refinement-review", "--proposal", previous, "--action", "accept") == 1
    assert _run(tmp_path, "refine", "--passage", identifier, "--no-context") == 0
    proposal = _rows(review)[-1]["id"]
    assert _run(tmp_path, "refinement-review", "--proposal", proposal, "--action", "accept") == 0
    accepted = _rows(tmp_path / "translations.jsonl")[0]
    assert accepted["english"] == "Mira never arrived."
    assert accepted["model_output"] == original[0]["model_output"]
    assert accepted["rewriter_provenance"]["family"] == "qwen3"
    assert _run(tmp_path, "refinement-review", "--proposal", proposal, "--action", "undo") == 0
    assert _rows(tmp_path / "translations.jsonl") == original


def test_rewriter_provenance_survives_rebuilding_the_draft(tmp_path, monkeypatch):
    sources, _ = make_book(tmp_path)
    identifier = sources[0]["id"]
    monkeypatch.setattr(translate, "load_backend", lambda *_, **__: SimpleNamespace(
        translate=lambda pairs, size: [TranslationResult("Original English.", 5, 6, 1, False) for _ in pairs]
    ))
    assert _run(tmp_path, "translate", "--model", "200m") == 0
    _editor(monkeypatch, [])
    assert _run(tmp_path, "refine", "--passage", identifier) == 0
    proposal = _rows(tmp_path / "review/literary-proposals.jsonl")[0]["id"]
    assert _run(tmp_path, "refinement-review", "--proposal", proposal, "--action", "accept") == 0
    (tmp_path / "translations.jsonl").unlink()
    monkeypatch.setattr(translate, "load_backend", lambda *_, **__: pytest.fail("Cached translation was regenerated."))
    assert _run(tmp_path, "translate", "--model", "200m") == 0
    row = _rows(tmp_path / "translations.jsonl")[0]
    assert row["english"] == "Mira never arrived." and row["model_output"]["english"] == "Original English."
    assert row["rewriter_provenance"]["model_id"] == "Qwen/Qwen3-1.7B"
    substitute = SimpleNamespace(check=lambda batch: [{"id": item["id"], "verdict": "pass", "findings": []} for item in batch])
    monkeypatch.setattr(translation_verification, "BilingualJudge", lambda _: substitute)
    assert _run(tmp_path, "verify-translation") == 0
    assert read_json(tmp_path / "review/translation-status.json")["passages"][0]["status"] == "verified"


def test_legacy_override_database_reads_without_migration_on_export(tmp_path):
    sources, _ = make_book(tmp_path)
    with sqlite3.connect(tmp_path / "state.sqlite") as db:
        db.execute("CREATE TABLE translation_overrides (passage_id TEXT PRIMARY KEY, source_sha256 TEXT, english TEXT)")
        db.execute("INSERT INTO translation_overrides VALUES (?, ?, ?)",
                   (sources[0]["id"], sources[0]["source_sha256"], "Legacy manual text."))
    assert _run(tmp_path, "export", "--formats", "txt") == 0
    assert (tmp_path / "exports/english.txt").read_text().startswith("Legacy manual text.")
    with sqlite3.connect(tmp_path / "state.sqlite") as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='translation_rewriters'").fetchone()


def test_invalid_literary_output_and_lost_verse_breaks_are_rejected():
    payload = {"id": "passage", "english": "The water rises.\nThe birds fly.", "role": "verse"}
    with pytest.raises(JudgeError, match="verse_line_count"):
        literary._validate({"id": "passage", "english": "Water rises and birds fly.", "reason": "Flow."}, payload)
    with pytest.raises(JudgeError, match="invalid_literary_response"):
        literary._validate({"id": "other", "english": None, "reason": "Faithful."}, payload)
