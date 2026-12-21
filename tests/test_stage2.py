import json
import os
import shutil
from pathlib import Path

import pytest

from novel import cli, ocr

pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFont, features


def command(name, book, *args):
    return cli.main([name, "--book", str(book), *map(str, args)])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_scan(path):
    image = Image.new("RGB", (120, 80), "white")
    ImageDraw.Draw(image).rectangle((20, 20, 45, 45), fill="black")
    image.save(path)


def test_scan_order_blank_and_unreadable(tmp_path):
    scans, book = tmp_path / "scans", tmp_path / "book"
    scans.mkdir()
    save_scan(scans / "p10.PNG")
    save_scan(scans / "p2.jpg")
    Image.new("RGB", (120, 80), "white").save(scans / "p11.tiff")
    (scans / "p12.png").write_bytes(b"bad scan")

    assert command("ingest", book, scans) == 1
    manifest = read_json(book / "manifest.json")
    assert [Path(source["path"]).name for source in manifest["sources"]] == [
        "p2.jpg", "p10.PNG", "p11.tiff", "p12.png",
    ]
    assert [page["ingest_status"] for page in manifest["pages"]] == ["ready", "ready", "blank", "unreadable"]
    assert [page["id"] for page in manifest["pages"]] == ["00001", "00002", "00003", "00004"]


@pytest.mark.parametrize(("suffix", "options"), [("jpg", {}), ("tiff", {}), ("tiff", {"compression": "tiff_lzw"})])
def test_orientation_tracks_original_pixel_coordinates(tmp_path, suffix, options):
    path = tmp_path / f"scan.{suffix}"
    image = Image.new("RGB", (120, 80), "white")
    ImageDraw.Draw(image).rectangle((20, 10, 40, 30), fill="black")
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif, **options)
    book = tmp_path / "book"

    assert command("ingest", book, path, "--threshold", 128) == 0
    page = read_json(book / "manifest.json")["pages"][0]
    assert page["source_size_px"] == [120, 80]
    assert page["ocr_size_px"] == [80, 120]
    assert page["raw_image"] != page["ocr_image"]
    assert ocr._source_box([49, 20, 70, 41], page) == [20, 10, 41, 31]
    with Image.open(book / page["raw_image"]) as raw:
        assert raw.size == (120, 80)
        assert raw.getpixel((25, 15))[0] < 30
    with Image.open(book / page["ocr_image"]) as processed:
        assert processed.getpixel((60, 25)) == 0


def test_multipage_tiff_and_deskew(tmp_path):
    path, book = tmp_path / "scan.tiff", tmp_path / "book"
    first = Image.new("RGB", (120, 80), "white")
    ImageDraw.Draw(first).rectangle((40, 25, 80, 55), fill="black")
    second = Image.new("RGB", (100, 60), "white")
    first.save(path, save_all=True, append_images=[second])

    assert command("ingest", book, path, "--deskew", 10) == 0
    pages = read_json(book / "manifest.json")["pages"]
    assert [page["frame"] for page in pages] == [1, 2]
    assert [page["ingest_status"] for page in pages] == ["ready", "blank"]
    assert pages[0]["deskew_degrees"] == 10
    width, height = pages[0]["ocr_size_px"]
    assert ocr._source_box([width // 2, height // 2] * 2, pages[0]) == [60, 40, 60, 40]


def test_form_feed_text_skips_ocr_and_keeps_corrections(tmp_path, monkeypatch):
    text, book = tmp_path / "source.txt", tmp_path / "book"
    text.write_text("মীরা এল।\f\fবৃষ্টি থামল।", encoding="utf-8")
    monkeypatch.setattr(ocr, "run_tool", lambda *args, **kwargs: pytest.fail("Tesseract ran for text input"))

    assert command("ingest", book, text) == 0
    assert command("ocr", book) == 0
    first = book / "bn/00001.txt"
    first.write_text("মীরা ফিরল।", encoding="utf-8")
    assert command("ingest", book, text) == 0
    assert first.read_text(encoding="utf-8") == "মীরা ফিরল।"
    assert (book / "bn/00002.txt").read_bytes() == b""
    assert not (book / "ocr").exists()


def test_resume_ocr_after_interruption(tmp_path, monkeypatch):
    scans, book = tmp_path / "scans", tmp_path / "book"
    scans.mkdir()
    save_scan(scans / "2.png")
    save_scan(scans / "10.png")
    Image.new("RGB", (120, 80), "white").save(scans / "11.png")
    assert command("ingest", book, scans, "--limit", 1) == 0
    assert command("ingest", book, scans) == 0

    calls = []

    def recognize(root, page, engine):
        calls.append(page["id"])
        if calls == ["00001", "00002"]:
            raise KeyboardInterrupt
        return {"page_id": page["id"], "status": "recognized", "text": "মীরা।\n"}

    monkeypatch.setattr(ocr, "run_tool", lambda args, **kwargs: "ben\n")
    monkeypatch.setattr(ocr, "_tesseract_page", recognize)
    with pytest.raises(KeyboardInterrupt):
        command("ocr", book)
    raw = book / "ocr/00001.json"
    original = raw.read_bytes()
    corrected = book / "bn/00001.txt"
    corrected.write_text("মীনা।\n", encoding="utf-8")

    assert command("ocr", book) == 0
    assert calls == ["00001", "00002", "00002"]
    assert corrected.read_text(encoding="utf-8") == "মীনা।\n"
    assert raw.read_bytes() == original
    assert read_json(book / "ocr/00003.json")["status"] == "blank"


@pytest.mark.skipif(not all(shutil.which(name) for name in ("pdfinfo", "pdftoppm")), reason="needs Poppler")
def test_pdf_limits_preserve_page_inventory(tmp_path):
    pdf, book = tmp_path / "source.pdf", tmp_path / "book"
    first = Image.new("RGB", (120, 80), "white")
    ImageDraw.Draw(first).rectangle((20, 20, 45, 45), fill="black")
    second = Image.new("RGB", first.size, "white")
    first.save(pdf, save_all=True, append_images=[second], resolution=72)

    assert command("ingest", book, pdf, "--dpi", 72, "--limit", 1) == 0
    pages = read_json(book / "manifest.json")["pages"]
    assert [page["ingest_status"] for page in pages] == ["ready", "pending"]
    assert pages[0]["source_size_px"] == [120, 80]
    assert pages[0]["media_box_pt"] == [0, 0, 120, 80]
    assert command("ingest", book, pdf, "--dpi", 72) == 0
    pages = read_json(book / "manifest.json")["pages"]
    assert [page["ingest_status"] for page in pages] == ["ready", "blank"]
    assert command("ingest", book, pdf, "--dpi", 144) == 1


def test_real_bengali_ocr(tmp_path):
    font_path = os.environ.get("NOVEL_TEST_BENGALI_FONT")
    if not font_path:
        pytest.skip("set NOVEL_TEST_BENGALI_FONT for the real Tesseract check")
    assert features.check_feature("raqm"), "Pillow needs RAQM for Bengali shaping"
    font = ImageFont.truetype(font_path, 84)
    reference = "বৃষ্টি থেমে গেছে। মীরা জানালা খুলল।"
    image = Image.new("RGB", (1900, 400), "white")
    ImageDraw.Draw(image).text((95, 105), reference, fill="black", font=font, language="bn")
    scan, book = tmp_path / "synthetic.png", tmp_path / "book"
    image.save(scan, dpi=(300, 300))

    assert command("ingest", book, scan) == 0
    assert command("ocr", book) == 0
    result = read_json(book / "ocr/00001.json")
    recognized = result["text"].strip()
    print(f"Synthetic reference: {reference}\nSynthetic OCR: {recognized}")
    assert recognized == reference
    assert all(word["source_bbox_px"] and word["confidence"] >= 0
               for word in result["regions"] if word["kind"] == "word")
