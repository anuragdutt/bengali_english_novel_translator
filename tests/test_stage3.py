import json

from novel import cli
from novel.align import _sentence_ranges
from novel.book import read_json, write_json


def _run(root, command="align", *args):
    return cli.main([command, "--book", str(root), *args])


def _read_segments(root):
    return [json.loads(line) for line in (root / "segments.jsonl").read_text(encoding="utf-8").splitlines()]


def _make_book(root, *pages, kind="text"):
    (root / "bn").mkdir(parents=True)
    inventory = []
    for number, text in enumerate(pages, 1):
        page_id = f"{number:05d}"
        page = {"id": page_id, "scan_index": number, "ingest_status": "text" if kind == "text" else "ready"}
        if kind == "scan":
            page.update(raw_image=f"pages/{page_id}.png", ocr_size_px=[100, 150])
        inventory.append(page)
        if text is not None:
            (root / "bn" / f"{page_id}.txt").write_bytes(text.encode())
    write_json(root / "manifest.json", {"version": 1, "kind": kind, "pages": inventory})


def _write_ocr(root, *lines):
    page_id = "00001"
    regions = [{"kind": "paragraph", "block": 1, "paragraph": 1, "ocr_bbox_px": [0, 0, 100, 150]}]
    hocr = []
    for number, text in enumerate(lines, 1):
        top = number * 20
        box = [10, top, 90, top + 10]
        geometry = {"block": 1, "paragraph": 1, "line": number, "ocr_bbox_px": box, "source_bbox_px": box}
        regions.append({"kind": "line", **geometry})
        word = {"kind": "word", **geometry, "text": text, "confidence": 35 if number == 1 else 90}
        if text == "৪২":
            word["role_candidate"] = "folio"
        regions.append(word)
        hocr.append(f'<span class="ocr_line" title="bbox 10 {top} 90 {top + 10}; baseline 0 -2">'
                    f'<span class="ocrx_word" title="bbox 10 {top} 90 {top + 10}"><strong>{text}</strong></span></span>')
    regions.append({"kind": "illustration", "source_bbox_px": [2, 3, 5, 6]})
    write_json(root / "ocr" / f"{page_id}.json",
               {"page_id": page_id, "status": "recognized", "printed_page_label_candidate": "৪২",
                "raw_hocr": "".join(hocr), "regions": regions})


def test_cross_page_join_is_explicit_reversible_and_preserves_spans(tmp_path):
    _make_book(tmp_path, "মীরা বলল, আজ\r\n", "  বৃষ্টি হবে। সে হাসল।\n\nসে হাসল।\n")
    assert _run(tmp_path) == 0
    assert read_json(tmp_path / "layout/00002.json")["possible_continuation_from"] == "00001"
    assert _run(tmp_path, "align", "--join", "1:2") == 0
    segments = _read_segments(tmp_path)
    assert [segment["text"] for segment in segments] == ["মীরা বলল, আজ বৃষ্টি হবে।", "সে হাসল।", "সে হাসল।"]
    assert len({segment["id"] for segment in segments}) == 3
    assert segments[0]["page_ids"] == ["00001", "00002"]
    for segment in segments:
        for span in segment["source_spans"]:
            layout = read_json(tmp_path / "layout" / f"{span['page_id']}.json")
            source = next(line for line in layout["lines"] if line.get("id") == span["line_id"])
            assert source["logical_paragraph_id"] == segment["paragraph_id"]
            assert source["text"][span["line_start"]:span["line_end"]] == segment["text"][span["segment_start"]:span["segment_end"]]
    assert read_json(tmp_path / "layout/00001.json")["text"].endswith("\r\n")
    assert _run(tmp_path, "align", "--unjoin", "1:2") == 0
    assert all(len(segment["page_ids"]) == 1 for segment in _read_segments(tmp_path))
    assert read_json(tmp_path / "alignment.json")["joins"] == []


def test_source_survives_corrections_and_unaffected_passages_keep_ids(tmp_path):
    _make_book(tmp_path, "মিরা এল। সে হাসল।\nআজও বৃষ্টি হল।\n", kind="scan")
    _write_ocr(tmp_path, "মিরা এল। সে হাসল।", "আজও বৃষ্টি হল।")
    assert _run(tmp_path) == 0
    initial = _read_segments(tmp_path)
    source = tmp_path / "bn/00001.txt"
    source.write_text("মীরা ফিরে এল। সে হাসল।\nআজও বৃষ্টি হল।\n", encoding="utf-8")
    raw = (tmp_path / "ocr/00001.json").read_bytes()
    assert _run(tmp_path) == 0
    revised = _read_segments(tmp_path)
    assert [segment["id"] for segment in revised] == [segment["id"] for segment in initial]
    assert revised[0]["source_sha256"] != initial[0]["source_sha256"]
    assert revised[1]["source_sha256"] == initial[1]["source_sha256"]
    assert revised[2] == initial[2]
    assert (tmp_path / "ocr/00001.json").read_bytes() == raw
    assert source.read_text(encoding="utf-8") == "মীরা ফিরে এল। সে হাসল।\nআজও বৃষ্টি হল।\n"
    assert _run(tmp_path) == 0
    assert _read_segments(tmp_path) == revised


def test_adjacent_spelling_corrections_keep_physical_addresses(tmp_path):
    _make_book(tmp_path, "মিরা ঘরে ফিরল।\nরিনা বই খুলল।\n", kind="scan")
    _write_ocr(tmp_path, "মিরা ঘরে ফিরল।", "রিনা বই খুলল।")
    assert _run(tmp_path) == 0
    earlier = _read_segments(tmp_path)
    (tmp_path / "bn/00001.txt").write_text("মীরা ঘরে ফিরল।\nরীনা বই খুলল।\n", encoding="utf-8")
    assert _run(tmp_path) == 0
    revised = _read_segments(tmp_path)
    assert [segment["id"] for segment in revised] == [segment["id"] for segment in earlier]
    assert [segment["source_spans"][0]["physical_line"] for segment in revised] == [1, 2]
    assert all(segment["source_spans"][0]["mapping"] == "approximate" for segment in revised)


def test_scan_review_preserves_geometry_and_reports_uncertain_lines(tmp_path, capsys):
    _make_book(tmp_path, "প্রথম কথা\n  <script>নতুন কথা</script>\nশেষ কথা।\n৪২\n", None, kind="scan")
    _write_ocr(tmp_path, "প্রথম কথা", "শেষ কথা।", "৪২")
    assert _run(tmp_path, "review") == 0
    report = (tmp_path / "review/index.html").read_text(encoding="utf-8")
    assert '<script>' not in report and '&lt;script&gt;' in report
    assert '../pages/00001.png' in report and '../bn/00001.txt' in report
    assert "Low OCR confidence" in report
    assert "scan location uncertain" in report
    assert "Possible printed page ৪২" in report
    assert "নতুন কথা" not in capsys.readouterr().out
    first = read_json(tmp_path / "layout/00001.json")
    assert first["lines"][0]["ocr_baseline"] == [0, -2]
    assert first["ocr_lines"][0]["style_spans"] == [{"start": 0, "end": len("প্রথম কথা"), "bold": True}]
    assert first["lines"][1]["nearby_anchors"] == {"before": "00001-l1", "after": "00001-l2"}
    assert first["lines"][2]["physical_line"] == 2
    assert first["lines"][3]["role"] == "folio"
    assert first["blocks"][-1]["kind"] == "illustration"
    assert "৪২" not in "".join(segment["text"] for segment in _read_segments(tmp_path))
    assert read_json(tmp_path / "layout/00002.json")["status"] == "pending"


def test_roles_preserve_verse_heading_and_furniture(tmp_path):
    _make_book(tmp_path, "অধ্যায় ২\nপাতার শিরোনাম\nজেগে উঠল নদী\nথেমে গেল আলো।\nটীকা\n")
    assert _run(tmp_path) == 0
    lines = read_json(tmp_path / "layout/00001.json")["lines"]
    write_json(tmp_path / "alignment.json", {"roles": {
        lines[1]["id"]: "header", lines[2]["id"]: "verse", lines[3]["id"]: "verse", lines[4]["id"]: "footnote",
    }})
    assert _run(tmp_path) == 0
    segments = _read_segments(tmp_path)
    assert [(record["role"], record["text"]) for record in segments] == [
        ("heading", "অধ্যায় ২"), ("verse", "জেগে উঠল নদী\nথেমে গেল আলো।"),
    ]
    assert "টীকা" in read_json(tmp_path / "layout/00001.json")["text"]


def test_sentence_boundaries_keep_abbreviations_decimals_and_quotes():
    text = 'ডা. মীরা বলল, “৩.৫ আছে!” “আজও?”—সে বলল।তারপর এল।'
    assert [text[start:end] for start, end in _sentence_ranges(text, "body")] == [
        'ডা. মীরা বলল, “৩.৫ আছে!”', '“আজও?”', '—সে বলল।', 'তারপর এল।',
    ]


def test_every_non_furniture_character_has_one_source_mapping(tmp_path):
    _make_book(tmp_path, "\tসুর  থামল না। মীনা\nফিরে এল॥\n\n“কোথায়?”\n—রাত ৩.৫টা।\n")
    assert _run(tmp_path) == 0
    layout = read_json(tmp_path / "layout/00001.json")
    spans = [span for segment in _read_segments(tmp_path) for span in segment["source_spans"]]
    for line in layout["lines"]:
        if "id" in line:
            actual = [offset for span in spans if span["line_id"] == line["id"]
                      for offset in range(span["line_start"], span["line_end"]) if not line["text"][offset].isspace()]
            assert actual == [offset for offset, char in enumerate(line["text"]) if not char.isspace()]


def test_invalid_join_leaves_existing_alignment_intact(tmp_path):
    _make_book(tmp_path, "খাতা\n", "\n", "কলম।\n")
    assert _run(tmp_path) == 0
    earlier = (tmp_path / "segments.jsonl").read_bytes()
    assert _run(tmp_path, "align", "--join", "1:3") == 1
    assert _run(tmp_path, "align", "--join", "1:2") == 1
    assert (tmp_path / "segments.jsonl").read_bytes() == earlier
    assert not (tmp_path / "alignment.json").exists()
