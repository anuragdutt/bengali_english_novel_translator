"""Bengali Tesseract OCR with resumable raw and editable page outputs."""

import csv
import io
import re
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory

from .book import BookError, book_lock, read_json, read_manifest, run_tool, write_editable, write_json
from .geometry import map_box

TSV_KINDS = {2: "block", 3: "paragraph", 4: "line", 5: "word"}


class ImageRegions(HTMLParser):
    """Capture illustration and separator boxes from hOCR layout markup."""

    def __init__(self):
        super().__init__()
        self.regions: list[tuple[str, list[int]]] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "ocr_photo" in classes:
            kind = "illustration"
        elif "ocr_separator" in classes:
            kind = "separator"
        else:
            return
        match = re.search(r"\bbbox (\d+) (\d+) (\d+) (\d+)", attributes.get("title") or "")
        if match:
            self.regions.append((kind, list(map(int, match.groups()))))


def _source_box(box: list[int], page: dict) -> list[float]:
    return map_box(box, page["ocr_to_source"], page["source_size_px"])


def _parse_tsv(tsv: str, page: dict) -> tuple[list[dict], str]:
    regions = []
    lines: dict[tuple[int, int, int], list[str]] = {}
    columns = {"level", "block_num", "par_num", "line_num", "word_num",
               "left", "top", "width", "height", "conf", "text"}
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    if not columns.issubset(reader.fieldnames or []):
        raise BookError("Tesseract returned invalid TSV columns.")
    try:
        for row in reader:
            kind = TSV_KINDS.get(int(row["level"]))
            if kind is None:
                continue
            left, top, width, height = (int(row[name]) for name in ("left", "top", "width", "height"))
            box = [left, top, left + width, top + height]
            block, paragraph, line, word = (int(row[f"{key}_num"]) for key in ("block", "par", "line", "word"))
            region = {"kind": kind, "block": block, "paragraph": paragraph, "line": line, "word": word,
                      "ocr_bbox_px": box, "source_bbox_px": _source_box(box, page)}
            if kind == "word":
                text = row["text"].strip()
                region.update(text=text, confidence=float(row["conf"]))
                if text:
                    lines.setdefault((block, paragraph, line), []).append(text)
            regions.append(region)
    except (KeyError, ValueError, TypeError, AttributeError, csv.Error):
        raise BookError("Tesseract returned an invalid TSV region.") from None
    # Preserve physical line endings, including paragraph and block breaks.
    transcription = []
    previous = None
    for (block, paragraph, _), words in lines.items():
        if previous is not None and previous != (block, paragraph):
            transcription.append("")
        transcription.append(" ".join(words))
        previous = block, paragraph
    return regions, "\n".join(transcription) + "\n" if transcription else ""


def _tesseract_page(root: Path, page: dict, engine: str, *, scratch: Path | None = None) -> dict:
    with TemporaryDirectory(dir=scratch if scratch is not None else root / "ocr") as temp:
        prefix = Path(temp) / "result"
        run_tool(["tesseract", str(root / page["ocr_image"]), str(prefix), "-l", "ben", "--psm", "3",
                  "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_hocr=1"])
        tsv = prefix.with_suffix(".tsv").read_text(encoding="utf-8")
        hocr = prefix.with_suffix(".hocr").read_text(encoding="utf-8")
    regions, text = _parse_tsv(tsv, page)
    images = ImageRegions()
    images.feed(hocr)
    for kind, box in images.regions:
        regions.append({"kind": kind, "ocr_bbox_px": box, "source_bbox_px": _source_box(box, page)})
    folio = _folio_candidate(regions, page)
    return {"page_id": page["id"], "status": "recognized" if text else "unreadable", "engine": engine,
            "language": "ben", "text": text, "regions": regions, "printed_page_label_candidate": folio,
            "raw_tsv": tsv, "raw_hocr": hocr}


def _folio_candidate(regions: list[dict], page: dict) -> str | None:
    """Flag a standalone marginal number without assigning a printed label."""
    words_by_line: dict[tuple[int, int, int], list[dict]] = {}
    for region in regions:
        if region["kind"] == "word" and region["text"]:
            key = (region["block"], region["paragraph"], region["line"])
            words_by_line.setdefault(key, []).append(region)
    height = page["ocr_size_px"][1]
    candidates = []
    for words in words_by_line.values():
        word = words[0]
        _, top, _, bottom = word["ocr_bbox_px"]
        if len(words) == 1 and (bottom <= height * 0.12 or top >= height * 0.88):
            if re.fullmatch(r"[০-৯0-9]+", word["text"]):
                word["role_candidate"] = "folio"
                candidates.append(word["text"])
    return candidates[0] if len(candidates) == 1 else None


def _ocr_page(root: Path, page: dict, engine: str) -> str:
    page_id = page["id"]
    target = root / "ocr" / f"{page_id}.json"
    if target.exists():
        record = read_json(target)
        if record.get("page_id") != page_id or record.get("status") not in {"recognized", "blank", "unreadable"}:
            raise BookError("Existing OCR record is invalid.")
    else:
        if page["ingest_status"] == "blank":
            record = {"page_id": page_id, "status": "blank", "text": "", "regions": []}
        else:
            record = _tesseract_page(root, page, engine)
        write_json(target, record)
    write_editable(root / "bn" / f"{page_id}.txt", record["text"])
    return record["status"]


def ocr(root: Path, *, limit: int | None) -> int:
    with book_lock(root):
        manifest = read_manifest(root)
        selected = manifest["pages"][:limit]
        if manifest["kind"] == "text":
            pending = sum(page["ingest_status"] == "pending" for page in selected)
            print(f"OCR skipped for UTF-8 text input. {pending} selected pages still need ingestion.")
            return int(pending > 0)
        (root / "ocr").mkdir(exist_ok=True)
        engine = ""
        if any(page["ingest_status"] == "ready" and not (root / "ocr" / f"{page['id']}.json").is_file()
               for page in selected):
            langs = run_tool(["tesseract", "--list-langs"], timeout=10)
            if "ben" not in {line.strip() for line in langs.splitlines()}:
                raise BookError("Tesseract Bengali language data (ben) is missing.")
            engine = run_tool(["tesseract", "--version"], timeout=10).splitlines()[0]
        counts = {status: 0 for status in ("recognized", "blank", "unreadable", "pending", "failed")}
        for page in selected:
            status = page["ingest_status"]
            if status in {"ready", "blank"}:
                try:
                    status = _ocr_page(root, page, engine)
                except (BookError, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    message = str(error) if isinstance(error, BookError) else type(error).__name__
                    print(f"Page {page['id']}: {message}")
                    status = "failed"
            counts[status] += 1
    summary = ", ".join(f"{count} {status}" for status, count in counts.items())
    print(f"OCR for {len(selected)}/{len(manifest['pages'])} pages: {summary}.")
    return int(any(counts[status] for status in ("pending", "unreadable", "failed")))
