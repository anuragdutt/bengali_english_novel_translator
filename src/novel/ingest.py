"""Ingest PDFs, ordered scans, or text one page at a time."""

import math
import re
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from .book import BookError, book_lock, read_manifest, run_tool, source_record
from .book import staged_file, write_editable, write_json
from .geometry import compose, deskew_to_oriented, orientation_to_source

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
PDF_ORIENTATION = {0: 1, 90: 6, 180: 3, 270: 8}
UNDO_ORIENTATION = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def natural_key(path: Path) -> tuple:
    parts = re.split(r"([0-9]+)", path.name.casefold())
    return tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), path.name


def _pdf_pages(path: Path) -> list[dict]:
    header = run_tool(["pdfinfo", str(path)])
    count = re.search(r"^Pages:\s*(\d+)\s*$", header, re.MULTILINE)
    if not count or not int(count[1]):
        raise BookError("PDF has no readable page inventory.")
    output = run_tool(["pdfinfo", "-box", "-f", "1", "-l", count[1], str(path)])
    pages = [{"frame": number} for number in range(1, int(count[1]) + 1)]
    for match in re.finditer(r"^Page\s+(\d+)\s+(rot|MediaBox|CropBox):\s*([^\n]+)", output, re.MULTILINE):
        number, field, values = match.groups()
        key = {"rot": "rotation", "MediaBox": "media_box_pt", "CropBox": "crop_box_pt"}[field]
        pages[int(number) - 1][key] = int(values) % 360 if field == "rot" else list(map(float, values.split()))
    if any(not {"rotation", "media_box_pt", "crop_box_pt"} <= page.keys() for page in pages):
        raise BookError("PDF geometry could not be read for all pages.")
    return pages


def _scan_frames(path: Path) -> list[dict]:
    try:
        with Image.open(path) as image:
            return [{"frame": frame} for frame in range(1, getattr(image, "n_frames", 1) + 1)]
    except (OSError, EOFError, ValueError, Image.DecompressionBombError):
        # Retain a slot even when the image header itself is unreadable.
        return [{"frame": 1}]


def _inventory(source: Path) -> tuple[str, list[Path]]:
    if source.is_dir():
        scans = sorted((path for path in source.iterdir() if path.is_file() and
                        path.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
        if not scans:
            raise BookError("The input directory contains no supported scans.")
        return "scan", scans
    if not source.is_file():
        raise BookError("Input does not exist or is unreadable.")
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        return "pdf", [source]
    if suffix == ".txt":
        return "text", [source]
    if suffix in IMAGE_SUFFIXES:
        return "scan", [source]
    raise BookError("Expected a PDF, PNG, JPEG, TIFF, scan directory, or UTF-8 .txt file.")


def _new_manifest(kind: str, sources: list[dict], settings: dict, text: list[str]) -> dict:
    pages = []
    for index, source in enumerate(sources):
        path = Path(source["path"])
        if kind == "pdf":
            frames = _pdf_pages(path)
        elif kind == "text":
            frames = [{"frame": number} for number in range(1, len(text) + 1)]
        else:
            frames = _scan_frames(path)
        for frame in frames:
            number = len(pages) + 1
            pages.append({"id": f"{number:05d}", "scan_index": number, "printed_page_label": None,
                          "source": index, **frame, "ingest_status": "pending"})
    return {"version": 1, "kind": kind, "sources": sources, "settings": settings, "pages": pages}


def _flatten(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(background, rgba).convert("RGB")


def _save_png(image: Image.Image, path: Path, dpi: int) -> None:
    with staged_file(path) as staging:
        image.save(staging, format="PNG", dpi=(dpi, dpi))


def _render_pdf(source: Path, frame: int, raw: Path, dpi: int) -> Image.Image:
    with TemporaryDirectory(dir=raw.parent) as temp:
        prefix = str(Path(temp) / "render")
        run_tool(["pdftoppm", "-f", str(frame), "-l", str(frame), "-r", str(dpi),
                  "-singlefile", "-png", str(source), prefix])
        with Image.open(prefix + ".png") as rendered:
            return rendered.convert("RGB")


def _read_scan(path: Path, frame: int) -> tuple[Image.Image, Image.Image, int]:
    with Image.open(path) as scan:
        scan.seek(frame - 1)
        orientation = scan.getexif().get(274, 1)
        scan.load()
        image = _flatten(scan)
        if orientation not in UNDO_ORIENTATION:
            return image, image, 1
        if scan.getexif().get(274, 1) == 1:
            # TIFF decoders may have already applied the tag during load.
            return image.transpose(UNDO_ORIENTATION[orientation]), image, orientation
        return image, _flatten(ImageOps.exif_transpose(scan)), orientation


def _ingest_image(root: Path, path: Path, kind: str, page: dict, settings: dict) -> None:
    page_id = page["id"]
    raw = root / "pages" / f"{page_id}.png"
    dpi = settings["dpi"]
    if kind == "pdf":
        raw.parent.mkdir(parents=True, exist_ok=True)
        image = _render_pdf(path, page["frame"], raw, dpi)
        orientation = PDF_ORIENTATION[page["rotation"]]
        source_size = image.size[::-1] if orientation >= 5 else image.size
        oriented = image
    else:
        image, oriented, orientation = _read_scan(path, page["frame"])
        source_size = image.size
    deskew = settings["deskew"]
    processed = oriented
    if deskew:
        processed = oriented.rotate(deskew, Image.Resampling.BICUBIC, expand=True, fillcolor="white")
    gray = ImageOps.grayscale(processed)
    blank = gray.getextrema()[0] >= 245
    threshold = settings["threshold"]
    if threshold is not None:
        processed = gray.point([0] * threshold + [255] * (256 - threshold))
        blank |= processed.getextrema()[0] == 255
    to_source = compose(orientation_to_source(orientation, *source_size),
                        deskew_to_oriented(deskew, oriented.size, processed.size))
    _save_png(image, raw, dpi)
    ocr_image = raw
    if processed is not image:
        ocr_image = root / "pages" / "processed" / f"{page_id}.png"
        _save_png(processed, ocr_image, dpi)
    page.update({"ingest_status": "blank" if blank else "ready", "raw_image": str(raw.relative_to(root)),
                 "ocr_image": str(ocr_image.relative_to(root)), "raw_size_px": image.size,
                 "source_size_px": source_size, "ocr_size_px": processed.size, "orientation": orientation,
                 "applied_crop_px": None, "deskew_degrees": deskew, "ocr_to_source": to_source})


def _ingest_page(root: Path, manifest: dict, page: dict, text: list[str]) -> None:
    kind = manifest["kind"]
    if kind == "text":
        # Keep the original editable page content after the initial creation.
        value = text[page["frame"] - 1]
        write_editable(root / "bn" / f"{page['id']}.txt", value)
        page["ingest_status"] = "text" if value.strip() else "blank"
        return
    if page["ingest_status"] in {"ready", "blank"} and all(
        (root / page[key]).is_file() for key in ("raw_image", "ocr_image")
    ):
        return
    path = Path(manifest["sources"][page["source"]]["path"])
    try:
        _ingest_image(root, path, kind, page, manifest["settings"])
    except (BookError, OSError, EOFError, ValueError, Image.DecompressionBombError) as error:
        page["ingest_status"] = "unreadable"
        page["ingest_error"] = str(error) if isinstance(error, BookError) else type(error).__name__
    else:
        page.pop("ingest_error", None)


def ingest(source: Path, root: Path, *, dpi: int, deskew: float, threshold: int | None,
           limit: int | None) -> int:
    source = source.resolve()
    if dpi < 1 or not math.isfinite(deskew) or abs(deskew) >= 45:
        raise BookError("DPI must be positive and deskew must be between -45 and 45 degrees, exclusive.")
    kind, inputs = _inventory(source)
    if kind == "pdf" and which("pdftoppm") is None:
        raise BookError("pdftoppm was not found on PATH.")
    sources = [source_record(path) for path in inputs]
    settings = {"dpi": dpi, "deskew": deskew, "threshold": threshold}
    text = source.read_text(encoding="utf-8-sig").split("\f") if kind == "text" else []
    manifest_path = root / "manifest.json"
    with book_lock(root):
        if manifest_path.exists():
            manifest = read_manifest(root)
            if (manifest["kind"], manifest["sources"], manifest["settings"]) != (kind, sources, settings):
                raise BookError("Input files or rendering settings changed. Use a new book directory.")
        else:
            manifest = _new_manifest(kind, sources, settings, text)
            write_json(manifest_path, manifest)
        selected = manifest["pages"][:limit]
        for page in selected:
            before = page.copy()
            _ingest_page(root, manifest, page, text)
            if page != before:
                write_json(manifest_path, manifest)
    counts = {status: sum(page["ingest_status"] == status for page in selected)
              for status in ("ready", "text", "blank", "unreadable")}
    print(f"Ingested {len(selected)}/{len(manifest['pages'])} pages: "
          f"{counts['ready']} scans, {counts['text']} text, {counts['blank']} blank, {counts['unreadable']} unreadable.")
    for page in selected:
        if page["ingest_status"] == "unreadable":
            print(f"Page {page['id']}: {page['ingest_error']}")
    return int(counts["unreadable"] > 0)
