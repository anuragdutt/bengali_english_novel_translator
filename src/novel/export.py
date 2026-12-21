"""Publish reusable manuscripts and browse their saved review state."""

import json
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

from .book import BookError, book_lock, read_manifest, staged_file
from .export_html import draft_label, render_html
from .export_state import counts, load_export, unresolved


def _english_text(draft: dict) -> str:
    english = draft.get("english")
    status = draft["status"]
    if status in {"translated", "manual"} and english:
        return english
    label = f"[{draft_label(draft)}]"
    return f"{label} {english}" if english else label


def _reading_text(state, language: str) -> str:
    paragraphs = []
    for _, group in groupby(state.passages, key=lambda row: row["paragraph_id"]):
        sources = list(group)
        separator = "\n" if sources[0]["role"] == "verse" else " "
        texts = (source["text"] if language == "bn" else _english_text(state.drafts[source["id"]])
                 for source in sources)
        paragraphs.append(separator.join(texts))
    return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


def export_book(root: Path, formats: tuple[str, ...], *, title: str | None = None,
                font_directory: Path | None = None) -> int:
    output = root / "exports"
    if not output.resolve().is_relative_to(root):
        raise BookError("The exports directory must be inside the book work directory.")
    with book_lock(root):
        state = load_export(root)
        attention = unresolved(state)
        files = {"unresolved.json": json.dumps(attention, ensure_ascii=False, indent=2) + "\n"}
        if "txt" in formats:
            files.update({"bengali.txt": _reading_text(state, "bn"), "english.txt": _reading_text(state, "en"),
                          "bengali-layout.txt": "\f".join(state.layouts[page["id"]]["text"] or ""
                                                           for page in state.pages)})
        if "html" in formats:
            reader, layout = render_html(state, attention)
            # Publish the reader after its linked layout and manifest have been staged.
            files = {"review.html": reader, **files, "bengali-layout.html": layout}
        editions = {f"{name}.{kind}": (language, kind) for kind in formats if kind in {"epub", "pdf"}
                    for name, language in (("bengali", "bn"), ("english", "en"))}
        if any((output / name).is_dir() for name in files.keys() | editions.keys()):
            raise BookError("An export filename is occupied by a directory.")
        with ExitStack() as stack:
            for name, content in files.items():
                staging = stack.enter_context(staged_file(output / name))
                staging.write_text(content, encoding="utf-8")
            if editions:
                from .ebook import write_ebook

                for name, (language, kind) in editions.items():
                    staging = stack.enter_context(staged_file(output / name))
                    write_ebook(staging, state, language, title or root.name, kind, font_directory)
    print(f"Exported {len(state.passages)} passages to {output}.")
    print(f"{len(attention['passages'])} passages need attention. "
          f"{len(attention['issues']['ocr'])} unresolved OCR findings and "
          f"{len(attention['issues']['translation'])} unresolved translation findings.")
    return 0


def status(root: Path) -> int:
    with book_lock(root):
        manifest = read_manifest(root)
        pages = manifest["pages"]
        print(f"Input: {len(pages)} pages · {counts(page['ingest_status'] for page in pages)}")
        if manifest["kind"] != "text":
            processed = sum((root / "ocr" / f"{page['id']}.json").is_file() for page in pages)
            print(f"OCR: {processed}/{len(pages)} pages have an OCR record.")
        if not (root / "segments.jsonl").is_file():
            print("Alignment has not run.")
            return 0
        state = load_export(root)
        attention = unresolved(state)
    print(f"English drafts: {counts(row['status'] for row in state.drafts.values())}")
    print(f"OCR verification: {counts(row['status'] for row in state.coverage['ocr'].values())}")
    print(f"Translation verification: {counts(row['status'] for row in state.coverage['translation'].values())}")
    print(f"Review: {len(state.issues['ocr'])} OCR findings, {len(state.issues['translation'])} translation findings, "
          f"{len(attention['passages'])} passages need attention.")
    if (root / "exports" / "unresolved.json").is_file():
        print(f"Export directory: {root / 'exports'}")
    return 0
