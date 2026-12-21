"""Command-line entry point for the novel pipeline."""

import argparse
import sys
from pathlib import Path

from .book import BookError
from .doctor import run_doctor


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _threshold(value: str) -> int:
    number = _positive_int(value)
    if number > 255:
        raise argparse.ArgumentTypeError("expected a threshold from 1 to 255")
    return number


def _ingest(args: argparse.Namespace) -> int:
    try:
        from .ingest import ingest
    except ModuleNotFoundError as error:
        if error.name != "PIL":
            raise
        raise BookError("Pillow is required for ingestion. Install the ocr extra.") from None
    return ingest(args.input, args.book.resolve(), dpi=args.dpi, deskew=args.deskew,
                  threshold=args.threshold, limit=args.limit)


def _ocr(args: argparse.Namespace) -> int:
    from .ocr import ocr

    return ocr(args.book.resolve(), limit=args.limit)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="novel", description="Bengali OCR and English translation pipeline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the local environment.")
    doctor.set_defaults(handler=lambda args: run_doctor())
    ingest = commands.add_parser("ingest", help="Import a PDF, scans, or UTF-8 text.")
    ingest.add_argument("input", type=Path)
    ingest.add_argument("--dpi", type=_positive_int, default=300, help="PDF rendering resolution (default 300).")
    ingest.add_argument("--deskew", type=float, default=0, help="Rotate the OCR image counterclockwise by this many degrees.")
    ingest.add_argument("--threshold", type=_threshold, help="Apply an optional grayscale threshold from 1 to 255.")
    ingest.set_defaults(handler=_ingest)
    ocr = commands.add_parser("ocr", help="Run or resume Bengali OCR on imported pages.")
    ocr.set_defaults(handler=_ocr)
    for command in (ingest, ocr):
        command.add_argument("--book", required=True, type=Path, help="Local book work directory.")
        command.add_argument("--limit", type=_positive_int, help="Process only the first N pages.")
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except BookError as error:
        print(f"novel: {error}", file=sys.stderr)
    except (OSError, UnicodeError) as error:
        print(f"novel: Cannot read or write the book files ({type(error).__name__}).", file=sys.stderr)
    return 1
