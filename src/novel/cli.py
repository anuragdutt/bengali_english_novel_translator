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


def _boundary(value: str) -> tuple[str, str]:
    start, separator, end = value.partition(":")
    if not separator or not start.isascii() or not start.isdecimal() or not end.isascii() or not end.isdecimal():
        raise argparse.ArgumentTypeError("expected consecutive scan numbers in FROM:TO form")
    return start.zfill(5), end.zfill(5)


def _align(args: argparse.Namespace) -> int:
    from .align import align

    return align(args.book.resolve(), add=args.join, remove=args.unjoin)


def _review(args: argparse.Namespace) -> int:
    if args.phase == "translation":
        from .translation_verification import verify_translation

        return verify_translation(args.book.resolve(), refresh_only=True)
    from .align import align

    return align(args.book.resolve(), review=True)


def _verify_ocr(args: argparse.Namespace) -> int:
    from .ocr_judge import JudgeSettings
    try:
        from .ocr_verification import verify_ocr
    except ModuleNotFoundError as error:
        if error.name != "PIL":
            raise
        raise BookError("Pillow is required for visual OCR verification. Install the ocr-judge extra.") from None

    settings = JudgeSettings(args.device, args.max_new_tokens, max_reading_tokens=args.max_reading_tokens)
    return verify_ocr(args.book.resolve(), settings, scope=args.scope, tile_size=args.tile_size, workers=args.workers,
                      batch_size=args.batch_size)


def _ocr_review(args: argparse.Namespace) -> int:
    from .ocr_review import review_decision

    if (args.action == "edit") != (args.from_file is not None):
        raise BookError("Use --from-file with the edit action only.")
    return review_decision(args.book.resolve(), args.issue, args.action, args.from_file)


def _translate(args: argparse.Namespace) -> int:
    from .model_identity import configured_models
    from .translate import translate
    from .translation_model import ModelSettings

    settings = ModelSettings(args.model, args.device, args.precision, args.beams, args.max_new_tokens)
    configured_models(args.book.resolve(), args.model)
    return translate(args.book.resolve(), settings, batch_size=args.batch_size,
                     trust_reviewed_code=args.trust_reviewed_code, workers=args.workers)


def _override_translation(args: argparse.Namespace) -> int:
    from .translate import override_translation

    return override_translation(args.book.resolve(), args.passage, args.from_file)


def _verify_translation(args: argparse.Namespace) -> int:
    from .translation_verification import verify_translation

    return verify_translation(args.book.resolve(), scope=args.scope, device=args.device,
                              max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, workers=args.workers)


def _translation_review(args: argparse.Namespace) -> int:
    from .translation_verification import decide_translation

    if (args.action == "edit") != (args.from_file is not None):
        raise BookError("Use --from-file with the edit action only.")
    return decide_translation(args.book.resolve(), args.issue, args.action, args.from_file)


def _evaluate(args: argparse.Namespace) -> int:
    from .evaluation import evaluate

    try:
        return evaluate(args.book.resolve(), args.reference.resolve(), args.output.resolve(),
                        models=[] if args.score_only else args.model or ["200m", "1b"],
                        batch_size=args.batch_size, device=args.device, precision=args.precision,
                        measure_runtime=args.measure_ocr, trust_reviewed_code=args.trust_reviewed_code)
    except KeyboardInterrupt:
        print("Evaluation interrupted. Completed translation batches are available for resume.", file=sys.stderr)
        return 130


def _export_formats(value: str) -> tuple[str, ...]:
    formats = tuple(dict.fromkeys(part.strip() for part in value.split(",")))
    if any(part not in {"txt", "html", "epub", "pdf"} for part in formats):
        raise argparse.ArgumentTypeError("expected comma-separated txt, html, epub, or pdf formats")
    return formats


def _export(args: argparse.Namespace) -> int:
    from .export import export_book

    return export_book(args.book.resolve(), args.formats, title=args.title, font_directory=args.bengali_font_dir)


def _status(args: argparse.Namespace) -> int:
    from .export import status

    return status(args.book.resolve())


def _refine(args: argparse.Namespace) -> int:
    from .literary import refine

    return refine(args.book.resolve(), args.passage, use_context=not args.no_context,
                  use_glossary=not args.no_glossary, max_new_tokens=args.max_new_tokens)


def _refinement_review(args: argparse.Namespace) -> int:
    from .literary import review_refinement

    return review_refinement(args.book.resolve(), args.proposal, args.action)


def _refinement_benchmark(args: argparse.Namespace) -> int:
    from .literary_benchmark import benchmark_refinements

    return benchmark_refinements(args.book.resolve(), args.reference.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="novel", description="Bengali OCR and English translation pipeline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the local environment.")
    doctor.add_argument("--book", type=Path, help="Validate this book's independent checkpoint configuration.")
    doctor.add_argument("--translator", choices=("1b", "200m"), default="1b")
    doctor.set_defaults(handler=lambda args: run_doctor(args.book, args.translator))
    ingest = commands.add_parser("ingest", help="Import a PDF, scans, or UTF-8 text.")
    ingest.add_argument("input", type=Path)
    ingest.add_argument("--dpi", type=_positive_int, default=300, help="PDF rendering resolution (default 300).")
    ingest.add_argument("--deskew", type=float, default=0, help="Rotate the OCR image counterclockwise by this many degrees.")
    ingest.add_argument("--threshold", type=_threshold, help="Apply an optional grayscale threshold from 1 to 255.")
    ingest.set_defaults(handler=_ingest)
    ocr = commands.add_parser("ocr", help="Run or resume Bengali OCR on imported pages.")
    ocr.set_defaults(handler=_ocr)
    align = commands.add_parser("align", help="Map Bengali corrections and assemble reading passages.")
    align.add_argument("--join", action="append", type=_boundary, help="Join two consecutive scans (FROM:TO).")
    align.add_argument("--unjoin", action="append", type=_boundary, help="Undo a cross-scan join (FROM:TO).")
    align.set_defaults(handler=_align)
    review = commands.add_parser("review", help="Write the offline Bengali or translation review.")
    review.add_argument("--phase", choices=("ocr", "translation"), default="ocr")
    review.set_defaults(handler=_review)
    verification = commands.add_parser("verify-ocr", help="Compare Bengali corrections against raw scan pixels.")
    verification.add_argument("--scope", choices=("all", "changed"), default="changed")
    verification.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    verification.add_argument("--workers", type=_positive_int, default=1, help="Independent workers on visible CUDA devices.")
    verification.add_argument("--batch-size", type=_positive_int, default=1, help="Maximum simultaneous visual requests per worker.")
    verification.add_argument("--tile-size", type=_positive_int, default=1024, help="Maximum crop side in pixels.")
    verification.add_argument("--max-new-tokens", type=_positive_int, default=1024)
    verification.add_argument("--max-reading-tokens", type=_positive_int, help="Separate token allowance for independent scan readings.")
    verification.set_defaults(handler=_verify_ocr)
    ocr_review = commands.add_parser("ocr-review", help="Record or undo a visual OCR review decision.")
    ocr_review.add_argument("--issue", required=True, help="Issue ID from the visual OCR review.")
    ocr_review.add_argument("--action", required=True, choices=("accept", "edit", "dismiss", "defer", "undo"))
    ocr_review.add_argument("--from-file", type=Path, help="Use one UTF-8 Bengali replacement line with --action edit.")
    ocr_review.set_defaults(handler=_ocr_review)
    translation = commands.add_parser("translate", help="Run or resume local Bengali-to-English translation.")
    translation.add_argument("--model", choices=("1b", "200m"), default="1b")
    translation.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    translation.add_argument("--workers", type=_positive_int, default=1, help="Independent workers on visible CUDA devices.")
    translation.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    translation.add_argument("--batch-size", type=_positive_int, default=8)
    translation.add_argument("--beams", type=_positive_int, default=5)
    translation.add_argument("--max-new-tokens", type=_positive_int, default=255)
    translation.add_argument("--trust-reviewed-code", action="store_true",
                             help="Load code from the pinned local checkpoint after reviewing it.")
    translation.set_defaults(handler=_translate)
    override = commands.add_parser("override-translation", help="Save a manual English translation for a passage.")
    override.add_argument("--passage", required=True, help="Passage ID from segments.jsonl.")
    override.add_argument("--from-file", required=True, type=Path, help="UTF-8 file with the English replacement.")
    override.set_defaults(handler=_override_translation)
    bilingual = commands.add_parser("verify-translation", help="Check the English draft against corrected Bengali.")
    bilingual.add_argument("--scope", choices=("all", "changed"), default="changed")
    bilingual.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    bilingual.add_argument("--workers", type=_positive_int, default=1, help="Independent workers on visible CUDA devices.")
    bilingual.add_argument("--batch-size", type=_positive_int, default=4)
    bilingual.add_argument("--max-new-tokens", type=_positive_int, default=256)
    bilingual.set_defaults(handler=_verify_translation)
    bilingual_review = commands.add_parser("translation-review", help="Record or undo a bilingual review decision.")
    bilingual_review.add_argument("--issue", required=True, help="Issue ID from the translation report.")
    bilingual_review.add_argument("--action", required=True, choices=("accept", "edit", "dismiss", "defer", "undo"))
    bilingual_review.add_argument("--from-file", type=Path, help="UTF-8 replacement for the exact proposed English span.")
    bilingual_review.set_defaults(handler=_translation_review)
    evaluation = commands.add_parser("evaluate", help="Score a private annotated sample and benchmark local translation.")
    evaluation.add_argument("--reference", required=True, type=Path, help="Private evaluation reference JSON.")
    evaluation.add_argument("--output", required=True, type=Path, help="Separate private directory for metrics, drafts and cache.")
    model_selection = evaluation.add_mutually_exclusive_group()
    model_selection.add_argument("--model", choices=("200m", "1b"), action="append",
                                 help="Benchmark only the specified model. Repeat to compare both.")
    model_selection.add_argument("--score-only", action="store_true", help="Score existing OCR and judge artifacts without translation.")
    evaluation.add_argument("--batch-size", type=_positive_int, default=4)
    evaluation.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluation.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    evaluation.add_argument("--measure-ocr", action="store_true", help="Time fresh OCR on the sample without changing its saved OCR.")
    evaluation.add_argument("--trust-reviewed-code", action="store_true", help="Allow the reviewed local IndicTrans2 checkpoint code.")
    evaluation.set_defaults(handler=_evaluate)
    export = commands.add_parser("export", help="Export Bengali and English manuscripts and offline review.")
    export.add_argument("--formats", type=_export_formats, default=("txt", "html"), help="Comma-separated txt, html, epub, or pdf formats.")
    export.add_argument("--title", help="Title for EPUB and PDF editions. Defaults to the book directory name.")
    export.add_argument("--bengali-font-dir", type=Path, help="Directory containing Noto Serif Bengali fonts and OFL.txt for EPUB.")
    export.set_defaults(handler=_export)
    status = commands.add_parser("status", help="Summarize saved book and review progress.")
    status.set_defaults(handler=_status)
    refinement = commands.add_parser("refine", help="Propose literary edits on explicitly selected passages.")
    refinement.add_argument("--passage", action="append", required=True, help="Aligned passage ID. Repeat to select more passages.")
    refinement.add_argument("--no-context", action="store_true", help="Omit neighboring passages for comparison.")
    refinement.add_argument("--no-glossary", action="store_true", help="Omit approved glossary entries for comparison.")
    refinement.add_argument("--max-new-tokens", type=_positive_int, default=192)
    refinement.set_defaults(handler=_refine)
    refinement_review = commands.add_parser("refinement-review", help="Apply, dismiss, or undo a saved literary proposal.")
    refinement_review.add_argument("--proposal", required=True, help="Proposal ID from the local literary review.")
    refinement_review.add_argument("--action", required=True, choices=("accept", "dismiss", "undo"))
    refinement_review.set_defaults(handler=_refinement_review)
    refinement_benchmark = commands.add_parser("refinement-benchmark", help="Compare saved literary proposals against their baselines.")
    refinement_benchmark.add_argument("--reference", required=True, type=Path, help="Private hash-bound benchmark reference JSON.")
    refinement_benchmark.set_defaults(handler=_refinement_benchmark)
    for command in (ingest, ocr):
        command.add_argument("--limit", type=_positive_int, help="Process only the first N pages.")
    for command in (ingest, ocr, align, review, verification, ocr_review, translation, override,
                    bilingual, bilingual_review, evaluation, export, status, refinement, refinement_review,
                    refinement_benchmark):
        command.add_argument("--book", required=True, type=Path, help="Local book work directory.")
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except BookError as error:
        print(f"novel: {error}", file=sys.stderr)
    except (OSError, UnicodeError) as error:
        print(f"novel: Cannot read or write the book files ({type(error).__name__}).", file=sys.stderr)
    return 1
