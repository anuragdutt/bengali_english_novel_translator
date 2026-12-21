"""Command-line entry point for the novel pipeline."""

import argparse

from .doctor import run_doctor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="novel", description="Bengali OCR and English translation pipeline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the local environment.")
    doctor.set_defaults(handler=run_doctor)
    args = parser.parse_args(argv)
    return args.handler()
