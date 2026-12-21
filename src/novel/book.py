"""Durable Stage 2 book files."""

import fcntl
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


class BookError(Exception):
    """An actionable error that can be shown without exposing book content."""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def digest(value) -> str:
    return text_hash(json.dumps(value, ensure_ascii=False, sort_keys=True))


@contextmanager
def book_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def staged_file(path: Path, *, replace: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        yield staging
        with staging.open("rb") as stream:
            os.fsync(stream.fileno())
        if replace:
            staging.replace(path)
        else:
            try:
                os.link(staging, path)
            except FileExistsError:
                pass
    finally:
        staging.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    with staged_file(path) as staging:
        staging.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_editable(path: Path, text: str) -> None:
    if not path.exists():
        with staged_file(path, replace=False) as staging:
            staging.write_text(text, encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_manifest(root: Path) -> dict:
    try:
        manifest = read_json(root / "manifest.json")
    except (OSError, ValueError):
        raise BookError("Cannot read the book manifest. Run novel ingest first.") from None
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise BookError("Unsupported book manifest version.")
    return manifest


def source_record(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def run_tool(command: list[str], *, timeout: int = 180) -> str:
    """Capture tool diagnostics privately and surface only the failure category."""
    name = Path(command[0]).name
    try:
        result = subprocess.run(
            command, capture_output=True, encoding="utf-8", errors="replace",
            check=True, timeout=timeout, env={**os.environ, "LC_ALL": "C"},
        )
    except FileNotFoundError:
        raise BookError(f"{name} was not found on PATH.") from None
    except subprocess.TimeoutExpired:
        raise BookError(f"{name} timed out.") from None
    except subprocess.CalledProcessError as error:
        raise BookError(f"{name} failed with exit code {error.returncode}.") from None
    except OSError:
        raise BookError(f"Could not run {name}.") from None
    return result.stdout
