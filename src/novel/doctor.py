"""Offline checks for the core runtime and optional pipeline tools."""

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as distribution_version
from pathlib import Path

from .book import BookError
from .model_identity import configured_models, local_snapshot


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _run(executable: str, *args: str) -> str | None:
    try:
        result = subprocess.run(
            [executable, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout


def _tool_version(name: str, executable: str | None, flag: str, pattern: str) -> Check:
    if executable is None:
        return Check(name, "OPTIONAL", "executable missing from PATH")
    output = _run(executable, flag)
    match = re.search(pattern, output or "", flags=re.MULTILINE)
    if match is None:
        return Check(name, "WARNING", "version probe failed")
    return Check(name, "OK", match[1])


def _ocr_checks() -> list[Check]:
    tesseract = shutil.which("tesseract")
    checks = [
        _tool_version(
            f"Poppler ({tool})", shutil.which(tool), "-v", rf"^{tool} version ([\d.]+)"
        )
        for tool in ("pdftoppm", "pdfinfo")
    ]
    checks.append(_tool_version("Tesseract", tesseract, "--version", r"^tesseract v?([\d.]+)"))
    if tesseract is None:
        language = Check("Bengali OCR data", "OPTIONAL", "requires Tesseract")
    else:
        output = _run(tesseract, "--list-langs")
        if output is None:
            language = Check("Bengali OCR data", "WARNING", "language probe failed")
        elif "ben" in (line.strip() for line in output.splitlines()):
            language = Check("Bengali OCR data", "OK", "ben is available")
        else:
            language = Check("Bengali OCR data", "OPTIONAL", "ben language data missing")
    return [*checks, language]


def _package(name: str, distribution: str) -> Check:
    try:
        version = distribution_version(distribution)
    except PackageNotFoundError:
        return Check(name, "OPTIONAL", "package missing")
    return Check(name, "OK", f"{version} installed")


def _torch_checks() -> list[Check]:
    package = _package("PyTorch", "torch")
    if package.status == "OPTIONAL":
        return [package, Check("CUDA (PyTorch)", "OPTIONAL", "requires PyTorch")]
    try:
        torch = import_module("torch")
    except Exception:
        return [
            Check("PyTorch", "WARNING", f"{package.detail}, import failed"),
            Check("CUDA (PyTorch)", "OPTIONAL", "requires working PyTorch"),
        ]

    try:
        build = torch.version.cuda
        if build is None:
            cuda = Check("CUDA (PyTorch)", "OPTIONAL", "PyTorch has no CUDA support")
        elif torch.cuda.is_available():
            count = torch.cuda.device_count()
            cuda = Check("CUDA (PyTorch)", "OK", f"build {build}, visible devices: {count}")
        else:
            cuda = Check("CUDA (PyTorch)", "OPTIONAL", f"build {build}, no usable CUDA device")
    except Exception:
        cuda = Check("CUDA (PyTorch)", "WARNING", "runtime probe failed")
    return [package, cuda]


def _nvidia_driver() -> Check:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return Check("NVIDIA driver", "OPTIONAL", "nvidia-smi missing from PATH")
    output = _run(executable, "--query-gpu=driver_version", "--format=csv,noheader")
    if output is None:
        return Check("NVIDIA driver", "WARNING", "driver probe failed")
    versions = output.strip().splitlines()
    if not versions:
        return Check("NVIDIA driver", "OPTIONAL", "no GPUs reported by nvidia-smi")
    if any(re.fullmatch(r"[\d.]+", version) is None for version in versions):
        return Check("NVIDIA driver", "WARNING", "unrecognized nvidia-smi output")
    drivers = ", ".join(sorted(set(versions)))
    return Check("NVIDIA driver", "OK", f"{drivers}, GPUs reported by nvidia-smi: {len(versions)}")


def _pipeline_models(root: Path | None, translator: str) -> list[Check]:
    try:
        identities = configured_models(root, translator)
    except BookError as error:
        return [Check("Model independence", "ERROR", str(error))]
    checks = [Check("Model independence", "OK", "translator, visual OCR and bilingual judges have distinct families")]
    for role, identity in zip(("Translator", "Visual OCR judge", "Bilingual judge"), identities, strict=True):
        cached = (local_snapshot(identity.model_id, identity.revision) / "config.json").is_file()
        detail = f"{identity.model_id} @ {identity.revision[:12]} ({identity.family})"
        checks.append(Check(role, "OK" if cached else "OPTIONAL", detail if cached else f"{detail}, config not cached"))
    return checks


def run_doctor(root: Path | None = None, translator: str = "1b") -> int:
    """Print diagnostic results and return a failure code for core runtime errors."""
    version = ".".join(map(str, sys.version_info[:3]))
    environment = "virtual environment" if sys.prefix != sys.base_prefix else "base environment"
    python = Check("Python", "OK", f"{version}, {environment}")
    if sys.version_info < (3, 11):
        python = Check("Python", "ERROR", f"{version}; requires Python 3.11 or newer")

    print(f"[{python.status}] {python.name}: {python.detail}")
    if python.status == "ERROR":
        return 1

    checks = [
        *_ocr_checks(),
        _nvidia_driver(),
        *_torch_checks(),
        _package("Transformers", "transformers"),
        _package("IndicTransToolkit", "IndicTransToolkit"),
        *_pipeline_models(root, translator),
    ]
    for variable in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if variable in os.environ:
            checks.append(Check(variable, "INFO", "set by the environment"))
    for check in checks:
        print(f"[{check.status}] {check.name}: {check.detail}")
    return int(any(check.status == "ERROR" for check in checks))
