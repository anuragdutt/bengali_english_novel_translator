import subprocess
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import pytest

from novel import doctor


@pytest.fixture(autouse=True)
def offline_probes(monkeypatch):
    def missing_package(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor, "distribution_version", missing_package)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)


def test_missing_optional_tools_exit_successfully(capsys):
    assert doctor.run_doctor() == 0

    report = capsys.readouterr().out
    for name in (
        "Poppler (pdftoppm)", "Poppler (pdfinfo)", "Tesseract", "Bengali OCR data",
        "NVIDIA driver", "PyTorch", "CUDA (PyTorch)", "Transformers", "IndicTransToolkit",
    ):
        assert f"[OPTIONAL] {name}:" in report


@pytest.mark.parametrize(
    ("build", "available", "expected"),
    [
        (None, False, "[OPTIONAL] CUDA (PyTorch): PyTorch has no CUDA support"),
        ("12.4", False, "[OPTIONAL] CUDA (PyTorch): build 12.4, no usable CUDA device"),
        ("12.4", True, "[OK] CUDA (PyTorch): build 12.4, visible devices: 2"),
    ],
)
def test_cuda_availability(monkeypatch, capsys, build, available, expected):
    monkeypatch.setattr(doctor, "distribution_version", lambda name: "2.5.1")
    torch = SimpleNamespace(
        version=SimpleNamespace(cuda=build),
        cuda=SimpleNamespace(is_available=lambda: available, device_count=lambda: 2),
    )
    monkeypatch.setattr(doctor, "import_module", lambda name: torch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "private-value")

    assert doctor.run_doctor() == 0

    report = capsys.readouterr().out
    assert "[OK] PyTorch: 2.5.1 installed" in report
    assert expected in report
    assert "[INFO] CUDA_VISIBLE_DEVICES: set by the environment" in report
    assert "private-value" not in report


def test_broken_optional_package_hides_exception_details(monkeypatch, capsys):
    def broken_import(name):
        raise OSError("private-value")

    monkeypatch.setattr(doctor, "distribution_version", lambda name: "2.5.1")
    monkeypatch.setattr(doctor, "import_module", broken_import)

    assert doctor.run_doctor() == 0

    report = capsys.readouterr().out
    assert "[WARNING] PyTorch: 2.5.1 installed, import failed" in report
    assert "private-value" not in report


@pytest.mark.parametrize(
    ("langs", "expected"),
    [
        ("List of available languages:\nben\neng\n", "[OK] Bengali OCR data: ben is available"),
        ("List of available languages:\nben_alt\neng\n", "[OPTIONAL] Bengali OCR data:"),
    ],
)
def test_ocr_language_requires_exact_code(monkeypatch, capsys, langs, expected):
    def run_command(args, **kwargs):
        output = {
            ("tesseract", "--version"): "tesseract 5.3.4\n",
            ("tesseract", "--list-langs"): langs,
            ("pdftoppm", "-v"): "pdftoppm version 24.02.0\n",
            ("pdfinfo", "-v"): "pdfinfo version 24.02.0\n",
        }[tuple(args)]
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(doctor.shutil, "which", lambda name: name if name != "nvidia-smi" else None)
    monkeypatch.setattr(doctor.subprocess, "run", run_command)

    assert doctor.run_doctor() == 0

    report = capsys.readouterr().out
    assert "[OK] Poppler (pdftoppm): 24.02.0" in report
    assert "[OK] Poppler (pdfinfo): 24.02.0" in report
    assert "[OK] Tesseract: 5.3.4" in report
    assert expected in report


def test_failed_external_probe_hides_its_output(monkeypatch, capsys):
    def failed_command(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, output="private-value")

    monkeypatch.setattr(doctor.shutil, "which", lambda name: name if name == "nvidia-smi" else None)
    monkeypatch.setattr(doctor.subprocess, "run", failed_command)

    assert doctor.run_doctor() == 0

    report = capsys.readouterr().out
    assert "[WARNING] NVIDIA driver: driver probe failed" in report
    assert "private-value" not in report


def test_unsupported_python_is_fatal(monkeypatch, capsys):
    with monkeypatch.context() as patch:
        patch.setattr(doctor.sys, "version_info", (3, 10, 0))
        result = doctor.run_doctor()

    assert result == 1
    assert "[ERROR] Python: 3.10.0" in capsys.readouterr().out
