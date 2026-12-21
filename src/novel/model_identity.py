"""Resolve pinned checkpoint identities and enforce independent reviewers."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .book import BookError, read_json

OCR_MODEL = ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17")
TRANSLATION_JUDGE = ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c")
LITERARY_EDITOR = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
TRANSLATORS = {
    "1b": ("ai4bharat/indictrans2-indic-en-1B", "ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a"),
    "200m": ("ai4bharat/indictrans2-indic-en-dist-200M", "d66a2122ad6d28184f3dc3797b652bd80ae3f65f"),
}
KNOWN = {model.lower(): "indictrans2" for model, _ in TRANSLATORS.values()}
KNOWN.update({OCR_MODEL[0].lower(): "qwen3-vl", TRANSLATION_JUDGE[0].lower(): "gemma4",
              LITERARY_EDITOR[0].lower(): "qwen3"})
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
COMMIT = re.compile(r"[a-f0-9]{40}")


@dataclass(frozen=True)
class Identity:
    model_id: str
    revision: str
    family: str


def local_snapshot(model_id: str, revision: str) -> Path:
    default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    home = Path(os.environ.get("HF_HOME", default_cache)).expanduser()
    cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub"))).expanduser()
    return cache / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision


def _model_family(model_type: str) -> str:
    name = re.sub(r"[^a-z0-9]", "", model_type.casefold())
    for prefix, family in (("qwen3vl", "qwen3-vl"), ("gemma4", "gemma4"), ("indictrans", "indictrans2")):
        if name.startswith(prefix):
            return family
    return name


def resolve_identity(model_id: str, revision: str) -> Identity:
    if (not isinstance(model_id, str) or not REPO_ID.fullmatch(model_id) or ".." in model_id or
            "--" in model_id or not isinstance(revision, str) or not COMMIT.fullmatch(revision)):
        raise BookError("A reviewer checkpoint must be a Hub repository with a pinned 40-character revision.")
    expected = KNOWN.get(model_id.lower())
    config = local_snapshot(model_id, revision) / "config.json"
    try:
        data = read_json(config)
    except FileNotFoundError:
        if expected:
            return Identity(model_id, revision, expected)
        raise BookError("Cannot determine a configured checkpoint family without its pinned local config.json.") from None
    except (OSError, ValueError):
        raise BookError("Cannot read a configured checkpoint's pinned config.json.") from None
    value = data.get("model_type") if isinstance(data, dict) else None
    if not isinstance(value, str) or not _model_family(value):
        raise BookError("The configured checkpoint does not declare a model family.")
    family = _model_family(value)
    if expected and family != expected:
        raise BookError("The cached checkpoint family disagrees with its configured repository.")
    return Identity(model_id, revision, family)


def ensure_independent(judge: Identity, *authors: Identity) -> None:
    if any(judge.model_id.casefold() == author.model_id.casefold() or judge.family == author.family for author in authors):
        raise BookError("The reviewer and the OCR judge, translator and rewriter must use independent model families.")


def configured_models(root: Path | None = None, translator: str = "1b") -> tuple[Identity, Identity, Identity]:
    config = {}
    if root:
        try:
            config = read_json(root / "models.json")
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            raise BookError("Cannot read models.json.") from None
    if not isinstance(config, dict) or config.keys() - {"ocr_judge", "translation_judge"}:
        raise BookError("models.json accepts only ocr_judge and translation_judge checkpoint objects.")

    def judge(name, default):
        if name not in config:
            return resolve_identity(*default)
        spec = config[name]
        if not isinstance(spec, dict) or spec.keys() != {"model_id", "revision"}:
            raise BookError("Each judge in models.json needs model_id and revision.")
        return resolve_identity(spec["model_id"], spec["revision"])

    first_pass = resolve_identity(*TRANSLATORS[translator])
    ocr = judge("ocr_judge", OCR_MODEL)
    bilingual = judge("translation_judge", TRANSLATION_JUDGE)
    ensure_independent(ocr, first_pass)
    ensure_independent(bilingual, ocr, first_pass)
    if ocr.family != "qwen3-vl" or bilingual.family != "gemma4":
        raise BookError("The available OCR judge backend requires Qwen3-VL and the bilingual backend requires Gemma 4.")
    return first_pass, ocr, bilingual
