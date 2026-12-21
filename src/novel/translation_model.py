"""IndicTrans2 inference on an explicitly approved, locally cached revision."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .book import BookError, read_json
from .model_identity import TRANSLATORS

MODELS = TRANSLATORS
SOURCE_LANG = "ben_Beng"
TARGET_LANG = "eng_Latn"
PREPROCESSING_VERSION = 1
CLAUSE_BOUNDARY = re.compile(r"(?<=[।॥!?;,:…])\s+")
SNAPSHOT_FILES = (
    "config.json", "tokenizer_config.json", "configuration_indictrans.py", "modeling_indictrans.py",
    "tokenization_indictrans.py", "model.safetensors", "model.SRC", "model.TGT", "dict.SRC.json", "dict.TGT.json",
)


class PassageError(Exception):
    """A passage could not be generated. Its error code is safe to persist."""


class BatchMemoryError(Exception):
    """CUDA ran out of memory while generating a batch."""


@dataclass(frozen=True)
class TranslationResult:
    english: str
    source_tokens: int
    generated_tokens: int
    chunks: int
    capped: bool


@dataclass(frozen=True)
class ModelSettings:
    model: str
    device: str
    precision: str
    beams: int
    max_new_tokens: int

    def provenance(self) -> dict:
        dependencies = {}
        for package in ("torch", "transformers", "huggingface-hub", "sentencepiece", "IndicTransToolkit"):
            try:
                dependencies[package] = version(package)
            except PackageNotFoundError:
                dependencies[package] = None
        model_id, revision = MODELS[self.model]
        return {"model_id": model_id, "revision": revision, "license": "MIT",
                "source_lang": SOURCE_LANG, "target_lang": TARGET_LANG,
                "preprocessing_version": PREPROCESSING_VERSION,
                "device": self.device, "precision": self.precision, "beams": self.beams,
                "max_new_tokens": self.max_new_tokens, "use_decoder_cache": False,
                "dependencies": dependencies}


def normalize(text: str, verse: bool) -> str:
    text = unicodedata.normalize("NFC", text)
    if verse:
        return "\n".join(" ".join(line.split()) for line in text.splitlines())
    return " ".join(text.split())


def split_input(text: str, fits: Callable[[str], bool]) -> list[str]:
    """Divide oversized input between clauses or words without dropping text."""
    if fits(text):
        return [text]
    midpoint = len(text) / 2
    boundaries = list(CLAUSE_BOUNDARY.finditer(text))
    interior = [match for match in boundaries if midpoint / 2 <= match.start() <= midpoint * 1.5]
    choices = interior or list(re.finditer(r"\s+", text))
    choices = [match for match in choices if match.start() and match.end() < len(text)]
    if not choices:
        raise PassageError("input_exceeds_limit_without_safe_boundary")
    cut = min(choices, key=lambda match: abs(match.start() - midpoint))
    return split_input(text[:cut.start()], fits) + split_input(text[cut.end():], fits)


def _local_snapshot(model_id: str, revision: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:
        raise BookError("Install the translation extra to load IndicTrans2.") from None
    try:
        return Path(snapshot_download(repo_id=model_id, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        raise BookError("The pinned IndicTrans2 checkpoint is absent from the local Hugging Face cache. "
                        "Request access and download the revision documented in the README.") from None


def _reviewed_snapshot(path: Path) -> None:
    """Allow only the expected in-repository custom classes and safe weights."""
    missing = [filename for filename in SNAPSHOT_FILES if not (path / filename).is_file()]
    if missing:
        raise BookError(f"The pinned local IndicTrans2 snapshot is incomplete. Missing {', '.join(missing)}.")
    expected = {
        "AutoConfig": {"configuration_indictrans.IndicTransConfig"},
        "AutoModelForSeq2SeqLM": {"modeling_indictrans.IndicTransForConditionalGeneration"},
        "AutoTokenizer": {"tokenization_indictrans.IndicTransTokenizer"},
    }
    try:
        config = read_json(path / "config.json")
        tokenizer = read_json(path / "tokenizer_config.json")
        for metadata in (config, tokenizer):
            for name, targets in metadata.get("auto_map", {}).items():
                values = targets if isinstance(targets, list) else [targets]
                if name not in expected or not all(target is None or target in expected[name] for target in values):
                    raise BookError("Checkpoint contains an unexpected custom class. Review its configuration.")
    except (OSError, ValueError, TypeError, AttributeError):
        raise BookError("Cannot validate the pinned local IndicTrans2 configuration.") from None


def load_backend(settings: ModelSettings, *, trust_reviewed_code: bool):
    if not trust_reviewed_code:
        raise BookError("IndicTrans2 needs custom checkpoint code. Inspect the pinned code, then use --trust-reviewed-code.")
    model_id, revision = MODELS[settings.model]
    snapshot = _local_snapshot(model_id, revision)
    _reviewed_snapshot(snapshot)
    try:
        import torch
        from IndicTransToolkit.processor import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        raise BookError("Install the translation extra to load IndicTrans2.") from None
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise BookError("No CUDA device is available to the current PyTorch process.")
    if settings.precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise BookError("The selected CUDA device does not support bfloat16.")
    options = {"local_files_only": True, "trust_remote_code": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(snapshot, **options, use_fast=False)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            snapshot, **options, use_safetensors=True, dtype=getattr(torch, settings.precision),
        ).to(settings.device).eval()
    except torch.cuda.OutOfMemoryError:
        raise BookError("The configured CUDA device cannot hold the checkpoint. Use CPU or an assigned GPU with more memory.") from None
    except Exception as error:
        raise BookError(f"The pinned IndicTrans2 checkpoint could not load ({type(error).__name__}).") from None
    return IndicTransBackend(torch, IndicProcessor, tokenizer, model, settings)


class IndicTransBackend:
    def __init__(self, torch, processor, tokenizer, model, settings: ModelSettings):
        self.torch = torch
        self.processor = processor
        self.tokenizer = tokenizer
        self.model = model
        self.settings = settings
        source_positions = getattr(model.config, "max_source_positions", None)
        tokenizer_limit = getattr(tokenizer, "model_max_length", None)
        target_positions = getattr(model.config, "max_target_positions", None)
        limits = [limit for limit in (source_positions, tokenizer_limit) if isinstance(limit, int) and 1 < limit < 10**9]
        if not limits or not isinstance(target_positions, int) or target_positions < 2:
            raise BookError("The checkpoint does not declare usable source and target positions.")
        self.source_limit = min(limits)
        self.max_new_tokens = min(settings.max_new_tokens, target_positions - 1)

    def _prepare(self, processor, texts: list[str]) -> list[str]:
        return processor.preprocess_batch(texts, src_lang=SOURCE_LANG, tgt_lang=TARGET_LANG)

    def _fits(self, text: str) -> bool:
        # Measurement uses an independent entity queue from the generation batch.
        prepared = self._prepare(self.processor(inference=True), [text])
        tokens = self.tokenizer(prepared, truncation=False, verbose=False)["input_ids"][0]
        return len(tokens) <= self.source_limit

    def _generate(self, texts: list[str]) -> list[TranslationResult]:
        processor = self.processor(inference=True)
        prepared = self._prepare(processor, texts)
        if len(prepared) != len(texts):
            raise PassageError("incomplete_preprocessing")
        inputs = self.tokenizer(prepared, truncation=False, padding=True, return_attention_mask=True, return_tensors="pt")
        if inputs["input_ids"].shape[-1] > self.source_limit:
            raise PassageError("prepared_input_exceeds_limit")
        source_counts = inputs["attention_mask"].sum(dim=1).tolist()
        with self.torch.inference_mode():
            generated = self.model.generate(
                input_ids=inputs["input_ids"].to(self.settings.device),
                attention_mask=inputs["attention_mask"].to(self.settings.device),
                do_sample=False, num_beams=self.settings.beams, num_return_sequences=1,
                # The pinned model expects tuple caches and cannot read DynamicCache.
                use_cache=False,
                max_new_tokens=self.max_new_tokens, forced_eos_token_id=None,
            ).cpu()
        decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        if len(decoded) != len(texts):
            raise PassageError("incomplete_generation")
        english = processor.postprocess_batch(decoded, lang=TARGET_LANG)
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        results = []
        for text, source_count, output in zip(english, source_counts, generated.tolist(), strict=True):
            output = output[1:]
            end = next((index + 1 for index, token in enumerate(output) if token in eos_ids), None)
            count = end if end is not None else len(output)
            result = text.strip()
            if not result:
                raise PassageError("empty_translation")
            results.append(TranslationResult(result, source_count, count, 1, end is None))
        return results

    def translate(self, passages: list[tuple[str, bool]], batch_size: int) -> list[TranslationResult]:
        results = []
        try:
            partitions = [[split_input(line, self._fits) if line else [] for line in (text.split("\n") if verse else [text])]
                          for text, verse in passages]
            chunks = [chunk for passage in partitions for line in passage for chunk in line]
            for start in range(0, len(chunks), batch_size):
                results.extend(self._generate(chunks[start:start + batch_size]))
        except self.torch.cuda.OutOfMemoryError:
            raise BatchMemoryError from None
        except PassageError:
            raise
        except Exception as error:
            raise PassageError(f"generation_{type(error).__name__}") from None
        parts = iter(results)
        output = []
        for passage in partitions:
            lines = [[next(parts) for _ in line] for line in passage]
            translated = [part for line in lines for part in line]
            output.append(TranslationResult(
                "\n".join(" ".join(part.english for part in line) for line in lines),
                sum(part.source_tokens for part in translated), sum(part.generated_tokens for part in translated),
                len(translated), any(part.capped for part in translated),
            ))
        return output
