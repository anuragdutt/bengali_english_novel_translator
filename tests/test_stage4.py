import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from novel import cli, translate
from novel.book import BookError, write_json
from novel.translation_model import BatchMemoryError, IndicTransBackend, ModelSettings, PassageError, TranslationResult
from novel.translation_model import _reviewed_snapshot, load_backend, normalize, split_input


def _case(root, text):
    (root / "bn").mkdir()
    source = root / "bn/00001.txt"
    source.write_text(text, encoding="utf-8")
    write_json(root / "manifest.json", {"version": 1, "kind": "text", "pages": [
        {"id": "00001", "scan_index": 1, "ingest_status": "text"},
    ]})
    assert cli.main(["align", "--book", str(root)]) == 0
    return source


def _translate(root, *args):
    return cli.main(["translate", "--book", str(root), "--model", "200m", *args])


def _records(root, name="translations.jsonl"):
    return [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines()]


def _result(text="An English sentence.", *, capped=False):
    return TranslationResult(text, 5, 4, 1, capped)


def test_cache_keeps_passages_distinct_and_regenerates_only_edits(tmp_path, monkeypatch):
    path = _case(tmp_path, "মীরা এল। মীরা এল। সে হাসল।\n")
    calls = []

    def generate(inputs, size):
        calls.extend(text for text, _ in inputs)
        return [_result() for _ in inputs]

    monkeypatch.setattr(translate, "load_backend", lambda *args, **kwargs: SimpleNamespace(translate=generate))
    assert _translate(tmp_path) == 0
    initial = _records(tmp_path)
    assert calls == ["মীরা এল।", "সে হাসল।"]
    assert len({row["id"] for row in initial}) == 3
    assert initial[0]["cache_key"] == initial[1]["cache_key"]

    def unexpected(*args, **kwargs):
        pytest.fail("the backend loaded on an unchanged rerun")

    with monkeypatch.context() as context:
        context.setattr(translate, "load_backend", unexpected)
        assert _translate(tmp_path, "--batch-size", "1") == 0
    assert _records(tmp_path) == initial
    path.write_text("মীরা এল। মীরা এল। সে দৌড়াল।\n", encoding="utf-8")
    assert _translate(tmp_path) == 1
    assert cli.main(["align", "--book", str(tmp_path)]) == 0
    assert _translate(tmp_path) == 0
    assert calls == ["মীরা এল।", "সে হাসল।", "সে দৌড়াল।"]
    new = _records(tmp_path)
    assert new[:2] == initial[:2]
    assert new[2]["id"] == initial[2]["id"] and new[2]["source_sha256"] != initial[2]["source_sha256"]


def test_resume_commits_generated_batches_and_marks_capped_outputs(tmp_path, monkeypatch):
    _case(tmp_path, "মীরা এল। রীনা এল। মীনা এল।\n")
    calls = []

    def generate(inputs, size):
        assert size == 1
        text = inputs[0][0]
        calls.append(text)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return [_result(capped=text == "মীনা এল।")]

    monkeypatch.setattr(translate, "load_backend", lambda *args, **kwargs: SimpleNamespace(translate=generate))
    assert _translate(tmp_path, "--batch-size", "1") == 130
    assert [row["status"] for row in _records(tmp_path)] == ["translated", "pending", "pending"]
    assert _translate(tmp_path, "--batch-size", "1") == 0
    assert calls == ["মীরা এল।", "রীনা এল।", "রীনা এল।", "মীনা এল।"]
    assert [row["status"] for row in _records(tmp_path)] == ["translated", "translated", "capped"]


def test_batch_reduction_isolates_failed_passage_without_losing_others(tmp_path, monkeypatch):
    _case(tmp_path, "মীরা এল। রীনা এল। মীনা এল।\n")
    calls = []

    def generate(inputs, size):
        calls.append((len(inputs), size))
        if size > 2:
            raise BatchMemoryError
        if any(text == "রীনা এল।" for text, _ in inputs):
            raise PassageError("input_exceeds_limit_without_safe_boundary")
        return [_result() for _ in inputs]

    monkeypatch.setattr(translate, "load_backend", lambda *args, **kwargs: SimpleNamespace(translate=generate))
    assert _translate(tmp_path, "--batch-size", "4") == 1
    assert calls == [(3, 4), (2, 2), (1, 1), (1, 1), (1, 1)]
    contents = _records(tmp_path)
    assert [row["status"] for row in contents] == ["translated", "failed", "translated"]
    assert contents[1]["english"] is None
    assert contents[1]["error"] == "input_exceeds_limit_without_safe_boundary"


def test_manual_translation_survives_changes_and_is_flagged_stale(tmp_path, monkeypatch):
    source = _case(tmp_path, "মীরা এল।\n")
    identifier = _records(tmp_path, "segments.jsonl")[0]["id"]
    replacement = tmp_path / "manual.txt"
    replacement.write_text("Mira arrived.", encoding="utf-8")
    assert cli.main(["override-translation", "--book", str(tmp_path), "--passage", identifier,
                     "--from-file", str(replacement)]) == 0
    monkeypatch.setattr(translate, "load_backend", lambda *args, **kwargs: pytest.fail("manual passage ran inference"))
    assert _translate(tmp_path) == 0
    assert _records(tmp_path)[0]["status"] == "manual"
    source.write_text("মীরা চলে গেল।\n", encoding="utf-8")
    assert cli.main(["align", "--book", str(tmp_path)]) == 0
    assert _translate(tmp_path) == 0
    record = _records(tmp_path)[0]
    assert record["status"] == "stale_manual" and record["english"] == "Mira arrived."
    assert record["override_source_sha256"] != record["source_sha256"]


def test_model_guards_prevent_unapproved_execution_and_unsafe_splitting():
    with pytest.raises(BookError, match="trust-reviewed-code"):
        load_backend(ModelSettings("200m", "cpu", "float32", 5, 255), trust_reviewed_code=False)
    source = "মীরা এল। তারপর সে হাসল। আজ ভালো দিন।"
    parts = split_input(source, lambda value: len(value.split()) <= 3)
    assert " ".join(parts) == source
    assert all(len(part.split()) <= 3 for part in parts)
    with pytest.raises(PassageError, match="safe_boundary"):
        split_input("বাংলা", lambda value: False)
    assert normalize("   খাতা\r\nকলম  ", verse=True) == "খাতা\nকলম"


def test_partial_hub_cache_reports_missing_code_and_weights(tmp_path):
    (tmp_path / "LICENSE").write_text("MIT", encoding="utf-8")
    with pytest.raises(BookError, match=r"incomplete.*config\.json.*model\.safetensors"):
        _reviewed_snapshot(tmp_path)


def test_backend_reassembles_verse_and_respects_model_position_limits(monkeypatch):
    settings = ModelSettings("200m", "cpu", "float32", 5, 255)
    model = SimpleNamespace(config=SimpleNamespace(max_source_positions=4, max_target_positions=8))
    tokenizer = SimpleNamespace(model_max_length=12)
    backend = IndicTransBackend(None, None, tokenizer, model, settings)
    assert backend.source_limit == 4
    assert backend.max_new_tokens == 7
    monkeypatch.setattr(backend, "_fits", lambda text: len(text.split()) <= 2)
    seen = []

    def generate(texts):
        seen.extend(texts)
        return [_result(value, capped=value == "তৃতীয়") for value in texts]

    monkeypatch.setattr(backend, "_generate", generate)
    result, = backend.translate([("প্রথম দ্বিতীয় তৃতীয়\nশেষ", True)], batch_size=2)
    assert " ".join(seen) == "প্রথম দ্বিতীয় তৃতীয় শেষ"
    assert result.english == "প্রথম দ্বিতীয় তৃতীয়\nশেষ"
    assert result.chunks == 3 and result.capped


def test_inference_uses_the_same_entity_queue_and_identifies_eos():
    class Tensor:
        def __init__(self, values):
            self.values = values
            self.shape = (len(values), len(values[0]))

        def sum(self, dim):
            assert dim == 1
            return SimpleNamespace(tolist=lambda: [sum(row) for row in self.values])

        def to(self, device):
            assert device == "cpu"
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self.values

    class Processor:
        def __init__(self, inference):
            assert inference
            self.loaded = False

        def preprocess_batch(self, texts, src_lang, tgt_lang):
            assert (src_lang, tgt_lang) == ("ben_Beng", "eng_Latn")
            self.loaded = True
            return texts

        def postprocess_batch(self, texts, lang):
            assert self.loaded and lang == "eng_Latn"
            return texts

    class Tokenizer:
        model_max_length = 12

        def __call__(self, texts, **kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids": Tensor([[3, 4], [5, 6]]), "attention_mask": Tensor([[1, 1], [1, 1]])}

        def batch_decode(self, generated, **kwargs):
            assert kwargs["skip_special_tokens"]
            return ["Mira came.", "Rina ran"]

    def generate(**kwargs):
        assert kwargs["max_new_tokens"] == 3 and kwargs["forced_eos_token_id"] is None
        assert kwargs["use_cache"] is False
        return Tensor([[2, 8, 2, 1], [2, 9, 10, 11]])

    model = SimpleNamespace(config=SimpleNamespace(max_source_positions=12, max_target_positions=4),
                            generation_config=SimpleNamespace(eos_token_id=2), generate=generate)
    settings = ModelSettings("200m", "cpu", "float32", 5, 255)
    backend = IndicTransBackend(SimpleNamespace(inference_mode=nullcontext), Processor, Tokenizer(), model, settings)
    first, second = backend._generate(["মীরা এল।", "রীনা দৌড়াল।"])
    assert first.generated_tokens == 2 and not first.capped
    assert second.generated_tokens == 3 and second.capped


def test_gpu_workers_partition_unique_translation_inputs_once(tmp_path, monkeypatch):
    _case(tmp_path, "মীরা এল। মীরা এল। সে হাসল। সে দৌড়াল।")
    attempts = []

    def generate(inputs, size):
        attempts.append([text for text, _ in inputs])
        return [_result() for _ in inputs]

    def dispatch(target, arguments, *, device, count):
        assert (device, count) == ("cuda", 2)
        for index in range(count):
            target(*arguments, index, count)

    monkeypatch.setattr(translate, "load_backend", lambda *args, **kwargs: SimpleNamespace(translate=generate))
    monkeypatch.setattr(translate, "run_gpu_workers", dispatch)
    assert _translate(tmp_path, "--device", "cuda", "--workers", "2") == 0
    assert attempts == [["মীরা এল।", "সে দৌড়াল।"], ["সে হাসল।"]]
    assert [row["status"] for row in _records(tmp_path)] == ["translated"] * 4
    assert _translate(tmp_path, "--device", "cuda", "--workers", "2") == 0
    assert len(attempts) == 2
