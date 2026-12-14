from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.platform.runtime.native.arch.deepseek_ocr.ar_loop import GenerationParams, generate
from src.platform.runtime.native.arch.deepseek_ocr.config import EOS_ID
from src.platform.runtime.native.arch.deepseek_ocr.lm import ATTENTION_EAGER, ATTENTION_SDPA
from src.platform.runtime.native.arch.deepseek_ocr.preprocess import pad_image, pixel_values
from src.platform.runtime.native.arch.deepseek_ocr.tokenizer import DeepseekOcrTokenizer

pytestmark = [pytest.mark.requires_gpu, pytest.mark.requires_models, pytest.mark.slow]

WEIGHTS_ENV = "POTIONUI_DEEPSEEK_OCR_WEIGHTS"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "deepseek_ocr"
REFERENCE = json.loads((FIXTURES / "reference.json").read_text(encoding="utf-8"))
RECORDS = REFERENCE["images"]
SAME_TORCH = torch.__version__.split("+")[0] == REFERENCE["reference"]["torch"].split("+")[0]
CROSS_VERSION_FEATURE_ERROR = {"sam": 0.02, "clip": 0.05, "projector": 0.10}
MIN_SHARED_PREFIX = 32


@pytest.fixture(scope="module")
def model():
    path = os.environ.get(WEIGHTS_ENV)
    if not path or not Path(path).is_file():
        pytest.skip(f"set {WEIGHTS_ENV} to the Unlimited-SVG or DeepSeek-OCR safetensors file")
    from src.platform.runtime.native.arch.deepseek_ocr.load import load_deepseek_ocr

    loaded = load_deepseek_ocr(path, device="cuda")
    yield loaded
    del loaded
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def features(model):
    encoded = {}
    for record in RECORDS:
        with Image.open(FIXTURES / f"{record['name']}.png") as image:
            encoded[record["name"]] = model.vision_features(pixel_values(pad_image(image, REFERENCE["image_size"])), 16)
    return encoded


def _relative_error(values: torch.Tensor, reference: list[float]) -> float:
    expected = torch.tensor(reference, dtype=torch.float64)
    return float((values.double() - expected).norm() / expected.norm())


def _shared_prefix(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _greedy(model, record, features, impl: str) -> list[int]:
    previous = model.attention_impl
    model.set_attention(impl)
    try:
        result = generate(
            model, record["input_ids"], features[record["name"]].tokens,
            GenerationParams(max_new_tokens=len(record["generated_ids"])),
        )
    finally:
        model.set_attention(previous)
    return result.token_ids + ([EOS_ID] if result.stopped else [])


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["name"])
def test_vision_features_match_the_reference(features, record):
    encoded = features[record["name"]]
    for key, tensor in (("sam", encoded.sam), ("clip", encoded.clip), ("projector", encoded.projected)):
        stats = record[key]
        assert list(tensor.shape) == stats["shape"]
        sample = tensor.float().flatten().cpu()[torch.tensor(stats["sample_index"])]
        error = _relative_error(sample, stats["sample"])
        print(f"{record['name']} {key} relative error {error:.3g}")
        assert error <= (1e-6 if SAME_TORCH else CROSS_VERSION_FEATURE_ERROR[key])


def test_query_chunking_is_exact_at_full_size(model, features):
    record = RECORDS[0]
    with Image.open(FIXTURES / f"{record['name']}.png") as image:
        pixels = pixel_values(pad_image(image, REFERENCE["image_size"]))
    assert torch.equal(model.encode_image(pixels, query_rows=8), model.encode_image(pixels, query_rows=32))
    assert torch.equal(model.encode_image(pixels, query_rows=16), features[record["name"]].tokens)


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["name"])
def test_eager_greedy_generation_matches_the_reference(model, features, record):
    produced = _greedy(model, record, features, ATTENTION_EAGER)
    shared = _shared_prefix(produced, record["generated_ids"])
    print(f"{record['name']} eager greedy: {shared}/{len(record['generated_ids'])} reference tokens reproduced")
    if SAME_TORCH:
        assert produced == record["generated_ids"]
        assert DeepseekOcrTokenizer().decode(produced) == record["decoded"]
    else:
        assert shared >= MIN_SHARED_PREFIX


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["name"])
def test_sdpa_greedy_generation_follows_the_reference(model, features, record):
    produced = _greedy(model, record, features, ATTENTION_SDPA)
    shared = _shared_prefix(produced, record["generated_ids"])
    print(f"{record['name']} sdpa greedy: {shared}/{len(record['generated_ids'])} reference tokens reproduced")
    assert shared >= MIN_SHARED_PREFIX


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["name"])
def test_first_token_logits_match_the_reference(model, features, record):
    cache = model.new_cache(len(record["input_ids"]))
    ids = torch.tensor([record["input_ids"]])
    logits = model.logits(model.forward_embeddings(model.embed_prompt(ids, features[record["name"]].tokens), cache))[0, -1]
    top = logits.topk(5)
    expected = record["first_logits_top5"][0]
    assert top.indices.tolist()[0] == expected["ids"][0]
    if SAME_TORCH:
        assert top.indices.tolist() == expected["ids"]
        assert top.values.tolist() == pytest.approx(expected["values"], abs=1e-6)
    else:
        assert top.values.tolist()[0] == pytest.approx(expected["values"][0], abs=2.0)


def _pair(model, features, record, params, impl):
    previous = model.attention_impl
    model.set_attention(impl)
    try:
        graphed = generate(model, record["input_ids"], features[record["name"]].tokens, params)
        stepped = generate(model, record["input_ids"], features[record["name"]].tokens, params, cuda_graph=False)
    finally:
        model.set_attention(previous)
    return graphed, stepped


@pytest.mark.parametrize("impl", [ATTENTION_EAGER, ATTENTION_SDPA])
def test_graph_decoding_matches_the_stepped_decoding(model, features, impl):
    record = RECORDS[1]
    graphed, stepped = _pair(model, features, record, GenerationParams(max_new_tokens=len(record["generated_ids"])), impl)
    print(f"{record['name']} {impl} decode: {graphed.tokens_per_second:.1f} tokens/s graphed, "
          f"{stepped.tokens_per_second:.1f} stepped, capture {graphed.capture_seconds * 1000:.0f} ms")
    assert graphed.graphed and not stepped.graphed
    assert graphed.token_ids == stepped.token_ids


def test_graph_decoding_matches_the_stepped_decoding_when_sampling(model, features):
    record = RECORDS[2]
    params = GenerationParams(max_new_tokens=160, temperature=0.8, top_p=0.9, seed=1234)
    graphed, stepped = _pair(model, features, record, params, ATTENTION_EAGER)
    assert graphed.graphed
    assert graphed.token_ids == stepped.token_ids
    assert graphed.token_ids != record["generated_ids"][: len(graphed.token_ids)]


def test_two_graphed_generations_in_a_row_agree(model, features):
    record = RECORDS[3]
    params = GenerationParams(max_new_tokens=len(record["generated_ids"]))
    first = generate(model, record["input_ids"], features[record["name"]].tokens, params)
    second = generate(model, record["input_ids"], features[record["name"]].tokens, params)
    assert first.graphed and second.graphed
    assert first.token_ids == second.token_ids
    assert first.token_ids == record["generated_ids"][:-1] or not SAME_TORCH
