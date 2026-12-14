from __future__ import annotations

import pytest
import torch

from src.platform.runtime.native.arch.deepseek_ocr.ar_loop import GenerationParams, filter_top_p, generate, pick_token
from src.platform.runtime.native.arch.deepseek_ocr.config import IMAGE_TOKEN_ID
from src.platform.runtime.native.errors import SamplingCancelled

from ._tiny import tiny_model

PROMPT = [0, 7, 9, 11]


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=21)


def _greedy_by_full_forward(model, prompt: list[int], count: int) -> list[int]:
    ids = list(prompt)
    for _ in range(count):
        tensor = torch.tensor([ids])
        cache = model.new_cache(len(ids))
        logits = model.logits(model.forward_embeddings(model.embed_prompt(tensor, None), cache))
        ids.append(int(logits[0, -1].argmax()))
    return ids[len(prompt):]


def test_greedy_matches_repeated_full_forwards(model):
    result = generate(model, PROMPT, None, GenerationParams(max_new_tokens=10, stop_ids=()))
    assert result.token_ids == _greedy_by_full_forward(model, PROMPT, 10)
    assert not result.stopped
    assert result.prompt_tokens == 4
    assert result.decode_steps == 9


def test_stop_token_ends_generation_without_being_returned(model):
    first = generate(model, PROMPT, None, GenerationParams(max_new_tokens=3, stop_ids=())).token_ids
    result = generate(model, PROMPT, None, GenerationParams(max_new_tokens=3, stop_ids=(first[1],)))
    assert result.stopped
    assert result.token_ids == first[:first.index(first[1])]


def test_should_stop_ends_generation_after_keeping_the_token(model):
    first = generate(model, PROMPT, None, GenerationParams(max_new_tokens=6, stop_ids=())).token_ids
    seen = []

    def should_stop(token):
        seen.append(token)
        return len(seen) == 3

    result = generate(model, PROMPT, None, GenerationParams(max_new_tokens=6, stop_ids=()), should_stop=should_stop)
    assert result.token_ids == first[:3]
    assert result.stopped
    assert result.decode_steps == 2


def test_image_prompt_runs_through_the_loop(model):
    pixels = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    tokens = model.encode_image(pixels)
    prompt = [0, *([IMAGE_TOKEN_ID] * tokens.shape[0]), 5, 6]
    result = generate(model, prompt, tokens, GenerationParams(max_new_tokens=4, stop_ids=()))
    assert len(result.token_ids) == 4
    assert all(0 <= token < 96 for token in result.token_ids)


def test_seeded_sampling_is_reproducible(model):
    params = GenerationParams(max_new_tokens=12, temperature=1.5, top_p=0.95, seed=1234, stop_ids=())
    first = generate(model, PROMPT, None, params).token_ids
    second = generate(model, PROMPT, None, params).token_ids
    assert first == second
    others = {tuple(generate(model, PROMPT, None, GenerationParams(
        max_new_tokens=12, temperature=1.5, seed=seed, stop_ids=())).token_ids) for seed in range(6)}
    assert len(others) > 1


def test_tiny_top_p_reduces_sampling_to_greedy(model):
    greedy = generate(model, PROMPT, None, GenerationParams(max_new_tokens=8, stop_ids=())).token_ids
    sampled = generate(model, PROMPT, None, GenerationParams(
        max_new_tokens=8, temperature=0.7, top_p=1e-6, seed=5, stop_ids=())).token_ids
    assert sampled == greedy


def test_top_p_keeps_the_smallest_covering_set():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    kept = torch.isfinite(filter_top_p(logits, 0.7))
    assert kept.tolist() == [[True, True, False, False]]
    kept = torch.isfinite(filter_top_p(logits, 0.8))
    assert kept.tolist() == [[True, True, False, False]]
    kept = torch.isfinite(filter_top_p(logits, 0.81))
    assert kept.tolist() == [[True, True, True, False]]
    assert filter_top_p(logits, 1.0) is logits
    shuffled = logits[:, [2, 0, 3, 1]]
    assert torch.isfinite(filter_top_p(shuffled, 0.7)).tolist() == [[False, True, False, True]]


def test_pick_token_is_argmax_at_zero_temperature():
    logits = torch.tensor([[0.1, 3.0, -1.0]])
    assert pick_token(logits, GenerationParams(), None).tolist() == [1]


def test_cancellation_reports_the_step_it_stopped_at(model):
    flag = {"cancel": False}

    def on_token(step: int, token: int) -> None:
        if step == 3:
            flag["cancel"] = True

    with pytest.raises(SamplingCancelled) as caught:
        generate(model, PROMPT, None, GenerationParams(max_new_tokens=50, stop_ids=()),
                 is_cancelled=lambda: flag["cancel"], on_token=on_token)
    assert caught.value.step_index == 3
    assert caught.value.block_index == 0


def test_cancellation_inside_the_first_decode_step(model):
    calls = {"count": 0}
    prompt_checks = 1 + model.cfg.lm.num_hidden_layers

    def cancelled() -> bool:
        calls["count"] += 1
        return calls["count"] > prompt_checks

    with pytest.raises(SamplingCancelled) as caught:
        generate(model, PROMPT, None, GenerationParams(max_new_tokens=50, stop_ids=()), is_cancelled=cancelled)
    assert caught.value.step_index == 0
    assert caught.value.block_index == 0


def test_cancellation_before_start(model):
    with pytest.raises(SamplingCancelled):
        generate(model, PROMPT, None, GenerationParams(max_new_tokens=5), is_cancelled=lambda: True)


def test_progress_callback_sees_every_returned_token(model):
    seen = []
    result = generate(model, PROMPT, None, GenerationParams(max_new_tokens=6, stop_ids=()),
                      on_token=lambda step, token: seen.append((step, token)))
    assert [token for _, token in seen] == result.token_ids
    assert [step for step, _ in seen] == list(range(6))


def test_progress_callback_never_sees_the_stop_token(model):
    first = generate(model, PROMPT, None, GenerationParams(max_new_tokens=3, stop_ids=())).token_ids
    seen = []
    result = generate(model, PROMPT, None, GenerationParams(max_new_tokens=3, stop_ids=(first[0],)),
                      on_token=lambda step, token: seen.append(token))
    assert result.stopped and result.token_ids == [] and seen == []


@pytest.mark.parametrize("kwargs, message", [
    ({"max_new_tokens": 0}, "max_new_tokens"),
    ({"temperature": -1.0}, "temperature"),
    ({"temperature": float("nan")}, "temperature"),
    ({"temperature": float("inf")}, "temperature"),
    ({"top_p": 0.0}, "top_p"),
    ({"top_p": 1.5}, "top_p"),
    ({"top_p": float("nan")}, "top_p"),
    ({"top_p": float("inf")}, "top_p"),
])
def test_invalid_parameters_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GenerationParams(**kwargs)


@pytest.mark.parametrize("kwargs", [{"max_new_tokens": 12.0}, {"max_new_tokens": True}, {"max_new_tokens": "8"}, {"seed": 1.5}])
def test_integer_parameters_must_be_integers(kwargs):
    with pytest.raises(TypeError):
        GenerationParams(**kwargs)


def test_default_budget_follows_the_model_card():
    assert GenerationParams().max_new_tokens == 30000


def test_prompt_and_budget_must_fit_the_position_table(model):
    with pytest.raises(ValueError, match="exceed the model's 512 positions"):
        generate(model, PROMPT, None, GenerationParams(max_new_tokens=509))
    with pytest.raises(ValueError, match="empty"):
        generate(model, [], None, GenerationParams(max_new_tokens=5))


def test_cpu_models_decode_without_a_graph(model):
    from src.platform.runtime.native.arch.deepseek_ocr.decode_graph import DecodeGraph, decode_graph_supported

    assert not decode_graph_supported(model)
    result = generate(model, PROMPT, None, GenerationParams(max_new_tokens=3, stop_ids=()))
    assert not result.graphed
    with pytest.raises(RuntimeError, match="CUDA"):
        DecodeGraph(model, model.new_cache(8))


def test_experts_are_packed_by_the_first_single_token_step(model):
    from src.platform.runtime.native.arch.deepseek_ocr.lm import MoE

    moe_layers = [layer.mlp for layer in model.model.layers if isinstance(layer.mlp, MoE)]
    assert moe_layers
    generate(model, PROMPT, None, GenerationParams(max_new_tokens=2, stop_ids=()))
    assert all(layer.packed() for layer in moe_layers)
