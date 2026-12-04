from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.platform.runtime.native.arch.deepseek_ocr.config import IMAGE_TOKEN_ID
from src.platform.runtime.native.arch.deepseek_ocr.lm import ATTENTION_EAGER, ATTENTION_SDPA
from src.platform.runtime.native.arch.deepseek_ocr.positions import rel_pos_table
from src.platform.runtime.native.arch.deepseek_ocr.sam import window_partition, window_unpartition

from ._tiny import tiny_model


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=11)


def _reference_global_attention(attn, x: torch.Tensor) -> torch.Tensor:
    batch, height, width, _ = x.shape
    qkv = attn.qkv(x).reshape(batch, height * width, 3, attn.heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, batch * attn.heads, height * width, -1).unbind(0)
    table_h = rel_pos_table(height, height, attn.rel_pos_h)
    table_w = rel_pos_table(width, width, attn.rel_pos_w)
    grid = q.reshape(batch * attn.heads, height, width, -1)
    rel_h = torch.einsum("bhwc,hkc->bhwk", grid, table_h).reshape(batch * attn.heads, height * width, height, 1)
    rel_w = torch.einsum("bhwc,wkc->bhwk", grid, table_w).reshape(batch * attn.heads, height * width, 1, width)
    bias = (rel_h + rel_w).view(batch, attn.heads, height * width, height * width)
    out = F.scaled_dot_product_attention(
        q.view(batch, attn.heads, height * width, -1), k.view(batch, attn.heads, height * width, -1),
        v.view(batch, attn.heads, height * width, -1), attn_mask=bias,
    )
    out = out.view(batch, attn.heads, height, width, -1).permute(0, 2, 3, 1, 4).reshape(batch, height, width, -1)
    return attn.proj(out)


@pytest.mark.parametrize("rows", [None, 1, 3, 5, 16, 40])
def test_query_chunked_global_attention_matches_the_full_bias(model, rows):
    attn = model.model.sam_model.blocks[1].attn
    x = torch.randn(1, 16, 16, 32, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        torch.testing.assert_close(attn(x, rows), _reference_global_attention(attn, x), atol=1e-5, rtol=1e-4)


def test_whole_encoder_is_invariant_to_the_query_chunk(model):
    pixels = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    full = model.vision_features(pixels, query_rows=None)
    chunked = model.vision_features(pixels, query_rows=2)
    torch.testing.assert_close(chunked.tokens, full.tokens, atol=2e-4, rtol=1e-3)


def test_window_partition_round_trips_with_padding():
    x = torch.randn(2, 16, 13, 5)
    windows, padded = window_partition(x, 3)
    assert windows.shape == (2 * 6 * 5, 3, 3, 5)
    assert padded == (18, 15)
    torch.testing.assert_close(window_unpartition(windows, 3, padded, (16, 13)), x)


def test_encoded_image_layout(model):
    features = model.vision_features(torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(2)))
    assert features.sam.shape == (1, 128, 4, 4)
    assert features.clip.shape == (1, 17, 128)
    assert features.clip.dtype == torch.float32
    assert features.projected.shape == (1, 16, 64)
    tokens = features.tokens
    assert tokens.shape == (model.cfg.image_token_count, 64)
    newline = model.model.image_newline
    for row in range(4):
        torch.testing.assert_close(tokens[row * 5:row * 5 + 4], features.projected[0, row * 4:row * 4 + 4])
        torch.testing.assert_close(tokens[row * 5 + 4], newline)
    torch.testing.assert_close(tokens[-1], model.model.view_seperator)


@pytest.mark.parametrize("bad", [(1, 3, 64, 48), (1, 3, 72, 72), (2, 3, 64, 64), (1, 1, 64, 64)])
def test_encoder_refuses_unsupported_shapes(model, bad):
    with pytest.raises(ValueError):
        model.vision_features(torch.zeros(bad))


def test_prompt_embedding_places_image_tokens(model):
    image_tokens = torch.randn(3, 64)
    ids = torch.tensor([[0, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 5, 6]])
    embeddings = model.embed_prompt(ids, image_tokens)
    torch.testing.assert_close(embeddings[0, 1:4], image_tokens)
    torch.testing.assert_close(embeddings[0, 4], model.model.embed_tokens.weight[5])
    with pytest.raises(ValueError, match="3 image slots but 2"):
        model.embed_prompt(ids, image_tokens[:2])
    with pytest.raises(ValueError, match="3 image slots but 0"):
        model.embed_prompt(ids, None)


def _full_logits(model, ids: torch.Tensor) -> torch.Tensor:
    cache = model.new_cache(ids.shape[1])
    return model.logits(model.forward_embeddings(model.embed_prompt(ids, None), cache))


@pytest.mark.parametrize("impl", [ATTENTION_SDPA, ATTENTION_EAGER])
def test_kv_cache_steps_match_a_full_forward(model, impl):
    previous = model.attention_impl
    model.set_attention(impl)
    try:
        ids = torch.randint(0, 96, (1, 12), generator=torch.Generator().manual_seed(3))
        full = _full_logits(model, ids)
        cache = model.new_cache(20)
        hidden = model.forward_embeddings(model.embed_prompt(ids[:, :5], None), cache)
        torch.testing.assert_close(model.logits(hidden), full[:, :5], atol=1e-4, rtol=1e-4)
        for position in range(5, 12):
            step = model.logits(model.step(ids[:, position], cache))
            torch.testing.assert_close(step[:, 0], full[:, position], atol=1e-4, rtol=1e-4)
        assert cache.filled == 12
    finally:
        model.set_attention(previous)


def test_eager_is_the_default_and_agrees_with_sdpa_in_float32(model):
    assert model.attention_impl == ATTENTION_EAGER
    ids = torch.randint(0, 96, (1, 9), generator=torch.Generator().manual_seed(4))
    eager = _full_logits(model, ids)
    model.set_attention(ATTENTION_SDPA)
    try:
        sdpa = _full_logits(model, ids)
    finally:
        model.set_attention(ATTENTION_EAGER)
    torch.testing.assert_close(eager, sdpa, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="unknown LM attention"):
        model.set_attention("flash")


def test_a_dtype_cast_leaves_the_rope_frequencies_in_float32():
    cast = tiny_model(seed=3)
    exact = cast.model.inv_freq.clone()
    cast.to(torch.bfloat16)
    assert cast.model.inv_freq.dtype == torch.float32
    assert torch.equal(cast.model.inv_freq, exact)


def test_cache_bounds_are_enforced(model):
    with pytest.raises(ValueError, match="exceeds the model's 512 positions"):
        model.new_cache(513)
    cache = model.new_cache(4)
    with pytest.raises(ValueError, match="overflow"):
        model.forward_embeddings(model.embed_prompt(torch.zeros(1, 5, dtype=torch.long), None), cache)
    assert cache.nbytes() == 2 * 3 * 4 * 4 * 16 * 4
