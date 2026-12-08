from __future__ import annotations

import pytest
import torch

from src.platform.runtime.native.arch.deepseek_ocr.decode_graph import DecodeGraph, WeightsMovedError
from src.platform.runtime.native.arch.deepseek_ocr.lm import MoE

from ._tiny import tiny_model


def _watching(model) -> DecodeGraph:
    for layer in model.model.layers:
        if isinstance(layer.mlp, MoE):
            assert layer.mlp.pack_experts()
    graph = DecodeGraph.__new__(DecodeGraph)
    graph.model = model
    graph.slots = graph._weight_slots()
    graph.addresses = graph._addresses()
    graph.stacks = [layer.mlp.stacks if isinstance(layer.mlp, MoE) else None for layer in model.model.layers]
    return graph


def test_the_watch_covers_the_decoder_but_not_the_vision_encoder_or_each_expert():
    model = tiny_model(seed=5)
    graph = _watching(model)
    watched = {id(module._parameters.get(name, module._buffers.get(name))) for module, name in graph.slots}
    assert id(model.lm_head.weight) in watched
    assert id(model.model.embed_tokens.weight) in watched
    assert id(model.model.layers[1].self_attn.q_proj.weight) in watched
    assert id(model.model.inv_freq) in watched
    assert id(model.model.layers[1].mlp.experts[0].gate_proj.weight) not in watched
    assert id(model.model.sam_model.patch_embed.proj.weight) not in watched
    graph.check_weights()


def test_a_replaced_weight_stops_the_graph():
    model = tiny_model(seed=5)
    graph = _watching(model)
    with torch.no_grad():
        model.model.layers[2].self_attn.o_proj.weight.data = model.model.layers[2].self_attn.o_proj.weight.data.clone()
    with pytest.raises(WeightsMovedError, match="moved while its decode graph was live"):
        graph.check_weights()


def test_a_module_move_drops_the_stacks_and_stops_the_graph():
    model = tiny_model(seed=5)
    graph = _watching(model)
    model.to(torch.bfloat16)
    with pytest.raises(WeightsMovedError):
        graph.check_weights()


@pytest.mark.requires_gpu
def test_an_offload_during_a_live_graph_is_refused():
    model = tiny_model(seed=5).to("cuda", torch.bfloat16)
    cache = model.new_cache(16)
    with torch.inference_mode():
        model.forward_embeddings(model.embed_prompt(torch.tensor([[0, 5, 6]], device="cuda"), None), cache)
    graph = DecodeGraph(model, cache)
    token = torch.tensor([[7]], device="cuda")
    assert graph.step(token).shape[-1] == model.cfg.lm.vocab_size
    model.to("cpu")
    with pytest.raises(WeightsMovedError):
        graph.step(token)
