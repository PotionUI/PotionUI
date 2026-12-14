from __future__ import annotations

import torch

from .lm import KVCache, MoE
from .model import DeepseekOcrModel

__all__ = ["DecodeGraph", "WeightsMovedError", "decode_graph_supported"]


class WeightsMovedError(RuntimeError):
    pass


def decode_graph_supported(model: DeepseekOcrModel) -> bool:
    if model.device.type != "cuda":
        return False
    for layer in model.model.layers:
        if isinstance(layer.mlp, MoE) and not layer.mlp.pack_experts():
            return False
    return True


class DecodeGraph:
    def __init__(self, model: DeepseekOcrModel, cache: KVCache) -> None:
        if not decode_graph_supported(model):
            raise RuntimeError("the decode graph needs a CUDA model whose experts can be packed")
        self.model = model
        self.cache = cache
        self.impl = model.attention_impl
        core = model.model
        device = model.device
        self.token = torch.zeros(1, 1, dtype=torch.long, device=device)
        self.position = torch.full((1,), cache.max_len - 1, dtype=torch.long, device=device)
        cfg = model.cfg.lm
        self.contexts = [
            torch.zeros(1, cfg.num_attention_heads, 1, cfg.head_dim, dtype=model.dtype, device=device)
            for _ in core.layers
        ]
        self.hidden: list[torch.Tensor | None] = [None] * len(core.layers)
        self.queries: list[torch.Tensor | None] = [None] * len(core.layers)
        self.logits: torch.Tensor | None = None
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self._capture()
        self.slots = self._weight_slots()
        self.addresses = self._addresses()
        self.stacks = [layer.mlp.stacks if isinstance(layer.mlp, MoE) else None for layer in core.layers]

    def _weight_slots(self) -> list[tuple[torch.nn.Module, str]]:
        core = self.model.model
        modules = [core.embed_tokens, core.norm, self.model.lm_head]
        for layer in core.layers:
            for name, module in layer.named_modules():
                if not name.startswith("mlp.experts"):
                    modules.append(module)
        slots = [(module, name) for module in modules for name in module._parameters if module._parameters[name] is not None]
        slots.extend((core, name) for name in core._buffers if core._buffers[name] is not None)
        return slots

    def _addresses(self) -> tuple[tuple[torch.device, int], ...]:
        found = []
        for module, name in self.slots:
            tensor = module._parameters.get(name) if name in module._parameters else module._buffers.get(name)
            found.append((tensor.device, tensor.data_ptr()) if tensor is not None else (None, 0))
        return tuple(found)

    def check_weights(self) -> None:
        layers = self.model.model.layers
        moved = any(
            stacks is not None and layer.mlp.stacks is not stacks for layer, stacks in zip(layers, self.stacks)
        ) or self._addresses() != self.addresses
        if moved:
            raise WeightsMovedError(
                "the DeepSeek-OCR weights moved while its decode graph was live; the graph replays fixed "
                "addresses, so the generation stops here instead of reading freed memory"
            )

    def _head(self, index: int, x: torch.Tensor) -> torch.Tensor:
        core = self.model.model
        layer = core.layers[index]
        cos, sin = core.rope_at(self.position, x.dtype)
        q, k, v = layer.self_attn.project(layer.input_layernorm(x), cos, sin)
        self.cache.keys[index].index_copy_(2, self.position, k.to(self.cache.keys[index].dtype))
        self.cache.values[index].index_copy_(2, self.position, v.to(self.cache.values[index].dtype))
        return q

    def _tail(self, index: int, x: torch.Tensor) -> torch.Tensor:
        layer = self.model.model.layers[index]
        x = x + layer.self_attn.merge(self.contexts[index])
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def _segment(self, index: int) -> None:
        core = self.model.model
        last = len(core.layers)
        if index == 0:
            x = core.embed_tokens(self.token)
        else:
            x = self._tail(index - 1, self.hidden[index - 1])
        if index == last:
            self.logits = self.model.lm_head(core.norm(x)).float()
            return
        self.hidden[index] = x
        self.queries[index] = self._head(index, x)

    def _capture(self) -> None:
        segments = range(len(self.model.model.layers) + 1)
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode(), torch.cuda.stream(stream):
            for index in segments:
                self._segment(index)
            for index in segments:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                try:
                    self._segment(index)
                finally:
                    graph.capture_end()
                self.graphs.append(graph)
        current.wait_stream(stream)

    @torch.inference_mode()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.check_weights()
        cache = self.cache
        position = cache.filled
        if position >= cache.max_len:
            raise ValueError(f"{position + 1} positions overflow the {cache.max_len}-token KV cache")
        self.token.copy_(token_ids.view(1, 1))
        self.position.fill_(position)
        layers = self.model.model.layers
        for index, graph in enumerate(self.graphs[:-1]):
            graph.replay()
            attention = layers[index].self_attn
            stop = position + 1
            context = attention.context(
                self.queries[index], cache.keys[index][:, :, :stop], cache.values[index][:, :, :stop], False, self.impl,
            )
            self.contexts[index].copy_(context)
        self.graphs[-1].replay()
        cache.filled = position + 1
        return self.logits
