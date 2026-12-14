# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c modeling_unlimitedsvg.py (Copyright (c) 2026 Baidu, MIT),
#     itself from deepseek-ai/DeepSeek-OCR modeling_deepseekocr.py (Copyright (c) 2023 DeepSeek, MIT), generation call
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c modeling_deepseekv2.py (Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team, Apache-2.0), greedy decode
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from ...cancellation import cancellation_scope
from ...errors import SamplingCancelled
from .config import EOS_ID
from .decode_graph import DecodeGraph, decode_graph_supported
from .model import DeepseekOcrModel

logger = logging.getLogger(__name__)

DEFAULT_MAX_NEW_TOKENS = 30000

__all__ = ["DEFAULT_MAX_NEW_TOKENS", "GenerationParams", "GenerationResult", "filter_top_p", "generate", "pick_token"]


@dataclass(frozen=True)
class GenerationParams:
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    stop_ids: tuple[int, ...] = (EOS_ID,)

    def __post_init__(self) -> None:
        if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int):
            raise TypeError(f"max_new_tokens must be an integer, got {self.max_new_tokens!r}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {self.max_new_tokens}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an integer, got {self.seed!r}")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError(f"temperature must be a finite non-negative number, got {self.temperature}")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0


@dataclass
class GenerationResult:
    token_ids: list[int]
    stopped: bool
    prompt_tokens: int
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    decode_steps: int = 0
    graphed: bool = False
    capture_seconds: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.decode_steps / self.decode_seconds if self.decode_seconds > 0 else 0.0


def filter_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1:
        return logits
    values, indices = logits.sort(dim=-1, descending=True)
    probabilities = values.softmax(dim=-1)
    removed = probabilities.cumsum(dim=-1) - probabilities > top_p
    removed[..., 0] = False
    values = values.masked_fill(removed, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, indices, values)


def pick_token(logits: torch.Tensor, params: GenerationParams, generator: torch.Generator | None) -> torch.Tensor:
    if params.greedy:
        return logits.argmax(dim=-1)
    scores = filter_top_p(logits.float() / params.temperature, params.top_p)
    return torch.multinomial(scores.softmax(dim=-1), 1, generator=generator).view(-1)


def _generator(device: torch.device, seed: int) -> torch.Generator:
    rng_device = device if device.type in ("cpu", "cuda") else torch.device("cpu")
    return torch.Generator(device=rng_device).manual_seed(int(seed))


def generate(
    model: DeepseekOcrModel,
    input_ids: Iterable[int],
    image_tokens: torch.Tensor | None,
    params: GenerationParams,
    is_cancelled: Callable[[], bool] | None = None,
    on_token: Callable[[int, int], None] | None = None,
    should_stop: Callable[[int], bool] | None = None,
    cuda_graph: bool = True,
) -> GenerationResult:
    prompt = [int(i) for i in input_ids]
    if not prompt:
        raise ValueError("the prompt is empty")
    needed = len(prompt) + params.max_new_tokens
    limit = model.cfg.lm.max_position_embeddings
    if needed > limit:
        raise ValueError(
            f"{len(prompt)} prompt tokens + {params.max_new_tokens} new tokens exceed the model's {limit} positions"
        )
    if is_cancelled is not None and is_cancelled():
        raise SamplingCancelled(0)
    device = model.device
    generator = None if params.greedy else _generator(device, params.seed)
    stops = set(params.stop_ids)
    tokens: list[int] = []
    stopped = False
    steps = 0
    graph = None
    capture_seconds = 0.0
    cache = model.new_cache(needed)
    try:
        with cancellation_scope(is_cancelled) as scope:
            started = time.perf_counter()
            ids = torch.tensor([prompt], dtype=torch.long, device=device)
            hidden = model.forward_embeddings(model.embed_prompt(ids, image_tokens), cache)
            next_id = pick_token(model.logits(hidden[:, -1]), params, generator)
            del hidden
            token = int(next_id.item())
            prefill_seconds = time.perf_counter() - started
            decode_started = time.perf_counter()
            for step in range(params.max_new_tokens):
                if scope is not None:
                    scope.step_index = step
                if step and is_cancelled is not None and is_cancelled():
                    raise SamplingCancelled(step)
                if token in stops:
                    stopped = True
                    break
                tokens.append(token)
                if on_token is not None:
                    on_token(step, token)
                if should_stop is not None and should_stop(token):
                    stopped = True
                    break
                if step + 1 == params.max_new_tokens:
                    break
                if step == 0 and cuda_graph and decode_graph_supported(model):
                    capture_started = time.perf_counter()
                    try:
                        graph = DecodeGraph(model, cache)
                    except RuntimeError as exc:
                        logger.warning("DeepSeek-OCR decode graph capture failed, decoding eagerly: %s", exc)
                    capture_seconds = time.perf_counter() - capture_started
                if graph is not None:
                    logits = graph.step(next_id)[:, -1]
                else:
                    logits = model.logits(model.step(next_id, cache)[:, -1])
                steps += 1
                next_id = pick_token(logits, params, generator)
                token = int(next_id.item())
            decode_seconds = time.perf_counter() - decode_started - capture_seconds
    finally:
        graph_used = graph is not None
        graph = None
        cache = None
    return GenerationResult(
        token_ids=tokens,
        stopped=stopped,
        prompt_tokens=len(prompt),
        prefill_seconds=prefill_seconds,
        decode_seconds=decode_seconds,
        decode_steps=steps,
        graphed=graph_used,
        capture_seconds=capture_seconds,
    )
