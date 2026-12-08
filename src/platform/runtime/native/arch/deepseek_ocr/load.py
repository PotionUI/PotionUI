from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ...base import load_into_module
from ...detect.registry import ModelSpec
from ...io.safetensors_loader import load_torch_file
from ...kernels import disable_weight_init
from .config import DEEPSEEK_OCR, DeepseekOcrConfig
from .detect import detect_deepseek_ocr_config, is_deepseek_ocr_checkpoint, is_deepseek_ocr_hf_config
from .lm import EXPERT_PROJECTIONS
from .model import DeepseekOcrModel

__all__ = ["DEEPSEEK_OCR_SPEC", "build_from_state_dict", "load_deepseek_ocr", "read_hf_config", "stack_expert_weights"]

DEEPSEEK_OCR_SPEC = ModelSpec(
    family=DEEPSEEK_OCR,
    variant="deepseek_ocr_3b",
    signature={"image_model": DEEPSEEK_OCR},
    model_class="src.platform.runtime.native.arch.deepseek_ocr.model:DeepseekOcrModel",
    expected_unexpected_keys={"model.vision_model.embeddings.position_ids"},
    memory_cost_gb=7.0,
    reference_dtype="bfloat16",
)


def read_hf_config(path: str | Path) -> dict[str, Any] | None:
    candidate = Path(path)
    if candidate.is_file():
        candidate = candidate.parent / "config.json"
    elif candidate.is_dir():
        candidate = candidate / "config.json"
    if not candidate.is_file():
        return None
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if is_deepseek_ocr_hf_config(data) else None


def stack_expert_weights(state_dict: dict[str, torch.Tensor], cfg: DeepseekOcrConfig) -> dict[int, tuple[torch.Tensor, ...]]:
    stacks: dict[int, tuple[torch.Tensor, ...]] = {}
    for index in range(cfg.lm.num_hidden_layers):
        if not cfg.lm.is_moe_layer(index):
            continue
        layer: list[torch.Tensor] = []
        for projection in EXPERT_PROJECTIONS:
            keys = [
                f"model.layers.{index}.mlp.experts.{expert}.{projection}.weight"
                for expert in range(cfg.lm.n_routed_experts)
            ]
            if not all(key in state_dict for key in keys):
                continue
            weights = [state_dict.pop(key) for key in keys]
            if len({(w.shape, w.dtype, w.device) for w in weights}) != 1 or not weights[0].is_floating_point():
                state_dict.update(zip(keys, weights))
                continue
            stack = torch.stack(weights)
            weights.clear()
            state_dict.update((key, stack[expert]) for expert, key in enumerate(keys))
            layer.append(stack)
        if len(layer) == len(EXPERT_PROJECTIONS):
            stacks[index] = tuple(layer)
    return stacks


def build_from_state_dict(
    state_dict: dict[str, torch.Tensor],
    hf_config: Mapping[str, Any] | None = None,
    *,
    operations: Any = disable_weight_init,
    dtype: torch.dtype | None = None,
    image_size: int | None = None,
    consume: bool = False,
) -> DeepseekOcrModel:
    if not is_deepseek_ocr_checkpoint(state_dict):
        raise ValueError("not a DeepSeek-OCR checkpoint: the SAM, CLIP, projector and LM signature keys are missing")
    config = detect_deepseek_ocr_config({key: tuple(value.shape) for key, value in state_dict.items()}, hf_config)
    if image_size is not None:
        config["image_size"] = int(image_size)
    state = state_dict if consume else dict(state_dict)
    if dtype is not None:
        for key, value in state.items():
            if value.is_floating_point():
                state[key] = value.to(dtype)
    cfg = DeepseekOcrConfig.from_detect_config(config)
    stacks = stack_expert_weights(state, cfg) if operations is disable_weight_init else {}
    with torch.device("meta"):
        model = DeepseekOcrModel(cfg, operations)
    for index, layer_stacks in stacks.items():
        model.model.layers[index].mlp.adopt_stacks(layer_stacks)
    load_into_module(model, state, DEEPSEEK_OCR_SPEC)
    del state, stacks
    if model.device.type == "cuda":
        torch.cuda.empty_cache()
    return model.eval()


def load_deepseek_ocr(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    image_size: int | None = None,
) -> DeepseekOcrModel:
    hf_config = read_hf_config(path)
    return build_from_state_dict(
        load_torch_file(path, device=device)[0], hf_config, dtype=dtype, image_size=image_size, consume=True,
    )
