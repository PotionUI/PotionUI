from __future__ import annotations

import torch

from src.platform.runtime.native.arch.deepseek_ocr.config import ClipConfig, DeepseekOcrConfig, LmConfig, SamConfig
from src.platform.runtime.native.arch.deepseek_ocr.model import DeepseekOcrModel
from src.platform.runtime.native.kernels import disable_weight_init

TINY_HF_CONFIG = {
    "model_type": "deepseek_vl_v2",
    "language_config": {"num_attention_heads": 4, "num_experts_per_tok": 2, "max_position_embeddings": 512},
}


def tiny_config(image_size: int = 64, vocab_size: int = 96, n_shared_experts: int = 1) -> DeepseekOcrConfig:
    return DeepseekOcrConfig(
        sam=SamConfig(
            width=32, depth=4, heads=2, patch_size=4, image_size=32, window_size=3, global_attn_indexes=(1, 3),
            mlp_dim=48, out_chans=16, downsample_channels=(64, 128),
        ),
        clip=ClipConfig(width=128, layers=2, heads=2, mlp_dim=96, image_size=28, patch_size=14),
        lm=LmConfig(
            hidden_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4, intermediate_size=80,
            moe_intermediate_size=24, n_routed_experts=6, n_shared_experts=n_shared_experts, num_experts_per_tok=2,
            first_k_dense_replace=1, vocab_size=vocab_size, max_position_embeddings=512,
        ),
        projector_input=256,
        image_size=image_size,
    )


def tiny_model(seed: int = 0, cfg: DeepseekOcrConfig | None = None, dtype: torch.dtype = torch.float32) -> DeepseekOcrModel:
    cfg = cfg or tiny_config()
    model = DeepseekOcrModel(cfg, disable_weight_init, dtype=dtype)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name.split(".")[-2] or name.endswith(("neck.1.weight", "neck.3.weight")):
                values = 1.0 + 0.1 * torch.randn(parameter.shape, generator=generator)
            else:
                values = 0.2 * torch.randn(parameter.shape, generator=generator)
            parameter.copy_(values.to(dtype))
    model.post_load()
    return model.eval()


def unique_storage_bytes(module: torch.nn.Module, extra: tuple[torch.Tensor, ...] = ()) -> int:
    storages = {}
    for tensor in (*module.parameters(), *extra):
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def stack_tensors(module: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    from src.platform.runtime.native.arch.deepseek_ocr.lm import MoE

    return tuple(t for m in module.modules() if isinstance(m, MoE) and m.stacks is not None for t in m.stacks)


def tiny_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in tiny_model(seed).state_dict().items()}
