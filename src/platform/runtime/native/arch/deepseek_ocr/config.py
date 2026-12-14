# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c configuration_deepseek_v2.py (Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team, Apache-2.0)
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c config.json
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEEPSEEK_OCR = "deepseek_ocr"

BOS_ID = 0
EOS_ID = 1
IMAGE_TOKEN_ID = 128815
IMAGE_TOKEN = "<image>"

IMAGE_MEAN = 0.5
IMAGE_STD = 0.5
PAD_FILL = 127

DEFAULT_QUERY_ROWS = 16


@dataclass(frozen=True)
class SamConfig:
    width: int = 768
    depth: int = 12
    heads: int = 12
    patch_size: int = 16
    image_size: int = 1024
    window_size: int = 14
    global_attn_indexes: tuple[int, ...] = (2, 5, 8, 11)
    mlp_dim: int = 3072
    out_chans: int = 256
    downsample_channels: tuple[int, ...] = (512, 1024)
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.width % self.heads:
            raise ValueError(f"SAM width {self.width} is not a multiple of its {self.heads} heads")
        if any(not 0 <= i < self.depth for i in self.global_attn_indexes):
            raise ValueError(f"SAM global block indexes {self.global_attn_indexes} fall outside depth {self.depth}")

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @property
    def pretrain_grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def output_channels(self) -> int:
        return self.downsample_channels[-1]

    @property
    def stride(self) -> int:
        return self.patch_size * 2 ** len(self.downsample_channels)


@dataclass(frozen=True)
class ClipConfig:
    width: int = 1024
    layers: int = 24
    heads: int = 16
    mlp_dim: int = 4096
    image_size: int = 224
    patch_size: int = 14
    norm_eps: float = 1e-5
    pre_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.width % self.heads:
            raise ValueError(f"CLIP width {self.width} is not a multiple of its {self.heads} heads")

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_positions(self) -> int:
        return self.grid * self.grid + 1


@dataclass(frozen=True)
class LmConfig:
    hidden_size: int = 1280
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    num_experts_per_tok: int = 6
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = False
    vocab_size: int = 129280
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 32768

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError(
                f"LM hidden size {self.hidden_size} is not a multiple of its {self.num_attention_heads} heads"
            )
        if self.num_key_value_heads <= 0 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                f"{self.num_attention_heads} attention heads are not a multiple of "
                f"{self.num_key_value_heads} key/value heads"
            )
        if self.n_routed_experts and not 0 < self.num_experts_per_tok <= self.n_routed_experts:
            raise ValueError(
                f"{self.num_experts_per_tok} experts per token with {self.n_routed_experts} routed experts"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def is_moe_layer(self, index: int) -> bool:
        return (
            self.n_routed_experts > 0
            and index >= self.first_k_dense_replace
            and index % self.moe_layer_freq == 0
        )

    def kv_cache_bytes(self, tokens: int, bytes_per_element: int = 2) -> int:
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * tokens * bytes_per_element


@dataclass(frozen=True)
class DeepseekOcrConfig:
    sam: SamConfig = field(default_factory=SamConfig)
    clip: ClipConfig = field(default_factory=ClipConfig)
    lm: LmConfig = field(default_factory=LmConfig)
    projector_input: int = 2048
    image_size: int = 2048

    def __post_init__(self) -> None:
        if self.sam.output_channels != self.clip.width:
            raise ValueError(
                f"CLIP takes SAM's {self.sam.output_channels} channels as patch embeddings of width {self.clip.width}"
            )
        if self.projector_input != self.sam.output_channels + self.clip.width:
            raise ValueError(
                f"projector input {self.projector_input} != SAM channels {self.sam.output_channels} "
                f"+ CLIP width {self.clip.width}"
            )
        if self.image_size % self.sam.stride:
            raise ValueError(f"image size {self.image_size} is not a multiple of the encoder stride {self.sam.stride}")

    @property
    def query_grid(self) -> int:
        return self.image_size // self.sam.stride

    @property
    def image_token_count(self) -> int:
        return self.query_grid * (self.query_grid + 1) + 1

    def with_image_size(self, image_size: int) -> "DeepseekOcrConfig":
        return DeepseekOcrConfig(
            sam=self.sam, clip=self.clip, lm=self.lm, projector_input=self.projector_input, image_size=image_size,
        )

    @classmethod
    def from_detect_config(cls, config: dict[str, Any]) -> "DeepseekOcrConfig":
        if config.get("arch_type") != DEEPSEEK_OCR:
            raise ValueError(f"DeepseekOcrConfig: unsupported arch_type {config.get('arch_type')!r}")
        sam = config["sam"]
        clip = config["clip"]
        lm = config["lm"]
        return cls(
            sam=SamConfig(
                width=int(sam["width"]),
                depth=int(sam["depth"]),
                heads=int(sam["heads"]),
                patch_size=int(sam["patch_size"]),
                image_size=int(sam["image_size"]),
                window_size=int(sam["window_size"]),
                global_attn_indexes=tuple(int(i) for i in sam["global_attn_indexes"]),
                mlp_dim=int(sam["mlp_dim"]),
                out_chans=int(sam["out_chans"]),
                downsample_channels=tuple(int(c) for c in sam["downsample_channels"]),
            ),
            clip=ClipConfig(
                width=int(clip["width"]),
                layers=int(clip["layers"]),
                heads=int(clip["heads"]),
                mlp_dim=int(clip["mlp_dim"]),
                image_size=int(clip["image_size"]),
                patch_size=int(clip["patch_size"]),
            ),
            lm=LmConfig(
                hidden_size=int(lm["hidden_size"]),
                num_hidden_layers=int(lm["num_hidden_layers"]),
                num_attention_heads=int(lm["num_attention_heads"]),
                num_key_value_heads=int(lm.get("num_key_value_heads", lm["num_attention_heads"])),
                intermediate_size=int(lm["intermediate_size"]),
                moe_intermediate_size=int(lm["moe_intermediate_size"]),
                n_routed_experts=int(lm["n_routed_experts"]),
                n_shared_experts=int(lm["n_shared_experts"]),
                num_experts_per_tok=int(lm["num_experts_per_tok"]),
                first_k_dense_replace=int(lm["first_k_dense_replace"]),
                moe_layer_freq=int(lm.get("moe_layer_freq", 1)),
                routed_scaling_factor=float(lm.get("routed_scaling_factor", 1.0)),
                norm_topk_prob=bool(lm.get("norm_topk_prob", False)),
                vocab_size=int(lm["vocab_size"]),
                rms_norm_eps=float(lm.get("rms_norm_eps", 1e-6)),
                rope_theta=float(lm.get("rope_theta", 10000.0)),
                max_position_embeddings=int(lm.get("max_position_embeddings", 32768)),
            ),
            projector_input=int(config["projector_input"]),
            image_size=int(config.get("image_size", 2048)),
        )
