from __future__ import annotations

from dataclasses import dataclass
from typing import Any

IDEOGRAM4 = "ideogram4"
ROLE_COND = "cond"
ROLE_UNCOND = "uncond"


@dataclass(frozen=True)
class Ideogram4Config:
    hidden_size: int
    num_heads: int
    num_layers: int
    ffn_dim: int
    adaln_dim: int
    llm_features_dim: int
    in_channels: int
    ref_channels: int | None = None
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def reference_input(self) -> bool:
        return self.ref_channels is not None

    @classmethod
    def from_detect_config(cls, config: dict[str, Any]) -> "Ideogram4Config":
        hidden = int(config["hidden_size"])
        heads = int(config["num_attention_heads"])
        if heads <= 0 or hidden % heads or (hidden // heads) % 2:
            raise ValueError(f"ideogram4 needs hidden_size divisible by an even head_dim; got {hidden}/{heads}")
        ref_channels = config.get("ref_channels")
        return cls(
            hidden_size=hidden,
            num_heads=heads,
            num_layers=int(config["num_layers"]),
            ffn_dim=int(config["intermediate_size"]),
            adaln_dim=int(config["adaln_dim"]),
            llm_features_dim=int(config["llm_features_dim"]),
            in_channels=int(config["in_channels"]),
            ref_channels=int(ref_channels) if ref_channels else None,
            rope_theta=float(config.get("rope_theta", 5_000_000.0)),
            mrope_section=tuple(int(v) for v in config.get("mrope_section", (24, 20, 20))),
            norm_eps=float(config.get("norm_eps", 1e-5)),
        )
