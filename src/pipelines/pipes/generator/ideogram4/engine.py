from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.pipelines.pipes._shared.generation.native_generator import register_native_generator
from src.platform.runtime.native.arch.ideogram4.latents import LATENT_SCALE, LATENT_SHIFT
from src.platform.runtime.native.engine import NativeGenerator
from src.platform.runtime.native.errors import NativeEngineUnsupportedError

PACK = 2
VAE_BN_EPS = 1e-4


def packed_statistics() -> tuple[torch.Tensor, torch.Tensor]:
    ae_channels = len(LATENT_SHIFT) // (PACK * PACK)
    shift = torch.tensor(LATENT_SHIFT, dtype=torch.float32).view(PACK, PACK, ae_channels).permute(2, 0, 1).reshape(-1)
    scale = torch.tensor(LATENT_SCALE, dtype=torch.float32).view(PACK, PACK, ae_channels).permute(2, 0, 1).reshape(-1)
    return shift, scale


def vae_statistics(vae_module: Any) -> tuple[torch.Tensor, torch.Tensor]:
    bn = getattr(vae_module, "bn", None)
    if bn is None:
        raise NativeEngineUnsupportedError("Ideogram needs the FLUX 2 VAE (flux2-vae.safetensors); this VAE has no latent batch norm")
    mean = bn.running_mean.detach().to(torch.float32)
    std = torch.sqrt(bn.running_var.detach().to(torch.float32) + VAE_BN_EPS)
    return mean, std


def vae_to_family(latent: torch.Tensor, vae_mean: torch.Tensor, vae_std: torch.Tensor) -> torch.Tensor:
    shift, scale = packed_statistics()
    view = (1, -1, 1, 1)
    device = latent.device
    raw = latent.to(torch.float32) * vae_std.to(device).view(view) + vae_mean.to(device).view(view)
    return ((raw - shift.to(device).view(view)) / scale.to(device).view(view)).to(latent.dtype)


def family_to_vae(latent: torch.Tensor, vae_mean: torch.Tensor, vae_std: torch.Tensor) -> torch.Tensor:
    shift, scale = packed_statistics()
    view = (1, -1, 1, 1)
    device = latent.device
    raw = latent.to(torch.float32) * scale.to(device).view(view) + shift.to(device).view(view)
    return ((raw - vae_mean.to(device).view(view)) / vae_std.to(device).view(view)).to(latent.dtype)


@register_native_generator("ideogram4")
class Ideogram4NativeGenerator(NativeGenerator):
    @torch.no_grad()
    def encode_image(self, image: "np.ndarray | torch.Tensor", *, vram_free_gb: float | None = None) -> torch.Tensor:
        latent = super().encode_image(image, vram_free_gb=vram_free_gb)
        return vae_to_family(latent, *vae_statistics(self.vae.module))

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, *, vram_free_gb: float | None = None) -> np.ndarray:
        return super().decode(family_to_vae(latents, *vae_statistics(self.vae.module)), vram_free_gb=vram_free_gb)
