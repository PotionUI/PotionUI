from __future__ import annotations

from typing import Any, Dict, List

from src.pipelines.contracts import IOType, PipeConfigSpec, PipeOutputSpec
from src.pipelines.pipes._shared.generation.config_specs import loras_config_spec
from src.pipelines.pipes._shared.generation.three_component_loader import ThreeComponentLoaderPipe
from src.pipelines.pipes.model_loader.ideogram4.clip import Ideogram4ClipTextEncoder

_LOG_TAG = "MODEL LOADER IDEOGRAM"


class ModelLoaderIdeogram4Pipe(ThreeComponentLoaderPipe):
    name = "model_loader"
    description = "Load a native Ideogram 4.6 checkpoint set (DiT + Qwen3-VL-8B TE + FLUX 2 AE)"
    log_tag = _LOG_TAG
    family = "ideogram4"
    display_name = "Ideogram 4.6"
    component_labels = (
        ("diffusion_model", "ideogram4_dit"),
        ("text_encoder", "ideogram4_text_encoder"),
        ("vae", "ideogram4_vae"),
    )
    clip_cls = Ideogram4ClipTextEncoder
    te_suffix = "|ideogram4"
    te_load_kwargs = {"te_variant": "ideogram4"}
    sync_loras = False

    @classmethod
    def configuration(cls) -> List[PipeConfigSpec]:
        return [
            PipeConfigSpec("diffusion_model", dict, None, "Ideogram 4.6 DiT (int8 ConvRot or bf16)", required=True),
            PipeConfigSpec("text_encoder", dict, None, "Qwen3-VL-8B text encoder (the Qwen-Image 2.1 file)",
                           required=True),
            PipeConfigSpec("vae", dict, None, "FLUX 2 autoencoder (flux2-vae.safetensors)", required=True),
            PipeConfigSpec("edit", bool, False, "Encode the prompt as an edit instruction (no assistant turn)",
                           required=False),
            loras_config_spec("DiT LoRAs (applied at load; a change reloads the DiT, not the text encoder or VAE)"),
            *cls.runtime_config_specs(),
        ]

    @classmethod
    def outputs(cls) -> List[PipeOutputSpec]:
        return [
            PipeOutputSpec("model", IOType.MODEL, "Ideogram 4.6 model bundle (DiT + TE + VAE)", is_array=False),
            PipeOutputSpec("text_encoder", IOType.TEXT_ENCODER, "Qwen3-VL-8B text encoder (ClipTextEncoder ABC)",
                           is_array=False),
        ]

    def _clip_kwargs(self, dit_model: Any) -> Dict[str, Any]:
        return {"edit": bool(self.config.get("edit", False))}
