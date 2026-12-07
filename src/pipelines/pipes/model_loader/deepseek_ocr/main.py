from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from src.pipelines.contracts import (
    IOType,
    PipeConfigSpec,
    PipeInput,
    PipeInputSpec,
    PipeOutput,
    PipeOutputSpec,
)
from src.pipelines.outputs import ModelGenerationOutput, ModelsGenerationOutput
from src.pipelines.pipes._shared.generation.config_specs import device_config_spec, vram_limit_config_spec
from src.pipelines.pipes._shared.generation.loader_base import BaseModelLoaderPipe
from src.pipelines.pipes._shared.generation.loader_helpers import (
    ComponentProgress,
    path_of as _path_of,
    vram_budget as _vram_budget_fn,
)
from src.pipelines.pipes._shared.generation.loader_lifecycle import Component, ComponentLifecycle
from src.pipelines.pipes.model_loader.deepseek_ocr.bundle import DeepseekOcrModelBundle
from src.platform.runtime.model_lifecycle.lifecycle import file_size_gb
from src.platform.runtime.native.engine import NativeEngineLoader

FAMILY = "deepseek_ocr"


class ModelLoaderDeepseekOcrPipe(BaseModelLoaderPipe):
    name = "model_loader"
    description = "Load a native DeepSeek-OCR checkpoint (Unlimited-SVG): SAM and CLIP encoders, projector and MoE decoder"

    @classmethod
    def configuration(cls) -> List[PipeConfigSpec]:
        return [
            PipeConfigSpec("model", dict, None, "DeepSeek-OCR or Unlimited-SVG safetensors checkpoint", required=True),
            device_config_spec(),
            vram_limit_config_spec(),
        ]

    @classmethod
    def inputs(cls) -> List[PipeInputSpec]:
        return [
            PipeInputSpec("MODELS", IOType.SERVICE, False, "Model lifecycle service for reuse across runs", is_array=False),
            PipeInputSpec("GPU", IOType.SERVICE, False, "GPU manager for the VRAM budget", is_array=False),
        ]

    @classmethod
    def outputs(cls) -> List[PipeOutputSpec]:
        return [
            PipeOutputSpec("model", IOType.MODEL, "DeepSeek-OCR model bundle", is_array=False),
        ]

    def progress_message(self) -> str:
        model_path = _path_of(self.config.get("model")) or "?"
        return f"Loading DeepSeek-OCR model <<MODEL:{Path(model_path).stem}>>"

    def describe_models(self) -> List[ModelGenerationOutput]:
        cfg = self.config.get("model")
        path = _path_of(cfg)
        if not path:
            return []
        return [ModelGenerationOutput(name=cfg.get("name") or Path(path).stem, type="deepseek_ocr")]

    def process(self, pipe_input: PipeInput, generation_outputs: callable) -> PipeOutput:
        self.validate()
        generation_outputs(ModelsGenerationOutput(models=self.describe_models()))

        model_path = _path_of(self.config.get("model"))
        if not model_path:
            raise ValueError("model_loader/deepseek_ocr requires a model file path")

        device = self.config.get("device", "cuda")
        budget = self._vram_budget(pipe_input)
        loader = NativeEngineLoader(device=device, vram_gb=placement_budget(budget, file_size_gb(model_path)),
                                    fp8_quantize="off")

        models = pipe_input.input.get("MODELS", None)
        progress = ComponentProgress(generation_outputs, models, self.progress_message(), total=1)
        lifecycle = ComponentLifecycle(models, progress)
        cache_key = f"native/dit/{model_path}"
        model = lifecycle.acquire(Component(
            "SAM, CLIP and MoE decoder", cache_key, model_path,
            lambda: loader.load(model_path, "diffusion_model"), file_size_gb(model_path),
        ))
        spec = getattr(model, "spec", None)
        if spec is None or spec.family != FAMILY:
            found = f"{spec.family}/{spec.variant}" if spec is not None else "an unknown model"
            raise ValueError(
                f"model_loader/deepseek_ocr: '{Path(model_path).name}' is {found}, not a DeepSeek-OCR checkpoint"
            )
        if getattr(model, "tokenizer", None) is None:
            from src.platform.runtime.native.arch.deepseek_ocr.tokenizer import DeepseekOcrTokenizer

            model.tokenizer = DeepseekOcrTokenizer()
        return PipeOutput(output={"model": DeepseekOcrModelBundle(
            model=model, cache_key=cache_key, vram_cap_gb=self._vram_cap(pipe_input),
        )})

    def _vram_cap(self, pipe_input: PipeInput) -> Optional[float]:
        gpu = pipe_input.input.get("GPU", None)
        hint = self.config.get("vram_limit_gb", None)
        if gpu is None:
            return hint if hint and hint > 0 else None
        return gpu.get_vram_cap(hint)

    def _vram_budget(self, pipe_input: PipeInput) -> Optional[float]:
        return _vram_budget_fn(pipe_input, self.config.get("vram_limit_gb", None), "MODEL LOADER DEEPSEEK-OCR")


def placement_budget(budget: Optional[float], weights_gb: float) -> Optional[float]:
    # The generator holds every weight on the GPU while it decodes, so a streamed
    # manual_cast build saves nothing there and loses expert packing and the decode
    # CUDA graphs. A budget the BF16 file fits builds standard ops; one it does not
    # fit goes to placement as is. The generator checks its whole need against the configured cap.
    if budget is None or weights_gb <= budget:
        return None
    return budget
