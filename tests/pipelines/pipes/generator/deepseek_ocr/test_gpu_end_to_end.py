from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.pipelines.contracts import PipeInput
from src.pipelines.outputs import GalleryGenerationOutput
from src.pipelines.pipes.generator.deepseek_ocr.main import GeneratorDeepseekOcrPipe
from src.pipelines.pipes.model_loader.deepseek_ocr.main import ModelLoaderDeepseekOcrPipe
from src.platform.filesystem.vector_formats import probe_svg, sanitize_svg

pytestmark = [pytest.mark.requires_gpu, pytest.mark.requires_models, pytest.mark.slow]

WEIGHTS_ENV = "POTIONUI_DEEPSEEK_OCR_WEIGHTS"
FIXTURES = Path(__file__).resolve().parents[5] / "tests" / "platform" / "runtime" / "native" / "arch" / "fixtures" / "deepseek_ocr"
REFERENCE = json.loads((FIXTURES / "reference.json").read_text(encoding="utf-8"))
SAME_TORCH = torch.__version__.split("+")[0] == REFERENCE["reference"]["torch"].split("+")[0]
CROPS = {
    "bar_chart": ((600, 400), (0.0, 171.0, 1024.0, 682.5)),
    "flowchart": ((640, 480), (0.0, 128.0, 1024.0, 768.0)),
    "icon": ((512, 512), (0.0, 0.0, 1024.0, 1024.0)),
    "plate": ((800, 500), (0.0, 192.0, 1024.0, 640.0)),
}


def _body(svg):
    return svg.split(">", 1)[1]


class _Models:
    def __init__(self):
        self.held = {}

    def acquire(self, key, fingerprint, loader, estimated_vram_gb=None):
        if key not in self.held:
            self.held[key] = loader()
        return self.held[key]


@pytest.fixture(scope="module")
def loaded():
    path = os.environ.get(WEIGHTS_ENV)
    if not path or not Path(path).is_file():
        pytest.skip(f"set {WEIGHTS_ENV} to the Unlimited-SVG safetensors file")
    models = _Models()
    started = time.perf_counter()
    result = ModelLoaderDeepseekOcrPipe({"model": {"file_path": path}, "device": "cuda"}).process(
        PipeInput(input={"MODELS": models}), lambda output: None,
    )
    print(f"model_loader/deepseek_ocr: {time.perf_counter() - started:.1f}s")
    yield result.output["model"], models
    for model in models.held.values():
        model.unload()
    torch.cuda.empty_cache()


def test_the_pipes_vectorize_the_fixture_images_like_the_reference(loaded):
    bundle, _models = loaded
    records = REFERENCE["images"]
    images = []
    for record in records:
        with Image.open(FIXTURES / f"{record['name']}.png") as image:
            images.append(image.convert("RGB"))
    outputs = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = GeneratorDeepseekOcrPipe({"device": "cuda", "max_new_tokens": 1024, "seed": 3}).process(
        PipeInput(input={"model": bundle, "image": images}), outputs.append,
    )
    elapsed = time.perf_counter() - started
    print(f"generator/deepseek_ocr: {len(images)} images in {elapsed:.1f}s, "
          f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    gallery = [o for o in outputs if isinstance(o, GalleryGenerationOutput)]
    assert [len(g.vectors) for g in gallery] == [1] * len(records)
    assert [g.vectors[0].svg for g in gallery] == result.output["vector"]
    assert bundle.model.device == "cpu"
    for record, image, svg in zip(records, images, result.output["vector"]):
        size, view_box = CROPS[record["name"]]
        assert image.size == size
        info = probe_svg(svg)
        assert info.view_box == view_box, record["name"]
        assert (info.width, info.height) == view_box[2:], record["name"]
        assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
        if SAME_TORCH:
            reference = bundle.tokenizer.decode(record["generated_ids"])
            drawn = reference[reference.index("<svg"):reference.index("</svg>") + len("</svg>")]
            assert _body(svg) == _body(sanitize_svg(drawn)), record["name"]
