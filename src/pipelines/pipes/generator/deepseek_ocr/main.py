from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import torch
from PIL import Image, ImageOps

from src.pipelines.contracts import (
    BasePipe,
    IOType,
    PipeConfigSpec,
    PipeInput,
    PipeInputSpec,
    PipeOutput,
    PipeOutputSpec,
)
from src.pipelines.outputs import (
    GalleryGenerationOutput,
    Icon,
    Progress,
    ProgressGenerationOutput,
    SeedGenerationOutput,
    VectorGenerationOutput,
)
from src.pipelines.pipes._shared.generation.config_specs import device_config_spec
from src.pipelines.pipes._shared.imaging.flat_colors import (
    MAX_SCALE,
    flat_palette,
    flatten,
    is_flat,
    snap_to_palette,
)
from src.platform.filesystem.vector_formats import InvalidSvgError, crop_svg_view_box, probe_svg, sanitize_svg
from src.platform.runtime.native.errors import SamplingCancelled
from src.platform.runtime.native.memory.residency import (
    free_vram_gb,
    get_residency_registry,
    minimum_inference_memory_gb,
)
from src.platform.runtime.native.memory.text_encoder import module_weights_bytes
from src.platform.util.latents import generate_seed

logger = logging.getLogger(__name__)

FAMILY = "deepseek_ocr"
POSITIONS = 32768
PROMPT_TOKENS = 1100
DEFAULT_MAX_NEW_TOKENS = 30000
MIN_NEW_TOKENS = 256
MAX_NEW_TOKENS = POSITIONS - PROMPT_TOKENS
PROGRESS_EVERY = 64
ATTENTIONS = ("eager", "sdpa")
MODEL_VIEW = 1024.0
ENCODE_PEAK_GB = 1.0
BYTES_PER_GB = 1024 ** 3

PREVIEW_SECONDS = 0.5
PREVIEW_SHARE = 0.02
SMALL_FRACTION = 0.5

_TAG = re.compile(r"<!--.*?-->|<\?.*?\?>|<(/?)([A-Za-z][\w:.-]*)\b[^<>]*?(/?)>", re.DOTALL)
_SVG_TAG_HEAD = re.compile(r"<(/?)svg[\s/>]")
_TAG_HEAD_LENGTH = 6
_COMMENT_OPEN = "<!--"
_CDATA_OPEN = "<![CDATA["


class IncompleteSvgError(ValueError):
    pass


@dataclass
class Vectorized:
    svg: str
    seed: int
    width: Optional[float]
    height: Optional[float]


class SvgScanner:
    def __init__(self) -> None:
        self.depth = 0
        self.start: Optional[int] = None
        self.position = 0
        self.mode = "text"
        self.opening = ""
        self.head = ""
        self.last = ""
        self.quote: Optional[str] = None
        self.tag_start = 0
        self.tail = ""

    def feed(self, text: str) -> Optional[int]:
        for char in text:
            end = self._step(char)
            self.position += 1
            if end is not None:
                return end
        return None

    def _step(self, char: str) -> Optional[int]:
        if self.mode == "text":
            if char == "<":
                self._open_tag()
            return None
        if self.mode in ("comment", "cdata"):
            closing = "--" if self.mode == "comment" else "]]"
            if char == ">" and self.tail == closing:
                self.mode = "text"
            self.tail = (self.tail + char)[-2:]
            return None
        if self.mode == "opening":
            self.opening += char
            if self.opening == _COMMENT_OPEN:
                self.mode, self.tail = "comment", ""
                return None
            if self.opening == _CDATA_OPEN:
                self.mode, self.tail = "cdata", ""
                return None
            if _COMMENT_OPEN.startswith(self.opening) or _CDATA_OPEN.startswith(self.opening):
                return None
            self.mode = "tag"
            self.head = self.opening[:-1]
        return self._tag_char(char)

    def _open_tag(self) -> None:
        self.mode = "opening"
        self.opening = "<"
        self.head = ""
        self.last = ""
        self.quote = None
        self.tag_start = self.position

    def _tag_char(self, char: str) -> Optional[int]:
        if self.quote is not None:
            if char == self.quote:
                self.quote = None
            return None
        if char in "\"'":
            self.quote = char
        elif char == "<":
            self._open_tag()
            return None
        elif char == ">":
            self.mode = "text"
            return self._close_tag()
        if len(self.head) < _TAG_HEAD_LENGTH:
            self.head += char
        if not char.isspace():
            self.last = char
        return None

    def _close_tag(self) -> Optional[int]:
        match = _SVG_TAG_HEAD.match(self.head + ">")
        if match is None:
            return None
        end = self.position + 1
        if match.group(1) == "/":
            if self.depth == 0:
                return None
            self.depth -= 1
            return end if self.depth == 0 else None
        if self.depth == 0:
            self.start = self.tag_start
        if self.last == "/":
            return end if self.depth == 0 else None
        self.depth += 1
        return None


def complete_svg_span(text: str) -> Optional[tuple[int, int]]:
    scanner = SvgScanner()
    end = scanner.feed(text)
    return (scanner.start, end) if end is not None else None


def _last_close_span(text: str) -> Optional[tuple[int, int]]:
    scanner = SvgScanner()
    scanner.feed(text)
    if scanner.start is None:
        return None
    close = text.rfind("</svg")
    end = text.find(">", close) if close > scanner.start else -1
    return (scanner.start, end + 1) if end >= 0 else None


def extract_svg(text: str, tokens: int, stopped: bool) -> str:
    span = complete_svg_span(text)
    if span is None and stopped:
        span = _last_close_span(text)
    if span is None:
        if not stopped:
            raise IncompleteSvgError(
                f"the SVG was still open after {tokens} tokens; raise max_new_tokens to let it finish"
            )
        raise IncompleteSvgError(f"the model stopped after {tokens} tokens without writing a complete <svg> element")
    return text[span[0]:span[1]]


class SvgEnd:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.scanner = SvgScanner()

    def __call__(self, token: int) -> bool:
        return self.scanner.feed(self.tokenizer.decode([token])) is not None


def partial_svg(text: str) -> Optional[str]:
    start = text.find("<svg")
    if start < 0:
        return None
    body = text[start:]
    end = body.rfind(">")
    if end < 0:
        return None
    body = body[:end + 1]
    stack: list[str] = []
    for match in _TAG.finditer(body):
        name = match.group(2)
        if name is None or match.group(3):
            continue
        if not match.group(1):
            stack.append(name)
        elif stack and stack[-1] == name:
            stack.pop()
            if not stack:
                return body[:match.end()] if name == "svg" else None
    if not stack or stack[0] != "svg":
        return None
    return body + "".join(f"</{name}>" for name in reversed(stack))


def prepare_small(image: Image.Image, canvas: int) -> Image.Image:
    flat = flatten(image)
    longest = max(flat.size)
    if longest >= canvas * SMALL_FRACTION:
        return image
    scale = min(float(MAX_SCALE), canvas / longest)
    size = tuple(max(1, round(side * scale)) for side in flat.size)
    palette = flat_palette(flat)
    enlarged = flat.resize(size, Image.Resampling.LANCZOS)
    if is_flat(flat, palette):
        return snap_to_palette(enlarged, palette)
    return enlarged


class LivePreview:
    def __init__(self, tokenizer, finish: Callable[[str], str], emit: Callable[[VectorGenerationOutput], None],
                 every: Optional[float] = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.tokenizer = tokenizer
        self.finish = finish
        self.emit = emit
        self.every = PREVIEW_SECONDS if every is None else every
        self.wait = self.every
        self.clock = clock
        self.tokens: list[int] = []
        self.last = clock()
        self.shown = ""

    def __call__(self, token: int) -> None:
        self.tokens.append(token)
        now = self.clock()
        if now - self.last < self.wait:
            return
        self.show()
        self.last = self.clock()
        self.wait = max(self.every, (self.last - now) / PREVIEW_SHARE)

    def show(self) -> None:
        try:
            partial = partial_svg(self.tokenizer.decode(self.tokens))
            if partial is None or partial == self.shown:
                return
            svg = self.finish(partial)
            info = probe_svg(svg)
        except Exception as exc:
            if not isinstance(exc, ValueError):
                logger.warning("Unlimited-SVG live preview skipped: %s", exc)
            return
        self.shown = partial
        self.emit(VectorGenerationOutput(svg=svg, temporary=True, width=info.width, height=info.height))


def drawing_view(svg: str) -> tuple[float, float, float, float]:
    info = probe_svg(svg)
    if info.view_box is not None:
        return info.view_box
    if info.width is not None and info.height is not None:
        return 0.0, 0.0, info.width, info.height
    return 0.0, 0.0, MODEL_VIEW, MODEL_VIEW


def crop_to_source(svg: str, box: tuple[int, int, int, int], canvas: int) -> str:
    view_x, view_y, view_width, view_height = drawing_view(svg)
    x, y, w, h = box
    scale_x = view_width / canvas
    scale_y = view_height / canvas
    return crop_svg_view_box(svg, view_x + x * scale_x, view_y + y * scale_y, w * scale_x, h * scale_y)


def vram_need_gb(model, max_new_tokens: int) -> float:
    module = model.module
    resident = str(getattr(model, "device", "cpu")).startswith("cuda")
    weights = 0 if resident else module_weights_bytes(module)
    cache = module.cfg.lm.kv_cache_bytes(min(POSITIONS, PROMPT_TOKENS + max_new_tokens))
    return (weights + cache) / BYTES_PER_GB + ENCODE_PEAK_GB + minimum_inference_memory_gb()


def check_budget(budget_gb: Optional[float], need_gb: float, device: str, max_new_tokens: int) -> None:
    if budget_gb is None or not str(device).startswith("cuda") or need_gb <= budget_gb:
        return
    raise ValueError(
        f"generator/deepseek_ocr needs {need_gb:.1f} GB of VRAM for {max_new_tokens} new tokens, "
        f"over the {budget_gb:.1f} GB VRAM limit; lower max_new_tokens or raise the limit"
    )


def make_room(model, device: str, need_gb: float) -> list[Any]:
    if not str(device).startswith("cuda"):
        return []
    free = free_vram_gb(device)
    if free is None or free >= need_gb:
        return []
    offloaded = get_residency_registry().ensure_free(device, need_gb, free, exclude=[model])
    logger.info(
        "Unlimited-SVG needs %.1f GB on %s with %.1f GB free; offloaded %d other model(s)",
        need_gb, device, free, len(offloaded),
    )
    if offloaded and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return offloaded


class GeneratorDeepseekOcrPipe(BasePipe):
    name = "generator"
    description = "Native Unlimited-SVG generator (DeepSeek-OCR): one image to an SVG drawing"

    @classmethod
    def configuration(cls) -> List[PipeConfigSpec]:
        return [
            PipeConfigSpec("max_new_tokens", int, DEFAULT_MAX_NEW_TOKENS,
                           "Most tokens the SVG may take. The KV cache is sized for the whole budget "
                           "(about 60 KiB per token, 1.8 GiB at 30,000); a drawing that is still open "
                           "when the budget runs out fails.",
                           required=False, min_value=MIN_NEW_TOKENS, max_value=MAX_NEW_TOKENS),
            PipeConfigSpec("temperature", float, 0.0,
                           "0 decodes greedily, as the model card does; above 0 samples with the seed",
                           required=False, min_value=0.0, max_value=2.0),
            PipeConfigSpec("top_p", float, 1.0, "Nucleus sampling threshold when temperature is above 0",
                           required=False, min_value=0.01, max_value=1.0),
            PipeConfigSpec("seed", int, -1, "Random seed for sampling; -1 draws a fresh one per image",
                           required=False, min_value=-1),
            PipeConfigSpec("attention", str, "eager",
                           "Decoder attention. eager reproduces the reference implementation token for "
                           "token; sdpa is slightly faster and drifts from it after a few dozen tokens.",
                           required=False, choices=list(ATTENTIONS)),
            PipeConfigSpec("live_preview", bool, True,
                           "Show the drawing as it is written: the SVG so far, closed and sanitized, about "
                           "twice a second", required=False),
            PipeConfigSpec("prepare_small", bool, False,
                           "Enlarge an image under half the model's canvas with Lanczos before it is padded, "
                           "and snap a flat-color image back to its own palette so its edges stay sharp",
                           required=False),
            PipeConfigSpec("crop_to_image", bool, True,
                           "The model draws on the padded square (a 1024 x 1024 viewBox for Unlimited-SVG); "
                           "crop the viewBox back to the source image's own aspect ratio", required=False),
            device_config_spec(),
        ]

    @classmethod
    def inputs(cls) -> List[PipeInputSpec]:
        return [
            PipeInputSpec("model", IOType.MODEL, True, "DeepSeek-OCR model bundle", is_array=False),
            PipeInputSpec("image", IOType.IMAGE, True, "Image(s) to vectorize", is_array=True),
            PipeInputSpec("seed", IOType.SEED, False, "Random seeds, one per image", is_array=True),
        ]

    @classmethod
    def outputs(cls) -> List[PipeOutputSpec]:
        return [
            PipeOutputSpec("vector", IOType.VECTOR, "Sanitized SVG documents, one per image", is_array=True),
            PipeOutputSpec("seed", IOType.SEED, "Seed each SVG was generated with", is_array=True),
        ]

    def process(
        self,
        pipe_input: PipeInput,
        generation_outputs: callable,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ) -> PipeOutput:
        is_cancelled = is_cancelled or (lambda: False)
        images = list(pipe_input.input.get("image") or [])
        if not images:
            raise ValueError("generator/deepseek_ocr needs an image to vectorize, but none was provided")
        bundle = pipe_input.input.get("model")
        if bundle is None:
            raise ValueError("generator/deepseek_ocr needs the model bundle from model_loader/deepseek_ocr")
        model = getattr(bundle, "model", None)
        if model is None:
            raise ValueError("generator/deepseek_ocr: the model bundle was released before the generator ran")
        spec = getattr(model, "spec", None)
        if spec is None or spec.family != FAMILY:
            found = f"{spec.family}/{spec.variant}" if spec is not None else "no model"
            raise ValueError(f"generator/deepseek_ocr: the loaded model is {found}; pick a DeepSeek-OCR checkpoint")
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("generator/deepseek_ocr: the model bundle has no tokenizer; load it with model_loader/deepseek_ocr")

        params = self._params()
        attention = str(self.config.get("attention") or "eager")
        seeds = self._seeds(pipe_input, len(images))
        greedy = params["temperature"] <= 0
        device = self.config.get("device") or "cuda"
        results: List[Vectorized] = []
        previous_attention = model.module.attention_impl
        need_gb = vram_need_gb(model, params["max_new_tokens"])
        check_budget(getattr(bundle, "vram_cap_gb", None), need_gb, device, params["max_new_tokens"])
        try:
            make_room(model, device, need_gb)
            model.move_to(device)
            model.module.set_attention(attention)
            for index, (image, seed) in enumerate(zip(images, seeds)):
                if is_cancelled():
                    raise SamplingCancelled()
                if not greedy:
                    generation_outputs(SeedGenerationOutput(index=index, seed=seed))
                result = self._vectorize(
                    model.module, tokenizer, image, seed, params, index, len(images), generation_outputs, is_cancelled,
                )
                results.append(result)
                generation_outputs(GalleryGenerationOutput(images=[], vectors=[VectorGenerationOutput(
                    svg=result.svg, temporary=False, seed=None if greedy else result.seed,
                    width=result.width, height=result.height,
                )]))
        finally:
            model.module.set_attention(previous_attention)
            model.offload()

        generation_outputs(ProgressGenerationOutput(
            state="Vectorized the image" if len(results) == 1 else f"Vectorized <<NUMBER:{len(results)}>> images",
            icon=Icon(name="check"),
        ))
        return PipeOutput(output={"vector": [r.svg for r in results], "seed": [] if greedy else seeds})

    def _vectorize(
        self, module, tokenizer, image, seed: int, params, index: int, count: int,
        generation_outputs: callable, is_cancelled: Callable[[], bool],
    ) -> Vectorized:
        from src.platform.runtime.native.arch.deepseek_ocr.ar_loop import GenerationParams, generate
        from src.platform.runtime.native.arch.deepseek_ocr.preprocess import content_box, pad_image, pixel_values
        from src.platform.runtime.native.arch.deepseek_ocr.tokenizer import SVG_PROMPT

        upright = ImageOps.exif_transpose(image)
        canvas = int(module.cfg.image_size)
        if bool(self.config.get("prepare_small", False)):
            upright = prepare_small(upright, canvas)
        box = content_box(*upright.size, canvas)
        generation_outputs(ProgressGenerationOutput(
            state="Reading the image", icon=Icon(name="bolt", effect="pulse"), progress=Progress(index, count),
        ))
        pixels = pixel_values(pad_image(upright, canvas))
        image_tokens = module.encode_image(pixels)
        prompt = tokenizer.prompt_ids(SVG_PROMPT, int(image_tokens.shape[0]))

        crop = bool(self.config.get("crop_to_image", True))

        def finish(svg: str) -> str:
            if crop:
                svg = crop_to_source(svg, box, canvas)
            return sanitize_svg(svg)

        preview = LivePreview(tokenizer, finish, generation_outputs) if bool(self.config.get("live_preview", True)) else None

        def on_token(step: int, token: int) -> None:
            if preview is not None:
                preview(token)
            if step and step % PROGRESS_EVERY == 0:
                generation_outputs(ProgressGenerationOutput(
                    state=f"Drawing the SVG, <<NUMBER:{step}>> tokens",
                    icon=Icon(name="sparkles", effect="pulse"),
                    progress=Progress(index, count),
                ))

        result = generate(
            module, prompt, image_tokens,
            GenerationParams(max_new_tokens=params["max_new_tokens"], temperature=params["temperature"],
                             top_p=params["top_p"], seed=seed),
            is_cancelled=is_cancelled, on_token=on_token, should_stop=SvgEnd(tokenizer),
        )
        del image_tokens, pixels
        tokens = len(result.token_ids)
        logger.info(
            "Unlimited-SVG image %d: %d tokens in %.1fs (%.1f tokens/s, graphed=%s, stopped=%s)",
            index, tokens, result.prefill_seconds + result.decode_seconds, result.tokens_per_second,
            result.graphed, result.stopped,
        )
        svg = extract_svg(tokenizer.decode(result.token_ids), tokens, result.stopped)
        try:
            svg = finish(svg)
        except InvalidSvgError as exc:
            raise ValueError(f"generator/deepseek_ocr: image {index + 1} produced an SVG that cannot be kept: {exc}") from exc
        info = probe_svg(svg)
        return Vectorized(svg=svg, seed=seed, width=info.width, height=info.height)

    def _params(self) -> dict[str, Any]:
        return {
            "max_new_tokens": int(self.config.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
            "temperature": float(self.config.get("temperature", 0.0)),
            "top_p": float(self.config.get("top_p", 1.0)),
        }

    def _seeds(self, pipe_input: PipeInput, count: int) -> List[int]:
        provided = pipe_input.input.get("seed") or []
        if provided:
            return [int(provided[i % len(provided)]) for i in range(count)]
        configured = int(self.config.get("seed", -1))
        if configured < 0:
            return [generate_seed() for _ in range(count)]
        return [configured + i for i in range(count)]
