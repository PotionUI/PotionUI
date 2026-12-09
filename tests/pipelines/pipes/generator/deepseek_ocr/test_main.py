from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from src.pipelines.contracts import IOType, PipeInput
from src.pipelines.outputs import GalleryGenerationOutput, SeedGenerationOutput, VectorGenerationOutput
from src.pipelines.pipes.generator.deepseek_ocr import main as generator_main
from src.pipelines.pipes.generator.deepseek_ocr.main import (
    GeneratorDeepseekOcrPipe,
    IncompleteSvgError,
    LivePreview,
    SvgEnd,
    crop_to_source,
    extract_svg,
    partial_svg,
    prepare_small,
)
from src.platform.runtime.native.arch.deepseek_ocr import ar_loop
from src.platform.runtime.native.arch.deepseek_ocr.config import IMAGE_TOKEN_ID
from src.platform.runtime.native.arch.deepseek_ocr.preprocess import content_box
from src.platform.runtime.native.arch.deepseek_ocr.tokenizer import SVG_PROMPT
from src.platform.runtime.native.errors import SamplingCancelled
from tests.platform.runtime.native.arch.deepseek_ocr._tiny import tiny_model

SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'
    '<path fill="#fff" d="M0 0H1024V1024H0Z"/><circle cx="512" cy="512" r="100" fill="#f00" onclick="x()"/></svg>'
)


class _Tokenizer:
    def __init__(self, text: str) -> None:
        self.text = text

    def prompt_ids(self, prompt: str, count: int) -> list[int]:
        assert prompt == SVG_PROMPT
        return [0, *([IMAGE_TOKEN_ID] * count), 5, 6]

    def decode(self, ids) -> str:
        return self.text


class _Model:
    def __init__(self, module, tokenizer, family: str = "deepseek_ocr") -> None:
        self.module = module
        self.tokenizer = tokenizer
        self.spec = SimpleNamespace(family=family, variant="x")
        self.moves: list[str] = []

    def move_to(self, device) -> None:
        self.moves.append(f"to:{device}")
        if getattr(self, "fail_move", None):
            raise self.fail_move

    def offload(self) -> None:
        self.moves.append("offload")


def _bundle(text: str = "garbage " + SVG + " trailing", family: str = "deepseek_ocr"):
    model = _Model(tiny_model(seed=31), _Tokenizer(text), family)
    return SimpleNamespace(model=model, tokenizer=model.tokenizer, spec=model.spec)


def _run(bundle, images, config=None, is_cancelled=None):
    outputs = []
    pipe = GeneratorDeepseekOcrPipe({"device": "cpu", "max_new_tokens": 256, **(config or {})})
    result = pipe.process(PipeInput(input={"model": bundle, "image": images}), outputs.append, is_cancelled=is_cancelled)
    return result, outputs


def test_declares_an_image_to_vector_pipe():
    inputs = {spec.name: spec for spec in GeneratorDeepseekOcrPipe.inputs()}
    outputs = {spec.name: spec for spec in GeneratorDeepseekOcrPipe.outputs()}
    assert inputs["image"].io_type == IOType.IMAGE
    assert inputs["model"].io_type == IOType.MODEL
    assert outputs["vector"].io_type == IOType.VECTOR
    config = {spec.name: spec for spec in GeneratorDeepseekOcrPipe.configuration()}
    assert config["max_new_tokens"].default == 30000
    assert config["attention"].default == "eager"


def test_vectorizes_each_image_into_a_cropped_sanitized_svg():
    bundle = _bundle()
    images = [Image.new("RGB", (40, 20), (200, 10, 10)), Image.new("RGB", (20, 40), (10, 200, 10))]
    result, outputs = _run(bundle, images, {"seed": 7, "temperature": 0.5})
    svgs = result.output["vector"]
    assert result.output["seed"] == [7, 8]
    assert len(svgs) == 2
    assert 'viewBox="0 256 1024 512"' in svgs[0]
    assert 'viewBox="256 0 512 1024"' in svgs[1]
    assert all("onclick" not in svg and "<circle" in svg for svg in svgs)
    gallery = [o for o in outputs if isinstance(o, GalleryGenerationOutput)]
    assert len(gallery) == 2 and all(g.images == [] and len(g.vectors) == 1 for g in gallery)
    vectors = [g.vectors[0] for g in gallery]
    assert [v.svg for v in vectors] == svgs
    assert [(v.width, v.height) for v in vectors] == [(1024, 512), (512, 1024)]
    assert all(v.temporary is False for v in vectors)
    assert [o.seed for o in outputs if isinstance(o, SeedGenerationOutput)] == [7, 8]
    assert bundle.model.moves == ["to:cpu", "offload"]
    assert bundle.model.module.attention_impl == "eager"


def test_a_need_over_the_vram_cap_is_refused_before_the_move(monkeypatch):
    bundle = _bundle()
    bundle.vram_cap_gb = 0.001
    with pytest.raises(ValueError, match="VRAM limit"):
        _run(bundle, [Image.new("RGB", (16, 16))], {"device": "cuda:0"})
    assert bundle.model.moves == []


def test_no_cap_check_on_the_cpu():
    bundle = _bundle()
    bundle.vram_cap_gb = 0.001
    result, _ = _run(bundle, [Image.new("RGB", (16, 16))])
    assert len(result.output["vector"]) == 1


def test_greedy_decoding_reports_no_seed():
    result, outputs = _run(_bundle(), [Image.new("RGB", (16, 16))], {"seed": 7})

    assert result.output["seed"] == []
    assert not [o for o in outputs if isinstance(o, SeedGenerationOutput)]
    gallery = [o for o in outputs if isinstance(o, GalleryGenerationOutput)]
    assert gallery[0].vectors[0].seed is None


def test_crop_can_be_turned_off():
    result, _ = _run(_bundle(), [Image.new("RGB", (40, 20))], {"crop_to_image": False})
    assert 'viewBox="0 0 1024 1024"' in result.output["vector"][0]


def test_attention_choice_is_applied_then_restored(monkeypatch):
    bundle = _bundle()
    seen = []
    original = ar_loop.generate

    def spy(module, *args, **kwargs):
        seen.append(module.attention_impl)
        return original(module, *args, **kwargs)

    monkeypatch.setattr(ar_loop, "generate", spy)
    _run(bundle, [Image.new("RGB", (16, 16))], {"attention": "sdpa"})
    assert seen == ["sdpa"]
    assert bundle.model.module.attention_impl == "eager"


def test_an_unfinished_svg_asks_for_a_larger_budget(monkeypatch):
    monkeypatch.setattr(ar_loop, "generate", lambda *a, **k: ar_loop.GenerationResult([3, 4], False, 10))
    with pytest.raises(ValueError, match="raise max_new_tokens"):
        _run(_bundle(text="<svg xmlns='http://www.w3.org/2000/svg'><path"), [Image.new("RGB", (16, 16))])


def test_a_stopped_output_without_svg_is_reported(monkeypatch):
    monkeypatch.setattr(ar_loop, "generate", lambda *a, **k: ar_loop.GenerationResult([3], True, 10))
    with pytest.raises(ValueError, match="without writing a complete <svg>"):
        _run(_bundle(text="no drawing here"), [Image.new("RGB", (16, 16))])


def test_an_svg_the_sanitizer_refuses_fails_with_the_image_index():
    with pytest.raises(ValueError, match="image 1 produced an SVG that cannot be kept"):
        _run(_bundle(text='<svg xmlns="http://www.w3.org/2000/svg"><text>&xxe;</text></svg>'), [Image.new("RGB", (16, 16))])


def test_each_image_is_emitted_before_a_later_one_fails(monkeypatch):
    calls = []
    original = ar_loop.generate

    def second_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("decode failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(ar_loop, "generate", second_fails)
    bundle = _bundle()
    outputs = []
    pipe = GeneratorDeepseekOcrPipe({"device": "cpu", "max_new_tokens": 256})
    with pytest.raises(RuntimeError, match="decode failed"):
        pipe.process(PipeInput(input={"model": bundle, "image": [Image.new("RGB", (40, 20))] * 2}), outputs.append)
    gallery = [o for o in outputs if isinstance(o, GalleryGenerationOutput)]
    assert len(gallery) == 1 and 'viewBox="0 256 1024 512"' in gallery[0].vectors[0].svg
    assert bundle.model.moves[-1] == "offload"


def test_decoding_stops_at_the_end_of_the_svg(monkeypatch):
    seen = {}
    original = ar_loop.generate

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        seen["tokens"] = len(result.token_ids)
        seen["stopped"] = result.stopped
        return result

    monkeypatch.setattr(ar_loop, "generate", spy)
    _run(_bundle(), [Image.new("RGB", (16, 16))])
    assert seen == {"tokens": 1, "stopped": True}


def test_svg_end_watches_the_real_tokenizer():
    from src.platform.runtime.native.arch.deepseek_ocr.tokenizer import DeepseekOcrTokenizer

    tokenizer = DeepseekOcrTokenizer()
    text = 'a </svg> b <svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg><svg></svg>'
    ids = tokenizer.encode(text)
    watch = SvgEnd(tokenizer)
    decisions = [watch(token) for token in ids]
    stop = decisions.index(True)
    assert tokenizer.decode(ids[:stop + 1]).endswith("</svg>")
    assert tokenizer.decode(ids[:stop + 1]).count("</svg>") == 2


def test_the_memory_need_is_made_room_for_before_the_move(monkeypatch):
    calls = []

    class _Registry:
        def ensure_free(self, device, need, free, exclude=()):
            calls.append((device, need, free, list(exclude)))
            bundle.model.moves.append("ensure_free")
            return []

    monkeypatch.setattr(generator_main, "get_residency_registry", lambda: _Registry())
    monkeypatch.setattr(generator_main, "free_vram_gb", lambda device: 0.5)
    monkeypatch.setattr(generator_main, "minimum_inference_memory_gb", lambda: 0.25)
    bundle = _bundle()
    _run(bundle, [Image.new("RGB", (16, 16))], {"device": "cuda:0", "max_new_tokens": 300})
    module = bundle.model.module
    weights = sum(p.numel() * p.element_size() for p in module.parameters())
    cache = module.cfg.lm.kv_cache_bytes(generator_main.PROMPT_TOKENS + 300)
    expected = (weights + cache) / 2 ** 30 + generator_main.ENCODE_PEAK_GB + 0.25
    assert len(calls) == 1
    device, need, free, exclude = calls[0]
    assert (device, free) == ("cuda:0", 0.5)
    assert need == pytest.approx(expected)
    assert exclude == [bundle.model]
    assert bundle.model.moves[:2] == ["ensure_free", "to:cuda:0"]


def test_no_room_is_made_when_the_need_fits(monkeypatch):
    monkeypatch.setattr(generator_main, "get_residency_registry", lambda: pytest.fail("nothing to evict"))
    monkeypatch.setattr(generator_main, "free_vram_gb", lambda device: 1000.0)
    _run(_bundle(), [Image.new("RGB", (16, 16))], {"device": "cuda:0"})


def test_running_out_of_memory_on_the_move_still_offloads():
    bundle = _bundle()
    bundle.model.fail_move = torch.OutOfMemoryError("CUDA out of memory")
    with pytest.raises(torch.OutOfMemoryError):
        _run(bundle, [Image.new("RGB", (16, 16))], {"attention": "sdpa"})
    assert bundle.model.moves == ["to:cpu", "offload"]
    assert bundle.model.module.attention_impl == "eager"


def test_a_released_bundle_is_reported_as_released():
    bundle = SimpleNamespace(model=None)
    with pytest.raises(ValueError, match="released before the generator ran"):
        _run(bundle, [Image.new("RGB", (16, 16))])


def test_an_image_too_elongated_to_pad_is_refused_before_it_is_encoded():
    with pytest.raises(ValueError, match="too elongated"):
        _run(_bundle(), [Image.new("RGB", (2000, 3))])


def test_the_crop_follows_the_exif_orientation():
    image = Image.new("RGB", (40, 20), (255, 255, 255))
    exif = image.getexif()
    exif[0x0112] = 6
    image.info["exif"] = exif.tobytes()
    result, _ = _run(_bundle(), [image])
    assert 'viewBox="256 0 512 1024"' in result.output["vector"][0]


def test_an_svg_without_a_view_box_is_cropped_in_its_own_size():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512"><rect width="512" height="512"/></svg>'
    assert 'viewBox="0 128 512 256"' in crop_to_source(svg, content_box(40, 20, 2048), 2048)


def test_an_svg_without_any_size_is_cropped_in_the_model_view():
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="1024" height="1024"/></svg>'
    assert 'viewBox="0 256 1024 512"' in crop_to_source(svg, content_box(40, 20, 2048), 2048)


def test_a_null_view_box_falls_back_to_the_size_then_the_model_view():
    sized = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 0 0" width="256" height="256"><rect/></svg>'
    assert 'viewBox="0 64 256 128"' in crop_to_source(sized, content_box(40, 20, 2048), 2048)
    bare = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 0 0"><rect/></svg>'
    assert 'viewBox="0 256 1024 512"' in crop_to_source(bare, content_box(40, 20, 2048), 2048)


def test_another_family_is_refused():
    with pytest.raises(ValueError, match="pick a DeepSeek-OCR checkpoint"):
        _run(_bundle(family="yue2"), [Image.new("RGB", (16, 16))])


def test_no_image_is_refused():
    with pytest.raises(ValueError, match="needs an image"):
        _run(_bundle(), [])


def test_cancellation_offloads_the_model():
    bundle = _bundle()
    with pytest.raises(SamplingCancelled):
        _run(bundle, [Image.new("RGB", (16, 16))], is_cancelled=lambda: True)
    assert bundle.model.moves == ["to:cpu", "offload"]


def test_extract_svg_takes_the_first_complete_document():
    assert extract_svg("x" + SVG + SVG, 5, True) == SVG


NESTED = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
    '<svg x="1" width="4" height="4"><rect width="4" height="4"/></svg>'
    '<svg/><svg width="2" height="2"/>'
    '<circle r="1"/></svg>'
)


def test_extract_svg_keeps_a_nested_svg_whole():
    assert extract_svg("lead " + NESTED + " </svg> tail", 5, True) == NESTED


def test_extract_svg_ignores_a_stray_close_before_the_drawing():
    assert extract_svg("</svg> " + SVG, 5, True) == SVG


def test_extract_svg_refuses_a_drawing_cut_inside_a_nested_svg():
    cut = NESTED[: NESTED.index("<circle")]
    with pytest.raises(IncompleteSvgError):
        extract_svg(cut, 5, False)


def test_extract_svg_does_not_take_an_svgz_like_tag_for_svg():
    text = '<svgz></svgz>' + SVG
    assert extract_svg(text, 5, True) == SVG


class _CharTokenizer:
    def decode(self, ids):
        return "".join(chr(i) for i in ids)


@pytest.mark.parametrize("text,expected_end", [
    (NESTED + "<svg></svg>", NESTED),
    ("x </svg> " + SVG + SVG, "x </svg> " + SVG),
])
def test_svg_end_stops_where_the_outer_drawing_closes_one_character_at_a_time(text, expected_end):
    watch = SvgEnd(_CharTokenizer())
    decisions = [watch(ord(char)) for char in text]
    assert text[: decisions.index(True) + 1] == expected_end


def test_svg_end_does_not_stop_inside_a_nested_svg():
    watch = SvgEnd(_CharTokenizer())
    cut = NESTED[: NESTED.index("<circle")]
    assert not any(watch(ord(char)) for char in cut)


OPEN = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'


@pytest.mark.parametrize("text, expected", [
    ("chatter " + OPEN + '<g fill="#000"><path d="M0 0H10"/><path d="M5', OPEN + '<g fill="#000"><path d="M0 0H10"/></g></svg>'),
    (OPEN + "<g><g><rect/></g>", OPEN + "<g><g><rect/></g></g></svg>"),
    (OPEN + "<text>Hel", OPEN + "<text></text></svg>"),
    (OPEN + "<!-- a <g> --><circle r=\"4\"/>", OPEN + "<!-- a <g> --><circle r=\"4\"/></svg>"),
    (OPEN + "<g></g></svg> trailing <g>", OPEN + "<g></g></svg>"),
])
def test_a_partial_drawing_is_cut_at_its_last_tag_and_closed(text, expected):
    assert partial_svg(text) == expected


@pytest.mark.parametrize("text", ["no drawing yet", "<sv", "<svg xmlns", "<g></g>"])
def test_nothing_to_show_before_the_svg_opens(text):
    assert partial_svg(text) is None


class _GrowingTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids):
        return "".join(self.pieces[:len(ids)])


def test_the_live_preview_is_throttled_closed_and_deduplicated():
    pieces = [OPEN, '<rect width="5"/>', '<path d="M0', ' 0H9"/>', "<g>", "<circle/>"]
    clock = _Clock()
    shown = []
    preview = LivePreview(_GrowingTokenizer(pieces), lambda svg: svg, shown.append, every=0.5, clock=clock)
    for token, now in enumerate([0.1, 0.6, 0.7, 1.2, 1.8, 2.4]):
        clock.now = now
        preview(token)
    assert [o.svg for o in shown] == [
        OPEN + '<rect width="5"/></svg>',
        OPEN + '<rect width="5"/><path d="M0 0H9"/></svg>',
        OPEN + '<rect width="5"/><path d="M0 0H9"/><g></g></svg>',
        OPEN + '<rect width="5"/><path d="M0 0H9"/><g><circle/></g></svg>',
    ]
    assert all(isinstance(o, VectorGenerationOutput) and o.temporary for o in shown)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_slow_preview_waits_longer_before_the_next_one():
    clock = _Clock()
    shown = []

    def slow(svg):
        clock.now += 0.1
        return svg

    preview = LivePreview(_GrowingTokenizer([OPEN, "<a/>", "<b/>", "<c/>"]), slow, shown.append, every=0.5, clock=clock)
    for token, now in enumerate([0.5, 2.0, 5.7]):
        clock.now = now
        preview(token)
    assert len(shown) == 2
    assert preview.wait == pytest.approx(0.1 / generator_main.PREVIEW_SHARE)


def test_a_preview_the_sanitizer_refuses_is_skipped():
    def refuse(svg):
        raise ValueError("bad")

    shown = []
    preview = LivePreview(_GrowingTokenizer([OPEN, "<rect/>"]), refuse, shown.append, every=0.0)
    preview(0)
    preview(1)
    assert shown == []


def test_a_preview_that_breaks_never_stops_the_drawing():
    def explode(svg):
        raise RuntimeError("boom")

    shown = []
    preview = LivePreview(_GrowingTokenizer([OPEN, "<rect/>"]), explode, shown.append, every=0.0)
    preview(0)
    preview(1)
    assert shown == []


def test_the_generator_streams_temporary_previews_before_the_kept_svg(monkeypatch):
    monkeypatch.setattr(generator_main, "PREVIEW_SECONDS", 0.0)
    text = OPEN + '<rect width="1024" height="1024" fill="#fff" onclick="x()"/><circle r="9"/></svg>'
    _, outputs = _run(_bundle(text=text), [Image.new("RGB", (40, 20))])
    vectors = [o for o in outputs if isinstance(o, VectorGenerationOutput)]
    gallery = [o for o in outputs if isinstance(o, GalleryGenerationOutput)]
    assert vectors and all(v.temporary for v in vectors)
    assert all('viewBox="0 256 1024 512"' in v.svg and "onclick" not in v.svg for v in vectors)
    assert outputs.index(vectors[-1]) < outputs.index(gallery[0])
    assert gallery[0].vectors[0].temporary is False


def test_the_live_preview_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(generator_main, "PREVIEW_SECONDS", 0.0)
    _, outputs = _run(_bundle(), [Image.new("RGB", (40, 20))], {"live_preview": False})
    assert not [o for o in outputs if isinstance(o, VectorGenerationOutput)]


def _flat_logo(size):
    image = Image.new("RGB", (size[0] * 4, size[1] * 4), (255, 255, 255))
    ImageDraw.Draw(image).ellipse((8, 8, size[0] * 4 - 8, size[1] * 4 - 8), fill=(0, 0, 0))
    return image.resize(size, Image.Resampling.LANCZOS)


def test_a_small_flat_image_is_enlarged_and_snapped_to_its_colors():
    prepared = prepare_small(_flat_logo((200, 100)), 2048)
    assert prepared.size == (1600, 800)
    assert {color for _, color in prepared.getcolors(1 << 22)} <= {(0, 0, 0), (255, 255, 255)}


def test_a_small_photo_is_enlarged_without_snapping():
    photo = Image.new("RGB", (100, 50))
    photo.putdata([(x * 2, y * 4, (x * y) % 256) for y in range(50) for x in range(100)])
    prepared = prepare_small(photo, 2048)
    assert prepared.size == (800, 400)
    assert len(prepared.getcolors(1 << 22)) > 16


def test_a_small_image_is_enlarged_to_the_canvas_and_not_past_it():
    prepared = prepare_small(_flat_logo((600, 300)), 2048)
    assert prepared.size == (2048, 1024)
    assert {color for _, color in prepared.getcolors(1 << 22)} <= {(0, 0, 0), (255, 255, 255)}


def test_a_large_image_is_left_alone():
    image = Image.new("RGB", (1500, 200))
    assert prepare_small(image, 2048) is image


@pytest.mark.parametrize("enabled", [True, False])
def test_preparing_small_images_is_optional_and_keeps_the_crop(monkeypatch, enabled):
    seen = []
    original = generator_main.prepare_small

    def spy(image, canvas):
        prepared = original(image, canvas)
        seen.append((image.size, prepared.size, canvas))
        return prepared

    monkeypatch.setattr(generator_main, "prepare_small", spy)
    result, _ = _run(_bundle(), [_flat_logo((20, 10))], {"prepare_small": enabled, "live_preview": False})
    assert seen == ([((20, 10), (64, 32), 64)] if enabled else [])
    assert 'viewBox="0 256 1024 512"' in result.output["vector"][0]



HIDDEN_OPENINGS = [
    '<svg xmlns="http://www.w3.org/2000/svg"><!-- <svg> --><rect width="1" height="1"/></svg>',
    '<svg xmlns="http://www.w3.org/2000/svg"><text a="<svg>">x</text></svg>',
    "<svg xmlns=\"http://www.w3.org/2000/svg\"><text a='</svg>'>x</text><rect/></svg>",
    '<svg xmlns="http://www.w3.org/2000/svg"><text><![CDATA[<svg> ]] > ]]></text></svg>',
    '<svg xmlns="http://www.w3.org/2000/svg"><!-- -- > <svg> --><svg/></svg>',
]


@pytest.mark.parametrize("drawing", HIDDEN_OPENINGS)
def test_extract_svg_ignores_svg_tags_in_comments_cdata_and_attribute_values(drawing):
    assert extract_svg("lead " + drawing + "<svg></svg>", 5, False) == drawing


@pytest.mark.parametrize("drawing", HIDDEN_OPENINGS)
@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 7])
def test_svg_end_ignores_svg_tags_in_comments_cdata_and_attribute_values(drawing, chunk):
    class _ChunkTokenizer:
        def decode(self, ids):
            return pieces[ids[0]]

    text = drawing + "<svg></svg>"
    pieces = [text[index:index + chunk] for index in range(0, len(text), chunk)]
    watch = SvgEnd(_ChunkTokenizer())
    stop = [watch(index) for index in range(len(pieces))].index(True)
    assert stop == (len(drawing) - 1) // chunk


def test_a_stopped_model_falls_back_to_the_last_close_when_the_depth_never_returns_to_zero():
    text = 'lead <svg xmlns="http://www.w3.org/2000/svg"><svg><rect/></svg> trailing'
    assert extract_svg(text, 5, True) == text[5:-len(" trailing")]


def test_an_unfinished_drawing_without_a_stop_still_raises():
    text = '<svg xmlns="http://www.w3.org/2000/svg"><svg><rect/></svg>'
    with pytest.raises(IncompleteSvgError):
        extract_svg(text, 5, False)
