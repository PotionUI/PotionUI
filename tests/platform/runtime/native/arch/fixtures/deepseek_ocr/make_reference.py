# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c modeling_unlimitedsvg.py (Copyright (c) 2026 Baidu, MIT),
#     itself from deepseek-ai/DeepSeek-OCR modeling_deepseekocr.py (Copyright (c) 2023 DeepSeek, MIT), README.md preprocessing and greedy settings
# Runs the reference code unmodified; only the driver around it is local. See vendor/NOTICE.md.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

PROMPT = "<image> SVG:"
IMAGE_SIZE = 2048
SAMPLE_COUNT = 256


def draw_flowchart() -> Image.Image:
    image = Image.new("RGB", (640, 480), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    boxes = [(220, 30, 420, 110), (220, 200, 420, 280), (220, 370, 420, 450)]
    fills = [(198, 224, 250), (250, 230, 190), (200, 240, 200)]
    for box, fill in zip(boxes, fills):
        draw.rounded_rectangle(box, radius=18, fill=fill, outline=(40, 40, 40), width=4)
    for top, bottom in zip(boxes, boxes[1:]):
        x = (top[0] + top[2]) // 2
        draw.line((x, top[3], x, bottom[1] - 14), fill=(40, 40, 40), width=4)
        draw.polygon([(x - 12, bottom[1] - 16), (x + 12, bottom[1] - 16), (x, bottom[1])], fill=(40, 40, 40))
    draw.line((420, 240, 560, 240, 560, 70, 420, 70), fill=(200, 60, 60), width=4)
    return image


def draw_bar_chart() -> Image.Image:
    image = Image.new("RGB", (600, 400), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.line((60, 20, 60, 360, 580, 360), fill=(0, 0, 0), width=3)
    heights = [120, 260, 190, 310, 80]
    colors = [(66, 133, 244), (219, 68, 55), (244, 180, 0), (15, 157, 88), (171, 71, 188)]
    for index, (height, color) in enumerate(zip(heights, colors)):
        left = 90 + index * 100
        draw.rectangle((left, 360 - height, left + 60, 358), fill=color)
    for y in range(60, 360, 60):
        draw.line((55, y, 65, y), fill=(0, 0, 0), width=2)
    return image


def draw_icon() -> Image.Image:
    image = Image.new("RGB", (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 40, 472, 472), fill=(255, 214, 102), outline=(120, 80, 0), width=8)
    draw.polygon([(256, 110), (120, 240), (392, 240)], fill=(180, 50, 50))
    draw.rectangle((150, 240, 362, 400), fill=(250, 250, 250), outline=(60, 60, 60), width=6)
    draw.rectangle((230, 300, 282, 400), fill=(90, 60, 30))
    return image


def draw_plate() -> Image.Image:
    image = Image.new("RGB", (800, 500), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 60, 740, 440), outline=(0, 0, 0), width=5)
    for cx, cy in ((130, 130), (670, 130), (130, 370), (670, 370)):
        draw.ellipse((cx - 30, cy - 30, cx + 30, cy + 30), outline=(0, 0, 0), width=4)
    draw.ellipse((310, 160, 490, 340), outline=(0, 0, 0), width=5)
    draw.line((400, 130, 400, 370), fill=(0, 90, 200), width=2)
    draw.line((280, 250, 520, 250), fill=(0, 90, 200), width=2)
    return image


DRAWINGS = {
    "flowchart": draw_flowchart,
    "bar_chart": draw_bar_chart,
    "icon": draw_icon,
    "plate": draw_plate,
}


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        )


def stats(tensor: torch.Tensor) -> dict:
    flat = tensor.detach().float().flatten().cpu()
    picks = torch.linspace(0, flat.numel() - 1, SAMPLE_COUNT).round().long()
    return {
        "shape": list(tensor.shape),
        "mean": flat.mean().item(),
        "std": flat.std().item(),
        "absmax": flat.abs().max().item(),
        "sample_index": picks.tolist(),
        "sample": flat[picks].tolist(),
    }


class Replay(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.value = None

    def forward(self, *args, **kwargs):
        return self.value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--draw", action="store_true")
    args = parser.parse_args()

    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    args.fixture_dir.mkdir(parents=True, exist_ok=True)
    if args.draw:
        for name, drawing in DRAWINGS.items():
            drawing().save(args.fixture_dir / f"{name}.png", optimize=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = sorted(args.model_dir.glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(str(weights[0]), framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(str(weights[0]))}
    started = time.perf_counter()
    model = AutoModel.from_pretrained(
        str(args.model_dir), trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
    ).eval()
    load_seconds = time.perf_counter() - started
    reference = sys.modules[type(model).__module__]
    core = model.model
    sam, clip, projector = core.sam_model, core.vision_model, core.projector

    with torch.no_grad():
        for module in (sam, clip, projector):
            module.cuda()
        core.image_newline.data = core.image_newline.data.cuda()
        core.view_seperator.data = core.view_seperator.data.cuda()

    transform = reference.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    records = []
    prepared_paths = {}
    tmp = args.fixture_dir / "_prepared"
    tmp.mkdir(exist_ok=True)
    names = sorted(path.stem for path in args.fixture_dir.glob("*.png"))
    for name in names:
        padded = prepare(args.fixture_dir / f"{name}.png")
        pixels = np.asarray(padded, dtype=np.uint8)
        prepared = tmp / f"{name}.png"
        padded.save(prepared)
        prepared_paths[name] = prepared
        loaded = reference.load_pil_images([{"role": "<|User|>", "content": PROMPT, "images": [str(prepared)]}])[0]
        global_view = ImageOps.pad(loaded, (IMAGE_SIZE, IMAGE_SIZE), color=(127, 127, 127))
        image_ori = torch.stack([transform(global_view).to(torch.bfloat16)], dim=0).cuda()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            sam_out = sam(image_ori)
            clip_out = clip(image_ori, sam_out)
            features = torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)
            projected = projector(features)
        torch.cuda.synchronize()
        records.append({
            "name": name,
            "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "encode_seconds": time.perf_counter() - started,
            "encode_peak_bytes": torch.cuda.max_memory_allocated() - base,
            "sam": stats(sam_out),
            "clip": stats(clip_out),
            "projector": stats(projected),
            "projector_row_norms": projected[0].float().norm(dim=-1).cpu().tolist(),
            "_replay": (sam_out.cpu(), clip_out.cpu(), projected.cpu()),
        })
        del sam_out, clip_out, features, projected, image_ori

    replay_sam, replay_clip, replay_projector = Replay(), Replay(), Replay()
    core.sam_model, core.vision_model, core.projector = replay_sam, replay_clip, replay_projector
    del sam, clip, projector
    torch.cuda.empty_cache()
    model.cuda()

    original_generate = model.generate
    captured = {}

    def generate(*call_args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=args.tokens, no_repeat_ngram_size=0, do_sample=False, repetition_penalty=1,
            output_scores=True, return_dict_in_generate=True,
        )
        captured["input_ids"] = call_args[0][0].tolist()
        started = time.perf_counter()
        out = original_generate(*call_args, **kwargs)
        torch.cuda.synchronize()
        captured["seconds"] = time.perf_counter() - started
        captured["scores"] = [score[0].float().cpu() for score in out.scores[:4]]
        captured["sequences"] = out.sequences
        return out.sequences

    model.generate = generate
    for record in records:
        sam_out, clip_out, projected = record.pop("_replay")
        replay_sam.value = sam_out.cuda()
        replay_clip.value = clip_out.cuda()
        replay_projector.value = projected.cuda()
        captured.clear()
        with torch.inference_mode():
            text = model.infer(
                tokenizer, prompt=PROMPT, image_file=str(prepared_paths[record["name"]]),
                output_path=str(tmp / "out"), base_size=IMAGE_SIZE, image_size=IMAGE_SIZE,
                crop_mode=False, eval_mode=True,
            )
        prompt_ids = captured["input_ids"]
        generated = captured["sequences"][0, len(prompt_ids):].tolist()
        record.update({
            "input_ids": prompt_ids,
            "generated_ids": generated,
            "reached_eos": bool(generated and generated[-1] == tokenizer.eos_token_id),
            "decoded": tokenizer.decode(generated),
            "text": text,
            "generate_seconds": captured["seconds"],
            "first_logits_top5": [
                {"ids": score.topk(5).indices.tolist(), "values": score.topk(5).values.tolist()}
                for score in captured["scores"]
            ],
        })

    result = {
        "prompt": PROMPT,
        "image_size": IMAGE_SIZE,
        "tokens": args.tokens,
        "reference": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "load_seconds": load_seconds,
            "device": torch.cuda.get_device_name(0),
        },
        "images": records,
    }
    (args.fixture_dir / "reference.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for path in tmp.rglob("*"):
        if path.is_file():
            path.unlink()
    for path in sorted(tmp.rglob("*"), reverse=True):
        path.rmdir()
    tmp.rmdir()
    print(json.dumps([{k: r[k] for k in ("name", "encode_peak_bytes", "reached_eos")} for r in records]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
