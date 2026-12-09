from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.platform.runtime.native.arch.deepseek_ocr.config import EOS_ID, IMAGE_TOKEN_ID, DeepseekOcrConfig
from src.platform.runtime.native.arch.deepseek_ocr.preprocess import content_box, flatten_alpha, pad_image, pixel_values
from src.platform.runtime.native.arch.deepseek_ocr.tokenizer import ASSET_PATH, SVG_PROMPT, DeepseekOcrTokenizer

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "deepseek_ocr"
REFERENCE = json.loads((FIXTURES / "reference.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tokenizer() -> DeepseekOcrTokenizer:
    return DeepseekOcrTokenizer()


def test_vendored_tokenizer_is_present():
    assert ASSET_PATH.is_file()
    assert (ASSET_PATH.parent / "LICENSE").is_file()


@pytest.mark.parametrize("record", REFERENCE["images"], ids=lambda r: r["name"])
def test_prompt_ids_match_the_reference(tokenizer, record):
    image_tokens = DeepseekOcrConfig().image_token_count
    assert tokenizer.prompt_ids(SVG_PROMPT, image_tokens) == record["input_ids"]


@pytest.mark.parametrize("record", REFERENCE["images"], ids=lambda r: r["name"])
def test_decode_matches_the_reference(tokenizer, record):
    assert tokenizer.decode(record["generated_ids"]) == record["decoded"]
    assert record["generated_ids"][-1] == EOS_ID
    assert tokenizer.decode(record["generated_ids"][:-1]).strip() == record["text"]


def test_prompt_needs_exactly_one_image_placeholder(tokenizer):
    with pytest.raises(ValueError, match="exactly one"):
        tokenizer.prompt_ids("SVG:", 4)
    with pytest.raises(ValueError, match="exactly one"):
        tokenizer.prompt_ids("<image><image>", 4)
    assert tokenizer.prompt_ids("<image>", 2) == [0, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID]


def test_tokenizer_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        DeepseekOcrTokenizer(tmp_path)


def test_tokenizer_refuses_a_file_without_the_image_token(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    Tokenizer(WordLevel({"[UNK]": 0, "svg": 1}, unk_token="[UNK]")).save(str(tmp_path / "tokenizer.json"))
    with pytest.raises(ValueError, match="maps <image> to None"):
        DeepseekOcrTokenizer(tmp_path)


@pytest.mark.parametrize("record", REFERENCE["images"], ids=lambda r: r["name"])
def test_padding_reproduces_the_reference_pixels(record):
    with Image.open(FIXTURES / f"{record['name']}.png") as image:
        padded = pad_image(image, REFERENCE["image_size"])
    pixels = np.asarray(padded, dtype=np.uint8)
    assert pixels.shape == (2048, 2048, 3)
    assert hashlib.sha256(pixels.tobytes()).hexdigest() == record["pixel_sha256"]


def test_pad_fill_and_normalisation():
    image = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    padded = pad_image(image, 64)
    corner = padded.getpixel((0, 0))
    centre = padded.getpixel((32, 32))
    assert corner == (127, 127, 127)
    assert centre == (255, 255, 255)
    values = pixel_values(padded, dtype=torch.float32)
    assert values.shape == (1, 3, 64, 64)
    assert values[0, :, 0, 0].tolist() == pytest.approx([127 / 255 * 2 - 1] * 3)
    assert values[0, :, 32, 32].tolist() == pytest.approx([1.0] * 3)
    assert pixel_values(padded).dtype == torch.bfloat16


def test_sixteen_bit_grayscale_is_scaled_not_clipped():
    image = Image.fromarray(np.array([[0, 257, 32896, 65535]], dtype=np.uint16))
    assert image.mode == "I;16"
    rgb = np.asarray(flatten_alpha(image))
    assert rgb.shape == (1, 4, 3)
    assert rgb[0, :, 0].tolist() == [0, 1, 128, 255]
    assert (rgb == rgb[..., :1]).all()


def test_thirty_two_bit_integers_are_not_taken_for_sixteen_bit():
    image = Image.new("L", (2, 1), 200).convert("I")
    assert np.asarray(flatten_alpha(image)).tolist() == [[[200, 200, 200], [200, 200, 200]]]


def test_sixteen_bit_transparency_is_kept():
    ramp = np.array([[0, 65535]], dtype=np.uint16)
    image = Image.fromarray(ramp)
    image.info["transparency"] = 0
    assert np.asarray(flatten_alpha(image)).tolist() == [[[255, 255, 255], [255, 255, 255]]]


@pytest.mark.parametrize("size", [(40, 20), (20, 40), (37, 37), (300, 7), (7, 300), (641, 480), (480, 641)])
def test_content_box_matches_the_padding(size):
    image = Image.new("RGB", size, (255, 255, 255))
    padded = np.asarray(pad_image(image, 64))
    rows, cols = np.nonzero((padded != 127).any(axis=-1))
    found = (int(cols.min()), int(rows.min()), int(cols.max() - cols.min() + 1), int(rows.max() - rows.min() + 1))
    assert content_box(*size, 64) == found


def test_content_box_refuses_a_degenerate_image():
    with pytest.raises(ValueError, match="too elongated"):
        content_box(1000, 3, 64)
