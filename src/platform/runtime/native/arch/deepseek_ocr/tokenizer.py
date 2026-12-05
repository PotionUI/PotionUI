from __future__ import annotations

from pathlib import Path

from src.platform.runtime.guarded_import import guarded_from

from .config import BOS_ID, IMAGE_TOKEN, IMAGE_TOKEN_ID

__all__ = ["ASSET_PATH", "DeepseekOcrTokenizer", "SVG_PROMPT"]

ASSET_PATH = Path(__file__).resolve().parents[2] / "text_encoders" / "assets" / "deepseek_ocr_tokenizer" / "tokenizer.json"

SVG_PROMPT = "<image> SVG:"


class DeepseekOcrTokenizer:
    def __init__(self, path: str | Path | None = None) -> None:
        Tokenizer = guarded_from("tokenizers", "Tokenizer")
        source = Path(path) if path is not None else ASSET_PATH
        if source.is_dir():
            source = source / "tokenizer.json"
        if not source.is_file():
            raise FileNotFoundError(f"DeepSeek-OCR tokenizer not found: {source}")
        self._tok = Tokenizer.from_file(str(source))
        image_id = self._tok.token_to_id(IMAGE_TOKEN)
        if image_id != IMAGE_TOKEN_ID:
            raise ValueError(f"{source.name} maps {IMAGE_TOKEN} to {image_id}, expected {IMAGE_TOKEN_ID}")

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def prompt_ids(self, prompt: str, image_token_count: int) -> list[int]:
        parts = prompt.split(IMAGE_TOKEN)
        if len(parts) != 2:
            raise ValueError(f"the prompt must hold exactly one {IMAGE_TOKEN} placeholder, got {len(parts) - 1}")
        before, after = parts
        return [BOS_ID, *self.encode(before), *([IMAGE_TOKEN_ID] * image_token_count), *self.encode(after)]
