from __future__ import annotations

import torch

from src.pipelines.pipes.model_loader.ideogram4.clip import Ideogram4ClipTextEncoder
from src.pipelines.pipes.model_loader.ideogram4.main import ModelLoaderIdeogram4Pipe


class _FakeEncoder:
    role = "ideogram4"

    def __init__(self):
        self.calls = []

    def encode(self, texts, edit=False):
        self.calls.append((list(texts), edit))
        return {"context": torch.zeros(1, 3, 8)}


def _request(prompt="a cat"):
    return {"prompt": prompt, "negative_prompt": "ignored", "do_classifier_free_guidance": True}


def test_a_generate_encoder_uses_the_generate_template_and_no_negative():
    encoder = _FakeEncoder()
    clip = Ideogram4ClipTextEncoder(te_loader=lambda: encoder, model_fingerprint="fp")
    encode, key = clip._encode_fn_and_key(_request())
    positive, negative = encode()
    assert encoder.calls == [(["a cat"], False)]
    assert negative == {}
    assert positive["context"].shape == (1, 3, 8)
    assert key is not None


def test_the_edit_template_has_its_own_cache_key():
    encoder = _FakeEncoder()
    generate = Ideogram4ClipTextEncoder(te_loader=lambda: encoder, model_fingerprint="fp")
    edit = Ideogram4ClipTextEncoder(te_loader=lambda: encoder, model_fingerprint="fp", edit=True)
    _, generate_key = generate._encode_fn_and_key(_request())
    encode, edit_key = edit._encode_fn_and_key(_request())
    encode()
    assert encoder.calls == [(["a cat"], True)]
    assert generate_key != edit_key


def test_the_loader_asks_for_the_ideogram_text_encoder_and_passes_the_edit_flag():
    assert ModelLoaderIdeogram4Pipe.family == "ideogram4"
    assert ModelLoaderIdeogram4Pipe.te_load_kwargs == {"te_variant": "ideogram4"}
    assert ModelLoaderIdeogram4Pipe.te_suffix == "|ideogram4"
    config = ModelLoaderIdeogram4Pipe.get_default_config()
    assert config["edit"] is False
    assert ModelLoaderIdeogram4Pipe(config={**config, "edit": True})._clip_kwargs(None) == {"edit": True}
    assert ModelLoaderIdeogram4Pipe(config=config)._clip_kwargs(None) == {"edit": False}
