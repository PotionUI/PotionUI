from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

from src.features.remote_execution.known_sources import KnownDownloadSources

ROOT = Path(__file__).resolve().parents[3]
KREA2_MODELS = ROOT / "content" / "presets" / "marketplace" / "Krea2" / "files" / "form" / "models.yml"
DIT_SHA = "eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1"
ENCODER_SHA = "54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094"


def krea2_loader():
    data = yaml.safe_load(KREA2_MODELS.read_text(encoding="utf-8"))
    fields = [
        SimpleNamespace(name=raw["name"], type=raw["type"], children=None, configuration=raw["configuration"])
        for raw in data["fields"]
    ]
    mode = SimpleNamespace(forms=[SimpleNamespace(fields=fields)])
    return SimpleNamespace(all=lambda: [SimpleNamespace(modes={"txt2img": mode})])


def test_the_krea2_diffusion_model_and_text_encoder_resolve_by_checksum():
    sources = KnownDownloadSources(krea2_loader())

    dit = sources.url_for(DIT_SHA, 13141730784)
    encoder = sources.url_for(ENCODER_SHA, 5200000000)

    assert dit == "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_turbo_fp8_scaled.safetensors"
    assert encoder == "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"


def test_an_unknown_checksum_or_a_blank_one_has_no_source():
    sources = KnownDownloadSources(krea2_loader())

    assert sources.url_for("ab" * 32, None) is None
    assert sources.url_for(None, None) is None


def test_a_matching_checksum_with_a_very_different_size_is_rejected():
    assert KnownDownloadSources(krea2_loader()).url_for(DIT_SHA, 1_000_000) is None
