from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from src.pipelines.pipes.generator.seedvr2 import main as m
from src.pipelines.pipes.generator.seedvr2.main import SeedVR2NativeGenerator

GB = 1024 ** 3


class _Recorder:
    def __init__(self):
        self.marks = []

    def mark(self, event, **fields):
        self.marks.append((event, fields))

    def fields(self, event):
        return [f for e, f in self.marks if e == event]


class _Cuda:
    def __init__(self):
        self.resets = []

    def install(self, monkeypatch):
        monkeypatch.setattr(m.torch.cuda, "reset_peak_memory_stats", lambda d=None: self.resets.append(d))
        monkeypatch.setattr(m.torch.cuda, "max_memory_allocated", lambda d=None: int(2.5 * GB))
        monkeypatch.setattr(m.torch.cuda, "max_memory_reserved", lambda d=None: int(3.25 * GB))


class _VAE:
    def tiled_encode(self, pixels, tile_size, overlap):
        b, _c, t, h, w = pixels.shape
        return torch.zeros((b, 16, 1 + (t - 1) // 4, h // 8, w // 8), dtype=pixels.dtype)

    def tiled_decode(self, latent, tile_size, overlap):
        b, _c, t, h, w = latent.shape
        return torch.zeros((b, 3, t, h * 8, w * 8), dtype=latent.dtype)


def _generator():
    gen = SeedVR2NativeGenerator.__new__(SeedVR2NativeGenerator)
    gen.vae = SimpleNamespace(
        module=_VAE(), compute_dtype=torch.float32,
        move_to=lambda device: None, estimated_vram_gb=1.0, offload=lambda: None,
    )
    gen.dit = SimpleNamespace(
        module=lambda vid, timestep, txt: torch.zeros_like(vid[:, :16]),
        compute_dtype=torch.float32, offload=lambda: None, estimated_vram_gb=1.0,
    )
    gen.device_plan = SimpleNamespace(dit_device="cpu", vae_device="cpu")
    gen._resident = lambda name: True
    gen._build_placement = lambda shape: None
    gen._move_dit_to_gpu = lambda device: None
    gen._maybe_compile = lambda: None
    return gen


def _patch(monkeypatch, *, tracking):
    rec = _Recorder()
    cuda = _Cuda()
    cuda.install(monkeypatch)
    monkeypatch.setattr(m, "get_profiler", lambda: rec)
    monkeypatch.setattr(m, "effective_free_vram_gb", lambda device: 12.0)
    monkeypatch.setattr(m, "_peak_tracking", lambda device: tracking)
    return rec, cuda


def _run_video(gen):
    clip = np.zeros((5, 64, 64, 3), dtype=np.uint8)
    list(gen.upscale_video([clip], torch.zeros((1, 4, 8)), seed=1, latent_noise_scale=0.0))


def test_stage_and_tile_marks_carry_peak_and_estimate_fields(monkeypatch):
    rec, cuda = _patch(monkeypatch, tracking=True)

    _run_video(_generator())

    for event in ("seedvr2.encode", "seedvr2.dit", "seedvr2.decode",
                  "seedvr2.encode.tile", "seedvr2.decode.tile"):
        (fields,) = rec.fields(event)
        assert fields["peak_alloc_gb"] == 2.5
        assert fields["peak_reserved_gb"] == 3.25
    for event in ("seedvr2.encode.tile", "seedvr2.decode.tile"):
        (fields,) = rec.fields(event)
        assert fields["effective_free_vram_gb"] == 12.0
        assert fields["estimate_gb"] > 0
    assert len(cuda.resets) == 3


def test_marks_omit_peak_fields_without_cuda_and_do_not_raise(monkeypatch):
    rec, cuda = _patch(monkeypatch, tracking=False)

    _run_video(_generator())

    for event, fields in rec.marks:
        assert "peak_alloc_gb" not in fields
        assert "peak_reserved_gb" not in fields
        assert "estimate_gb" not in fields
    assert rec.fields("seedvr2.encode") and rec.fields("seedvr2.decode")
    assert cuda.resets == []


def test_peak_tracking_is_off_when_cuda_is_unavailable_or_profiling_disabled(monkeypatch):
    monkeypatch.setattr(m, "profiling_enabled", lambda: True)
    monkeypatch.setattr(m.torch.cuda, "is_available", lambda: False)
    assert m._peak_tracking("cuda:0") is False
    assert m._peak_fields("cuda:0") == {}

    monkeypatch.setattr(m.torch.cuda, "is_available", lambda: True)
    assert m._peak_tracking("cuda:0") is True
    assert m._peak_tracking("cpu") is False

    monkeypatch.setattr(m, "profiling_enabled", lambda: False)
    assert m._peak_tracking("cuda:0") is False


def test_peak_fields_never_raise_when_the_cuda_query_fails(monkeypatch):
    monkeypatch.setattr(m, "_peak_tracking", lambda device: True)

    def boom(*args, **kwargs):
        raise RuntimeError("driver gone")

    monkeypatch.setattr(m.torch.cuda, "max_memory_allocated", boom)
    monkeypatch.setattr(m.torch.cuda, "reset_peak_memory_stats", boom)

    assert m._peak_fields("cuda:0") == {}
    m._reset_peak("cuda:0")
