from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from src.platform.runtime.native.io import safetensors_loader, weight_reader
from src.platform.settings import runtime_flags

MOUNTINFO = """\
24 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw
30 24 0:27 / /models rw,nosuid,relatime shared:12 - fuse.geesefs geesefs rw,user_id=0
31 24 0:28 / /srv/nfsvol rw,relatime shared:13 - nfs4 srv:/x rw
32 24 0:29 / /srv/win\\040share rw,relatime shared:14 - cifs //h/s rw
33 24 8:3 / /data rw,relatime shared:15 - xfs /dev/sda3 rw
34 33 0:30 / /data/remote rw,relatime shared:16 - 9p tag rw
35 24 8:4 / /srv/ntfsvol rw,relatime shared:17 - fuseblk /dev/sdb1 rw
36 24 0:31 / /models2 rw,relatime shared:18 - fuse.overlayfs overlay rw
"""


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="mountinfo describes Linux mounts")


@pytest.fixture
def mountinfo(tmp_path):
    path = tmp_path / "mountinfo"
    path.write_text(MOUNTINFO)
    return str(path)


@pytest.fixture(autouse=True)
def _flags():
    runtime_flags.reset_runtime_flags()
    yield
    runtime_flags.reset_runtime_flags()


def _set(key, value):
    runtime_flags._values[key] = value


@posix_only
@pytest.mark.parametrize(
    "path,fstype,network",
    [
        ("/models/qwen/a.safetensors", "fuse.geesefs", True),
        ("/srv/nfsvol/x.safetensors", "nfs4", True),
        ("/srv/win share/x.safetensors", "cifs", True),
        ("/data/remote/x.safetensors", "9p", True),
        ("/data/x.safetensors", "xfs", False),
        ("/home/u/x.safetensors", "ext4", False),
        ("/srv/ntfsvol/x.safetensors", "fuseblk", False),
        ("/models2/x.safetensors", "fuse.overlayfs", False),
        ("/models", "fuse.geesefs", True),
        ("/modelsX/a", "ext4", False),
    ],
)
def test_filesystem_detection(mountinfo, path, fstype, network):
    assert weight_reader.filesystem_type(path, mountinfo) == fstype
    assert weight_reader.is_network_path(path, mountinfo) is network


def test_unreadable_mountinfo_is_not_network(tmp_path):
    assert weight_reader.is_network_path("/x", str(tmp_path / "missing")) is False


def _plan(path, mountinfo, nbytes=1024):
    return weight_reader.plan_read(path, nbytes, mountinfo_path=mountinfo)


@posix_only
def test_auto_picks_eager_on_fuse_and_mmap_on_local(mountinfo, monkeypatch):
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    assert _plan("/models/a.safetensors", mountinfo).mode == "eager"
    assert _plan("/data/a.safetensors", mountinfo).mode == "mmap"
    assert _plan("/home/a.safetensors", mountinfo).mode == "mmap"


def test_auto_picks_eager_on_remote_worker_even_for_local_disk(mountinfo, monkeypatch):
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    runtime_flags.mark_remote_worker()
    plan = _plan("/data/a.safetensors", mountinfo)
    assert plan.mode == "eager"
    assert "remote worker" in plan.reason


def test_explicit_modes_override_detection(mountinfo, monkeypatch):
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    _set("native_weight_read_mode", "mmap")
    assert _plan("/models/a.safetensors", mountinfo).mode == "mmap"
    _set("native_weight_read_mode", "eager")
    assert _plan("/data/a.safetensors", mountinfo).mode == "eager"


@posix_only
def test_threads_flag(mountinfo, monkeypatch):
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    assert _plan("/models/a", mountinfo).threads == weight_reader.DEFAULT_THREADS
    _set("native_weight_read_threads", 5)
    assert _plan("/models/a", mountinfo).threads == 5


@posix_only
def test_ram_shortage_falls_back_to_mmap(mountinfo, monkeypatch):
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=3.0))
    plan = _plan("/models/a.safetensors", mountinfo, nbytes=8 * 1024 ** 3)
    assert plan.mode == "mmap"
    assert "RAM" in plan.reason


def _sample_state():
    gen = torch.Generator().manual_seed(0)
    return {
        "a.f32": torch.randn(7, 5, generator=gen),
        "b.u8odd": torch.randint(0, 255, (3,), dtype=torch.uint8, generator=gen),
        "c.f32.after_odd": torch.randn(11, generator=gen),
        "d.bf16": torch.randn(4, 9, generator=gen).to(torch.bfloat16),
        "e.f16": torch.randn(33, generator=gen).to(torch.float16),
        "f.fp8": torch.randn(5, 13, generator=gen).to(torch.float8_e4m3fn),
        "g.fp8b": torch.randn(17, generator=gen).to(torch.float8_e5m2),
        "h.i8": torch.randint(-128, 127, (6, 6), dtype=torch.int8, generator=gen),
        "i.bool": torch.rand(10, generator=gen) > 0.5,
        "j.i64": torch.arange(9, dtype=torch.int64),
        "k.f64": torch.randn(3, 3, generator=gen, dtype=torch.float64),
        "l.empty": torch.zeros(0, 4),
        "m.scalar": torch.tensor(3.5),
        "n.big": torch.randn(64, 64, generator=gen),
    }


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


@pytest.mark.parametrize("chunk", [24, 100, 1000, 128 * 1024 * 1024])
@pytest.mark.parametrize("threads", [1, 4])
def test_eager_reader_matches_safetensors(tmp_path, monkeypatch, chunk, threads):
    monkeypatch.setattr(weight_reader, "CHUNK_BYTES", chunk)
    monkeypatch.setattr(weight_reader, "GROUP_GAP_BYTES", 8)
    state = _sample_state()
    path = tmp_path / "m.safetensors"
    save_file(state, str(path))
    header, start = weight_reader.read_header(path)
    got = weight_reader.read_tensors(path, header, start, list(state), threads=threads)
    assert set(got) == set(state)
    for key, ref in state.items():
        _same(got[key], ref)


def test_eager_reader_without_preadv_matches_safetensors(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "preadv", raising=False)
    monkeypatch.setattr(weight_reader, "CHUNK_BYTES", 100)
    monkeypatch.setattr(weight_reader, "GROUP_GAP_BYTES", 8)
    state = _sample_state()
    path = tmp_path / "m.safetensors"
    save_file(state, str(path))
    header, start = weight_reader.read_header(path)
    got = weight_reader.read_tensors(path, header, start, list(state), threads=4)
    for key, ref in state.items():
        _same(got[key], ref)


def test_windows_network_drive_picks_eager(monkeypatch):
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    monkeypatch.setattr(weight_reader.sys, "platform", "win32")
    monkeypatch.setattr(weight_reader, "_windows_is_network", lambda path: True)
    assert weight_reader.plan_read("Z:/m.safetensors", 1024).mode == "eager"


def test_eager_reader_subset_of_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_reader, "CHUNK_BYTES", 64)
    state = _sample_state()
    path = tmp_path / "m.safetensors"
    save_file(state, str(path))
    header, start = weight_reader.read_header(path)
    wanted = ["n.big", "a.f32", "h.i8"]
    got = weight_reader.read_tensors(path, header, start, wanted, threads=3)
    assert set(got) == set(wanted)
    for key in wanted:
        _same(got[key], state[key])


def test_truncated_file_raises(tmp_path):
    state = {"w": torch.randn(100)}
    path = tmp_path / "m.safetensors"
    save_file(state, str(path))
    data = path.read_bytes()
    path.write_bytes(data[:-50])
    header, start = weight_reader.read_header(path)
    with pytest.raises(EOFError):
        weight_reader.read_tensors(path, header, start, ["w"])


def _forbid_mmap(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("mmap path used")

    monkeypatch.setattr(safetensors_loader, "load_file", boom)
    monkeypatch.setattr(safetensors_loader, "safe_open", boom)


def test_loader_eager_owns_memory_after_file_is_deleted(tmp_path, monkeypatch):
    _set("native_weight_read_mode", "eager")
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    _forbid_mmap(monkeypatch)
    state = _sample_state()
    path = tmp_path / "m.safetensors"
    save_file(state, str(path), metadata={"format": "pt"})
    loaded, meta = safetensors_loader.load_torch_file(path)
    path.unlink()
    assert meta == {"format": "pt"}
    for key, ref in state.items():
        _same(loaded[key], ref)
    loaded["a.f32"].add_(1.0)


def test_loader_eager_prefixed_and_stripped(tmp_path, monkeypatch):
    _set("native_weight_read_mode", "eager")
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    _forbid_mmap(monkeypatch)
    state = {
        "model.diffusion_model.x": torch.randn(4),
        "model.diffusion_model.y": torch.randn(2, 2),
        "vae.z": torch.randn(3),
    }
    path = tmp_path / "m.safetensors"
    save_file(state, str(path))
    pre, _ = safetensors_loader.load_torch_file_prefixed(path, "vae.")
    assert set(pre) == {"vae.z"}
    none, _ = safetensors_loader.load_torch_file_prefixed(path, "absent.")
    assert set(none) == set(state)
    strip, _ = safetensors_loader.load_torch_file_stripped(path)
    for key, value in strip.items():
        assert torch.equal(value, state["model.diffusion_model." + key])


def test_loader_ram_shortage_uses_mmap(tmp_path, monkeypatch):
    _set("native_weight_read_mode", "eager")
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=0.5))
    calls = []
    real = safetensors_loader.load_file
    monkeypatch.setattr(safetensors_loader, "load_file", lambda *a, **k: calls.append(1) or real(*a, **k))
    path = tmp_path / "m.safetensors"
    save_file({"w": torch.randn(4)}, str(path))
    loaded, _ = safetensors_loader.load_torch_file(path)
    assert calls == [1]
    assert "w" in loaded


def test_log_line_per_file(tmp_path, monkeypatch, caplog):
    _set("native_weight_read_mode", "eager")
    _set("native_weight_read_threads", 3)
    monkeypatch.setattr(weight_reader, "get_system_memory", lambda: SimpleNamespace(available_gb=64.0))
    path = tmp_path / "m.safetensors"
    save_file({"w": torch.randn(256)}, str(path))
    with caplog.at_level(logging.INFO, logger=weight_reader.__name__):
        safetensors_loader.load_torch_file(path)
    lines = [r.getMessage() for r in caplog.records if "[WEIGHT_READ]" in r.getMessage()]
    assert len(lines) == 1
    for token in (str(path), "mode=eager", "threads=3", "seconds=", "rate="):
        assert token in lines[0]
