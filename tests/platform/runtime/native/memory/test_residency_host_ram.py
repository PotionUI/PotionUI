from __future__ import annotations

import pytest
import torch

import src.platform.runtime.model_lifecycle.lifecycle as lifecycle_module
from src.platform.runtime.model_lifecycle.lifecycle import ModelLifecycle
from src.platform.runtime.native.memory import residency
from src.platform.runtime.native.memory.residency import get_residency_registry, run_text_encode
from src.platform.runtime.system_memory import SystemMemory

GB = 1024 ** 3
DEVICE = "cuda:0"
DIT_GB = 18.9


class _Host:
    def __init__(self, total_gb: float, available_gb: float) -> None:
        self.total_gb = total_gb
        self.available_gb = available_gb
        self.unloaded: list[str] = []

    def read(self) -> SystemMemory:
        return SystemMemory(total=int(self.total_gb * GB), available=int(self.available_gb * GB))


class _Dit:
    def __init__(self) -> None:
        self.offloaded = 0
        self.unloaded = 0
        self.module = object()

    def offload(self) -> None:
        self.offloaded += 1
        get_residency_registry().note_offloaded(self)

    def unload(self) -> None:
        self.unloaded += 1
        self.module = None


class _IdleCacheEntry:
    def __init__(self, host: _Host, name: str, gb: float) -> None:
        self._host = host
        self._name = name
        self._gb = gb

    def unload(self) -> None:
        self._host.unloaded.append(self._name)
        self._host.available_gb += self._gb


@pytest.fixture
def host(monkeypatch):
    state = _Host(total_gb=94.0, available_gb=23.1)
    monkeypatch.setattr(residency, "get_system_memory", state.read)
    monkeypatch.setattr(lifecycle_module, "get_system_memory", state.read)
    get_residency_registry().clear()
    yield state
    get_residency_registry().clear()


@pytest.fixture
def lifecycle(monkeypatch):
    manager = ModelLifecycle(gpu_monitor=None, settings=None)
    monkeypatch.setattr(lifecycle_module, "_default_lifecycle", manager)
    return manager


def _park_idle(lifecycle, host, count: int, gb_each: float) -> None:
    for index in range(count):
        name = f"idle{index}"
        lifecycle.acquire(f"native/te/{name}", "fp", lambda n=name: _IdleCacheEntry(host, n, gb_each))


def _resident_dit() -> _Dit:
    dit = _Dit()
    get_residency_registry().note_resident(dit, DEVICE, DIT_GB)
    return dit


def test_idle_ram_cache_entries_are_evicted_to_make_room_before_the_dit_is_offloaded(host, lifecycle):
    _park_idle(lifecycle, host, 2, 5.0)
    dit = _resident_dit()

    offloaded = get_residency_registry().ensure_free(DEVICE, 15.6, 2.0)

    assert offloaded == [dit]
    assert dit.offloaded == 1
    assert dit.unloaded == 0
    assert sorted(host.unloaded) == ["idle0", "idle1"]


def test_dit_stays_on_the_gpu_when_host_ram_has_no_room_and_nothing_is_idle(host, lifecycle):
    dit = _resident_dit()

    offloaded = get_residency_registry().ensure_free(DEVICE, 15.6, 2.0)

    assert offloaded == []
    assert dit.offloaded == 0
    assert dit.unloaded == 0
    assert dit.module is not None
    assert get_residency_registry().resident_gb(DEVICE) == pytest.approx(DIT_GB)


def test_dit_is_offloaded_without_evicting_anything_when_host_ram_has_room(host, lifecycle):
    host.available_gb = 60.0
    _park_idle(lifecycle, host, 2, 5.0)
    dit = _resident_dit()

    offloaded = get_residency_registry().ensure_free(DEVICE, 15.6, 2.0)

    assert offloaded == [dit]
    assert dit.offloaded == 1
    assert host.unloaded == []


def test_skipped_entry_is_retried_by_the_next_reclaim_once_ram_frees_up(host, lifecycle):
    dit = _resident_dit()
    registry = get_residency_registry()
    assert registry.ensure_free(DEVICE, 15.6, 2.0) == []

    host.available_gb = 60.0

    assert registry.ensure_free(DEVICE, 15.6, 2.0) == [dit]
    assert dit.offloaded == 1


class _RecordingEncoder:
    def __init__(self) -> None:
        self.devices: list[str] = []

    def to(self, device):
        self.devices.append(str(device))
        if str(device).startswith("cuda"):
            raise torch.cuda.OutOfMemoryError("no room")
        return self


def test_text_encode_falls_back_to_the_cpu_when_the_dit_cannot_be_offloaded(host, lifecycle, monkeypatch):
    monkeypatch.setattr(residency.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(residency.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(residency, "free_vram_gb", lambda device: 2.0)
    monkeypatch.setattr(residency, "module_size_gb", lambda encoder: 14.6)
    dit = _resident_dit()
    encoder = _RecordingEncoder()

    result = run_text_encode(encoder, DEVICE, lambda: "EMBEDS")

    assert result == "EMBEDS"
    assert dit.offloaded == 0
    assert dit.unloaded == 0
    assert encoder.devices[-1] == "cpu"
