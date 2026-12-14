from types import SimpleNamespace

import pytest

import src.platform.runtime.model_lifecycle.lifecycle as lifecycle_module
from src.pipelines.contracts import PipeInput
from src.pipelines.pipes._shared.generation.loader_helpers import vram_budget
from src.pipelines.pipes._shared.video.idle_encoder import release_idle_te
from src.platform.runtime.gpu import GpuMonitor
from src.platform.runtime.model_lifecycle.lifecycle import IDLE_EVICTED, IDLE_KEPT, ModelLifecycle
from src.platform.runtime.native.memory.residency import get_residency_registry
from src.platform.runtime.system_memory import SystemMemory

GB = 1024 ** 3
DEVICE = "cuda:0"


class FakeGpu:
    def __init__(self, free_gb):
        self.free_gb = free_gb
        self.device_index = 0
        self.events = []
        self.reclaimable_seen = []

    def get_vram_budget(self, max_vram_gb=None, safety_margin=0.85, reclaimable_gb=0.0):
        self.events.append("budget")
        self.reclaimable_seen.append(reclaimable_gb)
        return (self.free_gb + reclaimable_gb) * safety_margin


class FakeModel:
    def __init__(self, name, gb, gpu, resident=True):
        self.name = name
        self.gb = gb
        self.gpu = gpu
        self.module = object()
        self.offloaded = False
        self.unloaded = False
        if resident:
            get_residency_registry().note_resident(self, DEVICE, gb)

    def offload(self):
        self.offloaded = True
        self.gpu.free_gb += self.gb
        self.gpu.events.append(f"offload:{self.name}")
        get_residency_registry().note_offloaded(self)

    def unload(self):
        self.unloaded = True
        self.module = None


@pytest.fixture(autouse=True)
def _isolation(monkeypatch):
    get_residency_registry().clear()
    lifecycle_module._cache_owner.set(None)
    lifecycle_module._active_lease_id.set(None)
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None, raising=False)
    monkeypatch.setattr("torch.cuda.synchronize", lambda: None, raising=False)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr(
        lifecycle_module, "get_system_memory",
        lambda: SystemMemory(available=100 * GB, total=128 * GB),
    )
    yield
    get_residency_registry().clear()
    lifecycle_module._cache_owner.set(None)
    lifecycle_module._active_lease_id.set(None)


@pytest.fixture
def lifecycle():
    return ModelLifecycle(gpu_monitor=None, settings=None)


def _pipe_input(lifecycle, gpu):
    return PipeInput(input={"GPU": gpu, "MODELS": lifecycle})


def _load(lifecycle, owner, key, model, lease=None):
    lifecycle.begin_generation(owner)
    if lease:
        lifecycle.begin_lease(lease)
    value = lifecycle.acquire(key, "fp", lambda: model, estimated_vram_gb=model.gb)
    if lease:
        lifecycle.end_lease(lease)
    return value


def test_budget_counts_vram_freed_from_a_foreign_presets_idle_models(lifecycle):
    gpu = FakeGpu(free_gb=18.0)
    foreign = FakeModel("krea_te", 12.0, gpu)
    _load(lifecycle, "krea2", "native/te/a", foreign)
    lifecycle.begin_generation("h3")

    budget = vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert foreign.offloaded
    assert budget == pytest.approx((18.0 + 12.0) * 0.97)


def test_foreign_vram_is_reclaimed_before_the_budget_is_read(lifecycle):
    gpu = FakeGpu(free_gb=18.0)
    stale_holder = FakeModel("krea_te", 12.0, gpu)
    _load(lifecycle, "krea2", "native/te/a", stale_holder)
    lifecycle.begin_generation("h3")

    vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert gpu.events == ["offload:krea_te", "budget"]


def test_global_scope_keeps_the_foreign_entry_cached_but_offloaded(lifecycle, monkeypatch):
    monkeypatch.setattr(lifecycle_module, "runtime_flag", lambda name: "global")
    gpu = FakeGpu(free_gb=18.0)
    foreign = FakeModel("krea_te", 12.0, gpu)
    _load(lifecycle, "krea2", "native/te/a", foreign)
    lifecycle.begin_generation("h3")

    vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert foreign.offloaded and not foreign.unloaded
    assert lifecycle.is_cached("native/te/a")


def test_same_owner_resident_model_is_not_offloaded_but_counts_as_reclaimable(lifecycle):
    gpu = FakeGpu(free_gb=11.0)
    own = FakeModel("h3_dit", 20.0, gpu)
    _load(lifecycle, "h3", "native/dit/a", own)
    lifecycle.begin_generation("h3")

    budget = vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert not own.offloaded
    assert lifecycle.is_cached("native/dit/a")
    assert gpu.reclaimable_seen == [pytest.approx(20.0)]
    assert budget == pytest.approx((11.0 + 20.0) * 0.97)


def test_a_model_leased_by_the_running_generation_is_neither_offloaded_nor_counted(lifecycle):
    gpu = FakeGpu(free_gb=11.0)
    leased = FakeModel("h3_dit", 20.0, gpu)
    lifecycle.begin_generation("h3")
    lifecycle.begin_lease("gen-1")
    lifecycle.acquire("native/dit/a", "fp", lambda: leased, estimated_vram_gb=20.0)

    budget = vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert not leased.offloaded
    assert budget == pytest.approx(11.0 * 0.97)


def test_owner_less_entries_are_left_alone(lifecycle):
    gpu = FakeGpu(free_gb=11.0)
    warm = FakeModel("warm", 6.0, gpu)
    lifecycle.acquire("native/x/a", "fp", lambda: warm, estimated_vram_gb=6.0)
    lifecycle.begin_generation("h3")

    vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert not warm.offloaded


def test_release_idle_keeps_the_entry_cached_when_ram_has_room(lifecycle):
    gpu = FakeGpu(free_gb=0.0)
    te = FakeModel("te", 14.6, gpu)
    _load(lifecycle, "h3", "native/te/a", te)

    outcome = lifecycle.release_idle("native/te/a")

    assert outcome == IDLE_KEPT
    assert te.offloaded and not te.unloaded
    assert lifecycle.is_cached("native/te/a")


def test_release_idle_evicts_the_entry_under_ram_pressure(lifecycle, monkeypatch):
    monkeypatch.setattr(
        lifecycle_module, "get_system_memory",
        lambda: SystemMemory(available=20 * GB, total=32 * GB),
    )
    gpu = FakeGpu(free_gb=0.0)
    te = FakeModel("te", 14.6, gpu)
    _load(lifecycle, "h3", "native/te/a", te)
    monkeypatch.setattr(lifecycle, "_evict_entry", lambda key: lifecycle._entries.pop(key) and True)

    outcome = lifecycle.release_idle("native/te/a")

    assert outcome == IDLE_EVICTED
    assert not lifecycle.is_cached("native/te/a")
    assert not te.offloaded


def test_release_idle_te_routes_through_the_keep_warm_path(lifecycle):
    gpu = FakeGpu(free_gb=0.0)
    te = FakeModel("te", 14.6, gpu)
    te.module = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 1 << 30, element_size=lambda: 4)])
    _load(lifecycle, "h3", "native/te/a", te)
    bundle = SimpleNamespace(te_cache_key="native/te/a", te=te)

    result = release_idle_te(bundle, lifecycle, "T")

    assert lifecycle.is_cached("native/te/a")
    assert te.offloaded
    assert result.freed_ram_gb == 0.0
    assert result.kept_in_ram_gb > 0.0


def test_release_idle_te_reports_ram_freed_when_it_had_to_evict(lifecycle, monkeypatch):
    monkeypatch.setattr(
        lifecycle_module, "get_system_memory",
        lambda: SystemMemory(available=20 * GB, total=32 * GB),
    )
    gpu = FakeGpu(free_gb=0.0)
    te = FakeModel("te", 14.6, gpu)
    te.module = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 1 << 30, element_size=lambda: 4)])
    _load(lifecycle, "h3", "native/te/a", te)
    bundle = SimpleNamespace(te_cache_key="native/te/a", te=te)

    result = release_idle_te(bundle, lifecycle, "T")

    assert result.kept_in_ram_gb == 0.0
    assert not lifecycle.is_cached("native/te/a")


def test_untracked_resident_model_is_not_offloaded(lifecycle):
    gpu = FakeGpu(free_gb=18.0)
    untracked = FakeModel("uncached_vae", 3.0, gpu)
    lifecycle.begin_generation("h3")

    vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert not untracked.offloaded


def test_offload_failure_does_not_credit_the_budget(lifecycle, monkeypatch):
    monkeypatch.setattr(lifecycle_module, "runtime_flag", lambda name: "global")
    gpu = FakeGpu(free_gb=18.0)
    foreign = FakeModel("krea_te", 12.0, gpu)

    def broken():
        raise RuntimeError("pinned copy failed")

    foreign.offload = broken
    _load(lifecycle, "krea2", "native/te/a", foreign)
    lifecycle.begin_generation("h3")

    budget = vram_budget(_pipe_input(lifecycle, gpu), None, "T")

    assert budget == pytest.approx(18.0 * 0.97)


def test_idle_offload_failure_falls_back_to_eviction(lifecycle):
    gpu = FakeGpu(free_gb=0.0)
    te = FakeModel("te", 14.6, gpu)

    def broken():
        raise RuntimeError("copy failed")

    te.offload = broken
    _load(lifecycle, "h3", "native/te/a", te)

    lifecycle.release_idle("native/te/a")

    assert not lifecycle.is_cached("native/te/a")


def test_a_model_acquired_during_reclaim_keeps_its_vram(lifecycle, monkeypatch):
    monkeypatch.setattr(lifecycle_module, "runtime_flag", lambda name: "global")
    gpu = FakeGpu(free_gb=10.0)
    first = FakeModel("first", 8.0, gpu)
    second = FakeModel("second", 8.0, gpu)
    _load(lifecycle, "krea2", "native/a", first)
    _load(lifecycle, "krea2", "native/b", second)
    lifecycle.begin_generation("h3")
    lifecycle.begin_lease("gen-h3")
    original = first.offload

    def offload_then_other_job_takes_second():
        original()
        lifecycle.acquire("native/b", "fp", lambda: None)

    first.offload = offload_then_other_job_takes_second

    lifecycle.reclaim_foreign_vram(DEVICE)

    assert first.offloaded
    assert not second.offloaded


def test_budget_credit_never_exceeds_the_card(monkeypatch):
    gpu = GpuMonitor.__new__(GpuMonitor)
    gpu._vram_cap_gb = None
    gpu.get_available_vram = lambda: 11.0
    gpu.get_total_vram = lambda: 32 * 1024

    budget = gpu.get_vram_budget(None, safety_margin=1.0, reclaimable_gb=60.0)

    assert budget == pytest.approx(32.0)

