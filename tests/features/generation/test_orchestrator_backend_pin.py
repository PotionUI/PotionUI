from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.features.generation.backend_pin import (
    PIN_ALLOWED_IDS_SETTING,
    PIN_USERS_SETTING,
    BackendPinPolicy,
)
from src.features.generation.exceptions import BackendPinError
from tests.features.generation.test_orchestrator_spread import (
    Setup,
    _bind_form_passthrough,
    repo,
)

__all__ = ["_bind_form_passthrough", "repo"]


class _Settings:
    def __init__(self):
        self.values = {PIN_USERS_SETTING: False, PIN_ALLOWED_IDS_SETTING: []}

    def get_setting(self, key, default=None, user_id=None):
        return self.values.get(key, default)

    def get_file_storage_directory(self, user_id):
        return "/outputs"


class PinSetup(Setup):
    def __init__(self, capacities=(1, 1)):
        super().__init__(list(capacities))
        self.settings = _Settings()
        self.configs = {
            bid: SimpleNamespace(id=bid, name=f"GPU {bid}", engine="native", enabled=True)
            for bid in self.backends
        }
        store = self.orchestrator.backend_registry.backend_config_store
        store.get_backends = lambda: list(self.configs.values())
        store.get_backend = lambda bid: self.configs.get(bid)
        self.orchestrator.settings = self.settings
        self.orchestrator.backend_pins = BackendPinPolicy(self.settings, self.orchestrator.backend_registry)

    def pinned_request(self, tab, backend):
        request = self.request(tab)
        request.backend = backend
        return request

    async def start_pinned(self, tab, gen_id, backend, acts_as_admin=True):
        with patch("src.features.generation.orchestrator.generate_ulid", return_value=gen_id):
            return await self.orchestrator.start_generation(
                self.pinned_request(tab, backend), "user_1", acts_as_admin=acts_as_admin
            )

    def queued_routing(self, backend_id):
        return self.orchestrator._queue_dispatcher.queue.pending_for_backend(backend_id)[0].payload["routing"]

    def assert_nothing_leaked(self, repo):
        repo.create.assert_not_called()
        assert all(self.orchestrator.load_ledger.load(b).reserved == 0 for b in self.backends)
        assert self.orchestrator.status_tracker.get("gx") is None


@pytest.mark.asyncio
async def test_a_pinned_job_lands_on_the_pinned_backend_despite_a_higher_priority_idle_one(repo):
    setup = PinSetup()

    await setup.start_pinned("t0", "g0", "b1")

    assert setup.backend_of("g0") == "b1"
    assert setup.backends["b1"].start_generation.await_count == 1
    assert setup.backends["b0"].start_generation.await_count == 0


@pytest.mark.asyncio
async def test_the_record_carries_the_pin_and_the_request_is_rewritten_to_the_resolved_id(repo):
    setup = PinSetup()
    request = setup.pinned_request("t0", "gpu b1")

    with patch("src.features.generation.orchestrator.generate_ulid", return_value="g0"):
        await setup.orchestrator.start_generation(request, "user_1", acts_as_admin=True)

    created = repo.create.call_args.args[0]
    assert created.pinned_backend_id == "b1"
    assert created.backend_id == "b1"
    assert request.backend == "b1"


@pytest.mark.asyncio
async def test_an_unpinned_job_records_no_pin(repo):
    setup = PinSetup()

    await setup.start("t0", "g0")

    assert repo.create.call_args.args[0].pinned_backend_id is None


@pytest.mark.asyncio
async def test_a_pinned_job_queues_behind_a_busy_pinned_backend_instead_of_taking_an_idle_one(repo):
    setup = PinSetup()
    await setup.start_pinned("t0", "g0", "b1")

    second = await setup.start_pinned("t1", "g1", "b1")

    assert setup.backend_of("g1") == "b1"
    assert second["queue_position"] == 0
    assert setup.backends["b0"].start_generation.await_count == 0
    assert setup.queued_routing("b1").pinned_backend_id == "b1"


@pytest.mark.asyncio
async def test_an_unpinned_queued_job_has_no_pin_in_its_routing_payload(repo):
    setup = PinSetup([1])
    await setup.start("t0", "g0")
    await setup.start("t1", "g1")

    assert setup.queued_routing("b0").pinned_backend_id is None


@pytest.mark.asyncio
async def test_a_pinned_backend_that_is_down_keeps_the_job_waiting_for_it(repo):
    setup = PinSetup()
    setup.orchestrator.backend_health.record("b1", False, "connection refused")

    await setup.start_pinned("t0", "g0", "b1")

    assert setup.backend_of("g0") == "b1"
    assert setup.backends["b1"].start_generation.await_count == 0
    assert setup.backends["b0"].start_generation.await_count == 0
    assert setup.queued_routing("b1").pinned_backend_id == "b1"


@pytest.mark.asyncio
async def test_a_regular_user_is_refused_while_the_switch_is_off(repo):
    setup = PinSetup()

    with pytest.raises(BackendPinError) as raised:
        await setup.start_pinned("t0", "gx", "b1", acts_as_admin=False)

    assert raised.value.code == "backend_pin_forbidden"
    setup.assert_nothing_leaked(repo)


@pytest.mark.asyncio
async def test_a_regular_user_may_pin_once_the_switch_is_on(repo):
    setup = PinSetup()
    setup.settings.values[PIN_USERS_SETTING] = True

    await setup.start_pinned("t0", "g0", "b1", acts_as_admin=False)

    assert setup.backend_of("g0") == "b1"


@pytest.mark.asyncio
async def test_an_unknown_backend_is_not_found_and_nothing_is_created(repo):
    setup = PinSetup()

    with pytest.raises(BackendPinError) as raised:
        await setup.start_pinned("t0", "gx", "nope")

    assert raised.value.code == "backend_not_found"
    setup.assert_nothing_leaked(repo)


@pytest.mark.asyncio
async def test_two_backends_with_one_name_are_ambiguous(repo):
    setup = PinSetup()
    for config in setup.configs.values():
        config.name = "Twin"

    with pytest.raises(BackendPinError) as raised:
        await setup.start_pinned("t0", "gx", "Twin")

    assert raised.value.code == "backend_pin_ambiguous"
    setup.assert_nothing_leaked(repo)


@pytest.mark.asyncio
async def test_a_disabled_backend_is_unusable(repo):
    setup = PinSetup()
    setup.configs["b1"].enabled = False

    with pytest.raises(BackendPinError) as raised:
        await setup.start_pinned("t0", "gx", "b1")

    assert raised.value.code == "backend_pin_unusable"
    setup.assert_nothing_leaked(repo)


@pytest.mark.asyncio
async def test_a_backend_of_another_engine_is_unusable(repo):
    setup = PinSetup()
    setup.configs["b1"].engine = "comfyui"

    with pytest.raises(BackendPinError) as raised:
        await setup.start_pinned("t0", "gx", "b1")

    assert raised.value.code == "backend_pin_unusable"
    assert "comfyui" in str(raised.value)
    setup.assert_nothing_leaked(repo)


@pytest.mark.asyncio
async def test_a_pinned_backend_the_router_does_not_offer_is_unusable(repo):
    setup = PinSetup()
    del setup.backends["b1"]

    with pytest.raises(BackendPinError) as raised:
        await setup.start_pinned("t0", "gx", "b1")

    assert raised.value.code == "backend_pin_unusable"
    setup.assert_nothing_leaked(repo)


@pytest.mark.asyncio
async def test_a_pinned_backend_a_rule_rules_out_never_falls_back_to_another(repo):
    setup = PinSetup()
    setup.backends["b0"].config.effective_driver = "native"
    setup.backends["b1"].config.effective_driver = "other"
    setup.orchestrator.preset_template_loader.load_preset_by_id.return_value.driver = "native"

    with pytest.raises(BackendPinError) as raised:
        await setup.start_pinned("t0", "gx", "b1")

    assert raised.value.code == "backend_pin_unusable"
    assert "preset requires driver native" in str(raised.value)
    setup.assert_nothing_leaked(repo)


@pytest.mark.asyncio
async def test_memory_preview_resolves_the_same_pin(repo):
    setup = PinSetup()
    request = setup.pinned_request("t0", "b1")
    setup.orchestrator.router.route = Mock(wraps=setup.orchestrator.router.route)

    setup.backends["b1"].config.gpu_max_vram = None
    setup.backends["b1"].config.driver = "native"
    estimate = SimpleNamespace(estimate=Mock(to_dict=lambda: {}), coverage=Mock(to_dict=lambda: {}))

    with patch("src.features.generation.orchestrator.estimate_request_memory", return_value=estimate), \
         patch("src.features.generation.orchestrator._prepare_director_form_data", side_effect=lambda *a, **k: a[2]), \
         patch("src.features.models.repository.model_repo"):
        await setup.orchestrator.preview_memory(request, "user_1", acts_as_admin=True)

    routed = setup.orchestrator.router.route.call_args.args[0]
    assert routed.pinned_backend_id == "b1"


@pytest.mark.asyncio
async def test_memory_preview_refuses_a_regular_user_the_same_way(repo):
    setup = PinSetup()

    with pytest.raises(BackendPinError):
        await setup.orchestrator.preview_memory(setup.pinned_request("t0", "b1"), "user_1", acts_as_admin=False)
