from unittest.mock import Mock

import pytest

from src.features.backends.backend_registry import BackendRegistry
from src.features.generation.routing.contracts import (
    Candidate,
    NoEligibleBackendError,
    PinnedBackendUnavailableError,
    RoutingContext,
    RoutingRequest,
)
from src.features.generation.routing.registry import BUILTIN_RULES
from src.features.generation.routing.router import GenerationRouter
from src.features.generation.routing.rules import PinnedBackend


def _backend(backend_id, name=None, priority=0):
    backend = Mock(backend_id=backend_id)
    backend.name = name or backend_id
    backend.config.priority = priority
    backend.config.effective_driver = "native.local"
    return backend


def _registry(backends, default_id=None):
    registry = object.__new__(BackendRegistry)
    registry.get_backends_for_engine = Mock(return_value=backends)
    registry._backends_cache = {b.backend_id: b for b in backends}
    registry.backend_config_store = Mock()
    registry.backend_config_store.get_default_backend.return_value = Mock(id=default_id) if default_id else None
    return registry


def _router(backends, default_id=None):
    return GenerationRouter(list(BUILTIN_RULES), backend_registry=_registry(backends, default_id))


def _request(pinned=None, **extra):
    return RoutingRequest(engine="native", preset=Mock(requirements=[], driver=None), pinned_backend_id=pinned, **extra)


class TestRuleOnItsOwn:
    @pytest.mark.asyncio
    async def test_without_a_pin_it_returns_the_candidates_untouched(self):
        candidates = [Candidate(backend=_backend("a")), Candidate(backend=_backend("b"))]

        result = await PinnedBackend().apply(candidates, _request(), RoutingContext(backend_registry=Mock()))

        assert result is candidates
        assert all(not c.dropped and c.reasons == [] for c in result)

    @pytest.mark.asyncio
    async def test_a_pin_drops_every_other_candidate_with_a_reason(self):
        a, b, c = (Candidate(backend=_backend(i)) for i in "abc")

        await PinnedBackend().apply([a, b, c], _request("b"), RoutingContext(backend_registry=Mock()))

        assert [x.dropped for x in (a, b, c)] == [True, False, True]
        assert a.reasons == ["the request is pinned to 'b'"]
        assert b.reasons == ["pinned by the request"]

    @pytest.mark.asyncio
    async def test_a_pin_that_is_not_a_candidate_raises(self):
        candidates = [Candidate(backend=_backend("a"))]

        with pytest.raises(PinnedBackendUnavailableError) as raised:
            await PinnedBackend().apply(candidates, _request("gone"), RoutingContext(backend_registry=Mock()))

        assert raised.value.backend_id == "gone"

    @pytest.mark.asyncio
    async def test_a_pin_on_an_empty_seed_raises(self):
        with pytest.raises(PinnedBackendUnavailableError):
            await PinnedBackend().apply([], _request("a"), RoutingContext(backend_registry=Mock()))


class TestInTheChain:
    def test_it_runs_second_so_every_later_rule_sees_only_the_pinned_backend(self):
        assert [r.name for r in BUILTIN_RULES][:3] == ["enabled_for_engine", "pinned_backend", "preset_driver"]

    @pytest.mark.asyncio
    async def test_the_pinned_backend_wins_over_a_higher_priority_default(self):
        a = _backend("a", priority=10)
        b = _backend("b", priority=1)

        decision = await _router([a, b], default_id="a").route(_request("b"))

        assert decision.chosen is b
        assert [c.backend_id for c in decision.dropped] == ["a"]
        assert "pinned by the request" in decision.candidates[1].reasons

    @pytest.mark.asyncio
    async def test_no_pin_leaves_the_decision_and_trace_untouched(self):
        a = _backend("a", priority=10)
        b = _backend("b", priority=1)

        decision = await _router([a, b], default_id="b").route(_request())

        assert decision.chosen is b
        assert decision.dropped == []
        pinned = next(t for t in decision.rule_trace if t.rule == "pinned_backend")
        assert pinned.before == pinned.after == 2
        assert all("pinned" not in reason for c in decision.candidates for reason in c.reasons)

    @pytest.mark.asyncio
    async def test_a_pin_to_an_unknown_backend_raises_instead_of_falling_back(self):
        with pytest.raises(PinnedBackendUnavailableError):
            await _router([_backend("a")]).route(_request("nope"))

    @pytest.mark.asyncio
    async def test_a_down_pinned_backend_stays_and_the_job_waits(self):
        a = _backend("a")
        b = _backend("b")
        router = _router([a, b])
        health = Mock()
        health.needs_probe.return_value = False
        health.is_healthy.side_effect = lambda backend_id: backend_id != "b"
        health.reason.return_value = "connection refused"
        router.bind_health(health)

        decision = await router.route(_request("b"))

        assert decision.chosen is b
        kept = decision.candidates[1]
        assert any("the job waits for it to recover" in reason for reason in kept.reasons)

    @pytest.mark.asyncio
    async def test_a_later_rule_dropping_the_pinned_backend_never_falls_back(self):
        a = _backend("a")
        b = _backend("b")
        preset = Mock(requirements=[], driver="comfyui")
        a.config.effective_driver = "comfyui"
        b.config.effective_driver = "native.local"
        request = RoutingRequest(engine="native", preset=preset, pinned_backend_id="b")

        with pytest.raises(NoEligibleBackendError) as raised:
            await _router([a, b]).route(request)

        by_id = {c.backend_id: c.reasons for c in raised.value.decision.candidates}
        assert by_id["a"] == ["the request is pinned to 'b'"]
        assert "preset requires driver comfyui" in " ".join(by_id["b"])
