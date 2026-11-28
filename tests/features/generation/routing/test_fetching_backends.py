from unittest.mock import Mock, patch

import pytest

from src.features.generation.routing.contracts import RoutingRequest
from src.features.models.availability import NoBackendHoldsAllModelsError
from src.features.models.form_refs import make_model_ref
from tests.features.generation.routing.test_spread import Cluster


def _request():
    return RoutingRequest(
        engine="native", preset=Mock(requirements=[], driver=None), form_data={"checkpoint": make_model_ref("m1")},
    )


def _cluster(*, fetcher_can_obtain=True):
    cluster = Cluster([1, 1])
    cluster.backends[0].can_obtain_models = Mock(return_value=fetcher_can_obtain)
    cluster.backends[1].can_obtain_models = Mock(return_value=False)
    return cluster


def _holders(holder_ids):
    repo = Mock()
    repo.any_indexed.return_value = True

    def require(engine, model_ids, registry):
        if not holder_ids:
            raise NoBackendHoldsAllModelsError("nobody has m1")
        return list(holder_ids)

    return (
        patch("src.features.models.availability_repository.model_availability_repo", repo),
        patch("src.features.models.availability.require_candidate_backends", side_effect=require),
    )


async def _route(cluster, holder_ids, reserve=False):
    repo_patch, require_patch = _holders(holder_ids)
    with repo_patch, require_patch:
        return await cluster.router.route(_request(), reserve=reserve)


@pytest.mark.asyncio
async def test_a_backend_that_already_has_the_models_wins_over_one_that_must_fetch_when_both_are_idle():
    cluster = _cluster()

    decision = await _route(cluster, ["b1"])

    assert decision.chosen.backend_id == "b1"
    fetcher = next(c for c in decision.candidates if c.backend_id == "b0")
    assert not fetcher.dropped
    assert fetcher.needs_models


@pytest.mark.asyncio
async def test_the_fetching_backend_is_used_when_the_one_with_the_models_is_busy():
    cluster = _cluster()
    cluster.running["b1"] = 1

    decision = await _route(cluster, ["b1"])

    assert decision.chosen.backend_id == "b0"


@pytest.mark.asyncio
async def test_a_backend_that_can_fetch_keeps_the_job_eligible_when_nobody_holds_the_models():
    cluster = _cluster()

    decision = await _route(cluster, [])

    assert decision.chosen.backend_id == "b0"


@pytest.mark.asyncio
async def test_nobody_holding_the_models_and_nobody_able_to_fetch_them_keeps_the_detailed_error():
    cluster = _cluster(fetcher_can_obtain=False)

    with pytest.raises(NoBackendHoldsAllModelsError, match="nobody has m1"):
        await _route(cluster, [])


@pytest.mark.asyncio
async def test_a_backend_that_cannot_fetch_is_dropped_even_when_the_other_is_busy():
    cluster = _cluster(fetcher_can_obtain=False)
    cluster.running["b1"] = 1

    decision = await _route(cluster, ["b1"])

    assert decision.chosen.backend_id == "b1"
    assert next(c for c in decision.candidates if c.backend_id == "b0").dropped
