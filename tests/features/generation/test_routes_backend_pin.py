from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from src.features.generation.dto import GenerationRequest
from src.features.generation.exceptions import BackendPinError
from src.features.generation.routes import GenerationController
from src.platform.security.user import AccountType

ERRORS = [
    (BackendPinError.forbidden(), 403, "backend_pin_forbidden"),
    (BackendPinError.not_found(), 404, "backend_not_found"),
    (BackendPinError.ambiguous("Twin"), 422, "backend_pin_ambiguous"),
    (BackendPinError.unusable("Backend 'X' is disabled."), 409, "backend_pin_unusable"),
]


def _controller(error=None):
    orchestrator = Mock()
    orchestrator.start_generation = AsyncMock(side_effect=error, return_value={"generation_id": "g1", "status": {}})
    orchestrator.preview_memory = AsyncMock(side_effect=error, return_value={})
    return GenerationController(orchestrator, Mock(), Mock(), Mock(), output_broadcaster=Mock()), orchestrator


def _user(account_type=AccountType.USER):
    return SimpleNamespace(id="u1", account_type=account_type)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_generation", "preview_memory"])
@pytest.mark.parametrize("error,status,code", ERRORS)
async def test_each_pin_error_maps_to_its_status_and_code(action, error, status, code):
    controller, _ = _controller(error)

    with pytest.raises(HTTPException) as caught:
        await getattr(controller, action)(GenerationRequest(preset_id="p", backend="b1"), _user())

    assert caught.value.status_code == status
    assert caught.value.detail["error"] == code
    assert caught.value.detail["message"] == str(error)


@pytest.mark.asyncio
async def test_the_request_reaches_the_orchestrator_with_its_backend_and_the_admin_flag():
    controller, orchestrator = _controller()
    request = GenerationRequest(preset_id="p", backend="Main GPU")

    await controller.start_generation(request, _user(AccountType.ADMIN))

    sent = orchestrator.start_generation.await_args
    assert sent.args[0].backend == "Main GPU"
    assert sent.kwargs["acts_as_admin"] is True


@pytest.mark.asyncio
async def test_a_regular_user_is_not_marked_as_acting_as_admin():
    controller, orchestrator = _controller()

    await controller.start_generation(GenerationRequest(preset_id="p", backend="b1"), _user())

    assert "acts_as_admin" not in orchestrator.start_generation.await_args.kwargs


def test_the_backend_field_is_optional_and_bounded():
    assert GenerationRequest(preset_id="p").backend is None
    with pytest.raises(ValueError):
        GenerationRequest(preset_id="p", backend="x" * 201)
