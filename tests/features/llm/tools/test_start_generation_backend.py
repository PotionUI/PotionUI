import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from src.features.generation.exceptions import BackendPinError
from src.features.llm.tools.base import ToolContext
from src.features.llm.tools.builtin.list_backends_tool import NOT_ENABLED_NOTE, ListBackendsTool
from src.features.llm.tools.builtin.start_generation_tool import StartGenerationTool
from src.features.generation.backend_pin import PinChoices
from src.features.sessions.generate import Overrides


def _orchestrator(error=None):
    orchestrator = AsyncMock()
    orchestrator.start_generation.side_effect = error
    orchestrator.start_generation.return_value = {"generation_id": "g1", "status": {"status": "pending"}}
    return orchestrator


def _context(orchestrator, acts_as_admin=False, sessions=None):
    return ToolContext(
        user_id="user-1", generation_orchestrator=orchestrator, acts_as_admin=acts_as_admin, sessions=sessions
    )


class TestStartGenerationBackendSchema:
    def test_the_backend_argument_is_offered_over_mcp_and_not_in_chat(self):
        tool = StartGenerationTool()

        assert "backend" in tool.mcp_parameters["properties"]
        assert tool.mcp_parameters["properties"]["backend"]["type"] == "string"
        assert "backend" not in tool.parameters["properties"]
        assert "list_backends" in tool.mcp_description


class TestStartGenerationBackendPreview:
    @pytest.mark.asyncio
    async def test_the_preview_names_the_backend_when_one_is_given(self):
        result = await StartGenerationTool().execute(_context(_orchestrator()), preset_id="p", backend="Main GPU")

        assert json.loads(result.data)["backend"] == "Main GPU"
        assert {"label": "Backend", "value": "Main GPU"} in result.preview.fields

    @pytest.mark.asyncio
    async def test_the_preview_has_no_backend_entry_without_one(self):
        result = await StartGenerationTool().execute(_context(_orchestrator()), preset_id="p")

        assert "backend" not in json.loads(result.data)
        assert all(f["label"] != "Backend" for f in result.preview.fields)


class TestStartGenerationBackendSubmit:
    @pytest.mark.asyncio
    async def test_the_backend_reaches_the_request_and_the_admin_flag_is_passed(self):
        orchestrator = _orchestrator()

        result = await StartGenerationTool().execute_confirmed(
            _context(orchestrator, acts_as_admin=True), preset_id="p", backend="Main GPU"
        )

        assert result.success is True
        call = orchestrator.start_generation.await_args.kwargs
        assert call["request"].backend == "Main GPU"
        assert call["acts_as_admin"] is True

    @pytest.mark.asyncio
    async def test_without_a_backend_the_request_carries_none(self):
        orchestrator = _orchestrator()

        await StartGenerationTool().execute_confirmed(_context(orchestrator), preset_id="p", backend="")

        assert orchestrator.start_generation.await_args.kwargs["request"].backend is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [
        BackendPinError.forbidden(),
        BackendPinError.not_found(["Main GPU"]),
        BackendPinError.ambiguous("Twin"),
        BackendPinError.unusable("Backend 'X' is disabled."),
    ])
    async def test_a_pin_error_is_shown_to_the_agent_as_its_own_message(self, error):
        result = await StartGenerationTool().execute_confirmed(
            _context(_orchestrator(error)), preset_id="p", backend="x"
        )

        assert result.success is False
        assert result.error == str(error)

    @pytest.mark.asyncio
    async def test_the_session_path_hands_the_backend_to_the_session_overrides(self):
        sessions = MagicMock()
        prepared = SimpleNamespace(request=Mock(), session={"id": "s1"}, notes=[], resolved_request={})
        sessions.prepare.return_value = prepared

        await StartGenerationTool().execute_confirmed(
            _context(_orchestrator(), sessions=sessions), session_id="s1", backend="Main GPU"
        )

        overrides = sessions.prepare.call_args.args[4]
        assert isinstance(overrides, Overrides)
        assert overrides.backend == "Main GPU"


class TestListBackendsTool:
    def _context(self, choices):
        pins = Mock(pickable=Mock(return_value=choices))
        return _context(SimpleNamespace(backend_pins=pins), acts_as_admin=True), pins

    def test_it_is_a_read_only_mcp_tool(self):
        tool = ListBackendsTool()

        assert tool.name == "list_backends"
        assert tool.read_only is True
        assert tool.mcp is True
        assert tool.parameters["required"] == []

    @pytest.mark.asyncio
    async def test_it_lists_name_id_and_engine_only(self):
        backends = [{"id": "b1", "name": "Main GPU", "engine": "native"}]
        context, pins = self._context(PinChoices(True, backends))

        result = await ListBackendsTool().execute(context)

        assert json.loads(result.data) == {
            "can_choose_backend": True,
            "backends": [{"name": "Main GPU", "id": "b1", "engine": "native"}],
        }
        pins.pickable.assert_called_once_with(True)

    @pytest.mark.asyncio
    async def test_a_non_admin_context_asks_for_the_regular_user_listing(self):
        pins = Mock(pickable=Mock(return_value=PinChoices(False, [])))
        context = _context(SimpleNamespace(backend_pins=pins), acts_as_admin=False)

        await ListBackendsTool().execute(context)

        pins.pickable.assert_called_once_with(False)

    @pytest.mark.asyncio
    async def test_when_choosing_is_not_enabled_it_says_so_and_lists_nothing(self):
        context, _ = self._context(PinChoices(False, []))

        payload = json.loads((await ListBackendsTool().execute(context)).data)

        assert payload == {"can_choose_backend": False, "backends": [], "note": NOT_ENABLED_NOTE}

    @pytest.mark.asyncio
    async def test_without_a_policy_it_fails_plainly(self):
        result = await ListBackendsTool().execute(_context(SimpleNamespace()))

        assert result.success is False
