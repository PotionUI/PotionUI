import json
from typing import Any, Dict

from src.features.llm.tools.base import BaseTool, ToolContext, ToolResult

NOT_ENABLED_NOTE = "Choosing a backend is not enabled by your administrator; omit 'backend' and the server picks one."


class ListBackendsTool(BaseTool):
    modes = ["mcp"]
    icon = "server"
    context_group = "library"

    name = "list_backends"
    mcp = True
    read_only = True
    group = "Generation"
    user_description = "Lists the backends a generation can be pinned to."

    @property
    def description(self) -> str:
        return (
            "List the backends you may pin a generation to with start_generation's 'backend' argument. "
            "Each entry has name, id and engine. When can_choose_backend is false the list is empty and "
            "you should leave 'backend' out."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    async def execute(self, context: ToolContext, **kwargs) -> ToolResult:
        orchestrator = context.generation_orchestrator
        pins = getattr(orchestrator, "backend_pins", None)
        if pins is None:
            return ToolResult(success=False, data="", error="Backends are not available on this server.")
        choices = pins.pickable(context.acts_as_admin)
        payload: Dict[str, Any] = {
            "can_choose_backend": choices.allowed,
            "backends": [
                {"name": b["name"], "id": b["id"], "engine": b["engine"]} for b in choices.backends
            ] if choices.allowed else [],
        }
        if not choices.allowed:
            payload["note"] = NOT_ENABLED_NOTE
        return ToolResult(success=True, data=json.dumps(payload))
