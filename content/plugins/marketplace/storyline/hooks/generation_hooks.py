import logging

from src.plugin_api import HookContext

if __name__.count(".") >= 2:
    from ..backend import service
else:
    from backend import service

logger = logging.getLogger("plugins.storyline")


def on_after_complete(context: HookContext) -> HookContext:
    data = context.data if isinstance(context.data, dict) else {}
    generation_id = data.get("generation_id")
    if not generation_id:
        return context
    try:
        service.complete_pending(generation_id, str(getattr(data.get("status"), "value", data.get("status")) or ""))
    except Exception:
        logger.exception("[STORYLINE] Could not settle the revisions of generation %s", generation_id)
    return context
