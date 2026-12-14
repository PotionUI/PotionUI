import logging

from src.plugin_api import HookContext

if __name__.count(".") >= 2:
    from ..backend import tables
else:
    from backend import tables

logger = logging.getLogger("plugins.storyline")


def on_boot(context: HookContext) -> HookContext:
    try:
        tables.create_tables()
        logger.info("[STORYLINE] Tables ready: %s", ", ".join(tables.TABLE_NAMES))
    except Exception:
        logger.exception("[STORYLINE] Could not create the plugin's tables")
    return context
