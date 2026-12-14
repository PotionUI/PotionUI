import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from src.plugin_api import (
    BaseTool,
    GenerationNotFoundException,
    HookContext,
    MediaRefError,
    NotificationTypeSpec,
    ToolContext,
    ToolResult,
    User,
    generate_ulid,
    get_current_active_user,
    get_user,
)
from src.plugin_api import generation as api_generation
from src.plugin_api import hooks as api_hooks
from src.plugin_api import media as api_media
from src.plugin_api import notifications as api_notifications
from src.plugin_api import storage as api_storage
from src.plugin_api.identity import ApiScope, authenticate_websocket, key_access, key_scope
from src.plugin_api.notifications import register_notification_types

from . import PLUGIN_ID

__all__ = [
    "ApiScope",
    "BaseTool",
    "GenerationNotFoundException",
    "HookContext",
    "MediaRefError",
    "NotificationTypeSpec",
    "ToolContext",
    "ToolResult",
    "User",
    "authenticate_websocket",
    "copy_media_file",
    "capabilities",
    "database",
    "generate_ulid",
    "generation_files",
    "generation_of_output",
    "generation_seed",
    "generation_status",
    "get_current_active_user",
    "get_user",
    "image_size",
    "key_access",
    "key_scope",
    "local_media_path",
    "notify",
    "probe_video",
    "register_notification_types",
    "resolve_media",
    "run_on_app_loop",
]

logger = logging.getLogger("plugins.storyline")


def database():
    return api_storage.db


def run_on_app_loop(coro: Any) -> Any:
    return api_hooks.run_on_app_loop(coro)


def generation_of_output(output_id: str) -> Optional[str]:
    with database().get_cursor() as cursor:
        cursor.execute(
            "SELECT generation_id FROM generation_files WHERE file_id = ? ORDER BY created_at ASC LIMIT 1",
            (output_id,),
        )
        row = cursor.fetchone()
    return row["generation_id"] if row else None


def generation_files(user: User, generation_id: str, final_only: bool = True) -> List[Dict[str, Any]]:
    return [dict(item) for item in api_generation.list_generation_files(user, generation_id, final_only=final_only)]


def generation_status(user: User, generation_id: str) -> Optional[str]:
    try:
        state = api_generation.generation_state(user, generation_id)
    except GenerationNotFoundException:
        return None
    status = state.get("status")
    return str(getattr(status, "value", status) or "")


def generation_seed(user: User, generation_id: str) -> Optional[int]:
    try:
        record = api_generation.generation_record(user, generation_id)
    except GenerationNotFoundException:
        return None
    seed = (record or {}).get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        return None
    return seed


def resolve_media(user: User, ref: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(api_generation.resolve_media_ref(user, dict(ref)))


def local_media_path(user: User, ref: Mapping[str, Any]) -> Optional[Path]:
    path = api_media.media_local_path(user, dict(ref))
    return None if path is None else Path(path)


def copy_media_file(user: User, ref: Mapping[str, Any], target: Path) -> None:
    api_media.copy_media_file(user, dict(ref), target)


def probe_video(path: Path) -> Optional[Any]:
    try:
        return api_media.probe_video(path)
    except Exception:
        logger.debug("[STORYLINE] Could not probe %s", path, exc_info=True)
        return None


def image_size(path: Path) -> Optional[tuple]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return image.size
    except Exception:
        return None


def notify(*, user_id: str, notification_type: str, title: str, message: str, metadata: Optional[Mapping[str, Any]] = None) -> None:
    try:
        api_notifications.notify(
            source=PLUGIN_ID,
            title=title,
            message=message,
            user_id=user_id,
            type=notification_type,
            level="info",
            category="plugin",
            metadata=dict(metadata) if metadata else None,
        )
    except Exception:
        logger.warning("[STORYLINE] Could not send the %r notification to %s", notification_type, user_id, exc_info=True)


def capabilities(user: User) -> Dict[str, Any]:
    from src.plugin_api import backends as api_backends
    from src.plugin_api import presets as api_presets

    try:
        engines = {str(item.get("engine")) for item in api_backends.list_backends() if item.get("engine")}
        presets = api_presets.list_presets(user)
    except Exception:
        logger.debug("[STORYLINE] Could not read the presets and backends", exc_info=True)
        return {"image_generation": None, "video_generation": None}

    def offered(marker: str) -> bool:
        return any(
            (not engines or preset.engine in engines or preset.engine is None)
            and any(marker in mode for mode in preset.modes)
            for preset in presets
        )

    return {"image_generation": offered("img"), "video_generation": offered("vid")}
