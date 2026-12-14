import logging
from typing import Any, Callable, Dict, Optional

from src.features.notes.records import Note, NoteMessage

logger = logging.getLogger(__name__)

PREVIEW_LENGTH = 120

CHANGE_FOR_EVENT = {
    "created": "created",
    "updated": "updated",
    "resolved": "updated",
    "deleted": "deleted",
    "message": "message",
    "read": "read",
}

NOTIFICATION_FOR_EVENT = {
    "created": ("note.flagged", "Claude flagged a finding"),
    "message": ("note.reply", "Claude replied to a note"),
    "resolved": ("note.resolved", "Claude resolved a note"),
}


def note_link(note: Note) -> str:
    if note.generation_id:
        return f"/history?generation={note.generation_id}&note={note.id}"
    return f"/library?item={note.library_item_id}&note={note.id}"


class NoteNotifier:
    def __init__(self, notify: Callable[..., Any], hub: Any):
        self.notify = notify
        self.hub = hub

    def __call__(self, event: str, note: Note, actor: Any, message: Optional[NoteMessage] = None) -> None:
        self._push(event, note, actor)
        if actor.is_mcp:
            self._notify(event, note, actor, message)

    def _push(self, event: str, note: Note, actor: Any) -> None:
        change = CHANGE_FOR_EVENT.get(event)
        if change is None or self.hub is None:
            return
        try:
            self.hub.schedule_send(note.owner_user_id, {
                "type": "note_changed",
                "change": change,
                "note_id": note.id,
                "generation_id": note.generation_id,
                "output_id": note.output_id,
                "library_item_id": note.library_item_id,
                "origin": "mcp" if actor.is_mcp else "ui",
            })
        except Exception:
            logger.warning("Could not push note %s to its owner", note.id, exc_info=True)

    def _notify(self, event: str, note: Note, actor: Any, message: Optional[NoteMessage]) -> None:
        spec = NOTIFICATION_FOR_EVENT.get(event)
        if spec is None:
            return
        key, title = spec
        body = (message.text if message is not None and message.text else note.text) or ""
        metadata: Dict[str, Any] = {
            "note_id": note.id,
            "generation_id": note.generation_id,
            "output_id": note.output_id,
            "library_item_id": note.library_item_id,
            "client": actor.label,
            "link": note_link(note),
        }
        try:
            self.notify(
                level="info",
                title=title,
                message=body[:PREVIEW_LENGTH],
                category="notes",
                user_id=note.owner_user_id,
                source="core",
                type=key,
                metadata=metadata,
            )
        except Exception:
            logger.warning("Could not notify the owner of note %s", note.id, exc_info=True)
