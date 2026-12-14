import logging
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from src.features.notes.records import AUTHOR_MCP, Note, NoteActivity, NoteMessage
from src.features.notes.repository import NoteRepository
from src.features.notes.subject_repository import LibraryInfo, NoteSubjects, OutputInfo
from src.platform.database.rows import dt_iso

logger = logging.getLogger(__name__)

KeyNames = Callable[[str, Iterable[str]], Mapping[str, str]]


def time_payload(note: Note) -> Optional[Dict[str, int]]:
    if note.time_start_ms is None:
        return None
    end = note.time_end_ms if note.time_end_ms is not None else note.time_start_ms
    return {"start_ms": note.time_start_ms, "end_ms": end}


def time_seconds(note: Note, fps: Optional[float] = None) -> Optional[Dict[str, Any]]:
    if note.time_start_ms is None:
        return None
    end = note.time_end_ms if note.time_end_ms is not None else note.time_start_ms
    payload: Dict[str, Any] = {"start_s": note.time_start_ms / 1000, "end_s": end / 1000}
    if fps:
        payload["fps"] = fps
    return payload


def summary(note: Note) -> Dict[str, Any]:
    return {
        "id": note.id,
        "status": note.status,
        "tags": list(note.tags),
        "text": note.text,
        "pin": note.pin,
        "time": time_seconds(note),
    }


class NotePresenter:
    def __init__(self, repository: NoteRepository, subjects: NoteSubjects, key_names: Optional[KeyNames] = None):
        self.repository = repository
        self.subjects = subjects
        self.key_names = key_names

    def labels(self, owner: str, key_ids: Iterable[Optional[str]]) -> Mapping[str, str]:
        wanted = sorted({key for key in key_ids if key})
        if not wanted or self.key_names is None:
            return {}
        try:
            return self.key_names(owner, wanted)
        except Exception:
            logger.warning("Could not resolve the current names of API keys behind notes", exc_info=True)
            return {}

    def notes(
        self,
        owner: str,
        notes: Sequence[Note],
        numbers: Mapping[str, int],
        library_item_id: Optional[str] = None,
        activity: Optional[Mapping[str, NoteActivity]] = None,
        unread: Optional[Mapping[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        if not notes:
            return []
        ids = [note.id for note in notes]
        activity = activity if activity is not None else self.repository.activity(ids)
        unread = unread if unread is not None else self.repository.unread_counts(owner, ids)
        outputs = self.subjects.outputs(owner, [n.output_id for n in notes if n.output_id])
        items = self.subjects.library_items(owner, [n.library_item_id for n in notes if n.library_item_id])
        names = self.labels(owner, [n.origin_key_id for n in notes])
        return [
            self.note(note, numbers.get(note.id, 0), outputs, items, activity.get(note.id) or NoteActivity(),
                      unread.get(note.id, 0), names, library_item_id)
            for note in notes
        ]

    def note(
        self,
        note: Note,
        number: int,
        outputs: Mapping[str, OutputInfo],
        items: Mapping[str, LibraryInfo],
        activity: NoteActivity,
        unread: int,
        names: Mapping[str, str],
        library_item_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        label = names.get(note.origin_key_id) or note.origin_label
        return {
            "id": note.id,
            "number": number,
            "target": self.target(note, outputs, items, library_item_id),
            "status": note.status,
            "resolved_by": note.resolved_by,
            "resolved_by_label": note.resolved_by_label,
            "resolved_at": dt_iso(note.resolved_at),
            "text": note.text,
            "tags": list(note.tags),
            "pin": note.pin,
            "time": time_payload(note),
            "origin": note.origin,
            "origin_label": label,
            "message_count": activity.messages,
            "unread_count": unread,
            "has_unread_reply": unread > 0,
            "linked_generation_ids": list(activity.follow_ups),
            "last_activity_at": dt_iso(note.last_activity_at),
            "created_at": dt_iso(note.created_at),
            "updated_at": dt_iso(note.updated_at),
        }

    def target(
        self,
        note: Note,
        outputs: Mapping[str, OutputInfo],
        items: Mapping[str, LibraryInfo],
        library_item_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if note.output_id:
            info = outputs.get(note.output_id)
            target: Dict[str, Any] = {
                "kind": "output",
                "output_id": note.output_id,
                "generation_id": note.generation_id,
            }
            if info is not None:
                if info.index is not None:
                    target["output_index"] = info.index
                target["media_type"] = info.media_type
            if library_item_id:
                target["from_generation_id"] = note.generation_id
            return target
        target = {"kind": "library_item", "library_item_id": note.library_item_id}
        item = items.get(note.library_item_id)
        if item is not None:
            target["media_type"] = item.media_type
        return target

    def messages(self, owner: str, messages: Sequence[NoteMessage]) -> List[Dict[str, Any]]:
        follow_ups = self.subjects.generations(owner, [m.follow_up_generation_id for m in messages if m.follow_up_generation_id])
        names = self.labels(owner, [m.origin_key_id for m in messages])
        return [self.message(m, follow_ups, names) for m in messages]

    def message(self, message: NoteMessage, follow_ups: Mapping[str, Any], names: Mapping[str, str]) -> Dict[str, Any]:
        follow_up = None
        if message.follow_up_generation_id:
            info = follow_ups.get(message.follow_up_generation_id)
            follow_up = {
                "generation_id": message.follow_up_generation_id,
                "status": info.status if info else None,
                "available": info is not None,
                "thumbnail_url": f"/api/media/files/{info.cover_file_id}?size=medium" if info and info.cover_file_id else None,
            }
        label = names.get(message.origin_key_id)
        return {
            "id": message.id,
            "note_id": message.note_id,
            "author": message.author,
            "kind": message.kind,
            "text": message.text,
            "origin_label": label or message.origin_label,
            "follow_up_generation_id": message.follow_up_generation_id,
            "follow_up": follow_up,
            "read": message.author != AUTHOR_MCP or message.read_at is not None,
            "created_at": dt_iso(message.created_at),
        }

    def output_summary(self, owner: str, note: Note) -> Optional[Dict[str, Any]]:
        if note.output_id:
            info = self.subjects.output(owner, note.output_id)
            if info is None:
                return None
            return {
                "url": info.url,
                "media_type": info.media_type,
                "width": info.width,
                "height": info.height,
                "fps": info.fps,
                "duration_seconds": info.duration_seconds,
            }
        item = self.subjects.library_item(owner, note.library_item_id)
        if item is None:
            return None
        return {
            "url": item.url,
            "media_type": item.media_type,
            "width": item.width,
            "height": item.height,
            "fps": item.fps,
            "duration_seconds": item.duration_seconds,
        }
