import base64
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.features.notes import validation
from src.features.notes.errors import (
    GenerationNotFound,
    LibraryItemNotFound,
    NoteInvalid,
    NoteLimitReached,
    NoteNotFound,
    OutputNotFound,
)
from src.features.notes.presenter import NotePresenter, summary
from src.features.notes.records import (
    AUTHOR_MCP,
    AUTHOR_USER,
    KIND_MESSAGE,
    KIND_REOPEN,
    KIND_RESOLVE,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Note,
    NoteCounts,
    NoteMessage,
)
from src.features.notes.repository import NoteRepository
from src.features.notes.subject_repository import LibraryInfo, NoteSubjects, OutputInfo
from src.features.notes.tags import DEFAULT_TAGS
from src.platform.database.rows import now_utc
from src.platform.util.ids import generate_ulid

logger = logging.getLogger(__name__)

Observer = Callable[..., None]

INBOX_DEFAULT_LIMIT = 50
INBOX_MAX_LIMIT = 200
READ_BATCH_LIMIT = 200


@dataclass(frozen=True)
class Actor:
    author: str = AUTHOR_USER
    label: Optional[str] = None
    key_id: Optional[str] = None

    @property
    def is_mcp(self) -> bool:
        return self.author == AUTHOR_MCP


UI_ACTOR = Actor()


def _encode_cursor(value: Tuple[str, str]) -> str:
    return base64.urlsafe_b64encode(json.dumps(list(value)).encode()).decode()


def _decode_cursor(value: Optional[str]) -> Optional[Tuple[str, str]]:
    if not value:
        return None
    try:
        first, second = json.loads(base64.urlsafe_b64decode(value.encode()).decode())
        return str(first), str(second)
    except (ValueError, TypeError):
        raise NoteInvalid("cursor", "is not a valid cursor")


def _counts(notes: Sequence[Note], unread: Mapping[str, int]) -> NoteCounts:
    counts = NoteCounts()
    for note in notes:
        if note.status == STATUS_OPEN:
            counts.open += 1
        else:
            counts.resolved += 1
        if unread.get(note.id):
            counts.unread += 1
    return counts


def _matches(note: Note, status: Optional[str], tag: Optional[str]) -> bool:
    if status and note.status != status:
        return False
    return not tag or tag in note.tags


class NoteManager:
    def __init__(
        self,
        repository: NoteRepository,
        subjects: NoteSubjects,
        presenter: NotePresenter,
        clock: Callable[[], datetime] = now_utc,
        id_factory: Callable[[], str] = generate_ulid,
        observers: Optional[List[Observer]] = None,
    ):
        self.repository = repository
        self.subjects = subjects
        self.presenter = presenter
        self.clock = clock
        self.id_factory = id_factory
        self.observers: List[Observer] = list(observers or [])

    def observe(self, observer: Observer) -> None:
        self.observers.append(observer)

    def _emit(self, event: str, note: Note, actor: Actor, message: Optional[NoteMessage] = None) -> None:
        for observer in self.observers:
            try:
                observer(event, note, actor, message)
            except Exception:
                logger.warning("A note observer failed for %s", event, exc_info=True)

    def ensure_tags(self, owner: str):
        tags = self.repository.list_tags(owner)
        if not tags:
            tags = self.repository.replace_tags(owner, DEFAULT_TAGS)
        return tags

    def tags(self, owner: str) -> List[Dict[str, Any]]:
        return [tag.to_dict() for tag in self.ensure_tags(owner)]

    def replace_tags(self, owner: str, items: Any) -> List[Dict[str, Any]]:
        cleaned = validation.clean_tag_list(items)
        self.repository.replace_tags(owner, cleaned or DEFAULT_TAGS)
        return self.tags(owner)

    def resolve_target(self, owner: str, item: LibraryInfo) -> Optional[OutputInfo]:
        if not item.source_output_id:
            return None
        return self.subjects.output(owner, item.source_output_id)

    def _numbers(self, notes: Sequence[Note]) -> Dict[str, int]:
        numbers: Dict[str, int] = {}
        seen: Dict[str, int] = {}
        for note in notes:
            target = note.output_id or note.library_item_id
            seen[target] = seen.get(target, 0) + 1
            numbers[note.id] = seen[target]
        return numbers

    def _merged_numbers(self, notes: Sequence[Note]) -> Dict[str, int]:
        ordered = sorted(notes, key=lambda note: (note.created_at, note.id))
        return {note.id: index for index, note in enumerate(ordered, start=1)}

    def _find(self, owner: str, note_id: str) -> Note:
        note = self.repository.get(owner, note_id)
        if note is None:
            raise NoteNotFound(note_id)
        return note

    def _media_of(self, owner: str, note: Note) -> Tuple[Optional[str], Optional[float], Optional[float]]:
        if note.output_id:
            info = self.subjects.output(owner, note.output_id)
            if info is not None:
                return info.media_type, info.fps, info.duration_seconds
        else:
            item = self.subjects.library_item(owner, note.library_item_id)
            if item is not None:
                return item.media_type, item.fps, item.duration_seconds
        return None, None, None

    def detail(self, owner: str, note: Note, number: Optional[int] = None) -> Dict[str, Any]:
        if number is None:
            siblings = self.repository.list_for_target(owner, output_id=note.output_id, library_item_id=note.library_item_id)
            number = self._numbers(siblings).get(note.id, 0)
        payload = self.presenter.notes(owner, [note], {note.id: number})[0]
        payload["thread"] = self.presenter.messages(owner, self.repository.list_messages(note.id))
        output = self.presenter.output_summary(owner, note)
        if output is not None:
            payload["output"] = output
        return payload

    def get(self, owner: str, note_id: str) -> Dict[str, Any]:
        return self.detail(owner, self._find(owner, note_id))

    def for_generation(self, owner: str, generation_id: str, status: Optional[str], tag: Optional[str]) -> Dict[str, Any]:
        if not self.subjects.generation_exists(owner, generation_id):
            raise GenerationNotFound(generation_id)
        outputs = self.subjects.generation_outputs(owner, generation_id)
        notes = self.repository.list_for_outputs(owner, [info.id for info in outputs])
        numbers = self._numbers(notes)
        unread = self.repository.unread_counts(owner, [note.id for note in notes])
        visible = [note for note in notes if _matches(note, status, tag)]
        rendered = {
            note["id"]: note
            for note in self.presenter.notes(
                owner, visible, numbers, activity=self.repository.activity([n.id for n in visible]), unread=unread
            )
        }
        entries = []
        for info in outputs:
            own = [note for note in notes if note.output_id == info.id]
            entries.append({
                "output_id": info.id,
                "output_index": info.index,
                "media_type": info.media_type,
                "thumbnail_url": info.thumbnail_url,
                "counts": _counts(own, unread).to_dict(),
                "notes": [rendered[note.id] for note in own if note.id in rendered],
            })
        return {
            "generation_id": generation_id,
            "counts": _counts(notes, unread).to_dict(),
            "outputs": entries,
        }

    def for_output(self, owner: str, output_id: str, status: Optional[str], tag: Optional[str]) -> Dict[str, Any]:
        if self.subjects.output(owner, output_id) is None:
            raise OutputNotFound(output_id)
        notes = self.repository.list_for_target(owner, output_id=output_id)
        unread = self.repository.unread_counts(owner, [note.id for note in notes])
        visible = [note for note in notes if _matches(note, status, tag)]
        return {
            "output_id": output_id,
            "counts": _counts(notes, unread).to_dict(),
            "notes": self.presenter.notes(owner, visible, self._numbers(notes), unread=unread),
        }

    def for_library_item(self, owner: str, item_id: str, status: Optional[str], tag: Optional[str]) -> Dict[str, Any]:
        item = self.subjects.library_item(owner, item_id)
        if item is None:
            raise LibraryItemNotFound(item_id)
        source = self.resolve_target(owner, item)
        notes = self.repository.list_for_target(
            owner, output_id=source.id if source else None, library_item_id=item_id
        )
        unread = self.repository.unread_counts(owner, [note.id for note in notes])
        visible = [note for note in notes if _matches(note, status, tag)]
        return {
            "library_item_id": item_id,
            "source": {"generation_id": source.generation_id, "output_id": source.id} if source else None,
            "counts": _counts(notes, unread).to_dict(),
            "notes": self.presenter.notes(
                owner, visible, self._merged_numbers(notes), library_item_id=item_id, unread=unread
            ),
        }

    def create_for_output(self, owner: str, output_id: str, payload: Mapping[str, Any], actor: Actor = UI_ACTOR) -> Dict[str, Any]:
        info = self.subjects.output(owner, output_id)
        if info is None:
            raise OutputNotFound(output_id)
        return self._create(owner, payload, actor, info.media_type, info.fps, info.duration_seconds, output=info)

    def create_for_library_item(self, owner: str, item_id: str, payload: Mapping[str, Any], actor: Actor = UI_ACTOR) -> Dict[str, Any]:
        item = self.subjects.library_item(owner, item_id)
        if item is None:
            raise LibraryItemNotFound(item_id)
        source = self.resolve_target(owner, item)
        if source is not None:
            return self._create(owner, payload, actor, source.media_type, source.fps, source.duration_seconds, output=source)
        return self._create(owner, payload, actor, item.media_type, item.fps, item.duration_seconds, item=item)

    def _create(
        self,
        owner: str,
        payload: Mapping[str, Any],
        actor: Actor,
        media_type: Optional[str],
        fps: Optional[float],
        duration: Optional[float],
        output: Optional[OutputInfo] = None,
        item: Optional[LibraryInfo] = None,
    ) -> Dict[str, Any]:
        known = [tag.key for tag in self.ensure_tags(owner)]
        tags = validation.clean_tag_keys(payload.get("tags"), known)
        text = validation.clean_text(payload.get("text"), allow_empty=bool(tags))
        pin = validation.clean_pin(payload.get("pin"))
        span = validation.clean_time(payload.get("time"), media_type, fps, duration)
        if output is not None:
            existing = self.repository.count_for_output(owner, output.id)
        else:
            existing = len(self.repository.list_for_target(owner, library_item_id=item.id))
        if existing >= validation.NOTES_PER_OUTPUT:
            raise NoteLimitReached(validation.NOTES_PER_OUTPUT)
        now = self.clock()
        note = self.repository.insert(Note(
            id=self.id_factory(),
            owner_user_id=owner,
            output_id=output.id if output else None,
            generation_id=output.generation_id if output else None,
            library_item_id=item.id if item else None,
            status=STATUS_OPEN,
            text=text,
            tags=tags,
            pin=pin,
            time_start_ms=span[0] if span else None,
            time_end_ms=span[1] if span else None,
            origin=AUTHOR_MCP if actor.is_mcp else "ui",
            origin_label=actor.label if actor.is_mcp else None,
            origin_key_id=actor.key_id if actor.is_mcp else None,
            created_at=now,
            updated_at=now,
            last_activity_at=now,
        ))
        self._emit("created", note, actor)
        return self.detail(owner, note)

    def _status_message(self, note: Note, kind: str, actor: Actor, text: str, follow_up: Optional[str], now: datetime) -> NoteMessage:
        message = NoteMessage(
            id=self.id_factory(),
            note_id=note.id,
            author=actor.author,
            kind=kind,
            text=text,
            origin_label=actor.label if actor.is_mcp else None,
            origin_key_id=actor.key_id if actor.is_mcp else None,
            follow_up_generation_id=follow_up,
            created_at=now,
        )
        return self.repository.add_message(message)

    def _change_status(
        self, owner: str, note: Note, status: str, actor: Actor, text: str = "", follow_up: Optional[str] = None
    ) -> Tuple[Note, Optional[NoteMessage]]:
        if status not in (STATUS_OPEN, STATUS_RESOLVED):
            raise NoteInvalid("status", "must be open or resolved")
        if note.status == status:
            return note, None
        now = self.clock()
        fields: Dict[str, Any] = {"status": status, "last_activity_at": now}
        if status == STATUS_RESOLVED:
            fields.update(resolved_by=actor.author, resolved_by_label=actor.label if actor.is_mcp else None, resolved_at=now)
        else:
            fields.update(resolved_by=None, resolved_by_label=None, resolved_at=None)
        updated = self.repository.update(owner, note.id, fields, now=now)
        message = self._status_message(
            updated, KIND_RESOLVE if status == STATUS_RESOLVED else KIND_REOPEN, actor, text, follow_up, now
        )
        return updated, message

    def patch(self, owner: str, note_id: str, payload: Mapping[str, Any], actor: Actor = UI_ACTOR) -> Dict[str, Any]:
        note = self._find(owner, note_id)
        fields: Dict[str, Any] = {}
        if "tags" in payload:
            known = {tag.key for tag in self.ensure_tags(owner)} | set(note.tags)
            fields["tags"] = validation.clean_tag_keys(payload["tags"], known)
        tags = fields.get("tags", note.tags)
        text = validation.clean_text(payload["text"], allow_empty=bool(tags)) if "text" in payload else note.text
        if not text and not tags:
            raise NoteInvalid("text", "must not be empty")
        if "text" in payload or "tags" in payload:
            fields["text"] = text
        if "pin" in payload:
            fields["pin"] = validation.clean_pin(payload["pin"])
        if "time" in payload:
            media_type, fps, duration = self._media_of(owner, note)
            span = validation.clean_time(payload["time"], media_type, fps, duration)
            fields["time_start_ms"], fields["time_end_ms"] = span if span else (None, None)
        if fields:
            note = self.repository.update(owner, note_id, fields, now=self.clock())
        if "status" in payload:
            note, _ = self._change_status(owner, note, payload["status"], actor)
        self._emit("updated", note, actor)
        return self.detail(owner, note)

    def delete(self, owner: str, note_id: str, actor: Actor = UI_ACTOR) -> None:
        note = self._find(owner, note_id)
        self.repository.delete(owner, note_id)
        self._emit("deleted", note, actor)

    def _follow_up(self, owner: str, value: Any) -> Optional[str]:
        generation_id = validation.check_follow_up(value)
        if generation_id and generation_id not in self.subjects.generations(owner, [generation_id]):
            raise NoteInvalid("follow_up_generation_id", "is not one of your generations")
        return generation_id

    def add_message(
        self, owner: str, note_id: str, text: Any, follow_up_generation_id: Any = None, actor: Actor = UI_ACTOR
    ) -> Dict[str, Any]:
        note = self._find(owner, note_id)
        cleaned = validation.clean_text(text, "text", validation.MESSAGE_LIMIT)
        follow_up = self._follow_up(owner, follow_up_generation_id)
        now = self.clock()
        message = self._status_message(note, KIND_MESSAGE, actor, cleaned, follow_up, now)
        note = self.repository.update(owner, note_id, {"last_activity_at": now}, now=now)
        self._emit("message", note, actor, message)
        return self.presenter.messages(owner, [message])[0]

    def resolve(
        self, owner: str, note_id: str, text: Any = None, follow_up_generation_id: Any = None, actor: Actor = UI_ACTOR
    ) -> Dict[str, Any]:
        note = self._find(owner, note_id)
        cleaned = validation.clean_text(text, "text", validation.MESSAGE_LIMIT, allow_empty=True)
        follow_up = self._follow_up(owner, follow_up_generation_id)
        note, message = self._change_status(owner, note, STATUS_RESOLVED, actor, cleaned, follow_up)
        if message is not None:
            self._emit("resolved", note, actor, message)
        elif (cleaned or follow_up) and not self._repeats_last_message(note.id, actor, cleaned, follow_up):
            now = self.clock()
            message = self._status_message(note, KIND_MESSAGE, actor, cleaned, follow_up, now)
            note = self.repository.update(owner, note_id, {"last_activity_at": now}, now=now)
            self._emit("message", note, actor, message)
        return {"note_id": note.id, "status": note.status}

    def _repeats_last_message(self, note_id: str, actor: Actor, text: str, follow_up: Optional[str]) -> bool:
        thread = self.repository.list_messages(note_id)
        if not thread:
            return False
        last = thread[-1]
        return (last.author, last.text, last.follow_up_generation_id) == (actor.author, text, follow_up)

    def mark_read(self, owner: str, note_id: str, actor: Actor = UI_ACTOR) -> Dict[str, Any]:
        note = self._find(owner, note_id)
        if self.repository.mark_read(owner, [note_id], self.clock()):
            self._emit("read", note, actor)
        return {"note_id": note_id, "unread_count": 0}

    def mark_read_many(self, owner: str, note_ids: Any, actor: Actor = UI_ACTOR) -> Dict[str, int]:
        if not isinstance(note_ids, (list, tuple)) or not all(isinstance(i, str) for i in note_ids):
            raise NoteInvalid("note_ids", "must be a list of ids")
        if len(note_ids) > READ_BATCH_LIMIT:
            raise NoteInvalid("note_ids", f"at most {READ_BATCH_LIMIT} ids")
        unique = list(dict.fromkeys(note_ids))
        changed = self.repository.mark_read(owner, unique, self.clock())
        for note in self.repository.get_many(owner, changed):
            self._emit("read", note, actor)
        return {"updated": len(changed)}

    def summaries_for_outputs(self, owner: str, output_ids: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {output_id: [] for output_id in output_ids}
        for note in self.repository.list_for_outputs(owner, list(output_ids)):
            grouped[note.output_id].append(summary(note))
        return grouped

    def generation_stats(
        self, owner: str, generation_ids: Sequence[str], tag: Optional[str] = None, open_only: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        stats: Dict[str, Dict[str, Any]] = {
            generation_id: {"notes_open": 0, "notes_total": 0, "tag_match": False} for generation_id in generation_ids
        }
        for note in self.repository.list_for_generations(owner, list(generation_ids)):
            entry = stats[note.generation_id]
            entry["notes_total"] += 1
            if note.status == STATUS_OPEN:
                entry["notes_open"] += 1
            if tag and tag in note.tags and (note.status == STATUS_OPEN or not open_only):
                entry["tag_match"] = True
        return stats

    def generation_ids_with_notes(self, owner: str, open_only: bool = False, tag: Optional[str] = None) -> List[str]:
        return self.repository.generation_ids_with_notes(owner, open_only, tag)

    def generation_states(self, owner: str, generation_ids: Sequence[str]) -> List[Dict[str, Any]]:
        known = self.subjects.generations(owner, list(generation_ids))
        return [
            {"generation_id": generation_id, "status": known[generation_id].status if generation_id in known else None,
             "available": generation_id in known}
            for generation_id in generation_ids
        ]

    def status_of(self, owner: str, note_id: str) -> str:
        return self._find(owner, note_id).status

    def inbox(
        self,
        owner: str,
        source: Optional[str] = None,
        status: Optional[str] = None,
        preset: Optional[str] = None,
        mode: Optional[str] = None,
        tag: Optional[str] = None,
        generation_id: Optional[str] = None,
        has_unread: Optional[bool] = None,
        limit: int = INBOX_DEFAULT_LIMIT,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        if source not in (None, "history", "library"):
            raise NoteInvalid("source", "must be history or library")
        if status not in (None, STATUS_OPEN, STATUS_RESOLVED):
            raise NoteInvalid("status", "must be open or resolved")
        limit = max(1, min(int(limit or INBOX_DEFAULT_LIMIT), INBOX_MAX_LIMIT))
        notes, after = self.repository.list_inbox(
            owner, source, status, preset, mode, tag, generation_id, has_unread, limit, _decode_cursor(cursor)
        )
        numbers = self.repository.numbers_for(owner, notes)
        counts = self.repository.inbox_counts(owner, source, preset, mode, tag, generation_id, has_unread)
        return {
            "notes": self.presenter.notes(owner, notes, numbers),
            "next_cursor": _encode_cursor(after) if after else None,
            "counts": counts.to_dict(),
        }
