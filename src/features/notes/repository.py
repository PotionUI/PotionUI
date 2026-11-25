import json
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.features.notes.records import (
    AUTHOR_MCP,
    STATUS_OPEN,
    Note,
    NoteActivity,
    NoteCounts,
    NoteMessage,
    NoteTag,
)
from src.features.notes.sql import note_conditions
from src.platform.database import get_cursor
from src.platform.database.rows import dt_iso_micro, now_utc

CHUNK = 400

UNREAD = (
    "((SELECT COUNT(*) FROM generation_note_messages m "
    "WHERE m.note_id = n.id AND m.author = 'mcp' AND m.read_at IS NULL) "
    "+ CASE WHEN n.origin = 'mcp' AND n.seen_at IS NULL THEN 1 ELSE 0 END)"
)

_UPDATABLE = {
    "text", "tags", "pin", "time_start_ms", "time_end_ms", "status",
    "resolved_by", "resolved_by_label", "resolved_at", "seen_at", "last_activity_at",
}


def _chunks(values: Sequence[Any]) -> Iterable[Sequence[Any]]:
    for start in range(0, len(values), CHUNK):
        yield values[start:start + CHUNK]


def _encode(column: str, value: Any) -> Any:
    if column == "tags":
        return json.dumps(list(value or []))
    if column == "pin":
        return json.dumps(value) if value is not None else None
    if column in ("resolved_at", "seen_at", "last_activity_at"):
        return dt_iso_micro(value) if isinstance(value, datetime) else value
    return value


class NoteRepository:
    def insert(self, note: Note) -> Note:
        with get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO generation_notes (id, owner_user_id, output_id, generation_id, library_item_id, "
                "status, resolved_by, resolved_by_label, resolved_at, text, tags, pin, time_start_ms, time_end_ms, "
                "origin, origin_label, origin_key_id, seen_at, created_at, updated_at, last_activity_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    note.id, note.owner_user_id, note.output_id, note.generation_id, note.library_item_id,
                    note.status, note.resolved_by, note.resolved_by_label, dt_iso_micro(note.resolved_at),
                    note.text, _encode("tags", note.tags), _encode("pin", note.pin),
                    note.time_start_ms, note.time_end_ms, note.origin, note.origin_label, note.origin_key_id,
                    dt_iso_micro(note.seen_at), dt_iso_micro(note.created_at), dt_iso_micro(note.updated_at), dt_iso_micro(note.last_activity_at),
                ),
            )
        return note

    def get(self, owner: str, note_id: str) -> Optional[Note]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT * FROM generation_notes WHERE id = ? AND owner_user_id = ?", (note_id, owner)
            )
            row = cursor.fetchone()
        return Note.from_row(row) if row else None

    def update(self, owner: str, note_id: str, fields: Dict[str, Any], now: Optional[datetime] = None) -> Optional[Note]:
        unknown = set(fields) - _UPDATABLE
        if unknown:
            raise ValueError(f"Cannot update {sorted(unknown)}")
        assignments = [f"{column} = ?" for column in fields]
        values = [_encode(column, value) for column, value in fields.items()]
        assignments.append("updated_at = ?")
        values.append(dt_iso_micro(now or now_utc()))
        with get_cursor() as cursor:
            cursor.execute(
                f"UPDATE generation_notes SET {', '.join(assignments)} WHERE id = ? AND owner_user_id = ?",
                (*values, note_id, owner),
            )
            if cursor.rowcount == 0:
                return None
        return self.get(owner, note_id)

    def delete(self, owner: str, note_id: str) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "DELETE FROM generation_notes WHERE id = ? AND owner_user_id = ?", (note_id, owner)
            )
            return cursor.rowcount > 0

    def numbers_for(self, owner: str, notes: Sequence[Note]) -> Dict[str, int]:
        outputs = sorted({note.output_id for note in notes if note.output_id})
        items = sorted({note.library_item_id for note in notes if note.library_item_id})
        wanted = {note.id for note in notes}
        numbers: Dict[str, int] = {}
        for targets, column in ((outputs, "output_id"), (items, "library_item_id")):
            for chunk in _chunks(targets):
                with get_cursor() as cursor:
                    cursor.execute(
                        f"SELECT id, ROW_NUMBER() OVER (PARTITION BY {column} ORDER BY created_at ASC, id ASC) AS number "
                        f"FROM generation_notes WHERE owner_user_id = ? AND {column} IN ({','.join('?' * len(chunk))})",
                        (owner, *chunk),
                    )
                    numbers.update({row["id"]: row["number"] for row in cursor.fetchall() if row["id"] in wanted})
        return numbers

    def count_for_output(self, owner: str, output_id: str) -> int:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) FROM generation_notes WHERE owner_user_id = ? AND output_id = ?",
                (owner, output_id),
            )
            return cursor.fetchone()[0]

    def list_for_target(
        self,
        owner: str,
        output_id: Optional[str] = None,
        library_item_id: Optional[str] = None,
    ) -> List[Note]:
        clauses, params = [], [owner]
        if output_id:
            clauses.append("output_id = ?")
            params.append(output_id)
        if library_item_id:
            clauses.append("library_item_id = ?")
            params.append(library_item_id)
        if not clauses:
            return []
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT * FROM generation_notes WHERE owner_user_id = ? AND (" + " OR ".join(clauses) + ") "
                "ORDER BY created_at ASC, id ASC",
                params,
            )
            return [Note.from_row(row) for row in cursor.fetchall()]

    def list_for_outputs(self, owner: str, output_ids: Sequence[str]) -> List[Note]:
        notes: List[Note] = []
        for chunk in _chunks(list(output_ids)):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT * FROM generation_notes WHERE owner_user_id = ? "
                    f"AND output_id IN ({','.join('?' * len(chunk))}) ORDER BY created_at ASC, id ASC",
                    (owner, *chunk),
                )
                notes.extend(Note.from_row(row) for row in cursor.fetchall())
        notes.sort(key=lambda note: (note.created_at, note.id))
        return notes

    def list_for_generations(self, owner: str, generation_ids: Sequence[str]) -> List[Note]:
        notes: List[Note] = []
        for chunk in _chunks(list(generation_ids)):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT * FROM generation_notes WHERE owner_user_id = ? "
                    f"AND generation_id IN ({','.join('?' * len(chunk))}) ORDER BY created_at ASC, id ASC",
                    (owner, *chunk),
                )
                notes.extend(Note.from_row(row) for row in cursor.fetchall())
        return notes

    def generation_ids_with_notes(self, owner: str, open_only: bool = False, tag: Optional[str] = None) -> List[str]:
        extra, extra_params = note_conditions(open_only, tag)
        clauses = ["n.owner_user_id = ?", "n.generation_id IS NOT NULL", *extra]
        with get_cursor() as cursor:
            cursor.execute(
                f"SELECT DISTINCT n.generation_id AS generation_id FROM generation_notes n WHERE {' AND '.join(clauses)}",
                [owner, *extra_params],
            )
            return [row["generation_id"] for row in cursor.fetchall()]

    def activity(self, note_ids: Sequence[str]) -> Dict[str, NoteActivity]:
        result = {note_id: NoteActivity() for note_id in note_ids}
        for chunk in _chunks(list(note_ids)):
            with get_cursor() as cursor:
                cursor.execute(
                    "SELECT note_id, author, follow_up_generation_id, read_at FROM generation_note_messages "
                    f"WHERE note_id IN ({','.join('?' * len(chunk))}) ORDER BY created_at ASC, id ASC",
                    list(chunk),
                )
                for row in cursor.fetchall():
                    entry = result[row["note_id"]]
                    entry.messages += 1
                    if row["author"] == AUTHOR_MCP and row["read_at"] is None:
                        entry.unread += 1
                    follow_up = row["follow_up_generation_id"]
                    if follow_up and follow_up not in entry.follow_ups:
                        entry.follow_ups.append(follow_up)
        return result

    def add_message(self, message: NoteMessage) -> NoteMessage:
        with get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO generation_note_messages (id, note_id, author, kind, text, origin_label, "
                "origin_key_id, follow_up_generation_id, created_at, read_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    message.id, message.note_id, message.author, message.kind, message.text,
                    message.origin_label, message.origin_key_id, message.follow_up_generation_id,
                    dt_iso_micro(message.created_at), dt_iso_micro(message.read_at),
                ),
            )
        return message

    def list_messages(self, note_id: str) -> List[NoteMessage]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT * FROM generation_note_messages WHERE note_id = ? ORDER BY created_at ASC, id ASC",
                (note_id,),
            )
            return [NoteMessage.from_row(row) for row in cursor.fetchall()]

    def touch(self, owner: str, note_id: str, now: datetime) -> None:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE generation_notes SET last_activity_at = ?, updated_at = ? "
                "WHERE id = ? AND owner_user_id = ?",
                (dt_iso_micro(now), dt_iso_micro(now), note_id, owner),
            )

    def mark_read(self, owner: str, note_ids: Sequence[str], now: datetime) -> List[str]:
        changed: List[str] = []
        for chunk in _chunks(list(note_ids)):
            pending = [note_id for note_id, unread in self.unread_counts(owner, chunk).items() if unread > 0]
            if not pending:
                continue
            marks = ",".join("?" * len(pending))
            with get_cursor() as cursor:
                cursor.execute(
                    f"UPDATE generation_note_messages SET read_at = ? "
                    f"WHERE author = 'mcp' AND read_at IS NULL AND note_id IN ({marks})",
                    (dt_iso_micro(now), *pending),
                )
                cursor.execute(
                    f"UPDATE generation_notes SET seen_at = ? "
                    f"WHERE seen_at IS NULL AND origin = 'mcp' AND id IN ({marks})",
                    (dt_iso_micro(now), *pending),
                )
            changed.extend(pending)
        return changed

    def get_many(self, owner: str, note_ids: Sequence[str]) -> List[Note]:
        notes: List[Note] = []
        for chunk in _chunks(list(note_ids)):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT * FROM generation_notes WHERE owner_user_id = ? AND id IN ({','.join('?' * len(chunk))})",
                    (owner, *chunk),
                )
                notes.extend(Note.from_row(row) for row in cursor.fetchall())
        return notes

    def unread_counts(self, owner: str, note_ids: Sequence[str]) -> Dict[str, int]:
        result: Dict[str, int] = {}
        for chunk in _chunks(list(note_ids)):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT n.id AS id, {UNREAD} AS unread FROM generation_notes n "
                    f"WHERE n.owner_user_id = ? AND n.id IN ({','.join('?' * len(chunk))})",
                    (owner, *chunk),
                )
                result.update({row["id"]: row["unread"] for row in cursor.fetchall()})
        return result

    def _inbox_filters(
        self,
        owner: str,
        source: Optional[str],
        preset: Optional[str],
        mode: Optional[str],
        tag: Optional[str],
        generation_id: Optional[str],
        has_unread: Optional[bool],
    ) -> Tuple[str, str, List[Any]]:
        joins, clauses, params = "", ["n.owner_user_id = ?"], [owner]
        if source == "history":
            clauses.append("n.generation_id IS NOT NULL")
        elif source == "library":
            clauses.append("n.library_item_id IS NOT NULL")
        if preset or mode:
            joins = " JOIN generations g ON g.id = n.generation_id"
            if preset:
                clauses.append("g.preset_id = ?")
                params.append(preset)
            if mode:
                clauses.append("g.mode = ?")
                params.append(mode)
        tag_clauses, tag_params = note_conditions(False, tag)
        clauses.extend(tag_clauses)
        params.extend(tag_params)
        if generation_id:
            clauses.append("n.generation_id = ?")
            params.append(generation_id)
        if has_unread:
            clauses.append(f"{UNREAD} > 0")
        return joins, " AND ".join(clauses), params

    def list_inbox(
        self,
        owner: str,
        source: Optional[str] = None,
        status: Optional[str] = None,
        preset: Optional[str] = None,
        mode: Optional[str] = None,
        tag: Optional[str] = None,
        generation_id: Optional[str] = None,
        has_unread: Optional[bool] = None,
        limit: int = 50,
        after: Optional[Tuple[str, str]] = None,
    ) -> Tuple[List[Note], Optional[Tuple[str, str]]]:
        joins, where, params = self._inbox_filters(owner, source, preset, mode, tag, generation_id, has_unread)
        if status:
            where += " AND n.status = ?"
            params.append(status)
        if after:
            where += " AND (n.last_activity_at < ? OR (n.last_activity_at = ? AND n.id < ?))"
            params.extend([after[0], after[0], after[1]])
        with get_cursor() as cursor:
            cursor.execute(
                f"SELECT n.* FROM generation_notes n{joins} WHERE {where} "
                "ORDER BY n.last_activity_at DESC, n.id DESC LIMIT ?",
                (*params, limit + 1),
            )
            rows = cursor.fetchall()
        notes = [Note.from_row(row) for row in rows[:limit]]
        more = len(rows) > limit
        cursor_value = (dt_iso_micro(notes[-1].last_activity_at), notes[-1].id) if more and notes else None
        return notes, cursor_value

    def inbox_counts(
        self,
        owner: str,
        source: Optional[str] = None,
        preset: Optional[str] = None,
        mode: Optional[str] = None,
        tag: Optional[str] = None,
        generation_id: Optional[str] = None,
        has_unread: Optional[bool] = None,
    ) -> NoteCounts:
        joins, where, params = self._inbox_filters(owner, source, preset, mode, tag, generation_id, has_unread)
        with get_cursor() as cursor:
            cursor.execute(
                f"SELECT n.status AS status, COUNT(*) AS total, "
                f"SUM(CASE WHEN {UNREAD} > 0 THEN 1 ELSE 0 END) AS unread "
                f"FROM generation_notes n{joins} WHERE {where} GROUP BY n.status",
                params,
            )
            rows = cursor.fetchall()
        counts = NoteCounts()
        for row in rows:
            if row["status"] == STATUS_OPEN:
                counts.open = row["total"]
            else:
                counts.resolved = row["total"]
            counts.unread += row["unread"] or 0
        return counts

    def counts_for_generations(self, owner: str, generation_ids: Sequence[str]) -> Dict[str, NoteCounts]:
        result: Dict[str, NoteCounts] = {}
        for chunk in _chunks(list(generation_ids)):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT n.generation_id AS generation_id, n.status AS status, COUNT(*) AS total, "
                    f"SUM(CASE WHEN {UNREAD} > 0 THEN 1 ELSE 0 END) AS unread FROM generation_notes n "
                    f"WHERE n.owner_user_id = ? AND n.generation_id IN ({','.join('?' * len(chunk))}) "
                    "GROUP BY n.generation_id, n.status",
                    (owner, *chunk),
                )
                for row in cursor.fetchall():
                    entry = result.setdefault(row["generation_id"], NoteCounts())
                    if row["status"] == STATUS_OPEN:
                        entry.open = row["total"]
                    else:
                        entry.resolved = row["total"]
                    entry.unread += row["unread"] or 0
        return result

    def open_generation_facets(self, owner: str) -> Dict[str, int]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(DISTINCT generation_id) FROM generation_notes "
                "WHERE owner_user_id = ? AND status = 'open' AND generation_id IS NOT NULL",
                (owner,),
            )
            return {"open_generations": cursor.fetchone()[0]}

    def counts_for_library(
        self, owner: str, items: Sequence[Tuple[str, Optional[str]]]
    ) -> Dict[str, NoteCounts]:
        item_ids = [item_id for item_id, _ in items]
        by_output: Dict[str, List[str]] = {}
        for item_id, output_id in items:
            if output_id:
                by_output.setdefault(output_id, []).append(item_id)
        by_item: Dict[str, NoteCounts] = {}
        rows: List[Any] = []
        for chunk in _chunks(item_ids):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT n.id AS id, n.library_item_id AS library_item_id, n.output_id AS output_id, "
                    f"n.status AS status, {UNREAD} AS unread FROM generation_notes n "
                    f"WHERE n.owner_user_id = ? AND n.library_item_id IN ({','.join('?' * len(chunk))})",
                    (owner, *chunk),
                )
                rows.extend(cursor.fetchall())
        for chunk in _chunks(list(by_output)):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT n.id AS id, n.library_item_id AS library_item_id, n.output_id AS output_id, "
                    f"n.status AS status, {UNREAD} AS unread FROM generation_notes n "
                    f"WHERE n.owner_user_id = ? AND n.output_id IN ({','.join('?' * len(chunk))})",
                    (owner, *chunk),
                )
                rows.extend(cursor.fetchall())
        for row in rows:
            targets = [row["library_item_id"]] if row["library_item_id"] else by_output.get(row["output_id"], [])
            for item_id in targets:
                entry = by_item.setdefault(item_id, NoteCounts())
                if row["status"] == STATUS_OPEN:
                    entry.open += 1
                else:
                    entry.resolved += 1
                if row["unread"]:
                    entry.unread += 1
        return by_item

    def list_tags(self, user_id: str) -> List[NoteTag]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT key, label, scope, position FROM note_tags WHERE user_id = ? ORDER BY position ASC, key ASC",
                (user_id,),
            )
            return [
                NoteTag(key=row["key"], label=row["label"], scope=row["scope"], position=row["position"])
                for row in cursor.fetchall()
            ]

    def replace_tags(self, user_id: str, tags: Sequence[Dict[str, Any]]) -> List[NoteTag]:
        with get_cursor() as cursor:
            cursor.execute("DELETE FROM note_tags WHERE user_id = ?", (user_id,))
            for position, tag in enumerate(tags):
                cursor.execute(
                    "INSERT INTO note_tags (user_id, key, label, scope, position) VALUES (?, ?, ?, ?, ?)",
                    (user_id, tag["key"], tag["label"], tag.get("scope", "all"), position),
                )
        return self.list_tags(user_id)
