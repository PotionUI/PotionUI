from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.platform.database.rows import dt_column, json_column

AUTHOR_USER = "user"
AUTHOR_MCP = "mcp"

STATUS_OPEN = "open"
STATUS_RESOLVED = "resolved"

KIND_MESSAGE = "message"
KIND_RESOLVE = "resolve"
KIND_REOPEN = "reopen"


@dataclass
class Note:
    id: str
    owner_user_id: str
    output_id: Optional[str]
    generation_id: Optional[str]
    library_item_id: Optional[str]
    status: str
    text: str
    created_at: datetime
    updated_at: datetime
    last_activity_at: datetime
    resolved_by: Optional[str] = None
    resolved_by_label: Optional[str] = None
    resolved_at: Optional[datetime] = None
    tags: List[str] = field(default_factory=list)
    pin: Optional[Dict[str, Any]] = None
    time_start_ms: Optional[int] = None
    time_end_ms: Optional[int] = None
    origin: str = "ui"
    origin_label: Optional[str] = None
    origin_key_id: Optional[str] = None
    seen_at: Optional[datetime] = None

    @classmethod
    def from_row(cls, row) -> "Note":
        return cls(
            id=row["id"],
            owner_user_id=row["owner_user_id"],
            output_id=row["output_id"],
            generation_id=row["generation_id"],
            library_item_id=row["library_item_id"],
            status=row["status"],
            resolved_by=row["resolved_by"],
            resolved_by_label=row["resolved_by_label"],
            resolved_at=dt_column(row["resolved_at"]),
            text=row["text"],
            tags=json_column(row["tags"], []),
            pin=json_column(row["pin"]),
            time_start_ms=row["time_start_ms"],
            time_end_ms=row["time_end_ms"],
            origin=row["origin"],
            origin_label=row["origin_label"],
            origin_key_id=row["origin_key_id"],
            seen_at=dt_column(row["seen_at"]),
            created_at=dt_column(row["created_at"]),
            updated_at=dt_column(row["updated_at"]),
            last_activity_at=dt_column(row["last_activity_at"]),
        )


@dataclass
class NoteMessage:
    id: str
    note_id: str
    author: str
    kind: str
    text: str
    created_at: datetime
    origin_label: Optional[str] = None
    origin_key_id: Optional[str] = None
    follow_up_generation_id: Optional[str] = None
    read_at: Optional[datetime] = None

    @classmethod
    def from_row(cls, row) -> "NoteMessage":
        return cls(
            id=row["id"],
            note_id=row["note_id"],
            author=row["author"],
            kind=row["kind"],
            text=row["text"] or "",
            origin_label=row["origin_label"],
            origin_key_id=row["origin_key_id"],
            follow_up_generation_id=row["follow_up_generation_id"],
            created_at=dt_column(row["created_at"]),
            read_at=dt_column(row["read_at"]),
        )


@dataclass
class NoteTag:
    key: str
    label: str
    scope: str
    position: int

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "label": self.label, "scope": self.scope, "position": self.position}


@dataclass
class NoteCounts:
    open: int = 0
    resolved: int = 0
    unread: int = 0

    @property
    def total(self) -> int:
        return self.open + self.resolved

    def to_dict(self) -> Dict[str, int]:
        return {"open": self.open, "resolved": self.resolved, "total": self.total, "unread": self.unread}


@dataclass
class NoteActivity:
    messages: int = 0
    unread: int = 0
    follow_ups: List[str] = field(default_factory=list)
