import json
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import core_bridge

JSON_COLUMNS = {"block_ids", "addresses", "pin"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return core_bridge.generate_ulid()


def _load(row: Any) -> Dict[str, Any]:
    data = dict(row)
    for column in JSON_COLUMNS & data.keys():
        raw = data[column]
        data[column] = json.loads(raw) if isinstance(raw, str) and raw else None
    return data


def _dump(values: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: (json.dumps(value) if key in JSON_COLUMNS and value is not None else value)
        for key, value in values.items()
    }


def rows(sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    with core_bridge.database().get_cursor() as cursor:
        cursor.execute(sql, tuple(params))
        return [_load(row) for row in cursor.fetchall()]


def row(sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
    found = rows(sql, params)
    return found[0] if found else None


def execute(sql: str, params: Sequence[Any] = ()) -> None:
    with core_bridge.database().get_cursor() as cursor:
        cursor.execute(sql, tuple(params))


def insert(table: str, values: Dict[str, Any]) -> Dict[str, Any]:
    dumped = _dump(values)
    columns = ", ".join(dumped)
    marks = ", ".join("?" for _ in dumped)
    execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(dumped.values()))
    return values


def update(table: str, row_id: str, values: Dict[str, Any]) -> None:
    if not values:
        return
    dumped = _dump(values)
    assignments = ", ".join(f"{column} = ?" for column in dumped)
    execute(f"UPDATE {table} SET {assignments} WHERE id = ?", [*dumped.values(), row_id])


def get(table: str, row_id: str) -> Optional[Dict[str, Any]]:
    return row(f"SELECT * FROM {table} WHERE id = ?", (row_id,))


def delete_where(table: str, column: str, values: Iterable[str]) -> None:
    items = list(values)
    if not items:
        return
    marks = ", ".join("?" for _ in items)
    execute(f"DELETE FROM {table} WHERE {column} IN ({marks})", items)


def in_marks(values: Sequence[Any]) -> str:
    return ", ".join("?" for _ in values)


def insert_revision(values: Dict[str, Any]) -> Dict[str, Any]:
    dumped = _dump(values)
    with core_bridge.database().get_cursor() as cursor:
        cursor.execute(
            "SELECT COALESCE(MAX(number), 0) + 1 AS next FROM storyline_revisions WHERE subject_kind = ? AND subject_id = ?",
            (values["subject_kind"], values["subject_id"]),
        )
        dumped["number"] = cursor.fetchone()["next"]
        columns = ", ".join(dumped)
        marks = ", ".join("?" for _ in dumped)
        cursor.execute(f"INSERT INTO storyline_revisions ({columns}) VALUES ({marks})", list(dumped.values()))
    return {**values, "number": dumped["number"]}
