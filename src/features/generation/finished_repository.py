from dataclasses import dataclass
from typing import List, Optional, Sequence

from src.platform.database import get_cursor

TERMINAL_STATUSES = ("completed", "failed", "cancelled")


@dataclass(frozen=True)
class FinishedRow:
    generation_id: str
    status: str
    completed_at: str
    preset_id: Optional[str]
    mode: Optional[str]
    outputs: int
    error: Optional[str]


class FinishedGenerationRepository:
    def latest(self, user_id: str) -> Optional[str]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT MAX(completed_at) FROM generations WHERE user_id = ? AND completed_at IS NOT NULL",
                (user_id,),
            )
            row = cursor.fetchone()
            return row[0] if row and row[0] else None

    def ids_at(self, user_id: str, completed_at: str) -> List[str]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT id FROM generations WHERE user_id = ? AND completed_at = ? ORDER BY id",
                (user_id, completed_at),
            )
            return [row[0] for row in cursor.fetchall()]

    def since(self, user_id: str, completed_at: str, seen: Sequence[str], limit: int) -> List[FinishedRow]:
        marks = ", ".join("?" for _ in seen)
        exclude = f" AND g.id NOT IN ({marks})" if seen else ""
        statuses = ", ".join("?" for _ in TERMINAL_STATUSES)
        sql = (
            "SELECT g.id, g.status, g.completed_at, g.preset_id, g.mode, g.error_user_message, "
            "(SELECT COUNT(*) FROM generation_files gf JOIN files f ON f.id = gf.file_id "
            "WHERE gf.generation_id = g.id AND f.is_final = 1) AS outputs "
            "FROM generations g "
            "WHERE g.user_id = ? AND g.completed_at IS NOT NULL AND g.completed_at >= ? "
            f"AND g.status IN ({statuses}){exclude} "
            "ORDER BY g.completed_at, g.id LIMIT ?"
        )
        params = [user_id, completed_at, *TERMINAL_STATUSES, *seen, limit]
        with get_cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()
        return [
            FinishedRow(
                generation_id=row["id"],
                status=row["status"],
                completed_at=str(row["completed_at"]),
                preset_id=row["preset_id"],
                mode=row["mode"],
                outputs=int(row["outputs"] or 0),
                error=(row["error_user_message"] or "The generation failed.") if row["status"] == "failed" else None,
            )
            for row in rows
        ]
