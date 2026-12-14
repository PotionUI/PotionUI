from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.platform.database import get_cursor

MEDIA_TYPES = {"image", "video", "audio"}
CHUNK = 400


@dataclass
class OutputInfo:
    id: str
    generation_id: str
    media_type: str
    index: Optional[int] = None
    fps: Optional[float] = None
    duration_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None

    @property
    def url(self) -> str:
        return f"/api/media/files/{self.id}"

    @property
    def thumbnail_url(self) -> str:
        return f"/api/media/files/{self.id}?size=medium"


@dataclass
class LibraryInfo:
    id: str
    filename: str
    media_type: str
    fps: Optional[float] = None
    duration_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    source_generation_id: Optional[str] = None
    source_output_id: Optional[str] = None

    @property
    def url(self) -> str:
        return f"/api/media/uploads/{self.filename}"


@dataclass
class GenerationInfo:
    id: str
    status: str
    cover_file_id: Optional[str] = None


def _media_type(file_type: Any) -> Optional[str]:
    value = str(file_type or "").lower()
    return value if value in MEDIA_TYPES else None


def _chunks(values: Sequence[Any]) -> Iterable[Sequence[Any]]:
    for start in range(0, len(values), CHUNK):
        yield values[start:start + CHUNK]


def _output(row: Any, generation_id: str, index: Optional[int]) -> OutputInfo:
    return OutputInfo(
        id=row["id"],
        generation_id=generation_id,
        media_type=_media_type(row["file_type"]),
        index=index,
        fps=row["fps"],
        duration_seconds=row["duration_seconds"],
        width=row["width"],
        height=row["height"],
    )


class NoteSubjects:
    def generation_exists(self, owner: str, generation_id: str) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM generations WHERE id = ? AND user_id = ?", (generation_id, owner)
            )
            return cursor.fetchone() is not None

    def generation_outputs(self, owner: str, generation_id: str) -> List[OutputInfo]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT f.* FROM files f JOIN generation_files gf ON gf.file_id = f.id "
                "JOIN generations g ON g.id = gf.generation_id "
                "WHERE gf.generation_id = ? AND g.user_id = ? ORDER BY f.created_at ASC, f.id ASC",
                (generation_id, owner),
            )
            rows = [row for row in cursor.fetchall() if _media_type(row["file_type"])]
        finals = [row for row in rows if row["is_final"]]
        return [_output(row, generation_id, index) for index, row in enumerate(finals or rows)]

    def output(self, owner: str, output_id: str) -> Optional[OutputInfo]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT f.*, gf.generation_id AS _generation_id FROM files f "
                "JOIN generation_files gf ON gf.file_id = f.id JOIN generations g ON g.id = gf.generation_id "
                "WHERE f.id = ? AND g.user_id = ? ORDER BY gf.created_at ASC, gf.id ASC LIMIT 1",
                (output_id, owner),
            )
            row = cursor.fetchone()
        if row is None or not _media_type(row["file_type"]):
            return None
        generation_id = row["_generation_id"]
        for candidate in self.generation_outputs(owner, generation_id):
            if candidate.id == output_id:
                return candidate
        return _output(row, generation_id, None)

    def outputs(self, owner: str, output_ids: Sequence[str]) -> Dict[str, OutputInfo]:
        found: Dict[str, OutputInfo] = {}
        owning: Dict[str, str] = {}
        for chunk in _chunks(list(dict.fromkeys(output_ids))):
            with get_cursor() as cursor:
                cursor.execute(
                    "SELECT f.id AS id, gf.generation_id AS generation_id FROM files f "
                    "JOIN generation_files gf ON gf.file_id = f.id JOIN generations g ON g.id = gf.generation_id "
                    f"WHERE f.id IN ({','.join('?' * len(chunk))}) AND g.user_id = ? "
                    "ORDER BY gf.created_at ASC, gf.id ASC",
                    (*chunk, owner),
                )
                for row in cursor.fetchall():
                    owning.setdefault(row["id"], row["generation_id"])
        by_generation: Dict[str, List[str]] = {}
        for output_id, generation_id in owning.items():
            by_generation.setdefault(generation_id, []).append(output_id)
        for generation_id, wanted in by_generation.items():
            members = {info.id: info for info in self.generation_outputs(owner, generation_id)}
            for output_id in wanted:
                if output_id in members:
                    found[output_id] = members[output_id]
        return found

    def library_item(self, owner: str, item_id: str) -> Optional[LibraryInfo]:
        return self.library_items(owner, [item_id]).get(item_id)

    def library_items(self, owner: str, item_ids: Sequence[str]) -> Dict[str, LibraryInfo]:
        found: Dict[str, LibraryInfo] = {}
        for chunk in _chunks(list(dict.fromkeys(item_ids))):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT * FROM uploads WHERE user_id = ? AND id IN ({','.join('?' * len(chunk))})",
                    (owner, *chunk),
                )
                for row in cursor.fetchall():
                    found[row["id"]] = LibraryInfo(
                        id=row["id"],
                        filename=row["filename"],
                        media_type=row["media_type"],
                        fps=row["fps"],
                        duration_seconds=row["duration_seconds"],
                        width=row["width"],
                        height=row["height"],
                        source_generation_id=row["source_generation_id"],
                        source_output_id=row["source_output_id"],
                    )
        return found

    def generations(self, owner: str, generation_ids: Sequence[str]) -> Dict[str, GenerationInfo]:
        found: Dict[str, GenerationInfo] = {}
        for chunk in _chunks(list(dict.fromkeys(generation_ids))):
            with get_cursor() as cursor:
                cursor.execute(
                    f"SELECT id, status FROM generations WHERE user_id = ? AND id IN ({','.join('?' * len(chunk))})",
                    (owner, *chunk),
                )
                for row in cursor.fetchall():
                    found[row["id"]] = GenerationInfo(id=row["id"], status=row["status"])
        for generation_id, info in found.items():
            outputs = self.generation_outputs(owner, generation_id)
            info.cover_file_id = outputs[0].id if outputs else None
        return found
