"""
Database records for the media feature.

`Upload` is the ownership/metadata row for a file sent through the
MediaLoader form field's upload flow (migration 087). It is
deliberately separate from `src.features.generation.records.File`: an upload
has no generation to belong to and is written by `MediaStore.upload_media`
rather than the pipe/output path.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from src.platform.database.rows import dt_column, row_get


def _flag_from_row(value) -> Optional[bool]:
    return None if value is None else bool(value)


def _provenance_from_row(value) -> Optional[dict]:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


@dataclass
class Upload:
    """One user-owned upload recorded in the `uploads` table (migration 087)."""

    user_id: str
    filename: str  # Unique on-disk name in storage/uploads/ (matches File.upload_media's uuid+ext)
    media_type: str  # 'image' | 'video' | 'audio'
    id: Optional[str] = None
    original_filename: Optional[str] = None  # As sent by the browser; display only, never used for path resolution
    mime_type: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    file_size: Optional[int] = None
    created_at: Optional[datetime] = None
    purpose: str = "user_upload"  # 'user_upload' | 'derived_artifact' (migration 120)
    # Paths relative to this row's own `uploads/<filename>` key, matching
    # `files.thumbnail_small/medium/large` (migration 128). NULL until a
    # thumbnail exists - synchronously for images, asynchronously for video.
    thumbnail_small: Optional[str] = None
    thumbnail_medium: Optional[str] = None
    thumbnail_large: Optional[str] = None
    # Fingerprint of the ThumbnailProfile these thumbnails were rendered under.
    thumbnail_profile: Optional[str] = None
    # sha256 hex digest of the uploaded bytes (migration 022). NULL for rows
    # written before this column existed - they never dedupe until
    # re-uploaded. Scoped to `user_id` (not global) by
    # `UploadRepository.find_by_hash`: two users uploading the same bytes get
    # two separate files, each independently deduped against their own past
    # uploads.
    content_hash: Optional[str] = None
    is_favorite: bool = False
    has_alpha: Optional[bool] = None
    has_audio: Optional[bool] = None
    source_generation_id: Optional[str] = None
    source_output_id: Optional[str] = None
    provenance: Optional[dict] = None

    @classmethod
    def from_row(cls, row) -> 'Upload':
        """Create an Upload instance from a database row."""
        return cls(
            id=row['id'],
            user_id=row['user_id'],
            filename=row['filename'],
            original_filename=row_get(row, 'original_filename'),
            media_type=row['media_type'],
            mime_type=row_get(row, 'mime_type'),
            width=row_get(row, 'width'),
            height=row_get(row, 'height'),
            duration_seconds=row_get(row, 'duration_seconds'),
            fps=row_get(row, 'fps'),
            file_size=row_get(row, 'file_size'),
            created_at=dt_column(row['created_at']),
            purpose=row_get(row, 'purpose') or "user_upload",
            thumbnail_small=row_get(row, 'thumbnail_small'),
            thumbnail_medium=row_get(row, 'thumbnail_medium'),
            thumbnail_large=row_get(row, 'thumbnail_large'),
            thumbnail_profile=row_get(row, 'thumbnail_profile'),
            content_hash=row_get(row, 'content_hash'),
            is_favorite=bool(row_get(row, 'is_favorite')),
            has_alpha=_flag_from_row(row_get(row, 'has_alpha')),
            has_audio=_flag_from_row(row_get(row, 'has_audio')),
            source_generation_id=row_get(row, 'source_generation_id'),
            source_output_id=row_get(row, 'source_output_id'),
            provenance=_provenance_from_row(row_get(row, 'provenance')),
        )
