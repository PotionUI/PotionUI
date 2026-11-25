"""
DTOs for the library API.

A library item is an upload row plus the curation attached to it (tags,
collections). It carries no generation fields even when it started life as a
copy of one - see `src.features.library.operations.copy_generation_file`.
"""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class LibrarySortBy(str, Enum):
    added = "added"
    name = "name"
    size = "size"


class MadeInEditor(BaseModel):
    edit_id: str
    tool: Optional[str] = None
    revision: Optional[int] = None
    available: bool = False
    continuable: bool = False


class LibraryItem(BaseModel):
    """One resource in a user's library."""

    id: str
    filename: str
    original_filename: Optional[str] = None
    media_type: str  # 'image' | 'video' | 'audio'
    mime_type: Optional[str] = None
    url: str
    thumbnail_small: Optional[str] = None
    thumbnail_medium: Optional[str] = None
    thumbnail_large: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    size: Optional[int] = None
    created_at: Optional[str] = None
    tags: List[Dict[str, Any]] = []
    is_favorite: bool = False
    has_alpha: Optional[bool] = None
    has_audio: Optional[bool] = None
    source_generation_id: Optional[str] = None
    source_output_id: Optional[str] = None
    provenance: Optional[Dict[str, Any]] = None
    made_in_editor: Optional[MadeInEditor] = None
    notes_open: int = 0
    notes_total: int = 0
    has_unread_reply: bool = False


class LibraryListResult(BaseModel):
    """One page of a user's library."""

    items: List[LibraryItem]
    total: int
    limit: int
    offset: int


class LibraryFacets(BaseModel):
    """Counts a library page shows alongside its filters."""

    media_types: Dict[str, int] = {}
    has_open_notes: int = 0


class CopyFromGenerationRequest(BaseModel):
    """Request model for copying a generated file into the library."""

    file_id: str


class SetLibraryFavoriteRequest(BaseModel):
    is_favorite: bool


class SetLibraryTagsRequest(BaseModel):
    """Request model for replacing a library item's tags."""

    tag_ids: List[str]


class LibraryExportRequest(BaseModel):
    """Request model for exporting library items as a zip."""

    item_ids: List[str]


class BulkDeleteLibraryByCriteriaRequest(BaseModel):
    """Request to count/delete the current user's library items matching
    criteria, AND-ed: tags (all of them), age, a created date range, and
    media type."""
    tag_ids: Optional[List[str]] = None
    older_than_days: Optional[int] = None
    created_from: Optional[str] = None
    created_to: Optional[str] = None
    media_type: Optional[str] = None
